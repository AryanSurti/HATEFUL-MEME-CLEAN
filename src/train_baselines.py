import argparse
import random
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

from .dataset import MemeDataset
from .baselines import CLIPLinear, CLIPMLP, LateFusion, CLIPOnly


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collate_batch(batch):
    images, texts, labels, ids = zip(*batch)
    labels_tensor = torch.tensor(labels, dtype=torch.float)
    return {
        "images": list(images),
        "texts": list(texts),
        "labels": labels_tensor,
        "ids": list(ids),
    }


def extract_cls_features(
    processor: CLIPProcessor,
    model: CLIPModel,
    images: List,
    texts: List[str],
    device: torch.device,
):
    inputs = processor(
        text=list(texts),
        images=list(images),
        return_tensors="pt",
        padding=True,
        truncation=True,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(
            **inputs,
            output_hidden_states=True,
            return_dict=True,
        )
    
    text_cls = outputs.text_model_output.last_hidden_state[:, 0, :]
    image_cls = outputs.vision_model_output.last_hidden_state[:, 0, :]
    
    return text_cls, image_cls


def evaluate(model, clip_model, processor, dataloader, device):
    model.eval()
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch in dataloader:
            images = batch["images"]
            texts = batch["texts"]
            labels = batch["labels"].to(device)
            
            text_cls, image_cls = extract_cls_features(
                processor, clip_model, images, texts, device
            )
            
            logits = model(text_cls, image_cls)
            probs = torch.sigmoid(logits)
            
            all_labels.extend(labels.cpu().tolist())
            all_probs.extend(probs.cpu().tolist())
    
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auc = 0.5
    return auc


def compute_pos_weight(dataset):
    labels = [int(s.get("label", 0)) for s in dataset.samples]
    pos = sum(labels)
    neg = len(labels) - pos
    return torch.tensor(neg / max(pos, 1), dtype=torch.float)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, 
                        choices=["clip_linear", "clip_mlp", "late_fusion", "clip_only"])
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--clip_backbone", type=str, default="openai/clip-vit-large-patch14")
    args = parser.parse_args()

    set_seed(args.seed)
    base_dir = Path(__file__).resolve().parent.parent
    train_path = base_dir / "archive" / "data" / "train.jsonl"
    dev_path = base_dir / "archive" / "data" / "dev.jsonl"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = MemeDataset(str(train_path), require_label=True)
    dev_ds = MemeDataset(str(dev_path), require_label=True)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=0, collate_fn=collate_batch
    )
    dev_loader = DataLoader(
        dev_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=0, collate_fn=collate_batch
    )

    print(f"Loading CLIP: {args.clip_backbone}")
    processor = CLIPProcessor.from_pretrained(args.clip_backbone)
    clip_model = CLIPModel.from_pretrained(args.clip_backbone)
    clip_model.eval()
    for p in clip_model.parameters():
        p.requires_grad = False
    clip_model.to(device)

    text_dim = clip_model.config.text_config.hidden_size
    vision_dim = clip_model.config.vision_config.hidden_size

    if args.model == "clip_linear":
        model = CLIPLinear(text_dim=text_dim, vision_dim=vision_dim, dropout=args.dropout)
    elif args.model == "clip_mlp":
        model = CLIPMLP(text_dim=text_dim, vision_dim=vision_dim, dropout=args.dropout)
    elif args.model == "late_fusion":
        model = LateFusion(text_dim=text_dim, vision_dim=vision_dim, dropout=args.dropout)
    elif args.model == "clip_only":
        model = CLIPOnly(text_dim=text_dim, vision_dim=vision_dim)
    
    model = model.to(device)
    print(f"Model: {args.model}, params: {sum(p.numel() for p in model.parameters()):,}")

    pos_weight = compute_pos_weight(train_ds).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=2, min_lr=1e-7
    )

    best_auc = 0.0
    patience_counter = 0
    save_path = base_dir / f"baseline_{args.model}_seed{args.seed}.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}", leave=False):
            images = batch["images"]
            texts = batch["texts"]
            labels = batch["labels"].to(device)

            text_cls, image_cls = extract_cls_features(
                processor, clip_model, images, texts, device
            )
            
            logits = model(text_cls, image_cls)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item() * labels.size(0)

        train_loss = epoch_loss / len(train_ds)
        dev_auc = evaluate(model, clip_model, processor, dev_loader, device)
        scheduler.step(dev_auc)

        print(f"Epoch {epoch}: loss={train_loss:.4f}, dev_auc={dev_auc:.4f}")

        if dev_auc > best_auc:
            best_auc = dev_auc
            patience_counter = 0
            torch.save({
                "model_state": model.state_dict(),
                "config": {"model": args.model, "seed": args.seed},
                "best_auc": best_auc,
            }, save_path)
            print(f"  New best: {dev_auc:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

    print(f"\n{'='*50}")
    print(f"Model: {args.model}")
    print(f"Seed: {args.seed}")
    print(f"Best AUROC: {best_auc:.4f}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()

