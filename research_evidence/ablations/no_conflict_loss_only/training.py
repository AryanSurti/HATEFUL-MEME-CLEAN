import torch, pandas as pd, os
import torch.nn as nn
import json
from pathlib import Path
from typing import Optional, Tuple
from PIL import Image

class MemeDataset:
    def __init__(self, jsonl_path: str, require_label: bool = True):
        self.jsonl_path = Path(jsonl_path)
        self.base_dir = self.jsonl_path.parent.parent
        self.require_label = require_label
        self.samples = []
        
        with open(self.jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                sample = json.loads(line.strip())
                if require_label and 'label' not in sample:
                    continue
                self.samples.append(sample)
        
        print(f"Loaded {len(self.samples)} samples from {jsonl_path}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple:
        sample = self.samples[idx]
        img_path = self.base_dir / sample['img']
        image = Image.open(img_path).convert('RGB')
        text = sample.get('text', '')
        label = sample.get('label', 0)
        sample_id = sample.get('id', idx)
        return image, text, label, sample_id
import math
import torch
import torch.nn.functional as F

EDGE_TEXT_TEXT = 0
EDGE_IMG_IMG = 1
EDGE_TEXT_IMG = 2
EDGE_GLOBAL = 3

def build_graph(text_feats, image_feats, top_k=8):
    device = text_feats.device
    text_len = text_feats.shape[0]
    img_len = image_feats.shape[0]
    
    # Combine nodes + global
    node_feats = torch.cat([text_feats, image_feats], dim=0)
    global_feat = node_feats.mean(dim=0, keepdim=True)
    x = torch.cat([node_feats, global_feat], dim=0)
    
    edge_index, edge_type, edge_weight = [], [], []
    
    # Text-text chain
    for i in range(max(text_len - 1, 0)):
        edge_index.extend([(i, i + 1), (i + 1, i)])
        edge_type.extend([EDGE_TEXT_TEXT, EDGE_TEXT_TEXT])
        edge_weight.extend([0.0, 0.0])
    
    # Image-image grid
    grid = int(math.sqrt(img_len))
    for p in range(img_len):
        row, col = divmod(p, grid)
        neighbors = []
        if row > 0: neighbors.append((row - 1) * grid + col)
        if row < grid - 1: neighbors.append((row + 1) * grid + col)
        if col > 0: neighbors.append(row * grid + (col - 1))
        if col < grid - 1: neighbors.append(row * grid + (col + 1))
        
        for n in neighbors:
            edge_index.append((text_len + p, text_len + n))
            edge_type.append(EDGE_IMG_IMG)
            edge_weight.append(0.0)
    
    # Text-image edges (cosine similarity)
    if text_len > 0 and img_len > 0:
        text_norm = F.normalize(text_feats, p=2, dim=-1)
        image_norm = F.normalize(image_feats, p=2, dim=-1)
        sim = torch.matmul(text_norm, image_norm.t())
        
        k = min(top_k, img_len)
        topk_vals, topk_idx = torch.topk(sim, k=k, dim=1)
        for t in range(text_len):
            for j in range(k):
                p_idx = topk_idx[t, j].item()
                weight = topk_vals[t, j].item()
                edge_index.extend([(t, text_len + p_idx), (text_len + p_idx, t)])
                edge_type.extend([EDGE_TEXT_IMG, EDGE_TEXT_IMG])
                edge_weight.extend([weight, weight])
    
    # Global connections
    global_idx = text_len + img_len
    for node in range(global_idx):
        edge_index.extend([(global_idx, node), (node, global_idx)])
        edge_type.extend([EDGE_GLOBAL, EDGE_GLOBAL])
        edge_weight.extend([0.0, 0.0])
    
    return {
        "x": x.float(),
        "edge_index": torch.tensor(edge_index, device=device, dtype=torch.long).t(),
        "edge_type": torch.tensor(edge_type, device=device, dtype=torch.long),
        "edge_weight": torch.tensor(edge_weight, device=device, dtype=torch.float),
        "text_indices": torch.arange(text_len, device=device, dtype=torch.long),
        "image_indices": torch.arange(img_len, device=device, dtype=torch.long) + text_len,
        "global_index": torch.tensor(global_idx, device=device, dtype=torch.long),
    }
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, pos_weight=None):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.pos_weight = pos_weight
    
    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1 - probs)
        alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        focal_weight = (1 - pt) ** self.gamma
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        if self.pos_weight is not None:
            weight = torch.where(targets == 1, self.pos_weight, torch.ones_like(targets))
            bce = bce * weight
        return (alpha_t * focal_weight * bce).mean()

class ContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, text_pool, image_pool, labels):
        text_norm = F.normalize(text_pool, dim=-1)
        image_norm = F.normalize(image_pool, dim=-1)
        sim = (text_norm * image_norm).sum(dim=-1) / self.temperature
        target_sim = 1 - labels
        return F.mse_loss(torch.sigmoid(sim), target_sim)
import random
import numpy as np
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

def collate_batch(batch):
    images, texts, labels, ids = zip(*batch)
    return {"images": list(images), "texts": list(texts), 
            "labels": torch.tensor(labels, dtype=torch.float), "ids": list(ids)}

def extract_clip_features(processor, model, images, texts, device, layer_idx=-2, no_grad=False):
    inputs = processor(text=list(texts), images=list(images), return_tensors="pt", padding=True, truncation=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    if no_grad:
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True, return_dict=True)
    else:
        outputs = model(**inputs, output_hidden_states=True, return_dict=True)
    
    return (outputs.text_model_output.hidden_states[layer_idx],
            outputs.vision_model_output.hidden_states[layer_idx],
            inputs["attention_mask"])

def build_graphs_from_clip(text_hidden, vision_hidden, attention_mask, text_proj, image_proj, top_k):
    graphs = []
    for i in range(text_hidden.size(0)):
        txt_len = int(attention_mask[i].sum().item())
        text_feats = text_proj(text_hidden[i, 1:max(txt_len - 1, 1)])
        image_feats = image_proj(vision_hidden[i, 1:])
        graphs.append(build_graph(text_feats, image_feats, top_k))
    return graphs

def prepare_batch_tensors(graphs, device):
    max_nodes = max(g["x"].size(0) for g in graphs)
    batch_size = len(graphs)
    input_dim = graphs[0]["x"].size(1)
    
    node_feats = torch.zeros(batch_size, max_nodes, input_dim, device=device)
    node_mask = torch.zeros(batch_size, max_nodes, dtype=torch.bool, device=device)
    text_mask = torch.zeros(batch_size, max_nodes, dtype=torch.bool, device=device)
    image_mask = torch.zeros(batch_size, max_nodes, dtype=torch.bool, device=device)
    global_indices = torch.zeros(batch_size, dtype=torch.long, device=device)
    edge_index_list, edge_type_list, edge_weight_list = [], [], []
    
    for i, g in enumerate(graphs):
        n = g["x"].size(0)
        node_feats[i, :n] = g["x"]
        node_mask[i, :n] = True
        text_mask[i, g["text_indices"]] = True
        image_mask[i, g["image_indices"]] = True
        global_indices[i] = g["global_index"]
        edge_index_list.append(g["edge_index"])
        edge_type_list.append(g["edge_type"])
        edge_weight_list.append(g["edge_weight"])
    
    return (node_feats, node_mask, text_mask, image_mask, global_indices,
            edge_index_list, edge_type_list, edge_weight_list)

def evaluate(model, text_proj, image_proj, clip_model, processor, dataloader, device, top_k, layer_idx=-2):
    model.eval(); text_proj.eval(); image_proj.eval(); clip_model.eval()
    all_labels, all_probs = [], []
    
    with torch.no_grad():
        for batch in dataloader:
            images, texts, labels = batch["images"], batch["texts"], batch["labels"].to(device)
            text_hidden, vision_hidden, attention_mask = extract_clip_features(
                processor, clip_model, images, texts, device, layer_idx, no_grad=True)
            graphs = build_graphs_from_clip(text_hidden, vision_hidden, attention_mask, text_proj, image_proj, top_k)
            outputs = model(*prepare_batch_tensors(graphs, device))
            all_labels.extend(labels.cpu().tolist())
            all_probs.extend(torch.sigmoid(outputs["logits"]).cpu().tolist())
    
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except:
        raise
    if len(all_labels) != 500 or not np.isfinite(auc):
        raise ValueError('Invalid development evaluation')
    return {"auc": auc}

def compute_pos_weight(dataset):
    labels = [int(s.get("label", 0)) for s in dataset.samples]
    pos, neg = sum(labels), len(labels) - sum(labels)
    return torch.tensor(neg / max(pos, 1), dtype=torch.float)

def get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps, min_lr_ratio=0.1):
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(min_lr_ratio, 0.5 * (1.0 + np.cos(np.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
import torch.nn as nn
from typing import List, Tuple, Dict

class LearnableEdgeWeights(nn.Module):
    def __init__(self, num_edge_types=4, hidden_dim=64):
        super().__init__()
        self.edge_transforms = nn.ModuleList([
            nn.Sequential(nn.Linear(1, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1), nn.Sigmoid())
            for _ in range(num_edge_types)
        ])
        self.base_weights = nn.Parameter(torch.ones(num_edge_types))
    
    def forward(self, edge_weights, edge_types):
        output = torch.zeros_like(edge_weights)
        for et in range(4):
            mask = edge_types == et
            if mask.any():
                w = edge_weights[mask].unsqueeze(-1)
                transformed = self.edge_transforms[et](w).squeeze(-1)
                output[mask] = transformed * self.base_weights[et]
        return output

class GraphormerLayerV2(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model), nn.Dropout(dropout)
        )
        self.res_scale = nn.Parameter(torch.ones(1) * 0.1)
    
    def forward(self, x, attn_bias, node_mask):
        B, N, _ = x.shape
        x_norm = self.norm1(x)
        qkv = self.qkv(x_norm).view(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        scores = scores + attn_bias
        scores = scores.masked_fill(~node_mask.unsqueeze(1).unsqueeze(2), float("-inf"))
        
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, self.d_model)
        out = self.out_proj(out)
        x = x + self.res_scale * self.dropout(out)
        
        x = x + self.res_scale * self.ff(self.norm2(x))
        return x

class ModalityDropout(nn.Module):
    def __init__(self, drop_prob=0.15):
        super().__init__()
        self.drop_prob = drop_prob
    
    def forward(self, node_feats, text_mask, image_mask):
        if not self.training or self.drop_prob == 0:
            return node_feats
        output = node_feats.clone()
        for b in range(node_feats.size(0)):
            r = torch.rand(1).item()
            if r < self.drop_prob:
                output[b, text_mask[b]] = 0
            elif r < 2 * self.drop_prob:
                output[b, image_mask[b]] = 0
        return output

class ConflictDetector(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.text_proj = nn.Linear(d_model, d_model)
        self.image_proj = nn.Linear(d_model, d_model)
        self.conflict_net = nn.Sequential(
            nn.Linear(d_model * 4, d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1)
        )
    
    def forward(self, text_pool, image_pool):
        text_p = self.text_proj(text_pool)
        image_p = self.image_proj(image_pool)
        diff = text_p - image_p
        prod = text_p * image_p
        conflict_features = torch.cat([text_p, image_p, diff, prod], dim=-1)
        conflict_score = self.conflict_net(conflict_features)
        return conflict_score, conflict_features

class GraphormerModelV2(nn.Module):
    def __init__(self, input_dim, d_model=256, num_heads=8, num_layers=4, dropout=0.3, modality_drop=0.15):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        
        self.node_proj = nn.Sequential(nn.Linear(input_dim, d_model), nn.LayerNorm(d_model), nn.Dropout(dropout))
        self.layers = nn.ModuleList([GraphormerLayerV2(d_model, num_heads, dropout) for _ in range(num_layers)])
        self.edge_type_emb = nn.Embedding(4, num_heads)
        self.edge_weight_learner = LearnableEdgeWeights(4, hidden_dim=32)
        self.modality_dropout = ModalityDropout(drop_prob=modality_drop)
        self.conflict_detector = ConflictDetector(d_model, dropout)
        
        classifier_input_dim = d_model * 3 + d_model * 4 + 1
        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_dim, d_model * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, 1)
        )
        self.layer_weights = nn.Parameter(torch.ones(num_layers) / num_layers)
        self.final_norm = nn.LayerNorm(d_model)
    
    def _build_attention_bias(self, edge_index_list, edge_type_list, edge_weight_list, max_nodes, device):
        bias = torch.zeros(len(edge_index_list), self.num_heads, max_nodes, max_nodes, device=device)
        et_emb = self.edge_type_emb.weight
        
        for b, (edge_index, edge_type, edge_weight) in enumerate(zip(edge_index_list, edge_type_list, edge_weight_list)):
            if edge_index.numel() == 0:
                continue
            src, dst = edge_index[0], edge_index[1]
            edge_weight = self.edge_weight_learner(edge_weight, edge_type)
            bias[b, :, src, dst] += et_emb[edge_type].transpose(0, 1)
            
            text_img_mask = edge_type == EDGE_TEXT_IMG
            if text_img_mask.any():
                bias[b, :, src[text_img_mask], dst[text_img_mask]] += edge_weight[text_img_mask].unsqueeze(0)
        return bias
    
    def forward(self, node_feats, node_mask, text_mask, image_mask, global_indices,
                edge_index_list, edge_type_list, edge_weight_list):
        device = node_feats.device
        max_nodes = node_feats.size(1)
        
        node_feats = self.modality_dropout(node_feats, text_mask, image_mask)
        attn_bias = self._build_attention_bias(edge_index_list, edge_type_list, edge_weight_list, max_nodes, device)
        
        x = self.node_proj(node_feats)
        layer_outputs = []
        for layer in self.layers:
            x = layer(x, attn_bias, node_mask)
            layer_outputs.append(x)
        
        weights = F.softmax(self.layer_weights, dim=0)
        x = sum(w * out for w, out in zip(weights, layer_outputs))
        x = self.final_norm(x)
        
        text_pool = (x * text_mask.float().unsqueeze(-1)).sum(dim=1) / text_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        image_pool = (x * image_mask.float().unsqueeze(-1)).sum(dim=1) / image_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        global_embeds = x[torch.arange(x.size(0), device=device), global_indices]
        
        conflict_logits, conflict_features = self.conflict_detector(text_pool, image_pool)
        cosine_conflict = (1.0 - F.cosine_similarity(text_pool, image_pool, dim=-1, eps=1e-6)).unsqueeze(-1)
        
        combined = torch.cat([global_embeds, text_pool, image_pool, conflict_features, cosine_conflict], dim=-1)
        logits = self.classifier(combined).squeeze(-1)
        
        return {"logits": logits, "conflict_logits": conflict_logits.squeeze(-1),
                "text_pool": text_pool, "image_pool": image_pool}
# Configuration
BATCH_SIZE = 16
GRAD_ACCUM = 2
EPOCHS = 20
LR = 2e-4
CLIP_LR = 1e-5
NUM_LAYERS = 4
TOP_K = 8
PATIENCE = 8

# Setup
set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n{'='*60}")
print(f"Device: {device}")
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
print(f"{'='*60}\n")

# Load data
train_ds = MemeDataset(DATA / 'train.jsonl', require_label=True)
dev_ds = MemeDataset(DATA / 'dev.jsonl', require_label=True)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, collate_fn=collate_batch)
dev_loader = DataLoader(dev_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, collate_fn=collate_batch)

# Load CLIP
print("Loading CLIP...")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")

# Unfreeze last 3 layers
for p in clip_model.parameters():
    p.requires_grad = False

for attr in ["visual_projection", "text_projection"]:
    proj = getattr(clip_model, attr, None)
    if proj is not None:
        for p in proj.parameters():
            p.requires_grad = True

for layer in clip_model.vision_model.encoder.layers[-3:]:
    for p in layer.parameters():
        p.requires_grad = True
for layer in clip_model.text_model.encoder.layers[-3:]:
    for p in layer.parameters():
        p.requires_grad = True

clip_model.to(device)

# Model
text_dim = clip_model.config.text_config.hidden_size
vision_dim = clip_model.config.vision_config.hidden_size
text_proj = nn.Identity() if text_dim == text_dim else nn.Linear(text_dim, text_dim)
image_proj = nn.Linear(vision_dim, text_dim)
text_proj, image_proj = text_proj.to(device), image_proj.to(device)

model = GraphormerModelV2(
    input_dim=text_dim, d_model=256, num_heads=8, 
    num_layers=NUM_LAYERS, dropout=0.3, modality_drop=0.15
).to(device)


# Losses & Optimizer
pos_weight = compute_pos_weight(train_ds).to(device)
main_criterion = FocalLoss(alpha=0.25, gamma=2.0, pos_weight=pos_weight)
conflict_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
contrastive_criterion = ContrastiveLoss(temperature=0.07)

clip_params = [p for p in clip_model.parameters() if p.requires_grad]
graphormer_params = list(model.parameters()) + list(text_proj.parameters()) + list(image_proj.parameters())

optimizer = torch.optim.AdamW([
    {"params": clip_params, "lr": CLIP_LR, "weight_decay": 0.005},
    {"params": graphormer_params, "lr": LR, "weight_decay": 0.05}
])

total_steps = len(train_loader) * EPOCHS // GRAD_ACCUM
warmup_steps = int(total_steps * 0.1)
scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

print(f"\nStarting training for {EPOCHS} epochs...\n")

best_auc = 0.0
patience_counter = 0

import random, numpy as np
resume_file = folder / 'latest.pt'
start_epoch, best_epoch = 1, 0
if resume_file.exists():
    ck = torch.load(resume_file, map_location='cpu', weights_only=True)
    assert ck['variant'] == variant and ck['aux'] == aux_weight
    for name, module in [('model',model), ('text',text_proj), ('image',image_proj)]:
        module.load_state_dict(ck[name])
    tuned = {k for k,v in clip_model.named_parameters() if v.requires_grad}
    assert tuned == set(ck['clip'])
    clip_model.load_state_dict(ck['clip'], strict=False)
    optimizer.load_state_dict(ck['opt'])
    scheduler.load_state_dict(ck['sched'])
    history[:] = ck['history']
    best_auc, best_epoch, patience_counter = ck['best'], ck['best_epoch'], ck['stale']
    start_epoch = ck['epoch'] + 1
    random.setstate(ck['py'])
    ns = ck['numpy']
    np.random.set_state((ns[0], np.array(ns[1], dtype='uint32'), *ns[2:]))
    torch.set_rng_state(ck['cpu'])
    torch.cuda.set_rng_state(ck['cuda'])
    del ck
    print('Restored through epoch', start_epoch - 1, flush=True)
    if patience_counter >= PATIENCE:
        start_epoch = EPOCHS + 1
for epoch in range(start_epoch, EPOCHS + 1):
    model.train(); text_proj.train(); image_proj.train(); clip_model.train()
    epoch_loss = 0.0
    optimizer.zero_grad()
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")
    for step, batch in enumerate(pbar):
        images, texts, labels = batch["images"], batch["texts"], batch["labels"].to(device)
        
        text_hidden, vision_hidden, attention_mask = extract_clip_features(
            processor, clip_model, images, texts, device, layer_idx=-2)
        graphs = build_graphs_from_clip(text_hidden, vision_hidden, attention_mask, text_proj, image_proj, TOP_K)
        outputs = model(*prepare_batch_tensors(graphs, device))
        
        loss = (main_criterion(outputs["logits"], labels) +
                aux_weight * conflict_criterion(outputs["conflict_logits"], labels) +
                0.2 * contrastive_criterion(outputs["text_pool"], outputs["image_pool"], labels))
        
        (loss / GRAD_ACCUM).backward()
        
        if (step + 1) % GRAD_ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad()
        
        epoch_loss += loss.item() * labels.size(0)
        pbar.set_postfix({"loss": f"{loss.item():.3f}", "lr": f"{scheduler.get_last_lr()[0]:.1e}"})
    
    metrics = evaluate(model, text_proj, image_proj, clip_model, processor, dev_loader, device, TOP_K)
    
    print(f"Epoch {epoch}: Loss={epoch_loss/len(train_ds):.4f}, Dev AUROC={metrics['auc']:.4f}")
    
    history.append(dict(epoch=epoch, train_loss=epoch_loss/len(train_ds), dev_auc=float(metrics['auc'])))
    pd.DataFrame(history).to_csv(folder / 'history.csv', index=False)
    if metrics['auc'] > best_auc:
        best_epoch = epoch
        best_auc = metrics["auc"]
        patience_counter = 0
        
        # Save to Google Drive
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "text_proj_state": text_proj.state_dict(),
            "image_proj_state": image_proj.state_dict(),
            "variant": variant, "seed": 42,
            "backbone": "openai/clip-vit-large-patch14",
            "clip_tuned_state": {k: v.detach().cpu() for k, v in clip_model.named_parameters() if v.requires_grad},
            "best_auc": best_auc,
            "config": {"d_model": 256, "num_heads": 8, "num_layers": NUM_LAYERS, "top_k": TOP_K}
        }, folder / 'pending.pt')
        (folder / 'pending.pt').replace(folder / 'best.pt')
        
        print(f"  >>> NEW BEST! AUROC: {best_auc:.4f}")
    else:
        patience_counter += 1
    ns = np.random.get_state()
    tmp = folder / 'latest.tmp'
    torch.save(dict(variant=variant, aux=aux_weight, epoch=epoch,
        model=model.state_dict(), text=text_proj.state_dict(), image=image_proj.state_dict(),
        clip={k:v.detach() for k,v in clip_model.named_parameters() if v.requires_grad},
        opt=optimizer.state_dict(), sched=scheduler.state_dict(), history=history,
        best=float(best_auc), best_epoch=best_epoch, stale=patience_counter,
        py=random.getstate(), numpy=(ns[0],ns[1].tolist(),*ns[2:]),
        cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()), tmp)
    tmp.replace(resume_file)
    print('Saved restart checkpoint for epoch', epoch, flush=True)
    if patience_counter >= PATIENCE:
            print(f"Early stopping at epoch {epoch}")
            break

print(f"\n{'='*60}")
print(f"TRAINING COMPLETE!")
print(f"Best AUROC: {best_auc:.4f}")
