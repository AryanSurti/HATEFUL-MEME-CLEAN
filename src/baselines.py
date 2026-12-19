import torch
import torch.nn as nn
import torch.nn.functional as F


class CLIPLinear(nn.Module):
    def __init__(self, text_dim: int = 768, vision_dim: int = 1024, dropout: float = 0.3):
        super().__init__()
        self.text_proj = nn.Linear(text_dim, 256)
        self.image_proj = nn.Linear(vision_dim, 256)
        self.classifier = nn.Linear(512, 1)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, text_cls: torch.Tensor, image_cls: torch.Tensor):
        text_feat = self.dropout(F.relu(self.text_proj(text_cls)))
        image_feat = self.dropout(F.relu(self.image_proj(image_cls)))
        combined = torch.cat([text_feat, image_feat], dim=-1)
        return self.classifier(combined).squeeze(-1)


class CLIPMLP(nn.Module):
    def __init__(self, text_dim: int = 768, vision_dim: int = 1024, hidden_dim: int = 512, dropout: float = 0.3):
        super().__init__()
        self.text_proj = nn.Linear(text_dim, 256)
        self.image_proj = nn.Linear(vision_dim, 256)
        self.mlp = nn.Sequential(
            nn.Linear(512, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
    
    def forward(self, text_cls: torch.Tensor, image_cls: torch.Tensor):
        text_feat = F.relu(self.text_proj(text_cls))
        image_feat = F.relu(self.image_proj(image_cls))
        combined = torch.cat([text_feat, image_feat], dim=-1)
        return self.mlp(combined).squeeze(-1)


class LateFusion(nn.Module):
    def __init__(self, text_dim: int = 768, vision_dim: int = 1024, hidden_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.text_encoder = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.image_encoder = nn.Sequential(
            nn.Linear(vision_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
    
    def forward(self, text_cls: torch.Tensor, image_cls: torch.Tensor):
        text_feat = self.text_encoder(text_cls)
        image_feat = self.image_encoder(image_cls)
        combined = torch.cat([text_feat, image_feat], dim=-1)
        return self.fusion(combined).squeeze(-1)


class CLIPOnly(nn.Module):
    def __init__(self, text_dim: int = 768, vision_dim: int = 1024):
        super().__init__()
        self.classifier = nn.Linear(text_dim + vision_dim, 1)
    
    def forward(self, text_cls: torch.Tensor, image_cls: torch.Tensor):
        combined = torch.cat([text_cls, image_cls], dim=-1)
        return self.classifier(combined).squeeze(-1)

