import timm
import torch
import torch.nn as nn
import torchvision.models as models

from src.config import NUM_CLASSES


class CrossAttentionGate(nn.Module):
    def __init__(self, dim: int = 512, num_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(dim)
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
            nn.Sigmoid(),
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, cnn_feat: torch.Tensor, vit_feat: torch.Tensor) -> torch.Tensor:
        # cnn_feat, vit_feat: [B, dim]
        q = cnn_feat.unsqueeze(1)  # [B, 1, dim]
        kv = vit_feat.unsqueeze(1)  # [B, 1, dim]
        attended, _ = self.attn(q, kv, kv)
        cnn_ctx = self.norm1(cnn_feat + attended.squeeze(1))

        alpha = self.gate(torch.cat([cnn_ctx, vit_feat], dim=-1))
        fused = alpha * cnn_ctx + (1.0 - alpha) * vit_feat
        return self.norm2(fused)


class NeuroSightModel(nn.Module):
    def __init__(
        self,
        mode: str = "hybrid",
        vit_name: str = "vit_small_patch16_224",
        pretrained: bool = True,
        proj_dim: int = 512,
        dropout: float = 0.3,
    ):
        super().__init__()
        if mode not in {"resnet", "vit", "hybrid"}:
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode

        if mode in {"resnet", "hybrid"}:
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            resnet = models.resnet50(weights=weights)
            self.cnn_stem = nn.Sequential(
                resnet.conv1,
                resnet.bn1,
                resnet.relu,
                resnet.maxpool,
                resnet.layer1,
                resnet.layer2,
                resnet.layer3,
                resnet.layer4,
            )
            self.cnn_pool = nn.AdaptiveAvgPool2d((1, 1))
            self.cnn_proj = nn.Linear(2048, proj_dim)
        else:
            self.cnn_stem = None

        if mode in {"vit", "hybrid"}:
            self.vit = timm.create_model(vit_name, pretrained=pretrained, num_classes=0)
            vit_dim = self.vit.num_features
            self.vit_proj = nn.Linear(vit_dim, proj_dim)
        else:
            self.vit = None

        if mode == "hybrid":
            self.fusion = CrossAttentionGate(dim=proj_dim, num_heads=4, dropout=dropout)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(proj_dim, NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor, return_feat_map: bool = False):
        cnn_feat_map = None
        cnn_emb = None
        vit_emb = None

        if self.cnn_stem is not None:
            cnn_feat_map = self.cnn_stem(x)  # [B, 2048, 7, 7]
            pooled = self.cnn_pool(cnn_feat_map).flatten(1)
            cnn_emb = self.cnn_proj(pooled)

        if self.vit is not None:
            vit_out = self.vit(x)
            vit_emb = self.vit_proj(vit_out)

        if self.mode == "resnet":
            emb = cnn_emb
        elif self.mode == "vit":
            emb = vit_emb
        else:
            emb = self.fusion(cnn_emb, vit_emb)

        logits = self.classifier(emb)
        if return_feat_map:
            return logits, cnn_feat_map
        return logits
