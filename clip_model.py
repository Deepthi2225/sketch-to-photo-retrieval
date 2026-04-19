"""
CLIP-based Pseudo-Siamese Network for cross-modal sketch-to-photo retrieval.

Uses CLIP ViT-B/16 visual encoder as backbone:
- 16x16 pixel patches → 14x14 patch grid (196 patches) for finer spatial resolution
- Freezes early transformer blocks (0-7) to preserve CLIP's rich visual understanding
- Fine-tunes top blocks (8-11) + layer norms for sketch-photo domain adaptation
- Separate modality projection heads for sketch vs photo branches
- 512-dim L2-normalized embeddings (compatible with existing evaluation pipeline)

CLIP preprocessing:
- Image size: 224x224
- Mean: [0.48145466, 0.4578275, 0.40821073]
- Std:  [0.26862954, 0.26130258, 0.27577711]
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD  = [0.26862954, 0.26130258, 0.27577711]
CLIP_SIZE = 224


class CLIPSiameseNet(nn.Module):
    """
    Pseudo-Siamese network using CLIP ViT-B/16 visual encoder.

    Architecture:
      - Shared CLIP visual encoder (partially frozen)
      - Separate sketch/photo projection heads for modality adaptation
      - L2-normalized 512-dim output embeddings
      - ViT-B/16: 14x14 patch grid (16px per patch) → finer spatial attention maps

    Freezing strategy:
      - Freeze: conv1, patch_dropout, ln_pre, transformer blocks 0-7
      - Train:  transformer blocks 8-11, ln_post, sketch_proj, photo_proj
    """

    def __init__(self, freeze_blocks=8, embed_dim=512,
                 clip_model='ViT-B-16', pretrained='laion2b_s34b_b88k'):
        super().__init__()

        import open_clip
        clip, _, _ = open_clip.create_model_and_transforms(
            clip_model, pretrained=pretrained
        )
        self.visual = clip.visual
        clip_dim = self.visual.output_dim  # 512 for ViT-B/16

        # Freeze early layers
        self._freeze_early_layers(freeze_blocks)

        # Modality-specific projection heads
        # Small 2-layer MLP: allows sketch/photo to occupy different subspaces
        self.sketch_proj = nn.Sequential(
            nn.Linear(clip_dim, clip_dim),
            nn.GELU(),
            nn.Linear(clip_dim, embed_dim),
        )
        self.photo_proj = nn.Sequential(
            nn.Linear(clip_dim, clip_dim),
            nn.GELU(),
            nn.Linear(clip_dim, embed_dim),
        )

        # Init projection heads close to identity to avoid disrupting CLIP features early
        for proj in (self.sketch_proj, self.photo_proj):
            nn.init.eye_(proj[0].weight)
            nn.init.zeros_(proj[0].bias)
            nn.init.eye_(proj[2].weight)
            nn.init.zeros_(proj[2].bias)

    def _freeze_early_layers(self, freeze_blocks):
        """Freeze conv1, patch_dropout, ln_pre, and first `freeze_blocks` transformer blocks."""
        frozen_parts = [self.visual.conv1, self.visual.ln_pre]
        for mod in frozen_parts:
            for p in mod.parameters():
                p.requires_grad = False

        for i, block in enumerate(self.visual.transformer.resblocks):
            if i < freeze_blocks:
                for p in block.parameters():
                    p.requires_grad = False

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"[CLIPSiameseNet] Trainable: {trainable/1e6:.1f}M / {total/1e6:.1f}M params")

    def _encode(self, x):
        """Run CLIP visual encoder, return CLS token features."""
        return self.visual(x)

    def forward_sketch(self, x):
        features = self._encode(x)
        return self.sketch_proj(features)

    def forward_photo(self, x):
        features = self._encode(x)
        return self.photo_proj(features)

    def forward(self, sketch, photo, neg_photo):
        """Triplet forward: returns (anchor, positive, negative) L2-normalized embeddings."""
        emb_s  = F.normalize(self.forward_sketch(sketch),    p=2, dim=1)
        emb_p  = F.normalize(self.forward_photo(photo),      p=2, dim=1)
        emb_n  = F.normalize(self.forward_photo(neg_photo),  p=2, dim=1)
        return emb_s, emb_p, emb_n


def get_clip_transforms(split='train'):
    """
    Returns torchvision transforms using CLIP's preprocessing statistics.
    Augmentations are asymmetric: sketch branch gets minimal aug, photo branch gets more.
    """
    from torchvision import transforms

    normalize = transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD)

    if split == 'train_sketch':
        return transforms.Compose([
            transforms.Resize((CLIP_SIZE, CLIP_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            normalize,
        ])
    elif split == 'train_photo':
        return transforms.Compose([
            transforms.Resize((CLIP_SIZE, CLIP_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.RandomGrayscale(p=0.1),
            transforms.ToTensor(),
            normalize,
        ])
    else:  # test / val
        return transforms.Compose([
            transforms.Resize((CLIP_SIZE, CLIP_SIZE)),
            transforms.ToTensor(),
            normalize,
        ])
