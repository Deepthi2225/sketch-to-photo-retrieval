import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import os
from pathlib import Path
import json
import random
import numpy as np
from datetime import datetime
from tqdm import tqdm
import argparse
import platform
from torchvision import transforms

_BASE = Path(__file__).parent
_DEFAULT_DATA_DIR = str(_BASE / 'data/dataset/CUFS_reorganized')

from dataset import CUFSDataset, set_seed, get_test_transform
from model import PseudoSiameseNet
from baseline_model import BaselineSiameseNet
from clip_model import CLIPSiameseNet, get_clip_transforms
from evaluation_metrics import evaluate_retrieval


def save_checkpoint(model, optimizer, epoch, metrics, args):
    """Save full checkpoint with metadata."""
    save_dir = os.path.join('checkpoints', args.experiment_name)
    os.makedirs(save_dir, exist_ok=True)

    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_recall': metrics.get('recall@1', 0.0),
        'val_metrics': metrics,
        'config': {
            'experiment_name': args.experiment_name,
            'epochs': args.epochs,
            'embedding_dim': 512,
            'margin': 0.5,
            'batch_size': args.batch_size,
        }
    }

    # Save best model
    best_path = os.path.join(save_dir, 'best_model.pth')
    torch.save(checkpoint, best_path)
    print(
        f"[SAVED] Best model -> {best_path} "
        f"(Epoch {epoch}, "
        f"Recall@1={metrics.get('recall@1', 0.0):.4f})"
    )

    # Periodic backup every 5 epochs
    if epoch % 5 == 0:
        backup_path = os.path.join(
            save_dir,
            f'checkpoint_epoch_{epoch:03d}.pth'
        )
        torch.save(checkpoint, backup_path)
        print(f"[BACKUP] Saved -> {backup_path}")


class BatchHardTripletLoss(nn.Module):
    """
    Batch-hard triplet loss with online hard negative mining.
    For each anchor, finds the hardest positive and hardest negative in the batch.
    """
    def __init__(self, margin=0.5, soft_margin=False):
        super().__init__()
        self.margin = margin
        self.soft_margin = soft_margin
    
    def forward(self, embeddings, labels):
        """
        Args:
            embeddings: (B, D) tensor of L2-normalized embeddings
            labels: (B,) tensor of person IDs
        Returns:
            loss: scalar tensor
        """
        B = embeddings.shape[0]
        
        dist_mat = torch.cdist(embeddings, embeddings)
        
        mask_pos = labels.unsqueeze(1) == labels.unsqueeze(0)
        mask_pos.fill_diagonal_(False)
        
        mask_neg = labels.unsqueeze(1) != labels.unsqueeze(0)
        
        pos_dist = dist_mat.clone()
        pos_dist[~mask_pos] = 0.0
        hardest_pos, _ = pos_dist.max(dim=1)
        
        neg_dist = dist_mat.clone()
        neg_dist[mask_neg == False] = float('inf')
        hardest_neg, _ = neg_dist.min(dim=1)
        
        if self.soft_margin:
            loss = F.softplus(hardest_pos - hardest_neg)
        else:
            loss = F.relu(hardest_pos - hardest_neg + self.margin)
        
        loss = loss[loss > 0]
        if loss.numel() == 0:
            return torch.tensor(0.0, device=embeddings.device, requires_grad=True)
        
        return loss.mean()


class CombinedLoss(nn.Module):
    """
    Combined Triplet + Contrastive loss for better gradient signal.
    """
    def __init__(self, triplet_margin=0.5, contrastive_margin=1.0):
        super().__init__()
        self.triplet_loss = nn.TripletMarginLoss(margin=triplet_margin, p=2)
        self.contrastive_loss = nn.MarginRankingLoss(margin=contrastive_margin)
    
    def forward(self, anchor, positive, negative):
        triplet = self.triplet_loss(anchor, positive, negative)
        
        d_pos = F.pairwise_distance(anchor, positive)
        d_neg = F.pairwise_distance(anchor, negative)
        target = torch.ones_like(d_pos)
        contrastive = self.contrastive_loss(d_pos, d_neg, target)
        
        return triplet + 0.5 * contrastive


def train_epoch(model, dataloader, optimizer, criterion, device, scaler, epoch, use_amp=True):
    """
    Train for one epoch with optional AMP.
    """
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch in pbar:
        sketches, photos, neg_photos, indices = batch
        sketches = sketches.to(device)
        photos = photos.to(device)
        neg_photos = neg_photos.to(device)
        
        optimizer.zero_grad()
        
        if use_amp and device.type == 'cuda':
            with autocast():
                emb_a, emb_p, emb_n = model(sketches, photos, neg_photos)
                loss = criterion(emb_a, emb_p, emb_n)
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            scaler.step(optimizer)
            scaler.update()
        else:
            emb_a, emb_p, emb_n = model(sketches, photos, neg_photos)
            loss = criterion(emb_a, emb_p, emb_n)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return total_loss / num_batches


def validate(model, data_dir, device, gallery_path=None):
    """
    Run validation by computing photo embeddings on-the-fly with the current model.
    This avoids stale gallery embeddings that would cause recall to decline as the model trains.
    Returns dict with Recall@1, Recall@5, MRR.
    """
    from PIL import Image
    from evaluation_metrics import load_test_pairs, calculate_metrics

    model.eval()
    # Use CLIP transform if model is CLIPSiameseNet
    if isinstance(model, CLIPSiameseNet):
        transform = get_clip_transforms('test')
    else:
        transform = get_test_transform()

    try:
        pairs = load_test_pairs(data_dir)
        if len(pairs) == 0:
            print(f"Validation: No test pairs found in {data_dir}")
            return {'recall@1': 0.0, 'recall@5': 0.0, 'mrr': 0.0}

        # Build gallery on-the-fly using CURRENT model weights (avoids stale embeddings)
        photos_dir = os.path.join(data_dir, 'test', 'photos')
        IMAGE_EXTS = ('.jpg', '.jpeg', '.png')
        photo_files = sorted([
            os.path.join(photos_dir, f)
            for f in os.listdir(photos_dir)
            if f.lower().endswith(IMAGE_EXTS)
        ]) if os.path.exists(photos_dir) else []

        gallery = {}
        with torch.no_grad():
            for photo_path in photo_files:
                photo_id = os.path.basename(photo_path)
                img = Image.open(photo_path).convert('RGB')
                img_tensor = transform(img).unsqueeze(0).to(device)
                emb = model.forward_photo(img_tensor)
                emb = torch.nn.functional.normalize(emb, p=2, dim=1)
                gallery[photo_id] = emb.squeeze().cpu()

        if len(gallery) == 0:
            print(f"Validation: No gallery photos found in {photos_dir}")
            return {'recall@1': 0.0, 'recall@5': 0.0, 'mrr': 0.0}

        results = []
        with torch.no_grad():
            for sketch_path, photo_path, correct_id in pairs:
                sketch_img = Image.open(sketch_path).convert('RGB')
                sketch_tensor = transform(sketch_img).unsqueeze(0).to(device)
                sketch_emb = model.forward_sketch(sketch_tensor)
                sketch_emb = torch.nn.functional.normalize(sketch_emb, p=2, dim=1).cpu()

                scores = [(gid, torch.sum(sketch_emb * gemb).item())
                          for gid, gemb in gallery.items()]
                scores.sort(key=lambda x: x[1], reverse=True)

                rank = next((i + 1 for i, (gid, _) in enumerate(scores) if gid == correct_id),
                            len(scores) + 1)
                results.append({'rank': rank})

        return calculate_metrics(results)

    except Exception as e:
        print(f"Validation error: {e}")
        return {'recall@1': 0.0, 'recall@5': 0.0, 'mrr': 0.0}


def main():
    parser = argparse.ArgumentParser(description='Train Pseudo-Siamese Network')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--epochs', type=int, default=35, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--lr', type=float, default=5e-5, help='Minimum learning rate (eta_min)')
    parser.add_argument('--max_lr', type=float, default=5e-5, help='Peak learning rate for warmup and cosine schedule')
    parser.add_argument('--weight_decay', type=float, default=0.001, help='Weight decay')
    parser.add_argument('--margin', type=float, default=0.5, help='Triplet margin')
    parser.add_argument('--data_dir', type=str, default=_DEFAULT_DATA_DIR, help='Data directory')
    parser.add_argument(
        '--dataset',
        type=str,
        default='CUFS',
        choices=['CUFS', 'FS2K', 'combined'],
        help='Dataset: CUFS, FS2K, or combined'
    )
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints', help='Checkpoint directory')
    parser.add_argument('--experiment_name', type=str, default='baseline', help='Experiment name')
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume from. Example: checkpoints/regularized_v5/best_model.pth'
    )
    parser.add_argument(
        '--reset_optimizer',
        action='store_true',
        help='Do not load optimizer state from checkpoint (use when switching datasets)'
    )
    parser.add_argument('--use_amp', action='store_true', help='Use mixed precision')
    parser.add_argument('--patience', type=int, default=7, help='Early stopping patience')
    parser.add_argument('--warmup_epochs', type=int, default=5, help='Warmup epochs')
    parser.add_argument(
        '--baseline',
        action='store_true',
        help='Train baseline fully-shared siamese'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='pseudo_siamese',
        choices=['pseudo_siamese', 'clip'],
        help='Backbone model: pseudo_siamese (InceptionResnetV1) or clip (CLIP ViT-B/16)'
    )
    parser.add_argument('--clip_freeze_blocks', type=int, default=8,
                        help='Number of CLIP transformer blocks to freeze (default: 8 of 12)')
    
    args = parser.parse_args()

    if args.baseline:
        args.experiment_name = 'baseline_siamese'

    if args.dataset == 'CUFS':
        data_dir = str(_BASE / 'data/dataset/CUFS_reorganized')
        print('Dataset: CUFS')
    elif args.dataset == 'FS2K':
        data_dir = str(_BASE / 'data/FS2K_reorganized')
        print('Dataset: FS2K')
    elif args.dataset == 'combined':
        data_dir = None
        print('Dataset: Combined CUFS + FS2K')
    
    set_seed(args.seed)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    experiment_dir = os.path.join(args.checkpoint_dir, args.experiment_name)
    os.makedirs(experiment_dir, exist_ok=True)

    if args.model == 'clip':
        sketch_transform = get_clip_transforms('train_sketch')
        photo_transform  = get_clip_transforms('train_photo')
        test_transform   = get_clip_transforms('test')
    else:
        sketch_transform = transforms.Compose([
            transforms.Resize((160, 160)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        photo_transform = transforms.Compose([
            transforms.Resize((160, 160)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.RandomGrayscale(p=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        test_transform = get_test_transform()
    
    if args.dataset == 'combined':
        cufs_train = CUFSDataset(
            data_dir=str(_BASE / 'data/dataset/CUFS_reorganized'),
            split='train',
            sketch_transform=sketch_transform,
            photo_transform=photo_transform,
            hard_negatives=True
        )
        fs2k_train = CUFSDataset(
            data_dir=str(_BASE / 'data/FS2K_reorganized'),
            split='train',
            sketch_transform=sketch_transform,
            photo_transform=photo_transform,
            hard_negatives=True,
            use_synthetic=False
        )
        train_dataset = ConcatDataset([cufs_train, fs2k_train])
        print(f'Combined: {len(train_dataset)} pairs')
        print(f'  CUFS: {len(cufs_train)} pairs')
        print(f'  FS2K: {len(fs2k_train)} pairs')
    else:
        train_dataset = CUFSDataset(
            data_dir=data_dir,
            split='train',
            sketch_transform=sketch_transform,
            photo_transform=photo_transform,
            hard_negatives=True,
            use_synthetic=(args.dataset == 'CUFS')
        )

    validation_data_dir = str(_BASE / 'data/dataset/CUFS_reorganized')
    fs2k_validation_data_dir = str(_BASE / 'data/FS2K_reorganized') if args.dataset in ('FS2K', 'combined') else None
    val_dataset = CUFSDataset(
        data_dir=validation_data_dir,
        split='test',
        sketch_transform=test_transform,
        photo_transform=test_transform,
        hard_negatives=False,
        use_synthetic=False
    )

    print(f'Training pairs: {len(train_dataset)}')
    print(f'Validation pairs: {len(val_dataset)}')

    if len(train_dataset) < 500:
        print('WARNING: Small dataset detected (<500 pairs)')
        print('Consider adding FS2K for better results')
        print('Expected peak epoch: ~10-15')
    else:
        print('Dataset size sufficient for stable training')
        print('Expected peak epoch: ~25-35')

    # Windows requires num_workers=0 to avoid
    # PermissionError WinError 5 with multiprocessing
    NUM_WORKERS = 0 if platform.system() == 'Windows' else 4
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(NUM_WORKERS > 0),
        persistent_workers=(NUM_WORKERS > 0),
        drop_last=True
    )
    
    print(f"Training samples: {len(train_dataset)}")
    
    if args.baseline:
        print('Architecture: Baseline fully-shared Siamese')
        print('Loss: TripletMarginLoss only')
        model = BaselineSiameseNet(pretrained='vggface2').to(device)
        criterion = nn.TripletMarginLoss(margin=args.margin, p=2)
    elif args.model == 'clip':
        print('Architecture: CLIP ViT-B/16 Siamese')
        print(f'Freezing first {args.clip_freeze_blocks} transformer blocks')
        model = CLIPSiameseNet(freeze_blocks=args.clip_freeze_blocks).to(device)
        criterion = CombinedLoss(triplet_margin=args.margin)
    else:
        print('Architecture: PseudoSiamese (InceptionResnetV1 + VGGFace2)')
        model = PseudoSiameseNet(pretrained='vggface2').to(device)
        criterion = CombinedLoss(triplet_margin=args.margin)
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.max_lr,
        weight_decay=args.weight_decay
    )

    start_epoch = 0
    best_recall = 0.0

    if args.resume:
        if os.path.exists(args.resume):
            print(f'Resuming from checkpoint: {args.resume}')
            checkpoint = torch.load(
                args.resume,
                map_location=device,
                weights_only=False
            )
            model.load_state_dict(checkpoint['model_state_dict'])
            if not args.reset_optimizer:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                start_epoch = checkpoint.get('epoch', 0)
                best_recall = checkpoint.get('best_recall', 0.0)
                print(f'Resumed from epoch {start_epoch}')
                print(f'Best recall so far: {best_recall:.4f}')
            else:
                print('Optimizer state reset (fresh fine-tune on new dataset)')
                print('Starting from epoch 0 with loaded model weights only')
        else:
            print(f'WARNING: Resume checkpoint not found: {args.resume}')
            print('Starting from scratch...')
    
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=args.epochs // 3,
        T_mult=2,
        eta_min=args.lr / 100
    )
    
    scaler = GradScaler() if args.use_amp and device.type == 'cuda' else None
    
    history = {
        'train_loss': [],
        'val_recall@1': [],
        'val_recall@5': [],
        'val_mrr': [],
        'lr': []
    }

    patience_counter = 0
    
    config = vars(args)
    config['device'] = str(device)
    config['num_params'] = sum(p.numel() for p in model.parameters())
    config['loss'] = 'TripletMarginLoss' if args.baseline else 'CombinedLoss(Triplet+Contrastive)'
    with open(os.path.join(experiment_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    def safe_validate(model, epoch):
        cufs_metrics = validate(model, validation_data_dir, device)
        if args.dataset == 'combined' and fs2k_validation_data_dir:
            fs2k_metrics = validate(model, fs2k_validation_data_dir, device)
            print(f"  CUFS  -> Recall@1: {cufs_metrics.get('recall@1', 0.0):.4f}  MRR: {cufs_metrics.get('mrr', 0.0):.4f}")
            print(f"  FS2K  -> Recall@1: {fs2k_metrics.get('recall@1', 0.0):.4f}  MRR: {fs2k_metrics.get('mrr', 0.0):.4f}")
            # Combined metric: equal weight on both datasets
            combined = {
                'recall@1': 0.5 * cufs_metrics.get('recall@1', 0.0) + 0.5 * fs2k_metrics.get('recall@1', 0.0),
                'recall@5': 0.5 * cufs_metrics.get('recall@5', 0.0) + 0.5 * fs2k_metrics.get('recall@5', 0.0),
                'mrr':      0.5 * cufs_metrics.get('mrr', 0.0)      + 0.5 * fs2k_metrics.get('mrr', 0.0),
                'cufs_recall@1': cufs_metrics.get('recall@1', 0.0),
                'fs2k_recall@1': fs2k_metrics.get('recall@1', 0.0),
            }
            return combined
        return cufs_metrics
    
    print(f"\n{'='*60}")
    print(f"Experiment: {args.experiment_name}")
    print(f"{'='*60}")
    
    for epoch in range(start_epoch + 1, args.epochs + 1):
        if epoch <= args.warmup_epochs:
            warmup_factor = epoch / args.warmup_epochs
            for param_group in optimizer.param_groups:
                param_group['lr'] = args.max_lr * warmup_factor
            current_lr = args.max_lr * warmup_factor
        else:
            scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']
        
        train_loss = train_epoch(
            model, train_loader, optimizer, criterion, device,
            scaler, epoch, use_amp=args.use_amp
        )
        
        history['train_loss'].append(train_loss)
        history['lr'].append(current_lr)
        
        print(f"\nEpoch {epoch}/{args.epochs}")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  LR: {current_lr:.6f}")
        
        if epoch % 5 == 0 or epoch == args.epochs:
            val_metrics = safe_validate(model, epoch)
            if val_metrics is None:
                history['val_recall@1'].append(0.0)
                history['val_recall@5'].append(0.0)
                history['val_mrr'].append(0.0)
                continue
            
            history['val_recall@1'].append(val_metrics.get('recall@1', 0.0))
            history['val_recall@5'].append(val_metrics.get('recall@5', 0.0))
            history['val_mrr'].append(val_metrics.get('mrr', 0.0))
            
            current_recall = val_metrics.get('recall@1', 0.0)
            
            print(f"  Val Recall@1: {current_recall:.4f}")
            print(f"  Val Recall@5: {val_metrics.get('recall@5', 0.0):.4f}")
            print(f"  Val MRR: {val_metrics.get('mrr', 0.0):.4f}")
            
            if val_metrics and val_metrics.get('recall@1', 0.0) > best_recall:
                best_recall = val_metrics['recall@1']
                patience_counter = 0
                save_checkpoint(model, optimizer, epoch, val_metrics, args)
            else:
                patience_counter += 1
            
            if patience_counter >= args.patience:
                print(f"\nEarly stopping at epoch {epoch}")
                break
    
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'history': history,
    }, os.path.join(experiment_dir, 'final_model.pth'))
    
    with open(os.path.join(experiment_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Training Complete")
    print(f"Best Recall@1: {best_recall:.4f}")
    print(f"Checkpoints saved to: {experiment_dir}")
    print(f"{'='*60}")
    
    return history


if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    main()
