"""
Generate gallery database for sketch-to-photo retrieval.

Supports different splits: train, test, display
Creates separate gallery databases for each purpose.
"""
import torch
import os
from pathlib import Path
import argparse
from PIL import Image
from torchvision import transforms
from facenet_pytorch import MTCNN
from model import PseudoSiameseNet
from tqdm import tqdm

_BASE = Path(__file__).parent


IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png')


def _list_image_files(directory):
    if not os.path.exists(directory):
        return []
    return sorted(
        [
            os.path.join(directory, f)
            for f in os.listdir(directory)
            if f.lower().endswith(IMAGE_EXTENSIONS)
        ]
    )


def generate_gallery(
    data_dir=None,
    split='display',
    checkpoint_path=None,
    output_path=None,
    device='cuda'
):
    """
    Generate gallery database from photos.
    
    Args:
        data_dir: Base data directory
        split: Which split to use ('train', 'test', 'display')
        checkpoint_path: Path to model checkpoint
        output_path: Output path for gallery database
        device: Device to use ('cuda' or 'cpu')
    """
    if data_dir is None:
        data_dir = str(_BASE / 'data/dataset/CUFS_reorganized')
    if checkpoint_path is None:
        checkpoint_path = str(_BASE / 'checkpoints/vitb16_clip/best_model.pth')
    device = torch.device(device if torch.cuda.is_available() else 'cpu')

    photos_dir = os.path.join(data_dir, split, 'photos')
    if output_path is None:
        output_path = str(_BASE / f'gallery_db_{split}.pt')
    
    print(f"Generating gallery for {split} split...")
    print(f"  Photos directory: {photos_dir}")
    print(f"  Output: {output_path}")
    
    if not os.path.exists(photos_dir):
        print(f"Error: Photos directory not found: {photos_dir}")
        return None
    
    # Auto-detect model type: check state dict keys for CLIP-specific layers
    _model_type = 'pseudo_siamese'
    if os.path.exists(checkpoint_path):
        _ck = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        _sd = _ck.get('model_state_dict', _ck)
        if any('visual.transformer' in k for k in _sd.keys()):
            _model_type = 'clip'

    if _model_type == 'clip':
        from clip_model import CLIPSiameseNet, get_clip_transforms
        model = CLIPSiameseNet(clip_model='ViT-B-16', pretrained='laion2b_s34b_b88k').to(device)
        transform = get_clip_transforms('test')
        print("Model type: CLIP ViT-B/16")
    else:
        model = PseudoSiameseNet(pretrained='vggface2').to(device)
        transform = transforms.Compose([
            transforms.Resize((160, 160)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        print("Model type: PseudoSiamese (InceptionResnetV1)")

    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f"Loaded model from: {checkpoint_path}")
    else:
        print(f"Warning: Checkpoint not found, using pretrained weights")
    model.eval()

    vector_db = {}

    photo_files = _list_image_files(photos_dir)

    print(f"\nProcessing {len(photo_files)} photos...")

    for photo_path in tqdm(photo_files):
        photo_id = os.path.basename(photo_path)

        try:
            img = Image.open(photo_path).convert('RGB')
            img_tensor = transform(img).unsqueeze(0).to(device)
            
            with torch.no_grad():
                embedding = model.forward_photo(img_tensor)
                embedding = torch.nn.functional.normalize(embedding, p=2, dim=1)
            
            vector_db[photo_id] = {
                'embedding': embedding.squeeze().cpu(),
                'filepath': photo_path
            }
            
        except Exception as e:
            print(f"  Error processing {photo_id}: {e}")
    
    torch.save(vector_db, output_path)
    print(f"\nGallery saved: {output_path}")
    print(f"  Total entries: {len(vector_db)}")
    
    return vector_db


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate gallery database')
    parser.add_argument('--data_dir', type=str, default=str(_BASE / 'data/dataset/CUFS_reorganized'),
                        help='Data directory')
    parser.add_argument('--split', type=str, default='display',
                        choices=['train', 'test', 'display'],
                        help='Which split to generate gallery for')
    parser.add_argument('--checkpoint', type=str, default=str(_BASE / 'checkpoints/vitb16_clip/best_model.pth'),
                        help='Model checkpoint path')
    parser.add_argument('--output', type=str, default=None,
                        help='Output path (default: gallery_db_{split}.pt)')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use')
    parser.add_argument('--all', action='store_true',
                        help='Generate galleries for all splits')
    
    args = parser.parse_args()
    
    if args.all:
        for split in ['train', 'test', 'display']:
            generate_gallery(
                data_dir=args.data_dir,
                split=split,
                checkpoint_path=args.checkpoint,
                output_path=f'gallery_db_{split}.pt',
                device=args.device
            )
    else:
        generate_gallery(
            data_dir=args.data_dir,
            split=args.split,
            checkpoint_path=args.checkpoint,
            output_path=args.output,
            device=args.device
        )
