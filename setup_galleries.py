"""
Regenerate all gallery databases using the best PseudoSiameseNet checkpoint.

Run this once after cloning / whenever the model checkpoint changes:

    python setup_galleries.py

This ensures that gallery embeddings and query embeddings live in the SAME
embedding space, which is required for correct similarity search.
"""
import torch
from pathlib import Path
from gallery import generate_gallery

_BASE = Path(__file__).parent
BEST_CHECKPOINT = str(_BASE / 'checkpoints/vitb16_clip/best_model.pth')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

print("=" * 60)
print("Gallery regeneration with vitb16_clip checkpoint")
print(f"Device: {DEVICE}")
print("=" * 60)

for split in ('display', 'test'):
    output = str(_BASE / f'gallery_db_{split}.pt')
    print(f"\n[{split}] -> {output}")
    generate_gallery(
        split=split,
        checkpoint_path=BEST_CHECKPOINT,
        output_path=output,
        device=DEVICE,
    )

print("\nDone. You can now run:")
print("  streamlit run app.py          # interactive demo")
print("  python evaluation_metrics.py  # full test-set evaluation")
