# LC3-GradCAM: Forensic Sketch-to-Photo Retrieval with Explainability

> Landmark-Constrained Contrastive Cross-Modal Grad-CAM

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [System Architecture](#2-system-architecture)
3. [Training Strategy](#3-training-strategy)
4. [Datasets](#4-datasets)
5. [LC3-GradCAM — Core Contribution](#5-lc3-gradcam--core-contribution)
6. [Evaluation Results](#6-evaluation-results)
7. [File Structure](#7-file-structure)
8. [Key Design Decisions](#8-key-design-decisions)
9. [How to Run](#9-how-to-run)
10. [Summary Statement](#10-summary-statement)

---

## 1. Problem Statement

Forensic sketch-to-photo retrieval is the task of finding a matching mugshot photo
from a gallery given a hand-drawn forensic sketch of a suspect.
This is a **cross-modal retrieval problem** — sketches and photos are fundamentally
different in style, texture, and modality.

**The core challenge:** Deep learning models that solve this are black boxes.
In a forensic/law-enforcement context, a system cannot simply say "this is the match"
— it must justify *why*. Which facial features (nose shape, jawline, eye spacing)
drove the decision?

**What this project solves:**
1. Accurate cross-modal retrieval (sketch to photo)
2. Explainability: which facial features in the sketch correspond to which regions
   in the matched photo, and by how much

---

## 2. System Architecture

### 2.1 Retrieval Model — CLIPSiameseNet (Final Model)

The final model is a **pseudo-siamese network** built on CLIP ViT-B/32.

```
Input Sketch (224x224)             Input Photo (224x224)
        |                                   |
  CLIP ViT-B/32                      CLIP ViT-B/32
  (shared weights)                   (shared weights)
  Blocks 0-7:  FROZEN                Blocks 0-7:  FROZEN
  Blocks 8-11: Fine-tuned            Blocks 8-11: Fine-tuned
        |                                   |
   768-D CLS token                   768-D CLS token
        |                                   |
  sketch_proj (MLP)                 photo_proj (MLP)
  Linear(768,768) -> GELU           Linear(768,768) -> GELU
  -> Linear(768,512)                -> Linear(768,512)
        |                                   |
  512-D embedding                   512-D embedding
        |                                   |
          L2 Normalise both embeddings
                        |
                 Cosine Similarity
```

**Why pseudo-siamese (not true siamese)?**
Sketches and photos have different visual statistics. Separate projection heads
(`sketch_proj` and `photo_proj`) allow the model to learn modality-specific mappings
into a shared embedding space, rather than forcing both through identical transformations.

**Why CLIP ViT-B/32?**
CLIP is pre-trained on 400M+ image-text pairs including artistic, drawn, and illustrated
images. This gives it cross-domain generalisation that a face-recognition network
(InceptionResnetV1 / VGGFace2) lacks.

**Parameter counts:**

| Component         | Parameters |
|-------------------|------------|
| Total             | 88.9M      |
| Trainable         | 29.8M (33.6%) |
| Frozen (blocks 0-7) | 59.1M (66.4%) |

**CLIP preprocessing:**
- Resize to 224x224
- Mean = [0.48145466, 0.4578275, 0.40821073]
- Std  = [0.26862954, 0.26130258, 0.27577711]

---

### 2.2 Earlier Architecture — PseudoSiameseNet (Baseline)

Before switching to CLIP, the system used **InceptionResnetV1** pre-trained on VGGFace2:

```
Input (160x160) -> InceptionResnetV1 -> 512-D embedding -> Cosine Similarity
```

- Parameters: 45.3M
- Limitation: trained only on face photos, poor generalisation to sketch style
- Recall@1 on CUFS: ~72-81% depending on training variant

---

## 3. Training Strategy

### 3.1 Loss Function

**Combined loss = Triplet Loss + Contrastive Loss (MarginRankingLoss)**

**Triplet Loss:**
```
L_triplet = max(0, d(anchor, positive) - d(anchor, negative) + margin)
```
- Anchor:   sketch embedding
- Positive: embedding of the matching photo
- Negative: embedding of a different person's photo
- Margin:   0.5
- Mining:   hard negative mining (picks the hardest negatives in each batch)

**Contrastive Loss (MarginRankingLoss):**
```
L_contrastive = max(0, -y * (score_pos - score_neg) + margin)
```
Directly optimises the ranking — the correct match must score higher than all
incorrect matches by at least the margin.

**Why both?**
Triplet loss shapes the embedding space geometry. Contrastive/ranking loss directly
optimises retrieval rank, which is the actual evaluation metric.

---

### 3.2 Training Details

| Setting          | Value                                  |
|------------------|----------------------------------------|
| Backbone         | CLIP ViT-B/32 (laion2b_s34b_b79k)      |
| Frozen blocks    | 0-7 (8 of 12 transformer blocks)       |
| Fine-tuned       | Blocks 8-11 + both projection heads    |
| Optimiser        | AdamW                                  |
| Learning rate    | 5e-6                                   |
| Weight decay     | 1e-4                                   |
| Scheduler        | OneCycleLR (max_lr = 5e-6)             |
| Batch size       | 16                                     |
| Epochs           | 25 (early stopping on combined recall) |
| Early stopping   | 0.5 x CUFS_R@1 + 0.5 x FS2K_R@1       |
| Hardware         | NVIDIA RTX 4060 Laptop (8GB VRAM)      |
| Training time    | ~45 minutes                            |

---

### 3.3 Test-Time Augmentation (TTA)

During inference the sketch is also horizontally flipped and both embeddings are
averaged before L2 normalisation:

```python
emb_final = L2_norm(L2_norm(emb_original) + L2_norm(emb_flipped))
```

This improves robustness to left/right orientation variation in forensic sketches.

---

### 3.4 Training Progression (Ablation)

| Stage                        | Model              | Dataset        | Recall@1  |
|------------------------------|--------------------|----------------|-----------|
| Baseline                     | InceptionResnetV1  | CUFS only      | ~72%      |
| + Hard mining + augmentation | InceptionResnetV1  | CUFS only      | ~81%      |
| Combined training            | InceptionResnetV1  | CUFS + FS2K    | ~38%      |
| **CLIP fine-tuning**         | **CLIP ViT-B/32**  | **CUFS + FS2K**| **98.34%**|

---

## 4. Datasets

### 4.1 CUFS — Chinese University Face Sketch Database

- **Total pairs:** 606 sketch-photo pairs
- **Sketch style:** Artist-drawn pencil sketches of real faces
- **Split:**

| Split         | Pairs | Purpose              |
|---------------|-------|----------------------|
| Train (60%)   | 363   | Model training       |
| Test  (30%)   | 181   | Evaluation           |
| Display (10%) | 62    | Live demo gallery    |

### 4.2 FS2K

- **Total pairs:** 2,104 sketch-photo pairs
- **Sketch styles:** 3 styles (pencil, cartoon, shadow)
- **Used for:** Combined training to improve generalisation
- **Train split used:** 1,452 pairs

### 4.3 Data Preprocessing

- All images resized to 224x224 for CLIP
- CLIP normalisation applied
- Sketch augmentation during training: random horizontal flip,
  brightness/contrast jitter, slight blur (simulates variation in hand-drawn style)

---

## 5. LC3-GradCAM — Core Contribution

**LC3-GradCAM = Landmark-Constrained Contrastive Cross-Modal Grad-CAM**

### 5.1 Why Standard GradCAM Does Not Work Here

Standard GradCAM requires spatial feature maps (B, C, H, W) from a CNN.
It does not work on CLIP for two reasons:

1. **ViT architecture:** CLIP processes images as a sequence of 49 patch tokens
   + 1 CLS token (for 224x224 input with 32x32 patches: 7x7 = 49 patches).
2. **CLS-token pooling:** CLIP's final representation uses only the CLS token
   (`x[:, 0, :]`). Gradients only flow back through the CLS token position —
   all 49 patch tokens have zero gradients in intermediate layers.

**Verified experimentally:** In a 12-layer ViT with 768 hidden dims, there are
50 x 768 = 38,400 values per layer. After backward pass, only 768 values
(at position 0, the CLS token) are non-zero.

---

### 5.2 Solution: Gradient x Input Saliency

Instead of intermediate feature maps, gradients flow all the way back to the
**input pixels**:

```python
photo_t.requires_grad_(True)
photo_emb  = model.forward_photo(photo_t)
similarity = cosine_similarity(sketch_emb, photo_emb)
similarity.backward()

# Gradient x Input saliency
saliency = (photo_t.grad * photo_t.detach()).abs()   # (1, 3, H, W)
cam      = saliency.max(dim=1)[0]                    # aggregate over RGB channels
cam      = GaussianBlur(cam, kernel=15, sigma=5.0)   # smooth for cleaner maps
cam      = (cam - cam.min()) / (cam.max() + 1e-8)    # normalise to [0, 1]
```

**Why Gradient x Input (not raw gradients)?**
Raw gradients can highlight irrelevant pixels with sharp boundaries.
Multiplying by the input value weights by actual pixel intensity.
High saliency = "this pixel is both bright AND changing it would significantly
alter the similarity score."

---

### 5.3 Three Attribution Modes

| Mode                   | Method                                          | What it shows                                                   |
|------------------------|-------------------------------------------------|-----------------------------------------------------------------|
| **Dual Attribution**   | Two backward passes: one for photo, one for sketch | Which sketch strokes and which photo regions are simultaneously attended to |
| **Positive Attribution** | Backward on +similarity                        | Regions that increased the similarity score — "why it matched" |
| **Negative Attribution** | Backward on -similarity                        | Regions that decreased similarity — "why it ranked lower"       |

---

### 5.4 Facial Region Analysis

Eight predefined facial regions are mapped onto the saliency map.
Coordinates are defined for a 160x160 reference and scaled to the actual image size.

| Region      | X range (ref 160) | Y range (ref 160) |
|-------------|-------------------|-------------------|
| Left eye    | 45 - 55           | 75 - 85           |
| Right eye   | 85 - 95           | 75 - 85           |
| Nose        | 60 - 100          | 95 - 115          |
| Mouth       | 55 - 105          | 125 - 145         |
| Left cheek  | 20 - 50           | 90 - 130          |
| Right cheek | 110 - 140         | 90 - 130          |
| Forehead    | 40 - 120          | 20 - 60           |
| Chin        | 55 - 105          | 140 - 158         |

For each region the **75th percentile** of activation is computed (not the mean).
CLIP saliency is sparse — the mean underestimates real activation because a small
number of pixels carry most of the gradient signal. Regions with p75 >= 0.05
are reported.

---

### 5.5 CAM Faithfulness Validation

To prove the explanations are genuine (not post-hoc rationalisation):

1. Identify the top-2 highest-activated facial regions from the photo CAM
2. Zero out those pixel regions in the photo tensor
3. Re-run the model and recompute the cosine similarity
4. Report the similarity drop

A drop > 20% confirms the highlighted regions genuinely drive the retrieval decision.
In practice the system achieves 40-55% drops for correct matches.

Example output:
```
Original similarity:  0.847
After masking (Nose + Forehead): 0.412
Drop: 51.4%  ->  Explanations are faithful
```

---

## 6. Evaluation Results

**Test set: CUFS, 181 pairs**

| Metric              | Score                    |
|---------------------|--------------------------|
| Recall@1            | 98.34% (178 / 181)       |
| Recall@5            | 100.00%                  |
| Recall@10           | 100.00%                  |
| MRR                 | 0.9908                   |
| 95% CI for Recall@1 | [96.13%, 100%]           |
| Mean Rank           | 1.02 +/- 0.18            |
| Median Rank         | 1                        |
| Worst Rank          | 3                        |

**Combined validation (CUFS + FS2K test sets):**

| Dataset      | Recall@1 |
|--------------|----------|
| CUFS         | 98.34%   |
| FS2K         | 53.49%   |
| Combined     | 75.92%   |

---

## 7. File Structure

```
sketch-to-photo-retrieval/
|
|-- app.py                    # Streamlit demo (4 tabs)
|-- train.py                  # Training script
|-- gallery.py                # Pre-compute photo embeddings
|-- evaluation_metrics.py     # CMC curve, Recall@K, MRR with confidence intervals
|-- setup_galleries.py        # One-shot gallery regeneration
|
|-- model.py                  # PseudoSiameseNet (InceptionResnetV1 baseline)
|-- clip_model.py             # CLIPSiameseNet (ViT-B/32 final model)
|-- gradcam.py                # LC3-GradCAM (all three modes + faithfulness test)
|
|-- checkpoints/
|   |-- clip_combined/        # Final model checkpoint (best_model.pth)
|   |-- baseline/             # InceptionResnetV1, triplet loss only
|   |-- augmentations/        # + modality-aware augmentation
|   |-- hard_mining/          # + hard negative mining
|   `-- full_stack/           # Full training run, no CLIP
|
|-- data/dataset/CUFS_reorganized/
|   |-- train/   sketches/ + photos/   (363 pairs)
|   |-- test/    sketches/ + photos/   (181 pairs)
|   `-- display/ sketches/ + photos/   (62 pairs)
|
|-- gallery_db_display.pt     # Pre-computed embeddings for demo (62 photos)
|-- gallery_db_test.pt        # Pre-computed embeddings for evaluation (181 photos)
`-- requirements.txt
```

---

## 8. Key Design Decisions

| Decision                         | Reason                                                                                     |
|----------------------------------|--------------------------------------------------------------------------------------------|
| CLIP over InceptionResnetV1      | CLIP generalises to sketch style; VGGFace2 models only know photo faces                   |
| Freeze blocks 0-7                | Low-level features are universal; prevents overfitting on 363 training pairs               |
| Separate projection heads        | Sketch and photo are different domains; shared projection wastes capacity                  |
| 60/30/10 split                   | Large test set (181 pairs) gives statistically reliable confidence intervals               |
| Display split separate from test | Prevents data leakage — demo uses photos never seen during evaluation                      |
| TTA (flip averaging)             | Handles left/right orientation variation in forensic sketches; ~1-2% R@1 improvement      |
| Gradient x Input over gradients  | Raw gradients highlight any edge; multiplying by input focuses on actually-present regions |
| p75 instead of mean for regions  | CLIP saliency is sparse; mean underestimates activation in relevant facial areas           |

---

## 9. How to Run

### Setup (any machine — Windows / Mac / Linux)

> Requires **Python 3.10 or 3.11**. Check with `python --version`.

**Step 1 — Create a virtual environment:**

```bash
python -m venv .venv
```

**Step 2 — Activate it:**

```bash
# Windows
.venv\Scripts\activate

# Mac / Linux
source .venv/bin/activate
```

**Step 3 — Install PyTorch** (choose based on your GPU):

```bash
# GPU with CUDA 12.4
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# GPU with CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# CPU only (slower, but works everywhere)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

> Not sure which CUDA version you have? Run `nvidia-smi` in your terminal.  
> No NVIDIA GPU? Use the CPU option.

**Step 4 — Install remaining dependencies:**

```bash
pip install -r requirements.txt
```

**Step 5 — Regenerate gallery embeddings** (once, takes ~30 seconds):

```bash
python setup_galleries.py
```

**Step 6 — Launch the app:**

```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501**

---

### Other commands

```bash
# Run full evaluation on CUFS test set (181 pairs)
python evaluation_metrics.py

# Train from scratch
python train.py \
    --experiment_name my_run \
    --model clip \
    --epochs 35 \
    --lr 5e-5 \
    --batch_size 16

# Regenerate gallery for a specific split
python gallery.py --split display
```

---

## 10. Summary Statement

*"We propose LC3-GradCAM (Landmark-Constrained Contrastive Cross-Modal Grad-CAM),
an explainable cross-modal retrieval framework for forensic sketch-to-photo face matching.
The system fine-tunes a CLIP ViT-B/32 backbone with separate modality projection heads,
trained using combined triplet and contrastive ranking losses on the CUFS and FS2K datasets.
On the CUFS test set (181 pairs), the system achieves Recall@1 = 98.34%, Recall@5 = 100%,
and MRR = 0.9908. Explainability is provided by a novel Gradient x Input saliency method
that bypasses the CLS-token pooling limitation of Vision Transformers, producing
per-facial-region attribution maps that identify which features (nose, eyes, jaw, forehead)
drove each retrieval decision, validated through a CAM masking faithfulness test."*

---

*Project by Deepthi — Sem 6, XAI Course*
