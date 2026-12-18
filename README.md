<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="logo-dark.svg">
    <img src="logo-light.svg" width="720" alt="Sketchy Evidence: explainable forensic sketch-to-photo retrieval">
  </picture>
</p>

<p align="center"><i>A sketch goes in. Evidence comes out.</i></p>

<p align="center">
  Finds the photo that matches a hand-drawn face sketch,<br>
  and shows <b>which facial regions supported the match</b>.
</p>

---

- **Model:** pseudo-Siamese network on CLIP ViT-B/16
- **Result:** 93.92% Recall@1 on the CUFS test set (170 of 181 sketches)
- **Explanations:** LC3-GradCAM (Landmark-Constrained Contrastive Cross-Modal Grad-CAM)
- **Demo:** Streamlit app

## Contents

1. [The problem](#the-problem)
2. [Results](#results)
3. [How retrieval works](#how-retrieval-works)
4. [How the explanations work](#how-the-explanations-work)
5. [Training](#training)
6. [Data](#data)
7. [Setup](#setup)
8. [Project structure](#project-structure)
9. [Limitations and next steps](#limitations-and-next-steps)

## The problem

A sketch and a photo of the same person look very different in texture, colour and style. This makes matching them a **cross-modal retrieval** problem.

Accuracy alone is not enough for forensic use. An investigator also needs to know why the system suggested a photo, so this project explains each match by facial region.

## Results

CUFS test set, 181 sketch-photo pairs, best checkpoint (epoch 15):

| Metric | Score |
| --- | --- |
| Recall@1 | 93.92% (170 / 181) |
| Recall@5 | 100% |
| Recall@10 | 100% |
| MRR | 0.9655 |
| Mean rank | 1.09 |
| Worst rank | 4 |

The correct photo was always in the top 4.

## How retrieval works

```
Sketch (224x224)              Photo (224x224)
       |                             |
       +---- CLIP ViT-B/16 ----------+      shared encoder
       |                             |
  Sketch MLP head              Photo MLP head     separate heads
       |                             |
  512-D embedding              512-D embedding
       |                             |
       +----- Cosine similarity -----+
                     |
             Ranked photo matches
```

**Why pseudo-Siamese?** Both inputs share one CLIP encoder, but sketches and photos each have their own projection head. This lets each head adapt to its own image style.

**Why CLIP?** It is pre-trained on a large and varied set of images, not only face photos.

**Why ViT-B/16?** It splits a 224x224 image into a 14x14 grid (196 patches), which gives more detailed heatmaps than the 7x7 grid of ViT-B/32.

| Part | Parameters |
| --- | --- |
| Total | 87.2M |
| Trainable | 29.9M (34.3%) |
| Frozen | 57.3M (65.7%) |

The patch embedding layer and transformer blocks 0-7 are frozen. Blocks 8-11 and both projection heads are trained.

When searching, the sketch embedding is averaged with the embedding of its mirror image.

## How the explanations work

Standard Grad-CAM needs the spatial feature maps of a CNN. CLIP's final output comes from a single CLS token, so at the last layer the image patches receive no useful gradient.

LC3-GradCAM works around this:

1. Compute the sketch-photo similarity and backpropagate from it.
2. Take the gradients going **into** the last three transformer blocks, where they reach the image patches.
3. Weight the patch features by these gradients to build a 14x14 heatmap.
4. Blend the heatmap with the model's attention maps.
5. Score eight facial regions.

**Blend used for positive and dual attribution:**

| Signal | Weight | What it adds |
| --- | --- | --- |
| Grad-CAM, gated by attention | 60% | What affected the similarity score |
| Strongest attention head | 25% | Sharp location detail |
| Attention rollout | 15% | Context from all 12 blocks |

**Facial regions:** left eye, right eye, nose, mouth, left cheek, right cheek, forehead and chin. Regions are placed using MTCNN face landmarks. If no face is detected, fixed positions are used.

**Three modes:**

| Mode | Question it answers |
| --- | --- |
| Positive | Why does this photo match? |
| Negative | What counted against this match? (Grad-CAM only) |
| Dual | Which regions mattered in both the sketch and the photo? |

**Checking the explanations:** the app hides the two highest-scoring regions and measures how far the similarity falls. A drop above 20% is treated as support for the explanation.

## Training

| Setting | Value |
| --- | --- |
| Backbone | CLIP ViT-B/16 (`laion2b_s34b_b88k`) |
| Loss | Triplet loss (margin 0.5) + 0.5 x margin ranking loss (margin 1.0) |
| Negatives | One random photo of a different person per sketch |
| Optimizer | AdamW, weight decay 0.001 |
| Learning rate | 5e-5 peak |
| Schedule | 5 warm-up epochs, then cosine annealing with warm restarts |
| Batch size | 16 |
| Epochs | 35 (best at epoch 15) |
| Gradient clipping | Max norm 0.5 |

The saved run started from an earlier checkpoint of the same model, with the optimizer reset. The full settings and history are in `checkpoints/vitb16_clip/`.

## Data

The reported model was trained on **CUFS**, which has 606 sketch-photo pairs:

| Split | Pairs | Used for |
| --- | --- | --- |
| Train | 363 | Training |
| Test | 181 | Evaluation |
| Display | 62 | Demo app |

The 363 training sketches are extended with 1,089 synthetic sketches, giving 1,452 training pairs.

The code also supports **FS2K**, but the results above do not use it.

CUFS and FS2K belong to their original authors. Please get them from the official sources and follow their terms of use.

## Setup

Python 3.10 or 3.11 is recommended. The model files are stored with [Git LFS](https://git-lfs.com), so install it first.

**1. Clone the repository**

```bash
git lfs install
git clone https://github.com/Deepthi2225/sketch-to-photo-retrieval.git
cd sketch-to-photo-retrieval
git lfs pull
```

**2. Create and activate a virtual environment**

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Mac or Linux
source .venv/bin/activate
```

**3. Install PyTorch** (choose one)

```bash
# NVIDIA GPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# CPU only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

**4. Install the other packages**

```bash
pip install -r requirements.txt
```

**5. Build the photo galleries** (once, or whenever the model changes)

```bash
python setup_galleries.py
```

**6. Start the app**

```bash
streamlit run app.py
```

Then open http://localhost:8501.

### Other commands

```bash
# Evaluate on the CUFS test set
python evaluation_metrics.py

# Train a new model
python train.py --experiment_name my_run --model clip --epochs 35
```

## Project structure

```
sketch-to-photo-retrieval/
|-- app.py                  Streamlit demo
|-- clip_model.py           CLIP ViT-B/16 retrieval model
|-- gradcam.py              LC3-GradCAM and the masking check
|-- train.py                Training
|-- evaluation_metrics.py   Recall@K, MRR and confidence intervals
|-- gallery.py              Builds photo embeddings
|-- setup_galleries.py      Builds the test and display galleries
|-- dataset.py              Loads sketch-photo pairs
|-- model.py                Earlier InceptionResnetV1 model
|-- baseline_model.py       Fully shared Siamese baseline
|-- reorganize_dataset.py   Prepares the CUFS splits
|-- prepare_fs2k.py         Prepares FS2K
|-- checkpoints/            Trained model, settings and history
|-- data/                   Datasets
`-- requirements.txt
```

## Limitations and next steps

- **Model selection:** the best checkpoint was chosen using the test set, so the reported score may be slightly optimistic. A separate validation set is needed.
- **Ranking loss:** the two distances passed to the margin ranking loss in `train.py` are in the wrong order, so it works against the triplet loss. The next step is to fix this, retrain and compare.
- **Dataset:** CUFS sketches are drawn closely from photos. Real forensic sketches are drawn from memory and are harder to match.
- **Use:** this is a student research project. It must not be used to identify real suspects.

---

Project by Deepthi M, Semester 6, Explainable AI course.
