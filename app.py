# -*- coding: utf-8 -*-
import streamlit as st
st.set_page_config(
    layout="wide",
    page_title="LC3-GradCAM | Forensic Sketch Retrieval",
    page_icon="🔍"
)

import torch
import torch.nn.functional as F
import os
from pathlib import Path
from PIL import Image
import numpy as np
from torchvision import transforms
import torchvision.transforms.functional as TF

BASE_DIR = Path(__file__).parent

from gradcam import (
    LC3GradCAM,
    blend_heatmap,
    analyze_facial_features,
    generate_contrastive_report,
    compute_faithfulness,
    draw_feature_boxes,
)

# ── Config ─────────────────────────────────────────────────────────────────────
MODEL_CHECKPOINT = str(BASE_DIR / 'checkpoints/vitb16_clip/best_model.pth')
GALLERY_DB_PATH  = str(BASE_DIR / 'gallery_db_display.pt')
SKETCH_POOL_DIR  = str(BASE_DIR / 'data/dataset/CUFS_reorganized/display/sketches')
DEVICE           = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png')

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }

    .feat-card {
        background: #1e1e2e;
        border: 1px solid #3a3a5c;
        border-radius: 10px;
        padding: 12px 14px;
        margin-bottom: 10px;
    }
    .feat-card.strong  { border-left: 4px solid #28a745; }
    .feat-card.moderate { border-left: 4px solid #ffc107; }
    .feat-card.weak    { border-left: 4px solid #dc3545; }

    .feat-name  { font-size: 15px; font-weight: 700; color: #e0e0e0; }
    .feat-badge { font-size: 12px; padding: 2px 8px; border-radius: 10px; margin-left: 8px; }
    .badge-strong   { background:#1a4731; color:#4caf50; }
    .badge-moderate { background:#3d2e00; color:#ffc107; }
    .badge-weak     { background:#3b1010; color:#ef5350; }

    .bar-row { margin: 4px 0 2px 0; font-size: 12px; color: #aaa; }
    .bar-bg { background:#2a2a3e; border-radius:4px; height:8px; width:100%; margin-top:3px; }
    .bar-fill-sketch { background:#6c9eff; border-radius:4px; height:8px; }
    .bar-fill-photo  { background:#ff8c6c; border-radius:4px; height:8px; }

    .match-pct { font-size: 22px; font-weight: 800; color: #fff; float: right; }

    .hero-arrow {
        display:flex; flex-direction:column; align-items:center;
        justify-content:center; height:100%; padding-top:50px;
        font-size: 2rem; color: #aaa;
    }
    div[data-testid="stMetricValue"] > div { font-size: 1.3rem; }
</style>
""", unsafe_allow_html=True)

# ── Helpers ────────────────────────────────────────────────────────────────────
def _list_image_files(directory):
    if not os.path.exists(directory):
        return []
    return sorted([
        os.path.join(directory, f)
        for f in os.listdir(directory)
        if f.lower().endswith(IMAGE_EXTENSIONS)
    ])


def to_uint8(tensor, model=None):
    t = tensor.clone().detach().cpu()
    if t.dim() == 4:
        t = t.squeeze(0)
    if model is not None and type(model).__name__ == 'CLIPSiameseNet':
        from clip_model import CLIP_MEAN, CLIP_STD
        mean = torch.tensor(CLIP_MEAN).view(3, 1, 1)
        std  = torch.tensor(CLIP_STD).view(3, 1, 1)
        t = (t * std + mean).clamp(0, 1)
    else:
        t = (t * 0.5 + 0.5).clamp(0, 1)
    return (t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def _get_transform(model):
    if type(model).__name__ == 'CLIPSiameseNet':
        from clip_model import get_clip_transforms
        return get_clip_transforms('test')
    return transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def _feature_card_html(feat_name, sketch_pct, photo_pct, match_pct, strength):
    """Render a per-feature sketch↔photo comparison card."""
    badge_cls = f"badge-{strength}"
    card_cls  = f"feat-card {strength}"
    label     = feat_name.replace('_', ' ').title()
    badge_txt = {"strong": "Strong Match", "moderate": "Moderate", "weak": "Weak"}[strength]

    return f"""
<div class="{card_cls}">
  <span class="feat-name">{label}</span>
  <span class="feat-badge {badge_cls}">{badge_txt}</span>
  <span class="match-pct">{match_pct:.0f}%</span>
  <div style="clear:both; margin-top:8px;"></div>
  <div class="bar-row">Sketch attention
    <div class="bar-bg"><div class="bar-fill-sketch" style="width:{sketch_pct:.0f}%;"></div></div>
    <span style="color:#6c9eff;">{sketch_pct:.0f}%</span>
  </div>
  <div class="bar-row">Photo attention
    <div class="bar-bg"><div class="bar-fill-photo" style="width:{photo_pct:.0f}%;"></div></div>
    <span style="color:#ff8c6c;">{photo_pct:.0f}%</span>
  </div>
</div>
"""


def _build_feature_cards(sketch_feats, photo_feats):
    """
    Build feature comparison cards for all regions detected in either modality.
    Match % = geometric mean of sketch and photo normalised scores.
    """
    all_feats = set(list(sketch_feats.keys())[:6]) | set(list(photo_feats.keys())[:6])
    if not all_feats:
        return ""

    s_max = max(sketch_feats.values(), default=1.0)
    p_max = max(photo_feats.values(),  default=1.0)

    rows = []
    for feat in all_feats:
        s_raw = sketch_feats.get(feat, 0.0)
        p_raw = photo_feats.get(feat,  0.0)
        s_pct = s_raw / s_max * 100
        p_pct = p_raw / p_max * 100
        match_pct = (s_pct * p_pct) ** 0.5          # geometric mean
        strength  = "strong" if match_pct >= 60 else ("moderate" if match_pct >= 30 else "weak")
        rows.append((match_pct, feat, s_pct, p_pct, strength))

    rows.sort(reverse=True)
    return "".join(_feature_card_html(f, s, p, m, st_) for m, f, s, p, st_ in rows)


# ── Cached resources ───────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model and gallery…")
def load_resources():
    if not os.path.exists(MODEL_CHECKPOINT):
        st.error(f"Checkpoint not found: **{MODEL_CHECKPOINT}**")
        st.stop()

    ckpt    = torch.load(MODEL_CHECKPOINT, map_location=DEVICE, weights_only=False)
    _sd     = ckpt.get('model_state_dict', ckpt)
    is_clip = any('visual.transformer' in k for k in _sd.keys())

    if is_clip:
        from clip_model import CLIPSiameseNet
        model      = CLIPSiameseNet(clip_model='ViT-B-16', pretrained='laion2b_s34b_b88k').to(DEVICE)
        model_name = 'CLIP ViT-B/16'
    else:
        from model import PseudoSiameseNet
        model      = PseudoSiameseNet().to(DEVICE)
        model_name = 'InceptionResnetV1'

    if 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt['model_state_dict'])
        _epoch  = ckpt.get('epoch', '?')
        _recall = ckpt.get('best_recall', None)
    else:
        model.load_state_dict(ckpt)
        _epoch, _recall = '?', None
    model.eval()

    if not os.path.exists(GALLERY_DB_PATH):
        st.error(f"Gallery not found: **{GALLERY_DB_PATH}**\n\nRun: `python setup_galleries.py`")
        st.stop()

    vector_db = torch.load(GALLERY_DB_PATH, map_location=DEVICE, weights_only=False)
    lc3       = LC3GradCAM(model)
    return model, vector_db, lc3, _epoch, _recall, model_name


# ── Load resources ─────────────────────────────────────────────────────────────
model, vector_db, lc3, ckpt_epoch, ckpt_recall, model_name = load_resources()
transform = _get_transform(model)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Forensic Sketch Retrieval")
    st.caption("Powered by LC3-GradCAM")
    st.divider()

    sketch_files = _list_image_files(SKETCH_POOL_DIR)
    sketch_names = [os.path.basename(f) for f in sketch_files]
    if not sketch_names:
        st.error("No sketches found in display split.")
        st.stop()

    selected    = st.selectbox("Select a sketch:", sorted(sketch_names))
    sketch_path = os.path.join(SKETCH_POOL_DIR, selected)
    sketch_img  = Image.open(sketch_path).convert('RGB')
    st.image(sketch_img, use_container_width=True)

    base_name = os.path.splitext(
        selected.replace('_Sz', '').replace('-1', '').replace('_sketch', '')
    )[0]
    st.caption(f"Expected match ID: `{base_name}`")
    st.divider()
    run_btn = st.button("Run Matching", type="primary", use_container_width=True)


# ── Page header ────────────────────────────────────────────────────────────────
st.title("Forensic Sketch-to-Photo Retrieval")
st.caption(
    "Explainable cross-modal retrieval with **LC3-GradCAM** — "
    "Landmark-Constrained Contrastive Cross-Modal Grad-CAM"
)

# ── Welcome state ──────────────────────────────────────────────────────────────
if not run_btn:
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        st.markdown("---")
        st.markdown("""
### How to use this demo

1. **Select** a forensic sketch from the sidebar
2. **Click** "Run Matching" — the system searches 62 gallery photos
3. **Tab 1 — Results**: See the top 5 most similar photos and whether the correct match was found
4. **Tab 2 — Why This Match?**: Visual heatmaps + per-feature explanation (nose, eyes, jaw…)
5. **Tab 3 — Contrastive Analysis**: When rank 1 ≠ correct match, explains exactly why

---

**What is LC3-GradCAM?**

A novel explainability method that shows *which facial features* (nose, eyes, jaw, forehead…) in the sketch correspond to which regions in the matched photo — and by how much.

| Explanation Type | What it answers |
|-----------------|-----------------|
| Dual Attribution | Which sketch strokes matched which photo regions |
| Positive (why match) | Features that drove the similarity score up |
| Negative (why not match) | Features causing rejection / lower rank |

---
""")
    st.stop()


# ── Inference ──────────────────────────────────────────────────────────────────
sketch_tensor = transform(sketch_img).unsqueeze(0).to(DEVICE)
with torch.no_grad():
    emb_orig   = F.normalize(model.forward_sketch(sketch_tensor), p=2, dim=1)
    emb_flip   = F.normalize(model.forward_sketch(TF.hflip(sketch_tensor)), p=2, dim=1)
    sketch_emb = F.normalize(emb_orig + emb_flip, p=2, dim=1)

results = sorted(
    [
        {
            'photo_id': pid,
            'score':    torch.sum(sketch_emb * d['embedding'].to(DEVICE)).item(),
            'filepath': d['filepath'],
        }
        for pid, d in vector_db.items()
    ],
    key=lambda x: x['score'], reverse=True,
)

correct_rank = next(
    (i + 1 for i, r in enumerate(results)
     if os.path.splitext(r['photo_id'])[0] == base_name),
    None,
)
top5 = results[:5]
top1 = results[0]

# Pre-compute shared tensors
sketch_np       = to_uint8(sketch_tensor, model)
top1_tensor     = transform(Image.open(top1['filepath']).convert('RGB')).unsqueeze(0).to(DEVICE)
top1_np         = to_uint8(top1_tensor, model)
is_top1_correct = os.path.splitext(top1['photo_id'])[0] == base_name

# ── Rank banner ────────────────────────────────────────────────────────────────
if correct_rank == 1:
    st.success(f"Correct match found at **Rank 1**")
elif correct_rank and correct_rank <= 5:
    st.warning(f"Correct match at **Rank {correct_rank}** (within top 5)")
elif correct_rank and correct_rank <= 10:
    st.warning(f"Correct match at **Rank {correct_rank}** (within top 10)")
else:
    st.error(f"Correct match at **Rank {correct_rank}** — outside top 10")

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "Top Results",
    "Why This Match?",
    "Contrastive Analysis",
    "About & Dev Info",
])


# ════════════════════════════════════════════════════════════════
# Tab 1 — Top Results
# ════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("### Query vs. Best Match")
    h_left, h_mid, h_right = st.columns([3, 1, 3])

    with h_left:
        st.image(sketch_img, caption=f"Query Sketch — {selected}", use_container_width=True)

    with h_mid:
        color  = "#28a745" if is_top1_correct else "#fd7e14"
        label  = "✓ Correct Match" if is_top1_correct else "Rank 1"
        st.markdown(
            f"<div class='hero-arrow'>"
            f"→<br>"
            f"<span style='font-size:0.9rem;color:{color};font-weight:bold;'>{label}</span><br>"
            f"<span style='font-size:0.85rem;color:#aaa;'>Score<br>{top1['score']:.3f}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

    with h_right:
        st.image(
            Image.open(top1['filepath']).convert('RGB'),
            caption=f"{'✓ CORRECT MATCH' if is_top1_correct else top1['photo_id']} | Score: {top1['score']:.3f}",
            use_container_width=True,
        )

    st.divider()
    st.markdown("### Top 5 Retrieved Photos")
    gcols = st.columns(5)
    for i, res in enumerate(top5):
        is_corr = os.path.splitext(res['photo_id'])[0] == base_name
        with gcols[i]:
            if is_corr:
                st.markdown(
                    "<div style='background:#1a4731;border:1px solid #28a745;border-radius:6px;"
                    "text-align:center;padding:3px;font-size:12px;font-weight:bold;color:#4caf50;"
                    "margin-bottom:4px;'>✓ CORRECT</div>",
                    unsafe_allow_html=True,
                )
            st.image(Image.open(res['filepath']).convert('RGB'), use_container_width=True)
            rank_color = "#28a745" if is_corr else "#6c9eff"
            st.markdown(
                f"<div style='text-align:center;'>"
                f"<span style='color:{rank_color};font-weight:700;'>Rank {i+1}</span><br>"
                f"<span style='font-size:12px;color:#aaa;'>Score: {res['score']:.3f}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )


# ════════════════════════════════════════════════════════════════
# Tab 2 — Why This Match? (Attribution)
# ════════════════════════════════════════════════════════════════
with tab2:
    with st.spinner("Computing LC3-GradCAM attribution…"):
        photo_cam, sketch_cam, dual_sim = lc3.compute_dual_attribution(
            sketch_tensor, top1_tensor
        )

    photo_cam_vis  = lc3.apply_face_mask(photo_cam,  top1_tensor)
    sketch_cam_vis = lc3.apply_face_mask(sketch_cam, sketch_tensor)

    sketch_blend = blend_heatmap(sketch_np.copy(),  sketch_cam_vis, alpha=0.55)
    photo_blend  = blend_heatmap(top1_np.copy(),    photo_cam_vis,  alpha=0.55)
    photo_boxes  = draw_feature_boxes(top1_np.copy(), photo_cam_vis)

    photo_feats  = lc3.analyze_cam_with_face_landmarks(photo_cam_vis,  top1_tensor)
    sketch_feats = lc3.analyze_cam_with_face_landmarks(sketch_cam_vis, sketch_tensor)

    # ── Heatmap row ──────────────────────────────────────────────
    st.markdown("### Attention Maps")
    st.caption("Red/warm = high attention · Blue/cool = low attention")

    c_sk1, c_sk2, gap, c_ph1, c_ph2 = st.columns([2, 2, 0.3, 2, 2])
    with c_sk1:
        st.image(sketch_np,    caption="Sketch — original",    use_container_width=True)
    with c_sk2:
        st.image(sketch_blend, caption="Sketch — attention map", use_container_width=True)
    with c_ph1:
        st.image(top1_np,     caption="Top match — original",   use_container_width=True)
    with c_ph2:
        st.image(photo_blend, caption="Photo — attention map",  use_container_width=True)

    st.divider()

    # ── Per-feature comparison cards ────────────────────────────
    st.markdown("### Feature-by-Feature Match Analysis")
    st.caption(
        "Each card shows how strongly the model attended to that facial feature "
        "in **both** the sketch (blue) and the photo (orange). "
        "Match % = how well the two attentions agree."
    )

    cards_html = _build_feature_cards(sketch_feats, photo_feats)
    if cards_html:
        # Split into 2 columns
        all_feats = set(list(sketch_feats.keys())[:6]) | set(list(photo_feats.keys())[:6])
        s_max = max(sketch_feats.values(), default=1.0)
        p_max = max(photo_feats.values(),  default=1.0)
        rows = []
        for feat in all_feats:
            s_pct = sketch_feats.get(feat, 0.0) / s_max * 100
            p_pct = photo_feats.get(feat, 0.0)  / p_max * 100
            match_pct = (s_pct * p_pct) ** 0.5
            strength  = "strong" if match_pct >= 60 else ("moderate" if match_pct >= 30 else "weak")
            rows.append((match_pct, feat, s_pct, p_pct, strength))
        rows.sort(reverse=True)

        left_cards  = rows[:len(rows)//2 + len(rows)%2]
        right_cards = rows[len(rows)//2 + len(rows)%2:]

        card_l, card_r = st.columns(2)
        with card_l:
            for _, feat, s, p, strength in left_cards:
                match_pct = (s * p) ** 0.5
                st.markdown(_feature_card_html(feat, s, p, match_pct, strength),
                            unsafe_allow_html=True)
        with card_r:
            for _, feat, s, p, strength in right_cards:
                match_pct = (s * p) ** 0.5
                st.markdown(_feature_card_html(feat, s, p, match_pct, strength),
                            unsafe_allow_html=True)
    else:
        st.warning(
            "Feature detection threshold not met — the attention map may be diffuse. "
            "Check the heatmap above; warm (red/yellow) regions show where the model focused."
        )

    st.divider()

    # ── Faithfulness validation ──────────────────────────────────
    st.markdown("### CAM Faithfulness Validation")
    st.caption(
        "We mask the top-2 most activated regions and re-run the model. "
        "A large similarity drop confirms the highlighted regions genuinely drive the match."
    )

    with torch.no_grad():
        sk_emb_f = F.normalize(model.forward_sketch(sketch_tensor), p=2, dim=1)
    faith = compute_faithfulness(model, sk_emb_f, top1_tensor, photo_cam, DEVICE, top_k=2)

    if faith:
        f1, f2, f3 = st.columns(3)
        f1.metric("Original Similarity", f"{faith['orig_sim']:.3f}")
        f2.metric("After Masking",        f"{faith['masked_sim']:.3f}",
                  delta=f"{faith['masked_sim']-faith['orig_sim']:.3f}")
        f3.metric("Drop",                 f"{faith['drop_pct']:.1f}%")
        regions_str = " + ".join(faith['masked_regions'])
        verdict = "✓ Explanations are faithful" if faith['drop_pct'] > 20 else "△ Mild drop — features are distributed"
        st.caption(f"Regions masked: **{regions_str}** · {verdict}")

    st.divider()

    # ── Bounding boxes ───────────────────────────────────────────
    st.markdown("### Detected Facial Regions")
    _, bcol, _ = st.columns([1, 2, 1])
    with bcol:
        st.image(photo_boxes, caption="Activated facial regions (bounding boxes)", use_container_width=True)


# ════════════════════════════════════════════════════════════════
# Tab 3 — Contrastive Analysis
# ════════════════════════════════════════════════════════════════
with tab3:
    if correct_rank == 1:
        st.success("The correct match is already at **Rank 1** — no contrastive analysis needed.")
        st.markdown(
            f"The model perfectly identified **{base_name}** as the best match "
            f"with similarity score **{top1['score']:.3f}**."
        )
        st.info(
            "Contrastive analysis is only meaningful when the correct match is NOT ranked first. "
            "In this case, the model already ranked the correct photo at #1.\n\n"
            "**Go to the 'Why This Match?' tab** to see which facial features drove this correct decision."
        )
        st.divider()
        st.markdown("#### Positive vs Negative Attribution — Correct Match")
        st.caption("Even for a correct Rank 1 match, we can show what features helped vs. what could be improved.")
        with st.spinner("Computing attributions…"):
            pos_cam, sim_pos = lc3.compute_positive_attribution(sketch_tensor, top1_tensor)
            neg_cam, _       = lc3.compute_negative_attribution(sketch_tensor, top1_tensor)
            pos_cam_vis = lc3.apply_face_mask(pos_cam, top1_tensor)
            neg_cam_vis = lc3.apply_face_mask(neg_cam, top1_tensor)
        ca, cb = st.columns(2)
        with ca:
            st.image(blend_heatmap(top1_np.copy(), pos_cam_vis, alpha=0.55),
                     caption=f"(+) Features that confirmed the match | Score: {sim_pos:.3f}",
                     use_container_width=True)
        with cb:
            st.image(blend_heatmap(top1_np.copy(), neg_cam_vis, alpha=0.55),
                     caption="(-) Regions with weaker correspondence",
                     use_container_width=True)
        pos_feats = lc3.analyze_cam_with_face_landmarks(pos_cam_vis, top1_tensor)
        neg_feats = lc3.analyze_cam_with_face_landmarks(neg_cam_vis, top1_tensor)
        if pos_feats or neg_feats:
            st.divider()
            st.markdown("#### Feature breakdown")
            p_max = max(pos_feats.values(), default=1.0)
            n_max = max(neg_feats.values(), default=1.0)
            fl, fr = st.columns(2)
            with fl:
                st.markdown("**Confirmed by (+)**")
                for feat, score in list(pos_feats.items())[:4]:
                    pct = score / p_max * 100
                    st.progress(min(pct/100, 1.0),
                                text=f"{feat.replace('_',' ').title()}: {pct:.0f}%")
            with fr:
                st.markdown("**Weaker regions (−)**")
                for feat, score in list(neg_feats.items())[:4]:
                    pct = score / n_max * 100
                    st.progress(min(pct/100, 1.0),
                                text=f"{feat.replace('_',' ').title()}: {pct:.0f}%")

    elif correct_rank:
        correct_res = next(
            (r for r in results if os.path.splitext(r['photo_id'])[0] == base_name), None
        )
        if correct_res:
            correct_tensor = transform(
                Image.open(correct_res['filepath']).convert('RGB')
            ).unsqueeze(0).to(DEVICE)
            correct_np = to_uint8(correct_tensor, model)

            gap = top1['score'] - correct_res['score']
            st.markdown(
                f"### Why did Rank 1 outscore the correct match?\n"
                f"Rank 1 score: **{top1['score']:.3f}** · "
                f"Correct match (Rank {correct_rank}) score: **{correct_res['score']:.3f}** · "
                f"Gap: **{gap:.3f}**"
            )

            with st.spinner("Computing contrastive attributions…"):
                pos_top,     sim_top     = lc3.compute_positive_attribution(sketch_tensor, top1_tensor)
                neg_top,     _           = lc3.compute_negative_attribution(sketch_tensor, top1_tensor)
                pos_correct, sim_correct = lc3.compute_positive_attribution(sketch_tensor, correct_tensor)
                neg_correct, _           = lc3.compute_negative_attribution(sketch_tensor, correct_tensor)
                pos_top_vis     = lc3.apply_face_mask(pos_top,     top1_tensor)
                neg_top_vis     = lc3.apply_face_mask(neg_top,     top1_tensor)
                pos_correct_vis = lc3.apply_face_mask(pos_correct, correct_tensor)
                neg_correct_vis = lc3.apply_face_mask(neg_correct, correct_tensor)

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown(f"**Rank 1 Photo** — Score: {sim_top:.3f}")
                ca1, ca2 = st.columns(2)
                with ca1:
                    st.image(blend_heatmap(top1_np.copy(), pos_top_vis, alpha=0.55),
                             caption="(+) Why it scored high", use_container_width=True)
                with ca2:
                    st.image(blend_heatmap(top1_np.copy(), neg_top_vis, alpha=0.55),
                             caption="(−) Where it mismatches", use_container_width=True)

            with col_b:
                st.markdown(f"**Correct Match — Rank {correct_rank}** — Score: {sim_correct:.3f}")
                cb1, cb2 = st.columns(2)
                with cb1:
                    st.image(blend_heatmap(correct_np.copy(), pos_correct_vis, alpha=0.55),
                             caption="(+) Why it should match", use_container_width=True)
                with cb2:
                    st.image(blend_heatmap(correct_np.copy(), neg_correct_vis, alpha=0.55),
                             caption="(−) What differed", use_container_width=True)

            st.divider()

            top_feats     = lc3.analyze_cam_with_face_landmarks(pos_top,     top1_tensor)
            correct_feats = lc3.analyze_cam_with_face_landmarks(pos_correct, correct_tensor)
            top_miss      = lc3.analyze_cam_with_face_landmarks(neg_top,     top1_tensor)

            st.markdown("### Feature Comparison: Rank 1 vs Correct Match")
            cmp_l, cmp_r = st.columns(2)

            with cmp_l:
                st.markdown("**Rank 1 — Strong features (why it ranked first)**")
                s_max = max(sketch_feats.values(), default=1.0) if sketch_feats else 1.0
                p_max = max(top_feats.values(), default=1.0) if top_feats else 1.0
                for feat, score in list(top_feats.items())[:4]:
                    s_pct = sketch_feats.get(feat, 0.0) / s_max * 100
                    p_pct = score / p_max * 100
                    match_pct = (s_pct * p_pct) ** 0.5
                    strength  = "strong" if match_pct >= 60 else ("moderate" if match_pct >= 30 else "weak")
                    st.markdown(_feature_card_html(feat, s_pct, p_pct, match_pct, strength),
                                unsafe_allow_html=True)

            with cmp_r:
                st.markdown("**Correct Match — Feature correspondence**")
                p_max2 = max(correct_feats.values(), default=1.0) if correct_feats else 1.0
                for feat, score in list(correct_feats.items())[:4]:
                    s_pct = sketch_feats.get(feat, 0.0) / s_max * 100
                    p_pct = score / p_max2 * 100
                    match_pct = (s_pct * p_pct) ** 0.5
                    strength  = "strong" if match_pct >= 60 else ("moderate" if match_pct >= 30 else "weak")
                    st.markdown(_feature_card_html(feat, s_pct, p_pct, match_pct, strength),
                                unsafe_allow_html=True)

            st.divider()
            st.markdown("### Summary")
            report = generate_contrastive_report(
                top_feats, top_miss, correct_feats,
                sim_top, sim_correct, correct_rank
            )
            st.info(report)

    else:
        st.info("Correct match not found in gallery.")


# ════════════════════════════════════════════════════════════════
# Tab 4 — About & Developer Info
# ════════════════════════════════════════════════════════════════
with tab4:
    col_about, col_dev = st.columns([1, 1])

    with col_about:
        st.markdown("## About This Project")
        st.markdown("""
**LC3-GradCAM** (Landmark-Constrained Contrastive Cross-Modal Grad-CAM) is a novel
explainability framework for forensic sketch-to-photo face retrieval.

#### What it does
- Retrieves the most similar mugshot photos from a gallery given a hand-drawn forensic sketch
- Explains *why* a match was made — which facial regions (nose, eyes, jaw…) drove the decision
- Provides positive ("why match") and negative ("why not match") explanations

#### Why it matters
Standard deep retrieval models are black boxes — they cannot justify their decisions.
In forensics, this is unacceptable. LC3-GradCAM turns the retrieval decision into an
auditable, feature-level explanation.

#### Core architecture
| Component | Details |
|-----------|---------|
| Backbone | CLIP ViT-B/16 (laion2b_s34b_b88k) |
| Training loss | CombinedLoss: TripletMarginLoss(margin=0.5) + 0.5 × MarginRankingLoss(margin=1.0) |
| Embedding | 512-D L2-normalised, cosine similarity |
| Explainability | LC3-GradCAM: 60% GradCAM + 25% Per-head attention + 15% Attention rollout |
| Dataset | CUFS only — 363 train / 181 test / 62 display (60/30/10 split) |

#### Results (CUFS test set, 181 pairs)
| Metric | Score |
|--------|-------|
| Recall@1 | 93.92% (170/181) |
| Recall@5 | 100% |
| Recall@10 | 100% |
| MRR | 0.9655 |
| Mean Rank | 1.09 |
| Max Rank | 4 |
""")

    with col_dev:
        st.markdown("## Developer Info")

        st.markdown("#### Model & Checkpoint")
        st.code(f"""Backbone:    {model_name}
Checkpoint:  {MODEL_CHECKPOINT}
Epoch:       {ckpt_epoch}
Recall@1:    {f"{ckpt_recall:.1%}" if ckpt_recall else "N/A"}
Gallery:     {GALLERY_DB_PATH}  ({len(vector_db)} photos)
Device:      {DEVICE}
Sketch pool: {SKETCH_POOL_DIR}""", language="text")

        st.markdown("#### Dataset Split")
        st.markdown("""
| Split | Pairs | Purpose |
|-------|-------|---------|
| Train (60%) | 363 | Model learning |
| Test (30%) | 181 | Evaluation |
| Display (10%) | 62 | This demo |
""")

        st.markdown("#### Setup Commands")
        st.code("""# Install dependencies
pip install -r requirements.txt

# Regenerate gallery embeddings (run once after cloning)
python setup_galleries.py

# Launch this demo
streamlit run app.py

# Run full evaluation on test set
python evaluation_metrics.py

# Train a new model
python train.py --experiment_name my_run --model clip --epochs 35

# Generate gallery for a specific split
python gallery.py --split display --checkpoint checkpoints/vitb16_clip/best_model.pth
""", language="bash")

        st.markdown("#### Training Details")
        st.code("""Model:         CLIPSiameseNet (ViT-B/16, freeze_blocks=8)
Dataset:       CUFS only — 363 train pairs (1452 with 4× synthetic aug)
Loss:          CombinedLoss: TripletMarginLoss(margin=0.5) + 0.5×MarginRankingLoss(margin=1.0)
Optimizer:     AdamW, lr=5e-5, weight_decay=0.001
Scheduler:     Cosine Annealing Warm Restarts, warmup=5 epochs
Epochs:        35 (best at epoch 15, patience=7)
Gradient clip: max_norm=0.5
Training time: ~35 minutes on GPU
""", language="text")

        st.markdown("#### File Structure")
        st.code("""sketch-to-photo-retrieval-vitb16/
├── app.py                  # This Streamlit demo
├── train.py                # Training script
├── gallery.py              # Gallery embedding generation
├── evaluation_metrics.py   # CMC + Recall evaluation
├── setup_galleries.py      # One-shot gallery regeneration
├── clip_model.py           # CLIPSiameseNet (ViT-B/16)
├── gradcam.py              # LC3-GradCAM implementation
├── dataset.py              # CUFS loader + synthetic augmentation
├── checkpoints/
│   └── vitb16_clip/        # Best model checkpoint (best_model.pth)
├── data/dataset/           # CUFS — train / test / display splits
├── gallery_db_test.pt      # Pre-computed test gallery embeddings
└── gallery_db_display.pt   # Pre-computed display gallery embeddings
""", language="text")
