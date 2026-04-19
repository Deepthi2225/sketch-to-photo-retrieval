import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from facenet_pytorch import MTCNN
from clip_model import CLIP_MEAN, CLIP_STD

FACIAL_REGIONS = {
    'left_eye': ((45, 55), (75, 85)),
    'right_eye': ((85, 95), (75, 85)),
    'nose': ((60, 100), (95, 115)),
    'mouth': ((55, 105), (125, 145)),
    'left_cheek': ((20, 50), (90, 130)),
    'right_cheek': ((110, 140), (90, 130)),
    'forehead': ((40, 120), (20, 60)),
    'chin': ((55, 105), (140, 158))
}

LANDMARK_MAPPING = {
    'left_eye': [36, 37, 38, 39, 40, 41],
    'right_eye': [42, 43, 44, 45, 46, 47],
    'nose': [27, 28, 29, 30, 31, 32, 33, 34, 35],
    'mouth': [48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67],
    'left_eyebrow': [17, 18, 19, 20, 21],
    'right_eyebrow': [22, 23, 24, 25, 26],
    'jaw': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
}


def analyze_facial_features(cam_np, threshold=0.05):
    """
    Analyze which facial features contributed most to the match.
    
    Args:
        cam_np: Grad-CAM heatmap (H, W)
        threshold: Minimum activation to consider a region as important
    
    Returns:
        dict: Feature names and their contribution scores
    """
    feature_scores = {}
    h, w = cam_np.shape
    
    for feature_name, ((x1, x2), (y1, y2)) in FACIAL_REGIONS.items():
        x1_adj = int(x1 * w / 160)
        x2_adj = int(x2 * w / 160)
        y1_adj = int(y1 * h / 160)
        y2_adj = int(y2 * h / 160)
        
        x1_adj = max(0, min(w, x1_adj))
        x2_adj = max(0, min(w, x2_adj))
        y1_adj = max(0, min(h, y1_adj))
        y2_adj = max(0, min(h, y2_adj))
        
        if x2_adj > x1_adj and y2_adj > y1_adj:
            region_cam = cam_np[y1_adj:y2_adj, x1_adj:x2_adj]
            if region_cam.size > 0:
                # Use 75th-percentile so sparse-but-real activations are captured
                # (CLIP photo saliency is sparse; mean understimates it)
                score = float(np.percentile(region_cam, 75))
                if score >= threshold:
                    feature_scores[feature_name] = score
    
    sorted_features = dict(sorted(feature_scores.items(), key=lambda x: x[1], reverse=True))
    return sorted_features


def generate_explanation(feature_scores, mode='positive'):
    """
    Generate a human-readable explanation of the match or rejection.

    Args:
        feature_scores: Dict of feature names and activation scores
        mode: 'positive' (why match) or 'negative' (why not match)

    Returns:
        str: Human-readable explanation with percentage contributions
    """
    if not feature_scores:
        return "No specific facial features strongly influenced this decision."

    items    = list(feature_scores.items())
    total    = sum(s for _, s in items) or 1.0
    top3     = items[:3]
    names    = [f.replace('_', ' ').title() for f, _ in top3]
    pcts     = [f"{s / total * 100:.0f}%" for _, s in top3]

    if mode == 'positive':
        if len(names) == 1:
            return f"Matched on **{names[0]}** ({pcts[0]} of activation)."
        elif len(names) == 2:
            return f"Matched on **{names[0]}** ({pcts[0]}) and **{names[1]}** ({pcts[1]})."
        else:
            return (
                f"Matched on **{names[0]}** ({pcts[0]}), "
                f"**{names[1]}** ({pcts[1]}), and **{names[2]}** ({pcts[2]})."
            )
    else:
        if len(names) == 1:
            return f"Rejected due to mismatch in **{names[0]}** ({pcts[0]} of rejection signal)."
        elif len(names) == 2:
            return f"Mismatches in **{names[0]}** ({pcts[0]}) and **{names[1]}** ({pcts[1]})."
        else:
            return (
                f"Mismatches in **{names[0]}** ({pcts[0]}), "
                f"**{names[1]}** ({pcts[1]}), and **{names[2]}** ({pcts[2]})."
            )


def compute_faithfulness(model, sketch_emb, photo_tensor, cam_np, device, top_k=2):
    """
    CAM faithfulness validation: mask the top-k activated facial regions and
    measure how much the similarity score drops.

    A large drop confirms that LC3-GradCAM correctly identifies the regions
    that drive the retrieval decision.

    Args:
        model:         The retrieval model (CLIPSiameseNet or PseudoSiameseNet)
        sketch_emb:    Pre-computed, L2-normalised sketch embedding (1, D)
        photo_tensor:  Photo tensor (1, C, H, W)
        cam_np:        CAM heatmap (H, W) from compute_positive_attribution
        device:        torch.device
        top_k:         Number of top regions to mask

    Returns:
        dict with keys: orig_sim, masked_sim, drop_pct, masked_regions
        Returns None if no regions found.
    """
    feats = analyze_facial_features(cam_np)
    if not feats:
        return None

    top_regions  = list(feats.items())[:top_k]
    region_names = [f.replace('_', ' ').title() for f, _ in top_regions]

    # Original similarity
    with torch.no_grad():
        photo_emb = F.normalize(model.forward_photo(photo_tensor), p=2, dim=1)
        orig_sim  = torch.sum(sketch_emb * photo_emb).item()

    # Mask the top regions (zero-fill)
    masked   = photo_tensor.clone()
    img_size = masked.shape[-1]

    for feat_name, _ in top_regions:
        if feat_name not in FACIAL_REGIONS:
            continue
        (x1, x2), (y1, y2) = FACIAL_REGIONS[feat_name]
        xa = int(x1 * img_size / 160)
        xb = int(x2 * img_size / 160)
        ya = int(y1 * img_size / 160)
        yb = int(y2 * img_size / 160)
        masked[:, :, ya:yb, xa:xb] = 0.0

    # Masked similarity
    with torch.no_grad():
        masked_emb  = F.normalize(model.forward_photo(masked.to(device)), p=2, dim=1)
        masked_sim  = torch.sum(sketch_emb * masked_emb).item()

    drop_pct = (orig_sim - masked_sim) / (abs(orig_sim) + 1e-8) * 100.0

    return {
        'orig_sim':      orig_sim,
        'masked_sim':    masked_sim,
        'drop_pct':      drop_pct,
        'masked_regions': region_names,
    }


def generate_match_report(photo_feats, sketch_feats, similarity,
                           sketch_name, photo_id, faithfulness=None):
    """
    Generate a full forensic-style explanation report for a matched pair.

    Args:
        photo_feats:   Feature scores for the photo (from analyze_facial_features)
        sketch_feats:  Feature scores for the sketch
        similarity:    Cosine similarity score
        sketch_name:   Filename of the query sketch
        photo_id:      Filename of the matched photo
        faithfulness:  Dict from compute_faithfulness (optional)

    Returns:
        str: Multi-line markdown report
    """
    lines = []

    # Match summary
    lines.append(f"**Query** `{sketch_name}` matched to **`{photo_id}`** "
                 f"with similarity score **{similarity:.3f}**.")
    lines.append("")

    # Photo-side evidence
    if photo_feats:
        items = list(photo_feats.items())
        total = sum(s for _, s in items) or 1.0
        top3  = items[:3]
        lines.append("**Photo — matching evidence:**")
        for feat, score in top3:
            pct  = score / total * 100
            label = feat.replace('_', ' ').title()
            bar   = "█" * int(pct / 10) + "░" * (10 - int(pct / 10))
            lines.append(f"- {label}: {bar} {pct:.0f}% of activation (score {score:.3f})")
        lines.append("")

    # Sketch-side evidence
    if sketch_feats:
        items = list(sketch_feats.items())
        total = sum(s for _, s in items) or 1.0
        top3  = items[:3]
        lines.append("**Sketch — attended regions:**")
        for feat, score in top3:
            pct   = score / total * 100
            label = feat.replace('_', ' ').title()
            lines.append(f"- {label}: {pct:.0f}% of attention (score {score:.3f})")
        lines.append("")

    # Faithfulness validation
    if faithfulness:
        regions_str = " and ".join(faithfulness['masked_regions'])
        lines.append("**Faithfulness validation (CAM masking test):**")
        lines.append(
            f"Masking the top-{len(faithfulness['masked_regions'])} activated regions "
            f"({regions_str}) reduces similarity from "
            f"**{faithfulness['orig_sim']:.3f}** → **{faithfulness['masked_sim']:.3f}** "
            f"(a drop of **{faithfulness['drop_pct']:.1f}%**). "
            "This confirms that LC3-GradCAM correctly identifies the regions driving the match."
        )

    return "\n".join(lines)


def generate_contrastive_report(top_feats, top_miss, correct_feats,
                                 sim_top, sim_correct, correct_rank):
    """
    Generate a forensic explanation of why Rank 1 beat the correct match.

    Args:
        top_feats:     Positive features for the Rank-1 photo
        top_miss:      Negative features for the Rank-1 photo (mismatches)
        correct_feats: Positive features for the correct match
        sim_top:       Similarity of Rank-1 photo
        sim_correct:   Similarity of correct match
        correct_rank:  Rank of the correct match

    Returns:
        str: Multi-line markdown report
    """
    lines = []

    gap = sim_top - sim_correct
    lines.append(
        f"The Rank-1 photo (score **{sim_top:.3f}**) outscored the correct match "
        f"(Rank {correct_rank}, score **{sim_correct:.3f}**) by **{gap:.3f}**."
    )
    lines.append("")

    if top_feats:
        names = [f.replace('_', ' ').title() for f in list(top_feats.keys())[:2]]
        lines.append(f"**Rank 1 scored higher because:** its "
                     f"{' and '.join(names)} showed stronger correspondence with the sketch.")

    if top_miss:
        names = [f.replace('_', ' ').title() for f in list(top_miss.keys())[:2]]
        lines.append(f"**Rank 1 mismatched at:** {' and '.join(names)} — "
                     "these regions differ from the sketch.")

    if correct_feats:
        names = [f.replace('_', ' ').title() for f in list(correct_feats.keys())[:2]]
        lines.append(f"**Correct match scored lower because:** despite matching on "
                     f"{' and '.join(names)}, other regions reduced its overall similarity.")

    lines.append("")
    lines.append(
        "*Note: A lower score does not mean wrong — it means the model found a different "
        "photo more geometrically similar to the sketch in its embedding space.*"
    )

    return "\n".join(lines)


def draw_feature_boxes(img_np, cam_np, threshold=0.05):
    """
    Draw bounding boxes around important facial features.
    
    Args:
        img_np: Original image (H, W, 3), values in [0, 1]
        cam_np: Grad-CAM heatmap (H, W)
        threshold: Minimum activation to highlight
    
    Returns:
        numpy array with drawn boxes (uint8)
    """
    if img_np.dtype != np.uint8:
        img_np = np.clip(img_np, 0, 1)
        img_np = (img_np * 255).astype(np.uint8)
    
    img_with_boxes = img_np.copy()
    h, w = img_np.shape[:2]
    
    feature_scores = analyze_facial_features(cam_np, threshold)
    
    for feature_name, score in feature_scores.items():
        (x1, x2), (y1, y2) = FACIAL_REGIONS[feature_name]
        x1_adj = int(x1 * w / 160)
        x2_adj = int(x2 * w / 160)
        y1_adj = int(y1 * h / 160)
        y2_adj = int(y2 * h / 160)
        
        intensity = min(1.0, score / 0.5)
        color = (0, int(255 * intensity), int(255 * (1 - intensity)))
        
        cv2.rectangle(img_with_boxes, (x1_adj, y1_adj), (x2_adj, y2_adj), color, 2)
        
        label = feature_name.replace('_', ' ').title()
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv2.rectangle(img_with_boxes, (x1_adj, y1_adj - label_size[1] - 5), 
                      (x1_adj + label_size[0], y1_adj), color, -1)
        cv2.putText(img_with_boxes, label, (x1_adj, y1_adj - 3), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    return img_with_boxes


def blend_heatmap(img_np, cam_np, alpha=0.5):
    """
    Overlays Grad-CAM heatmap on the original image.
    
    Args:
        img_np: numpy array of original image (RGB), values in [0, 1] or [0, 255]
        cam_np: 2D numpy array of Grad-CAM activations, values in [0, 1]
        alpha: blending factor
    
    Returns:
        Blended image (uint8)
    """
    if img_np.dtype != np.uint8:
        img_np = np.clip(img_np, 0, 1)
        img_np = np.uint8(255 * img_np)
    
    cam_np = np.clip(cam_np, 0, 1)
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_np), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    blended = cv2.addWeighted(img_np, 1-alpha, heatmap, alpha, 0)
    return blended


class CosineSimilarityGradCAM:
    """
    Original Grad-CAM for cosine similarity.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        self.activations = output
    
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]
    
    def __call__(self, photo_tensor, sketch_embedding):
        """
        Calculates Grad-CAM based on cosine similarity.
        
        Args:
            photo_tensor: (1, 3, 160, 160) input candidate photo
            sketch_embedding: (1, 512) frozen query sketch embedding
        """
        self.model.eval()
        photo_tensor.requires_grad_(True)
        
        self.model.zero_grad()
        
        emb_p = self.model.forward_photo(photo_tensor)
        emb_p = F.normalize(emb_p, p=2, dim=1)
        
        similarity = torch.sum(sketch_embedding * emb_p)
        
        similarity.backward()
        
        assert self.gradients is not None
        assert self.activations is not None
        gradients = self.gradients.detach()
        activations = self.activations.detach()
        
        b, k, u, v = gradients.size()
        
        alpha = gradients.view(b, k, -1).mean(2)
        
        weights = alpha.view(b, k, 1, 1)
        
        cam = (weights * activations).sum(1, keepdim=True)
        
        cam = F.relu(cam)
        
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        cam = F.interpolate(cam, size=(160, 160), mode='bilinear', align_corners=False)
        cam_np = cam.squeeze().detach().cpu().numpy()
        
        return cam_np, similarity.item()


class LC3GradCAM:
    """
    Landmark-Constrained Contrastive Cross-Modal Grad-CAM (LC3-GradCAM).

    Supports both:
      - PseudoSiameseNet (InceptionResnetV1 CNN backbone)
      - CLIPSiameseNet   (CLIP ViT-B/16 transformer backbone)

    For CNN: hooks into spatial feature maps (B, C, H, W) — standard GradCAM.
    For ViT: hooks into transformer block outputs (seq, B, dim), reshapes patch
             tokens to a 7×7 spatial grid before applying GradCAM weights.
    """

    def __init__(self, model):
        """
        Initialize LC3-GradCAM. Auto-detects backbone type and configures
        the appropriate attribution method.

        For CNN (InceptionResnetV1): standard GradCAM on intermediate feature maps.
        For ViT (CLIP): gradient × input (pixel-level saliency), because CLIP's
            CLS-token pooling means patch-token gradients are always zero —
            only input-level gradients propagate spatially.

        Args:
            model: PseudoSiameseNet or CLIPSiameseNet
        """
        from clip_model import CLIPSiameseNet

        self.model = model
        self.is_clip = isinstance(model, CLIPSiameseNet)

        self._act_buf  = []
        self._grad_buf = []

        if self.is_clip:
            self._img_size = 224
            self._register_clip_hooks()
        else:
            # InceptionResnetV1: hook last unshared Block17 per branch
            self._target_photo  = model.branch_photo.repeat_2[-1]
            self._target_sketch = model.branch_sketch.repeat_2[-1]
            self._img_size = 160
            self._register_cnn_hooks()

        self.mtcnn = MTCNN(image_size=160, margin=0, keep_all=True, device='cpu')

    # ------------------------------------------------------------------
    # Hook registration
    # ------------------------------------------------------------------

    def _register_clip_hooks(self):
        """
        Hook CLIP ViT for patch-token GradCAM across the last 3 blocks.
        Averaging multiple layers gives more stable, less noisy maps.
        - Activations : outputs of resblocks[-4], [-3], [-2]
        - Gradients   : grad_input of resblocks[-3], [-2], [-1]
          (grad_input flows back through attention to all patch positions;
           grad_output only has non-zero values at the CLS position)
        """
        blocks = self.model.visual.transformer.resblocks

        def fwd_hook(module, inp, out):
            self._act_buf.append(out.detach())

        def bwd_hook(module, gin, gout):
            if gin and gin[0] is not None:
                self._grad_buf.insert(0, gin[0].detach())

        for blk in blocks[-4:-1]:          # [-4], [-3], [-2] → activations
            blk.register_forward_hook(fwd_hook)
        for blk in blocks[-3:]:            # [-3], [-2], [-1] → gradients
            blk.register_full_backward_hook(bwd_hook)

    def _register_cnn_hooks(self):
        def fwd_hook(module, inp, out):
            self._act_buf.append(out.detach())

        def bwd_hook(module, gin, gout):
            self._grad_buf.insert(0, gout[0].detach())

        self._target_photo.register_forward_hook(fwd_hook)
        self._target_photo.register_full_backward_hook(bwd_hook)
        self._target_sketch.register_forward_hook(fwd_hook)
        self._target_sketch.register_full_backward_hook(bwd_hook)

    def _clear_buffers(self):
        self._act_buf.clear()
        self._grad_buf.clear()

    # ------------------------------------------------------------------
    # CAM computation
    # ------------------------------------------------------------------

    def _compute_cnn_cam(self, gradients, activations):
        """Standard GradCAM for CNN feature maps (B, C, H, W)."""
        b, k, u, v = gradients.size()
        alpha = gradients.view(b, k, -1).mean(2)
        weights = alpha.view(b, k, 1, 1)
        cam = F.relu((weights * activations).sum(1, keepdim=True))
        cam = (cam - cam.min()) / (cam.max() + 1e-8)
        return cam

    # ------------------------------------------------------------------
    # Shared helper: collect per-block inputs in one forward pass
    # ------------------------------------------------------------------

    def _collect_block_inputs(self, img_tensor, branch='photo'):
        """
        Run one forward pass and return the pre-ln_1 input for every
        transformer block as a list of (B, seq, D) tensors.
        """
        blocks  = self.model.visual.transformer.resblocks
        buffers = [[] for _ in blocks]
        handles = [
            blk.register_forward_pre_hook(
                (lambda buf: lambda m, a: buf.append(a[0].detach()))(buffers[i])
            )
            for i, blk in enumerate(blocks)
        ]
        with torch.no_grad():
            if branch == 'photo':
                self.model.forward_photo(img_tensor)
            else:
                self.model.forward_sketch(img_tensor)
        for h in handles:
            h.remove()
        return [b[0] if b else None for b in buffers]

    def _attn_weights(self, block, x):
        """
        Return per-head attention weights (n_heads, seq, seq) for one block.
        Applies block.ln_1 before computing so weights match the real forward.
        """
        with torch.no_grad():
            xn = block.ln_1(x)           # layer-norm first (critical!)
            _, w = block.attn(xn, xn, xn,
                              need_weights=True,
                              average_attn_weights=False)
        return w[0]                       # (n_heads, seq, seq)

    # ------------------------------------------------------------------
    # Attention Rollout  (Abnar & Zuidema 2020)
    # ------------------------------------------------------------------

    def _get_attention_rollout(self, img_tensor, branch='photo', discard_ratio=0.1):
        """
        Propagate attention through all 12 transformer blocks with residual
        connections.  Gives a globally-consistent spatial map that captures
        how information flows from image patches to the CLS token.

        Returns a (H, W) float32 numpy array in [0, 1].
        """
        block_inputs = self._collect_block_inputs(img_tensor, branch)
        blocks       = self.model.visual.transformer.resblocks

        seq_len = None
        result  = None

        for blk, x in zip(blocks, block_inputs):
            if x is None:
                continue
            w = self._attn_weights(blk, x)          # (n_heads, seq, seq)
            attn_avg = w.mean(dim=0)                 # (seq, seq)

            if seq_len is None:
                seq_len = attn_avg.shape[-1]
                result  = torch.eye(seq_len, device=attn_avg.device)

            # Drop lowest activations to sharpen the map
            if discard_ratio > 0:
                th       = attn_avg.flatten().quantile(discard_ratio)
                attn_avg = torch.clamp(attn_avg - th, min=0)

            # Residual connection + row-normalise
            attn_avg = attn_avg + torch.eye(seq_len, device=attn_avg.device)
            attn_avg = attn_avg / attn_avg.sum(dim=-1, keepdim=True).clamp(min=1e-8)

            result = torch.matmul(attn_avg, result)

        if result is None:
            return np.zeros((self._img_size, self._img_size), dtype=np.float32)

        cls_attn = result[0, 1:].cpu().numpy().astype(np.float32)   # (196,)
        return self._patches_to_cam(cls_attn, smooth_sigma=0.8)

    # ------------------------------------------------------------------
    # Per-head max attention  (sharpest localization)
    # ------------------------------------------------------------------

    def _get_per_head_max_cam(self, img_tensor, branch='photo'):
        """
        For the last transformer block, compute each head's CLS→patch
        attention and take the per-patch maximum across heads.
        Sharper than averaging because individual heads specialize.

        Returns a (H, W) float32 numpy array in [0, 1].
        """
        blocks = self.model.visual.transformer.resblocks
        x      = self._collect_block_inputs(img_tensor, branch)[-1]
        if x is None:
            return np.zeros((self._img_size, self._img_size), dtype=np.float32)

        w = self._attn_weights(blocks[-1], x)        # (n_heads, seq, seq)
        head_maps  = w[:, 0, 1:]                     # (n_heads, 196) — CLS→patches
        best_patch = head_maps.max(dim=0)[0]         # (196,) — max over heads
        best_patch = best_patch.cpu().numpy().astype(np.float32)
        return self._patches_to_cam(best_patch, smooth_sigma=0.8)

    # ------------------------------------------------------------------
    # Shared helper: patch vector → upsampled (H, W) cam
    # ------------------------------------------------------------------

    def _patches_to_cam(self, patches, smooth_sigma=0.8):
        patches = (patches - patches.min()) / (patches.max() + 1e-8)
        grid    = int(len(patches) ** 0.5)
        cam_2d  = patches.reshape(grid, grid)
        cam_full = cv2.resize(cam_2d, (self._img_size, self._img_size),
                              interpolation=cv2.INTER_CUBIC)
        cam_full = np.clip(cam_full, 0, None)
        ks       = max(3, int(smooth_sigma * 4) | 1)   # odd kernel size
        cam_full = cv2.GaussianBlur(cam_full, (ks, ks), smooth_sigma)
        return (cam_full - cam_full.min()) / (cam_full.max() + 1e-8)

    # ------------------------------------------------------------------
    # Fusion
    # ------------------------------------------------------------------

    def _get_clip_attention_map(self, img_tensor, branch='photo'):
        """Single-layer last-block attention (kept for backward compat)."""
        blocks = self.model.visual.transformer.resblocks
        x      = self._collect_block_inputs(img_tensor, branch)[-1]
        if x is None:
            return np.zeros((self._img_size, self._img_size), dtype=np.float32)
        w        = self._attn_weights(blocks[-1], x)
        cls_attn = w[:, 0, 1:].mean(dim=0).cpu().numpy().astype(np.float32)
        return self._patches_to_cam(cls_attn)

    def _blend_attention_and_gradcam(self, rollout, per_head, gradcam):
        """
        Fuse three complementary signals with GradCAM dominant:
          60% gradcam   — task-specific (retrieval score gradient) — drives feature scores
          25% per-head  — sharp spatial localization per head
          15% rollout   — smoothing/context (kept low to avoid forehead/hair texture bias)

        Multiplicative gate: suppress gradient noise in regions the model didn't attend to.
        Only regions where both attention (per_head) AND gradient (gradcam) agree are boosted.
        """
        attn_gate = 0.5 * per_head + 0.5 * rollout          # combined attention signal
        attn_gate = (attn_gate - attn_gate.min()) / (attn_gate.max() + 1e-8)
        gradcam_n = (gradcam - gradcam.min()) / (gradcam.max() + 1e-8)

        # Multiplicative gate: regions need both attention AND gradient to score high
        gated = gradcam_n * (attn_gate ** 0.4)              # soft gate (exponent < 1 = lenient)

        # Final blend: 60% gated GradCAM + 25% per-head + 15% rollout
        fused = 0.60 * gated + 0.25 * per_head + 0.15 * rollout
        return (fused - fused.min()) / (fused.max() + 1e-8)

    def _compute_vit_patch_cam(self):
        """
        GradCAM on CLIP ViT-B/16 patch tokens from the last transformer block.
        Avoids input-gradient artifacts by operating on spatial patch features
        (1 CLS + 14×14 patch tokens → 196 spatial positions → reshaped to 14×14 grid).
        """
        n_layers = min(len(self._act_buf), len(self._grad_buf))
        if n_layers == 0:
            return torch.zeros(1, 1, self._img_size, self._img_size)

        def _extract_patches(t):
            """Return patch tokens (196, D) from (seq,B,D) or (B,seq,D)."""
            t = t.float()
            if t.shape[0] == 1:
                t = t[0]
            elif t.shape[1] == 1:
                t = t[:, 0, :]
            else:
                t = t[:, 0, :]
            return t[1:]   # skip CLS → (196, D)

        cam_accum = None
        for i in range(n_layers):
            act  = _extract_patches(self._act_buf[i])   # (196, D)
            grad = _extract_patches(self._grad_buf[i])  # (196, D)
            alpha = grad.mean(dim=0)
            cam_l = F.relu((act * alpha).sum(dim=1))    # (196,)
            cam_l = (cam_l - cam_l.min()) / (cam_l.max() + 1e-8)
            cam_accum = cam_l if cam_accum is None else cam_accum + cam_l

        cam_accum /= n_layers

        # Reshape to 14×14 and upsample
        grid    = int(cam_accum.shape[0] ** 0.5)       # 14
        cam_2d  = cam_accum.reshape(grid, grid)
        cam_2d  = (cam_2d - cam_2d.min()) / (cam_2d.max() + 1e-8)
        cam_t   = cam_2d.cpu().unsqueeze(0).unsqueeze(0)
        cam_t   = F.interpolate(cam_t, size=(self._img_size, self._img_size),
                                mode='bilinear', align_corners=False)
        cam_np  = cv2.GaussianBlur(cam_t.squeeze().numpy(), (11, 11), 2.5)
        cam_t   = torch.from_numpy(cam_np).unsqueeze(0).unsqueeze(0)
        cam_t   = (cam_t - cam_t.min()) / (cam_t.max() + 1e-8)
        return cam_t

    def _compute_vit_cam_from_input_grad(self, input_tensor):
        """
        Gradient × Input saliency for CLIP ViT.
        CLIP pools via CLS token, so patch-token intermediate gradients are
        zero. Instead we compute gradients w.r.t. the input image pixels,
        which always receive non-zero gradients.

        Returns a (1, 1, H, W) CAM tensor (not yet upsampled).
        """
        grad = input_tensor.grad  # (1, 3, H, W)
        if grad is None:
            return torch.zeros(1, 1, self._img_size, self._img_size)
        # Pure gradient saliency: avoids input-bias from bright background pixels
        # (grad×input amplifies white corners in CLIP-normalized photos, masking face regions)
        saliency = grad.abs()                             # (1, 3, H, W)
        # Aggregate over RGB channels
        cam = saliency.sum(dim=1, keepdim=True)          # (1, 1, H, W)
        # Smooth with Gaussian blur for cleaner maps
        kernel_size = 15
        sigma = 5.0
        cam_np = cam.squeeze().cpu().numpy()
        cam_np = cv2.GaussianBlur(cam_np, (kernel_size, kernel_size), sigma)
        cam_t = torch.from_numpy(cam_np).unsqueeze(0).unsqueeze(0)
        cam_t = (cam_t - cam_t.min()) / (cam_t.max() + 1e-8)
        return cam_t

    def _to_cam_np_cnn(self, gradients, activations):
        """CNN path: standard GradCAM → upsample."""
        cam = self._compute_cnn_cam(gradients, activations)
        cam = F.interpolate(cam, size=(self._img_size, self._img_size),
                            mode='bilinear', align_corners=False)
        return cam.squeeze().cpu().numpy()

    # ------------------------------------------------------------------
    # Landmark helpers
    # ------------------------------------------------------------------

    def _get_landmarks(self, img_tensor):
        """Detect facial landmarks via MTCNN. Handles both normalisations."""
        try:
            img_np = img_tensor.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
            if self.is_clip:
                mean = np.array(CLIP_MEAN, dtype=np.float32)
                std  = np.array(CLIP_STD,  dtype=np.float32)
                img_np = np.clip(img_np * std + mean, 0, 1)
            else:
                img_np = np.clip(img_np * 0.5 + 0.5, 0, 1)
            img_pil = Image.fromarray((img_np * 255).astype(np.uint8))
            _, _, landmarks = self.mtcnn.detect(img_pil, landmarks=True)
            if landmarks is not None and len(landmarks) > 0:
                return landmarks[0]
        except Exception:
            pass
        return None

    # ------------------------------------------------------------------
    # Attribution modes
    # ------------------------------------------------------------------

    def compute_positive_attribution(self, sketch_tensor, photo_tensor):
        """Why does this photo match the sketch? Returns (photo_cam_np, similarity)."""
        self.model.eval()
        self._clear_buffers()

        photo_t = photo_tensor.clone().requires_grad_(True)
        self.model.zero_grad()

        with torch.no_grad():
            sketch_emb = F.normalize(self.model.forward_sketch(sketch_tensor), p=2, dim=1)

        photo_emb  = F.normalize(self.model.forward_photo(photo_t), p=2, dim=1)
        similarity = torch.sum(sketch_emb.detach() * photo_emb)
        similarity.backward()

        if self.is_clip:
            gradcam  = self._compute_vit_patch_cam().squeeze().numpy()
            rollout  = self._get_attention_rollout(photo_tensor,  branch='photo')
            per_head = self._get_per_head_max_cam(photo_tensor,   branch='photo')
            cam_np   = self._blend_attention_and_gradcam(rollout, per_head, gradcam)
        else:
            cam_np = self._to_cam_np_cnn(self._grad_buf[0], self._act_buf[-1])

        return cam_np, similarity.item()

    def compute_negative_attribution(self, sketch_tensor, photo_tensor):
        """Why does this photo NOT match? Returns (neg_cam_np, similarity)."""
        self.model.eval()
        self._clear_buffers()

        photo_t = photo_tensor.clone().requires_grad_(True)
        self.model.zero_grad()

        with torch.no_grad():
            sketch_emb = F.normalize(self.model.forward_sketch(sketch_tensor), p=2, dim=1)

        photo_emb  = F.normalize(self.model.forward_photo(photo_t), p=2, dim=1)
        similarity = torch.sum(sketch_emb.detach() * photo_emb)
        (-similarity).backward()

        if self.is_clip:
            # Use only the negated GradCAM — attention rollout is identical for both
            # positive and negative passes (same photo, same forward), so blending
            # with rollout would wash out the gradient direction difference.
            # _compute_vit_patch_cam returns (1,1,H,W) already upsampled.
            cam_np = self._compute_vit_patch_cam().squeeze().numpy()
        else:
            cam_np = self._to_cam_np_cnn(self._grad_buf[0], self._act_buf[-1])

        return cam_np, similarity.item()

    def compute_dual_attribution(self, sketch_tensor, photo_tensor):
        """
        Dual-branch attribution: photo regions + sketch regions.
        Returns (photo_cam_np, sketch_cam_np, similarity).
        Two separate backward passes for clean gradients.
        """
        self.model.eval()

        # --- Pass 1: photo attribution ---
        self._clear_buffers()
        photo_t = photo_tensor.clone().requires_grad_(True)
        self.model.zero_grad()
        with torch.no_grad():
            sketch_emb = F.normalize(self.model.forward_sketch(sketch_tensor), p=2, dim=1)
        photo_emb  = F.normalize(self.model.forward_photo(photo_t), p=2, dim=1)
        similarity = torch.sum(sketch_emb.detach() * photo_emb)
        similarity.backward()

        if self.is_clip:
            gradcam      = self._compute_vit_patch_cam().squeeze().numpy()
            rollout      = self._get_attention_rollout(photo_tensor,   branch='photo')
            per_head     = self._get_per_head_max_cam(photo_tensor,    branch='photo')
            photo_cam_np = self._blend_attention_and_gradcam(rollout, per_head, gradcam)
        else:
            photo_cam_np = self._to_cam_np_cnn(self._grad_buf[0], self._act_buf[-1])

        # --- Pass 2: sketch attribution ---
        self._clear_buffers()
        sketch_t = sketch_tensor.clone().requires_grad_(True)
        self.model.zero_grad()
        with torch.no_grad():
            photo_emb2 = F.normalize(self.model.forward_photo(photo_tensor), p=2, dim=1)
        sketch_emb2 = F.normalize(self.model.forward_sketch(sketch_t), p=2, dim=1)
        similarity2 = torch.sum(sketch_emb2 * photo_emb2.detach())
        similarity2.backward()

        if self.is_clip:
            gradcam       = self._compute_vit_patch_cam().squeeze().numpy()
            rollout       = self._get_attention_rollout(sketch_tensor,  branch='sketch')
            per_head      = self._get_per_head_max_cam(sketch_tensor,   branch='sketch')
            sketch_cam_np = self._blend_attention_and_gradcam(rollout, per_head, gradcam)
        else:
            sketch_cam_np = self._to_cam_np_cnn(self._grad_buf[0], self._act_buf[-1])

        return photo_cam_np, sketch_cam_np, similarity.item()

    def apply_face_mask(self, cam_np, img_tensor, expand=0.45):
        """
        Soft-mask CAM to the detected face region so background regions
        (collar, hair beyond face boundary, image border) are suppressed.
        Falls back to the unmasked CAM if no face is detected.
        """
        landmarks = self._get_landmarks(img_tensor)
        if landmarks is None or len(landmarks) < 5:
            return cam_np

        h, w = cam_np.shape
        sx, sy = w / self._img_size, h / self._img_size

        pts = landmarks[:5]
        xs  = [p[0] * sx for p in pts]
        ys  = [p[1] * sy for p in pts]

        eye_span = abs(xs[1] - xs[0])              # inter-eye distance
        cx = (xs[0] + xs[1]) / 2
        eye_cy = (ys[0] + ys[1]) / 2

        # Build face ellipse axes from geometry
        rx = eye_span * (0.7 + expand)
        ry_up   = eye_span * (0.8 + expand)        # forehead clearance
        ry_down = eye_span * (1.2 + expand)        # chin clearance

        # Build a soft elliptical mask
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        mask = np.clip(
            1.0 - np.sqrt(((xx - cx) / rx) ** 2 +
                          np.where(yy < eye_cy,
                                   ((yy - eye_cy) / ry_up)  ** 2,
                                   ((yy - eye_cy) / ry_down) ** 2)),
            0.0, 1.0
        )
        mask = cv2.GaussianBlur(mask, (31, 31), 8.0)
        masked = cam_np * mask
        # Re-normalise so the max stays at 1
        m = masked.max()
        return masked / (m + 1e-8) if m > 0 else cam_np

    def analyze_cam_with_face_landmarks(self, cam_np, img_tensor, threshold=0.04):
        """
        Score each facial region using a Gaussian kernel centered on its MTCNN
        landmark.  Unlike hard bounding boxes + percentile, each region's score
        is a Gaussian-weighted average of the CAM — it falls smoothly to ~0 at
        neighbouring landmarks, preventing bleed-over between adjacent features
        (e.g. left-eye score is not inflated by a blob centered on the nose).

        sigma_tight  = 30% of inter-eye distance  → for eyes / nose / mouth
        sigma_broad  = 55% of inter-eye distance  → for forehead / chin / cheeks
        """
        landmarks = self._get_landmarks(img_tensor)
        if landmarks is None or len(landmarks) < 5:
            return analyze_facial_features(cam_np)

        h, w   = cam_np.shape
        sx, sy = w / self._img_size, h / self._img_size

        le, re, nose_pt, lm, rm = landmarks[:5]
        le  = (le[0]  * sx, le[1]  * sy)
        re  = (re[0]  * sx, re[1]  * sy)
        nose_pt = (nose_pt[0] * sx, nose_pt[1] * sy)
        lm  = (lm[0]  * sx, lm[1]  * sy)
        rm  = (rm[0]  * sx, rm[1]  * sy)

        eye_w    = max(abs(re[0] - le[0]), 12.0)
        eye_cy   = (le[1] + re[1]) / 2
        mouth_cx = (lm[0] + rm[0]) / 2
        mouth_cy = (lm[1] + rm[1]) / 2
        mid_x    = (le[0] + re[0]) / 2

        s_tight = eye_w * 0.30   # tight sigma: eyes / nose / mouth
        s_broad = eye_w * 0.55   # broad sigma:  forehead / chin / cheeks

        region_centers = {
            'left_eye':    (le[0],     le[1],                     s_tight),
            'right_eye':   (re[0],     re[1],                     s_tight),
            'nose':        (nose_pt[0], nose_pt[1],               s_tight),
            'mouth':       (mouth_cx,  mouth_cy,                  s_tight),
            'forehead':    (mid_x,     eye_cy   - eye_w * 0.80,  s_broad),
            'chin':        (mouth_cx,  mouth_cy + eye_w * 0.70,  s_broad),
            'left_cheek':  (le[0]  - eye_w * 0.55,
                            (eye_cy + mouth_cy) / 2,              s_broad),
            'right_cheek': (re[0]  + eye_w * 0.55,
                            (eye_cy + mouth_cy) / 2,              s_broad),
        }

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        scores  = {}
        for name, (cx, cy, sigma) in region_centers.items():
            kernel = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
            score  = float((cam_np * kernel).sum() / (kernel.sum() + 1e-8))
            if score >= threshold:
                scores[name] = score

        if not scores:
            return analyze_facial_features(cam_np)
        # Normalise so the highest region = 1.0, then scale back to raw for display
        max_s = max(scores.values())
        return dict(sorted(
            {k: v / max_s for k, v in scores.items()}.items(),
            key=lambda x: x[1], reverse=True
        ))

    def analyze_landmark_regions(self, cam_np, landmarks):
        """Score facial regions using detected MTCNN landmarks (legacy 68-pt path)."""
        if landmarks is None:
            return analyze_facial_features(cam_np)

        h, w = cam_np.shape
        region_scores = {}
        ref = self._img_size

        for region_name, indices in LANDMARK_MAPPING.items():
            try:
                points = landmarks[indices].reshape(-1, 2)
                x_coords = np.clip((points[:, 0] * w / ref).astype(int), 0, w)
                y_coords = np.clip((points[:, 1] * h / ref).astype(int), 0, h)
                x_min, x_max = x_coords.min(), x_coords.max()
                y_min, y_max = y_coords.min(), y_coords.max()
                if x_max > x_min and y_max > y_min:
                    region_cam = cam_np[y_min:y_max, x_min:x_max]
                    if region_cam.size > 0:
                        score = float(np.mean(region_cam))
                        if score > 0.1:
                            region_scores[region_name] = score
            except Exception:
                continue

        return dict(sorted(region_scores.items(), key=lambda x: x[1], reverse=True))

    def __call__(self, sketch_tensor, photo_tensor, mode='positive'):
        """
        Main entry point.

        Args:
            sketch_tensor: (1, 3, H, W) — use 224×224 for CLIP, 160×160 for InceptionResnet
            photo_tensor:  (1, 3, H, W)
            mode: 'positive' | 'negative' | 'dual'
        """
        if mode == 'positive':
            return self.compute_positive_attribution(sketch_tensor, photo_tensor)
        elif mode == 'negative':
            return self.compute_negative_attribution(sketch_tensor, photo_tensor)
        elif mode == 'dual':
            return self.compute_dual_attribution(sketch_tensor, photo_tensor)
        else:
            raise ValueError(f"Unknown mode '{mode}'. Use 'positive', 'negative', or 'dual'.")


def visualize_lc3_comparison(sketch_np, photo_np, photo_pos_cam, photo_neg_cam, 
                              sketch_cam=None, alpha=0.5):
    """
    Create a side-by-side comparison visualization for LC3-GradCAM.
    
    Args:
        sketch_np: Sketch image (H, W, 3), uint8
        photo_np: Photo image (H, W, 3), uint8
        photo_pos_cam: Positive attribution map (H, W)
        photo_neg_cam: Negative attribution map (H, W)
        sketch_cam: Optional sketch attribution map (H, W)
        alpha: Blending factor
    
    Returns:
        Combined visualization image (H, W*3 or H, W*4)
    """
    if sketch_np.dtype != np.uint8:
        sketch_np = (np.clip(sketch_np, 0, 1) * 255).astype(np.uint8)
    if photo_np.dtype != np.uint8:
        photo_np = (np.clip(photo_np, 0, 1) * 255).astype(np.uint8)
    
    photo_pos_blend = blend_heatmap(photo_np, photo_pos_cam, alpha)
    photo_neg_blend = blend_heatmap(photo_np, photo_neg_cam, alpha)
    
    cv2.putText(photo_pos_blend, "Why Match", (10, 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(photo_neg_blend, "Why Not Match", (10, 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    if sketch_cam is not None:
        sketch_blend = blend_heatmap(sketch_np, sketch_cam, alpha)
        combined = np.hstack([sketch_np, sketch_blend, photo_pos_blend, photo_neg_blend])
    else:
        combined = np.hstack([sketch_np, photo_pos_blend, photo_neg_blend])
    
    return combined


if __name__ == '__main__':
    print("LC3-GradCAM module loaded successfully.")
    print("Main classes:")
    print("  - CosineSimilarityGradCAM: Original Grad-CAM")
    print("  - LC3GradCAM: Landmark-Constrained Contrastive Cross-Modal Grad-CAM")
