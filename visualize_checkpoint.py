# ── VISUALIZATION: Best Checkpoint Predictions ────────────────────────────────
# Paste this as a new cell in olmoearth_unet_decoder_river_seg.ipynb
# Requires: OUTPUT_DIR, DEVICE, EMBED_DIM, NUM_CLASSES, MASK_SIZE,
#           OlmoEarthUNetDecoderExtended, test_loader (all defined in prior cells)

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch.nn.functional as F
import numpy as np
import os
from matplotlib.colors import ListedColormap

# ── 1. Config ──────────────────────────────────────────────────────────────────
LR_BEST   = 5.7e-5         # <── Change to your best LR
N_TILES   = 12             # tiles in the overview grid
MASK_SIZE = TRAIN_MASK_SIZE  # = 224, aliased from Section 0
CMAP_SEG  = ListedColormap(['#d4b483', '#2196F3'])  # land=tan, water=blue
VIS_DIR   = os.path.join(OUTPUT_DIR, 'visualizations')
os.makedirs(VIS_DIR, exist_ok=True)

# ── 2. Load best checkpoint ────────────────────────────────────────────────────
ckpt_path = os.path.join(OUTPUT_DIR, 'checkpoints', f'unet_ext_lr{LR_BEST:.1e}_best.pt')
vis_probe = OlmoEarthUNetDecoderExtended(EMBED_DIM, NUM_CLASSES).to(DEVICE)
ckpt      = torch.load(ckpt_path, map_location=DEVICE)
vis_probe.load_state_dict(ckpt['state_dict'])
vis_probe.eval()
print(f"Loaded checkpoint: {ckpt_path}")
print(f"Best Val IoU: {ckpt.get('iou', 'N/A')}")

# ── 3. Run inference on test set ───────────────────────────────────────────────
all_preds, all_probs, all_masks = [], [], []

with torch.inference_mode(), torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
    for emb_b, mask_b in test_loader:
        logits = vis_probe(emb_b.to(DEVICE))
        logits = F.interpolate(logits, size=(MASK_SIZE, MASK_SIZE), mode='bilinear')
        probs  = torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy()
        preds  = (probs >= 0.5).astype(np.uint8)
        all_preds.append(preds)
        all_probs.append(probs)
        all_masks.append(mask_b.numpy())

all_preds = np.concatenate(all_preds, axis=0)   # [235, 224, 224]
all_probs = np.concatenate(all_probs, axis=0)
all_masks = np.concatenate(all_masks, axis=0)

# Use compute_metrics() — same function used during training for consistency
def run_metrics(preds_np, masks_np):
    """Compute IoU and F1 per tile using the same logic as compute_metrics()."""
    ious, f1s = [], []
    for pred, gt in zip(preds_np, masks_np):
        valid = gt >= 0
        tp = ((pred == 1) & (gt == 1) & valid).sum()
        fp = ((pred == 1) & (gt == 0) & valid).sum()
        fn = ((pred == 0) & (gt == 1) & valid).sum()
        iou = tp / max(tp + fp + fn, 1)
        f1  = (2 * tp) / max(2 * tp + fp + fn, 1)
        ious.append(float(iou))
        f1s.append(float(f1))
    return ious, f1s

ious, f1s = run_metrics(all_preds, all_masks)
print(f"\nTest tiles : {len(all_preds)}")
print(f"Mean IoU   : {np.mean(ious):.4f}  (training reported: 0.8543)")
print(f"Mean F1    : {np.mean(f1s):.4f}   (training reported: 0.9203)")
print(f"Std  IoU   : {np.std(ious):.4f}")
print(f"Std  F1    : {np.std(f1s):.4f}")

# ── 4. Overview Grid: Embedding Energy | GT | Prediction ──────────────────────
# Reload embeddings to get raw tokens for the energy proxy image
test_data  = torch.load(os.path.join(OUTPUT_DIR, 'embeddings', 'test_embeddings.pt'), map_location='cpu')
emb_tensor = test_data['embeddings'].numpy()   # [235, 28, 28, 768]

n   = min(N_TILES, len(all_preds))
fig, axes = plt.subplots(n, 3, figsize=(11, 3.4 * n),
                         gridspec_kw={'wspace': 0.05, 'hspace': 0.28})

for col, title in enumerate(['Embedding Energy (proxy)', 'Ground Truth', 'Prediction']):
    axes[0, col].set_title(title, fontsize=12, fontweight='bold', pad=8)

for i in range(n):
    energy = np.linalg.norm(emb_tensor[i], axis=-1)          # [28, 28]
    axes[i, 0].imshow(energy, cmap='viridis', interpolation='bilinear')
    axes[i, 0].set_ylabel(f'Tile {i}', fontsize=9)

    axes[i, 1].imshow(all_masks[i], cmap=CMAP_SEG, vmin=0, vmax=1, interpolation='nearest')

    axes[i, 2].imshow(all_preds[i], cmap=CMAP_SEG, vmin=0, vmax=1, interpolation='nearest')
    axes[i, 2].text(0.98, 0.02, f'IoU: {ious[i]:.3f} | F1: {f1s[i]:.3f}',
                    transform=axes[i, 2].transAxes, fontsize=8, color='white',
                    ha='right', va='bottom', bbox=dict(facecolor='black', alpha=0.55, pad=2))
    for ax in axes[i]:
        ax.axis('off')

fig.legend(handles=[mpatches.Patch(color='#2196F3', label='Water'),
                    mpatches.Patch(color='#d4b483', label='Land')],
           loc='lower center', ncol=2, fontsize=11, bbox_to_anchor=(0.5, 0.0))
fig.suptitle(f'RiverScope Predictions  |  IoU = {np.mean(ious):.4f}  |  F1 = {np.mean(f1s):.4f}  |  LR = {LR_BEST:.1e}',
             fontsize=13, fontweight='bold', y=1.01)
fig.savefig(os.path.join(VIS_DIR, 'prediction_grid.png'), dpi=150, bbox_inches='tight')
plt.show()
print(f"Saved → prediction_grid.png")

# ── 5. Per-tile Detail: GT | Pred | Error Map | Confidence ────────────────────
for tile_idx in range(min(6, len(all_preds))):
    pred = all_preds[tile_idx]
    gt   = all_masks[tile_idx]
    prob = all_probs[tile_idx]

    error = np.zeros_like(gt, dtype=np.float32)
    error[(pred == 1) & (gt == 1)] = 1.0   # TP
    error[(pred == 0) & (gt == 0)] = 0.2   # TN
    error[(pred == 1) & (gt == 0)] = 0.6   # FP
    error[(pred == 0) & (gt == 1)] = 0.4   # FN

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    fig.suptitle(f'Tile {tile_idx}  —  IoU: {ious[tile_idx]:.4f}', fontsize=13, fontweight='bold')

    for ax, data, title, cmap in zip(
        axes,
        [gt, pred, error, prob],
        ['Ground Truth', 'Prediction', 'Error Map', 'Water Confidence'],
        [CMAP_SEG, CMAP_SEG, 'RdYlGn', 'Blues']
    ):
        im = ax.imshow(data, cmap=cmap, vmin=0, vmax=1, interpolation='nearest')
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.axis('off')
        if title in ['Error Map', 'Water Confidence']:
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.legend(handles=[
        mpatches.Patch(facecolor='#4CAF50', label='TP — water correct'),
        mpatches.Patch(facecolor='#8BC34A', label='TN — land correct'),
        mpatches.Patch(facecolor='#FFC107', label='FN — missed water'),
        mpatches.Patch(facecolor='#F44336', label='FP — false alarm'),
    ], loc='lower center', ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.06))

    fig.savefig(os.path.join(VIS_DIR, f'tile_{tile_idx:03d}.png'), dpi=150, bbox_inches='tight')
    plt.show()

# ── 6. IoU Histogram ──────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(ious, bins=25, color='#2196F3', edgecolor='white', linewidth=0.8, alpha=0.85)
ax.axvline(np.mean(ious),   color='#FF5722', lw=2, label=f'Mean   = {np.mean(ious):.4f}')
ax.axvline(np.median(ious), color='#4CAF50', lw=2, ls='--', label=f'Median = {np.median(ious):.4f}')
ax.set_xlabel('Per-Tile IoU (water class)', fontsize=12)
ax.set_ylabel('Number of Tiles', fontsize=12)
ax.set_title('Test Set IoU Distribution', fontsize=13, fontweight='bold')
ax.legend(fontsize=11)
ax.set_xlim(0, 1)
ax.grid(axis='y', alpha=0.3)
fig.savefig(os.path.join(VIS_DIR, 'iou_histogram.png'), dpi=150, bbox_inches='tight')
plt.show()

print(f"\nTiles IoU > 0.9 : {sum(i > 0.9 for i in ious)} / {len(ious)}")
print(f"Tiles IoU < 0.5 : {sum(i < 0.5 for i in ious)} / {len(ious)}")
print(f"\nAll visualizations saved to: {VIS_DIR}")

# Cleanup
del vis_probe
import gc; gc.collect()
torch.cuda.empty_cache()
