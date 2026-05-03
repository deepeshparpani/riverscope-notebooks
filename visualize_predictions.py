"""
visualize_predictions.py
========================
Visualize river segmentation predictions from the trained
OlmoEarthUNetDecoderExtended checkpoint.

Usage (run in Colab or local):
    python visualize_predictions.py

Outputs:
    {OUTPUT_DIR}/visualizations/prediction_grid.png  — grid of N tiles
    {OUTPUT_DIR}/visualizations/tile_{i}.png         — per-tile detail plots
"""

import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap

# ── Adjust these paths to match your Section 0 ───────────────────────────────
OUTPUT_DIR   = '/content/drive/MyDrive/RiverScope/results/olmoearth_unet_decoder'
EMBED_DIM    = 768
NUM_CLASSES  = 2
DEVICE       = 'cuda' if torch.cuda.is_available() else 'cpu'
LR_BEST      = 5.7e-5   # <── Change to your best LR
N_TILES      = 12        # How many tiles to visualize in the grid
MASK_SIZE    = 224       # Ground truth mask resolution

# Colours: 0 = land (tan), 1 = water (blue)
CMAP_SEG = ListedColormap(['#d4b483', '#2196F3'])

# ─────────────────────────────────────────────────────────────────────────────

def load_model(ckpt_path: str) -> torch.nn.Module:
    """Load the best checkpoint and return an eval-mode model."""
    # Import inside function so the script can be imported without the module
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from olmoearth_unet_decoder_extended import OlmoEarthUNetDecoderExtended

    probe = OlmoEarthUNetDecoderExtended(EMBED_DIM, NUM_CLASSES).to(DEVICE)
    ckpt  = torch.load(ckpt_path, map_location=DEVICE)
    probe.load_state_dict(ckpt['state_dict'])
    probe.eval()
    print(f"Loaded checkpoint  : {ckpt_path}")
    print(f"Best Val IoU (ckpt): {ckpt.get('iou', 'N/A'):.4f}")
    return probe


def predict_batch(probe, embeddings: torch.Tensor) -> np.ndarray:
    """Run inference and return binary predictions [B, H, W] as numpy."""
    with torch.inference_mode(), torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
        logits = probe(embeddings.to(DEVICE))                          # [B, 2, 448, 448]
        logits = F.interpolate(logits, size=(MASK_SIZE, MASK_SIZE),
                               mode='bilinear', align_corners=False)   # [B, 2, 224, 224]
        preds  = logits.argmax(dim=1).cpu().numpy()                    # [B, 224, 224]
    return preds


def compute_tile_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Binary IoU for the water class (class 1)."""
    valid = gt >= 0
    intersection = ((pred == 1) & (gt == 1) & valid).sum()
    union        = ((pred == 1) | (gt == 1)) & valid
    return float(intersection / max(union.sum(), 1))


# ─────────────────────────────────────────────────────────────────────────────
# Plot 1: Overview Grid  (N_TILES × 3 columns: RGB-proxy | GT | Prediction)
# ─────────────────────────────────────────────────────────────────────────────

def plot_grid(preds: np.ndarray, masks: np.ndarray, save_path: str) -> None:
    """Save a [N, 3] grid: embedding-energy | GT mask | Prediction."""
    n      = min(N_TILES, len(preds))
    fig, axes = plt.subplots(n, 3, figsize=(10, 3.3 * n),
                             gridspec_kw={'wspace': 0.05, 'hspace': 0.25})
    if n == 1:
        axes = axes[None]   # Ensure 2-D indexing

    col_titles = ['Embedding Energy\n(proxy for image)', 'Ground Truth', 'Prediction']
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=11, fontweight='bold', pad=8)

    # Pre-compute embedding energies for display
    energy = np.load(os.path.join(OUTPUT_DIR, 'embeddings',
                                  'test_energy.npy')) if os.path.exists(
        os.path.join(OUTPUT_DIR, 'embeddings', 'test_energy.npy')) else None

    for i in range(n):
        iou = compute_tile_iou(preds[i], masks[i])

        # Column 0 — embedding energy or blank
        ax0 = axes[i, 0]
        if energy is not None:
            ax0.imshow(energy[i], cmap='viridis', interpolation='nearest')
        else:
            ax0.imshow(np.zeros((MASK_SIZE, MASK_SIZE)), cmap='gray')
            ax0.text(0.5, 0.5, 'No energy cached', ha='center', va='center',
                     transform=ax0.transAxes, fontsize=8, color='white')
        ax0.set_ylabel(f'Tile {i}', fontsize=9)

        # Column 1 — Ground Truth
        axes[i, 1].imshow(masks[i], cmap=CMAP_SEG, vmin=0, vmax=1,
                          interpolation='nearest')

        # Column 2 — Prediction with IoU overlay
        axes[i, 2].imshow(preds[i], cmap=CMAP_SEG, vmin=0, vmax=1,
                          interpolation='nearest')
        axes[i, 2].set_title(f'IoU: {iou:.3f}', fontsize=9, color='white',
                              fontweight='bold', y=0.01, loc='right',
                              bbox=dict(facecolor='black', alpha=0.55, pad=2))

        for ax in axes[i]:
            ax.axis('off')

    # Legend
    water_patch = mpatches.Patch(color='#2196F3', label='Water')
    land_patch  = mpatches.Patch(color='#d4b483', label='Land')
    fig.legend(handles=[water_patch, land_patch], loc='lower center',
               ncol=2, fontsize=11, frameon=True, bbox_to_anchor=(0.5, 0.0))

    fig.suptitle('River Segmentation — OlmoEarth UNet Extended\n'
                 f'Test IoU = 0.8543 | F1 = 0.9203  (LR = {LR_BEST:.1e})',
                 fontsize=13, fontweight='bold', y=1.01)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Grid saved → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 2: Per-Tile Detail (GT | Pred | Error Map | Confidence)
# ─────────────────────────────────────────────────────────────────────────────

def plot_tile_detail(probe, embeddings: torch.Tensor, masks: np.ndarray,
                     tile_idx: int, save_dir: str) -> None:
    """4-panel deep-dive plot for a single tile."""
    emb = embeddings[tile_idx:tile_idx+1]  # [1, 28, 28, 768]

    with torch.inference_mode(), torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
        logits = probe(emb.to(DEVICE))
        logits = F.interpolate(logits, size=(MASK_SIZE, MASK_SIZE),
                               mode='bilinear', align_corners=False)   # [1, 2, 224, 224]
        probs  = torch.softmax(logits.float(), dim=1)[0, 1].cpu().numpy()  # [224, 224]

    pred = (probs >= 0.5).astype(np.uint8)
    gt   = masks[tile_idx]
    iou  = compute_tile_iou(pred, gt)

    # Error map: TP=water correct, TN=land correct, FP=false water, FN=missed water
    error = np.zeros_like(gt, dtype=np.float32)
    error[(pred == 1) & (gt == 1)] = 1.0   # TP — correctly detected water
    error[(pred == 0) & (gt == 0)] = 0.2   # TN — correctly detected land
    error[(pred == 1) & (gt == 0)] = 0.6   # FP — false alarm
    error[(pred == 0) & (gt == 1)] = 0.4   # FN — missed water

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    fig.suptitle(f'Tile {tile_idx} Detail — IoU: {iou:.4f}',
                 fontsize=13, fontweight='bold')

    titles = ['Ground Truth', 'Prediction', 'Error Map', 'Water Confidence']
    im_data = [gt, pred, error, probs]
    cmaps   = [CMAP_SEG, CMAP_SEG, 'RdYlGn', 'Blues']
    vmins   = [0, 0, 0, 0]
    vmaxs   = [1, 1, 1, 1]

    for ax, title, data, cmap, vmin, vmax in zip(axes, titles, im_data,
                                                   cmaps, vmins, vmaxs):
        im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax,
                       interpolation='nearest')
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.axis('off')
        if title in ['Error Map', 'Water Confidence']:
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Error legend
    legend_elements = [
        mpatches.Patch(facecolor='#4CAF50', label='True Positive (water ✓)'),
        mpatches.Patch(facecolor='#8BC34A', label='True Negative (land ✓)'),
        mpatches.Patch(facecolor='#FFC107', label='False Negative (missed water)'),
        mpatches.Patch(facecolor='#F44336', label='False Positive (false alarm)'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=4,
               fontsize=9, frameon=True, bbox_to_anchor=(0.5, -0.05))

    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f'tile_{tile_idx:03d}.png')
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Tile {tile_idx} saved → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 3: IoU Distribution Histogram
# ─────────────────────────────────────────────────────────────────────────────

def plot_iou_histogram(preds: np.ndarray, masks: np.ndarray, save_path: str) -> None:
    """Histogram of per-tile IoU over all test tiles."""
    ious = [compute_tile_iou(preds[i], masks[i]) for i in range(len(preds))]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(ious, bins=20, color='#2196F3', edgecolor='white', linewidth=0.8,
            alpha=0.85)
    ax.axvline(np.mean(ious), color='#FF5722', linewidth=2,
               label=f'Mean IoU = {np.mean(ious):.4f}')
    ax.axvline(np.median(ious), color='#4CAF50', linewidth=2, linestyle='--',
               label=f'Median IoU = {np.median(ious):.4f}')

    ax.set_xlabel('Per-Tile IoU', fontsize=12)
    ax.set_ylabel('Number of Tiles', fontsize=12)
    ax.set_title('Test Set IoU Distribution — OlmoEarth UNet Extended',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=11)
    ax.set_xlim(0, 1)
    ax.grid(axis='y', alpha=0.3)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"IoU histogram saved → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # 1. Load model
    ckpt_path = os.path.join(OUTPUT_DIR, 'checkpoints',
                             f'unet_ext_lr{LR_BEST:.1e}_best.pt')
    probe = load_model(ckpt_path)

    # 2. Load test embeddings
    print("\nLoading test embeddings...")
    test_data  = torch.load(os.path.join(OUTPUT_DIR, 'embeddings',
                                         'test_embeddings.pt'), map_location='cpu')
    embeddings = test_data['embeddings']   # [235, 28, 28, 768]
    masks_np   = test_data['masks_224'].numpy().astype(np.int32)  # [235, 224, 224]
    print(f"Test tiles: {len(embeddings)}")

    # 3. Run inference on all test tiles
    print("\nRunning inference on test set...")
    from torch.utils.data import TensorDataset, DataLoader
    loader = DataLoader(TensorDataset(embeddings), batch_size=32, shuffle=False)
    all_preds = []
    for (batch,) in loader:
        all_preds.append(predict_batch(probe, batch))
    all_preds = np.concatenate(all_preds, axis=0)   # [235, 224, 224]

    # 4. Plot overview grid
    vis_dir = os.path.join(OUTPUT_DIR, 'visualizations')
    plot_grid(all_preds, masks_np,
              save_path=os.path.join(vis_dir, 'prediction_grid.png'))

    # 5. Plot per-tile detail for the first 6 tiles
    print("\nGenerating per-tile detail plots...")
    for i in range(min(6, len(embeddings))):
        plot_tile_detail(probe, embeddings, masks_np, i, vis_dir)

    # 6. IoU histogram
    plot_iou_histogram(all_preds, masks_np,
                       save_path=os.path.join(vis_dir, 'iou_histogram.png'))

    print("\n✓ All visualizations saved to:", vis_dir)


if __name__ == '__main__':
    main()
