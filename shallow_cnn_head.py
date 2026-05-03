"""
Approach 2 — Shallow CNN Head  (drop-in for olmoearth_cnn_adapter.ipynb)
=========================================================================

CELL A  — replace section-7 code cell entirely
CELL B  — replace section-8 code cell entirely
CELL C  — ONE line change in section-9 (inference)

The only change in section-9 is:
  OLD: probe_best = LinearProbePixelShuffle(EMBED_DIM, NUM_CLASSES, PIXELS_PER_PATCH).to(DEVICE)
  NEW: probe_best = ShallowCNNHead(EMBED_DIM, NUM_CLASSES).to(DEVICE)
"""

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CELL A — Section 7: model definition
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

import torch.nn as nn


class UpBlock(nn.Module):
    """Bilinear upsample ×2 → Conv2d(3×3) → BN → ReLU.

    Preferred over ConvTranspose2d: avoids checkerboard artefacts caused by
    uneven kernel overlap in stride-2 transposed convolutions.
    """
    def __init__(self, in_ch, out_ch, kernel_size=3):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size,
                              padding=kernel_size // 2, bias=False)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.act  = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(self.up(x))))


class ShallowCNNHead(nn.Module):
    """
    Input:  [B, H_p, W_p, embed_dim]  (pre-computed frozen-backbone tokens)
    Output: [B, num_classes, H_p*8, W_p*8]  (full-resolution logit map)

    Data flow (28×28 → 224×224):
      permute  → [B, 768, 28,  28]
      proj     → Conv(768→256,3×3)+BN+ReLU  → [B,256, 28, 28]
      up1      → Upsample+Conv(256→128)+BN+ReLU → [B,128, 56, 56]
      up2      → Upsample+Conv(128→ 64)+BN+ReLU → [B, 64,112,112]
      up3      → Upsample+Conv( 64→ 32)+BN+ReLU → [B, 32,224,224]
      head     → Conv(32→2, 1×1)                → [B,  2,224,224]

    Trainable params ≈ 2.16M  (vs 98K for the linear probe).
    """
    def __init__(self, embed_dim=768, num_classes=2):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(embed_dim, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.up1  = UpBlock(256, 128)   # 28  → 56
        self.up2  = UpBlock(128,  64)   # 56  → 112
        self.up3  = UpBlock( 64,  32)   # 112 → 224
        # No BN/activation — raw logits required by CrossEntropyLoss
        self.head = nn.Conv2d(32, num_classes, 1)

    def forward(self, x):
        # Tokens arrive channel-last; Conv2d needs NCHW
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.proj(x)
        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        return self.head(x)


# ── Sanity-check ──────────────────────────────────────────────────────────────
probe_test = ShallowCNNHead(EMBED_DIM, NUM_CLASSES)
n_params   = sum(p.numel() for p in probe_test.parameters())
dummy      = torch.zeros(2, 28, 28, EMBED_DIM)
out        = probe_test(dummy)
print(f"ShallowCNNHead params  : {n_params:,}")
print(f"Forward pass           : {list(dummy.shape)} → {list(out.shape)}")
assert out.shape == (2, NUM_CLASSES, 224, 224), f"Bad shape: {out.shape}"
del probe_test, dummy, out
print("Architecture verified.")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CELL B — Section 8: loss functions + training loop
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

import math
from torch.utils.data import TensorDataset, DataLoader

print('Loading precomputed embeddings...')
train_data = torch.load(os.path.join(OUTPUT_DIR, 'embeddings', 'train_embeddings.pt'))
valid_data = torch.load(os.path.join(OUTPUT_DIR, 'embeddings', 'valid_embeddings.pt'))

train_emb,  train_masks = train_data['embeddings'], train_data['masks_224']
valid_emb,  valid_masks = valid_data['embeddings'], valid_data['masks_224']
print(f'Train emb: {train_emb.shape}  masks: {train_masks.shape}')
print(f'Valid emb: {valid_emb.shape}  masks: {valid_masks.shape}')

train_loader = DataLoader(TensorDataset(train_emb, train_masks),
                          batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
valid_loader = DataLoader(TensorDataset(valid_emb, valid_masks),
                          batch_size=BATCH_SIZE, shuffle=False, num_workers=2)


def adjust_learning_rate(optimizer, epoch, step_in_epoch, n_batches,
                          total_epochs, max_lr, min_lr=1e-5):
    """Per-step cosine annealing with 10 % linear warmup."""
    total_steps  = total_epochs * n_batches
    warmup_steps = max(1, int(0.1 * total_steps))
    current_step = epoch * n_batches + step_in_epoch
    if current_step < warmup_steps:
        lr = max_lr * current_step / warmup_steps
    else:
        progress = (current_step - warmup_steps) / max(total_steps - warmup_steps, 1)
        lr = min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))
    for pg in optimizer.param_groups:
        pg['lr'] = lr


def dice_loss(logits, targets, smooth=1.0):
    """Soft Dice loss on the foreground (water) class.

    logits  : [B, 2, H, W]  float32  (raw, before softmax)
    targets : [B, H, W]     int64    (0=land, 1=water; -1 ignored)

    Steps:
      1. Softmax → P(water) = prob[:, 1]          shape [B, H, W]
      2. Build binary GT, masking ignore pixels    shape [B, H, W]
      3. Dice = 1 - (2·|P∩G| + smooth) / (|P| + |G| + smooth)

    Why Dice helps here:
      River pixels are sparse (≪50 % of each tile).  CrossEntropyLoss gives
      equal weight per pixel, so it can minimise loss by predicting all-land.
      Dice directly optimises the overlap ratio, forcing the model to find
      river pixels even when they are rare.
    """
    prob    = torch.softmax(logits.float(), dim=1)[:, 1]   # P(water) [B,H,W]
    valid   = (targets != -1)                               # ignore mask
    p       = prob[valid]
    g       = (targets[valid] == 1).float()
    inter   = (p * g).sum()
    return 1.0 - (2.0 * inter + smooth) / (p.sum() + g.sum() + smooth)


# Weight of Dice term relative to CrossEntropy (tune if needed)
DICE_WEIGHT = 0.5


def compute_f1_argmax(logits, masks):
    """F1 via argmax — no threshold needed. logits [B,2,H,W], masks [B,H,W]."""
    preds = torch.argmax(logits, dim=1).float()
    gt    = masks.float()
    TP = ((preds == 1) & (gt == 1)).sum().float()
    FP = ((preds == 1) & (gt == 0)).sum().float()
    FN = ((preds == 0) & (gt == 1)).sum().float()
    prec = TP / (TP + FP + 1e-7)
    rec  = TP / (TP + FN + 1e-7)
    return (2 * prec * rec / (prec + rec + 1e-7)).item()


def train_one_lr(lr):
    probe     = ShallowCNNHead(EMBED_DIM, NUM_CLASSES).to(DEVICE)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=-1)
    ckpt_path = os.path.join(OUTPUT_DIR, 'checkpoints', f'cnn_lr{lr:.0e}_last.pt')

    history   = {'train_loss': [], 'val_f1': []}
    n_batches = len(train_loader)

    for epoch in range(EPOCHS):
        # ── Train ──────────────────────────────────────────────────────────
        probe.train()
        epoch_loss = 0.0
        for step_i, (emb_b, mask_b) in enumerate(train_loader):
            emb_b  = emb_b.to(DEVICE)
            mask_b = mask_b.to(DEVICE)          # [B, 224, 224] int64
            optimizer.zero_grad()

            with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
                logits = probe(emb_b)            # [B, 2, 224, 224]
                ce     = criterion(logits, mask_b)
                # Dice computed in float32 (cast logits out of bfloat16)
                dl     = dice_loss(logits.float(), mask_b)
                loss   = ce + DICE_WEIGHT * dl

            loss.backward()
            # Gradient clipping — prevents explosions with more parameters
            torch.nn.utils.clip_grad_norm_(probe.parameters(), max_norm=1.0)
            adjust_learning_rate(optimizer, epoch, step_i, n_batches, EPOCHS, lr)
            optimizer.step()
            epoch_loss += loss.item()

        # ── Validate ───────────────────────────────────────────────────────
        probe.eval()
        val_f1s = []
        with torch.no_grad():
            for emb_b, mask_b in valid_loader:
                with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
                    logits = probe(emb_b.to(DEVICE))
                val_f1s.append(compute_f1_argmax(logits.float(), mask_b.to(DEVICE)))
        val_f1 = float(np.mean(val_f1s))

        history['train_loss'].append(epoch_loss / n_batches)
        history['val_f1'].append(val_f1)

        if (epoch + 1) % 10 == 0:
            print(f'    ep {epoch+1:3d}/{EPOCHS} | '
                  f'loss={history["train_loss"][-1]:.4f} | '
                  f'val_f1={val_f1:.4f}')

    torch.save({'state_dict': probe.state_dict(), 'lr': lr,
                'epoch': EPOCHS, 'val_f1_last': val_f1}, ckpt_path)

    return {'lr': lr, 'val_f1_last': val_f1,
            'val_f1_best': max(history['val_f1']),
            'ckpt_path': ckpt_path, 'history': history}


sweep_results = []
for lr in LR_SWEEP:
    print(f'\n── LR = {lr:.0e} ────────────────────────────────────')
    result = train_one_lr(lr)
    sweep_results.append(result)
    print(f'  Last epoch val F1: {result["val_f1_last"]:.4f}  '
          f'(best epoch: {result["val_f1_best"]:.4f})')

# Select best LR by last-epoch val F1 (paper default)
best_result = max(sweep_results, key=lambda x: x['val_f1_last'])
BEST_LR     = best_result['lr']
BEST_CKPT   = best_result['ckpt_path']

print(f'\n{"═"*55}')
print(f'BEST LR: {BEST_LR:.0e}  |  Last epoch val F1: {best_result["val_f1_last"]:.4f}')

sweep_df = pd.DataFrame([{'lr': r['lr'],
                           'val_f1_last': r['val_f1_last'],
                           'val_f1_best': r['val_f1_best']} for r in sweep_results])
sweep_df.to_csv(os.path.join(OUTPUT_DIR, 'lr_sweep_results.csv'), index=False)
print(sweep_df.to_string(index=False))
