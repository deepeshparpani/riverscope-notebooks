"""
olmoearth_unet_decoder_896.py
==============================
OlmoEarth UNet Decoder — 5 upsampling levels, 896×896 output.

Drop-in replacement for ``OlmoEarthUNetDecoderExtended`` (4 levels, 448×448).

Architecture overview
---------------------
Input:  [B, 28, 28, 768]  (frozen OlmoEarth token grid, channel-last)
Output: [B, 2, 896, 896]  (water / land logits at 1.5 m super-resolution)

                                         ┌─ lat1 skip ─ [B,  64,  56,  56]
[B, 768,  28,  28]  ──bottleneck──►  [B, 512,  28,  28]
                                         └─ lat2 skip ─ [B,  64, 112, 112]
         ↓  up1 (×2 + lat1 skip)
[B, 256,  56,  56]
         │                               ┌─ lat3 skip ─ [B,  64, 224, 224]
         ↓  up2 (×2 + lat2 skip)
[B, 256, 112, 112]
         │                               ┌─ lat4 skip ─ [B,  64, 448, 448]
         ↓  up3 (×2 + lat3 skip)
[B, 256, 224, 224]
         │                               ┌─ lat5 skip ─ [B,  64, 896, 896]
         ↓  up4 (×2 + lat4 skip)
[B, 128, 448, 448]
         ↓  up5 (×2 + lat5 skip)  ← NEW LEVEL
[B,  64, 896, 896]
         ↓  refine conv (no upsample)
[B,  32, 896, 896]
         ↓  head 1×1
[B,   2, 896, 896]  ← logits

Channel budget
--------------
  bottleneck  : 768 → 512
  up1 out     : 512 + 64  → 256
  up2 out     : 256 + 64  → 256
  up3 out     : 256 + 64  → 256
  up4 out     : 256 + 64  → 128
  up5 out     : 128 + 64  →  64   ← NEW
  refine      :  64 →  32
  head        :  32 →   2
  SKIP_CH     :  64 (all laterals)

Total trainable params ≈ 14–15 M.

Usage
-----
  from olmoearth_unet_decoder_896 import OlmoEarthUNetDecoderExtended896

  model = OlmoEarthUNetDecoderExtended896(embed_dim=768, num_classes=2)
  logits = model(tokens)   # tokens: [B, 28, 28, 768]
  # logits: [B, 2, 896, 896]

Training note
-------------
  Ground-truth masks are stored at 224×224.  Downsample logits before loss:

      logits = probe(emb_b)                                 # [B, 2, 896, 896]
      logits = F.interpolate(logits, size=(224, 224),
                             mode='bilinear', align_corners=False)
      loss = criterion(logits, mask_b) + ...
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Re-use identical building blocks from the 448 version
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class ConvBnRelu(nn.Module):
    """Conv2d → BatchNorm2d → ReLU (identical to 448 version)."""

    def __init__(self, in_ch: int, out_ch: int,
                 kernel_size: int = 3, stride: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size,
                      stride=stride,
                      padding=kernel_size // 2,
                      bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetUpBlock(nn.Module):
    """Bilinear upsample ×2 → concat skip → double conv (identical to 448 version)."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = nn.Sequential(
            ConvBnRelu(in_ch + skip_ch, out_ch),
            ConvBnRelu(out_ch, out_ch),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:],
                              mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 896-specific lateral projection module
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class LateralProject896(nn.Module):
    """5 lateral projections from the 28×28 token grid to each decoder scale.

    All laterals share the same input (frozen 28×28 tokens) and are interpolated
    to the required spatial size before concatenation with the decoder stream.

    Scales produced:
        lat1 →  56 ×  56  (for up1)
        lat2 → 112 × 112  (for up2)
        lat3 → 224 × 224  (for up3)
        lat4 → 448 × 448  (for up4)
        lat5 → 896 × 896  (for up5)  ← NEW
    """

    SCALES = [(56, 56), (112, 112), (224, 224), (448, 448), (896, 896)]

    def __init__(self, embed_dim: int, out_ch: int = 64) -> None:
        super().__init__()
        # One independent 1×1 conv per scale keeps parameters cheap
        self.convs = nn.ModuleList([
            ConvBnRelu(embed_dim, out_ch, kernel_size=1)
            for _ in self.SCALES
        ])

    def forward(self, tokens_nchw: torch.Tensor):
        """
        Args:
            tokens_nchw: [B, D, 28, 28]  (already permuted to NCHW)

        Returns:
            Tuple of 5 skip tensors at the scales listed above.
        """
        skips = []
        for conv, size in zip(self.convs, self.SCALES):
            x = F.interpolate(tokens_nchw, size=size,
                              mode='bilinear', align_corners=False)
            skips.append(conv(x))
        return tuple(skips)   # lat1 … lat5


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Extended decoder — 5 upsampling levels, 896×896 output
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class OlmoEarthUNetDecoderExtended896(nn.Module):
    """UNet-style decoder producing 896×896 logits.

    Extends ``OlmoEarthUNetDecoderExtended`` (448×448) by adding a 5th
    upsampling level (448→896) and a corresponding lateral projection.

    Input:  [B, H_p, W_p, D]  — frozen OlmoEarth tokens (channel-last).
    Output: [B, num_classes, 896, 896]  — raw logits.

    Parameters
    ----------
    embed_dim : int
        Encoder token dimensionality (default 768).
    num_classes : int
        Number of segmentation classes (default 2).
    bottleneck_ch : int
        Channels after bottleneck (default 512).
    decoder_chs : tuple[int, ...]
        Output channels for up1…up5 + refine (default 256,256,256,128,64,32).
    lateral_ch : int
        Channel width for all skip connections (default 64).
    """

    def __init__(
        self,
        embed_dim:     int = 768,
        num_classes:   int = 2,
        bottleneck_ch: int = 512,
        decoder_chs:   tuple = (256, 256, 256, 128, 64, 32),
        lateral_ch:    int = 64,
    ) -> None:
        super().__init__()

        d1, d2, d3, d4, d5, d6 = decoder_chs   # up1…up5 out, refine out
        s = lateral_ch

        # ── Bottleneck ────────────────────────────────────────────────────────
        self.bottleneck = nn.Sequential(
            ConvBnRelu(embed_dim, bottleneck_ch),
            ConvBnRelu(bottleneck_ch, bottleneck_ch),
        )

        # ── Lateral projections ───────────────────────────────────────────────
        self.lateral = LateralProject896(embed_dim, out_ch=s)

        # ── Decoder up-blocks ─────────────────────────────────────────────────
        self.up1 = UNetUpBlock(bottleneck_ch, s, d1)   # 512+64 → 256 @ 56
        self.up2 = UNetUpBlock(d1, s, d2)              # 256+64 → 256 @ 112
        self.up3 = UNetUpBlock(d2, s, d3)              # 256+64 → 256 @ 224
        self.up4 = UNetUpBlock(d3, s, d4)              # 256+64 → 128 @ 448
        self.up5 = UNetUpBlock(d4, s, d5)              # 128+64 →  64 @ 896  NEW

        # ── Refinement (no upsample) ──────────────────────────────────────────
        self.refine = nn.Sequential(
            ConvBnRelu(d5, d6),
            ConvBnRelu(d6, d6),
        )

        # ── Segmentation head ─────────────────────────────────────────────────
        self.head = nn.Conv2d(d6, num_classes, kernel_size=1)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tokens: [B, H_p, W_p, D]  — OlmoEarth patch tokens (channel-last).
                    Typically [B, 28, 28, 768].

        Returns:
            logits: [B, num_classes, 896, 896]
        """
        # Permute to NCHW for Conv2d
        x = tokens.permute(0, 3, 1, 2).contiguous()   # [B, D, 28, 28]

        # Build lateral skips BEFORE bottleneck modifies x
        lat1, lat2, lat3, lat4, lat5 = self.lateral(x)

        # Bottleneck
        x = self.bottleneck(x)  # [B, 512,  28,  28]

        # Five upsampling stages
        x = self.up1(x, lat1)  # [B, 256,  56,  56]
        x = self.up2(x, lat2)  # [B, 256, 112, 112]
        x = self.up3(x, lat3)  # [B, 256, 224, 224]
        x = self.up4(x, lat4)  # [B, 128, 448, 448]
        x = self.up5(x, lat5)  # [B,  64, 896, 896]  ← NEW

        # Refinement + prediction
        x = self.refine(x)     # [B,  32, 896, 896]
        return self.head(x)    # [B,   2, 896, 896]


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Standalone test
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _run_tests() -> None:
    EMBED_DIM   = 768
    NUM_CLASSES = 2
    BATCH_SIZE  = 2

    print("=" * 60)
    print("OlmoEarthUNetDecoderExtended896 — self-test")
    print("=" * 60)

    model = OlmoEarthUNetDecoderExtended896(embed_dim=EMBED_DIM, num_classes=NUM_CLASSES)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total trainable parameters : {n_params:,}")

    dummy = torch.zeros(BATCH_SIZE, 28, 28, EMBED_DIM)
    with torch.no_grad():
        out = model(dummy)

    print(f"Forward pass               : {list(dummy.shape)} → {list(out.shape)}")

    expected = (BATCH_SIZE, NUM_CLASSES, 896, 896)
    assert out.shape == expected, f"Shape mismatch! expected {expected}, got {tuple(out.shape)}"
    print("Shape assertion            : PASSED ✓")

    assert not torch.isnan(out).any(), "NaN in output!"
    assert not torch.isinf(out).any(), "Inf in output!"
    print("NaN / Inf check            : PASSED ✓")

    lo, hi = 10_000_000, 20_000_000
    assert lo <= n_params <= hi, f"Unexpected param count {n_params:,}"
    print(f"Parameter count in range   : PASSED ✓  (~{n_params/1e6:.1f}M)")

    print()
    print("Per-module breakdown:")
    for name, mod in model.named_children():
        n = sum(p.numel() for p in mod.parameters())
        print(f"  {name:<12} {n:>10,} params")

    print()
    print("All tests PASSED.")
    print("=" * 60)


if __name__ == "__main__":
    _run_tests()
