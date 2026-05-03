"""
olmoearth_unet_decoder_extended.py
===================================
Extended OlmoEarth UNet Decoder — 4 upsampling levels, native 3 m resolution.

Drop-in replacement for ``OlmoEarthUNetDecoder`` (3 levels, 224×224 output).

Architecture overview
---------------------
Input:  [B, 28, 28, 768]  (frozen OlmoEarth token grid, channel-last)
Output: [B, 2, 448, 448]  (water / land logits at native 3 m resolution)

                                         ┌─ lat0 skip ─ [B,  64,  28,  28]
[B, 768,  28,  28]  ──bottleneck──►  [B, 512,  28,  28]
                                         └─ lat1 skip ─ [B,  64,  56,  56]
         ↓  up1 (×2 + lat1 skip)
[B, 256,  56,  56]
         │                               ┌─ lat2 skip ─ [B,  64, 112, 112]
         ↓  up2 (×2 + lat2 skip)
[B, 128, 112, 112]
         │                               ┌─ lat3 skip ─ [B,  64, 224, 224]
         ↓  up3 (×2 + lat3 skip)
[B, 128, 224, 224]
         │                               ┌─ lat4 skip ─ [B,  64, 448, 448]
         ↓  up4 (×2 + lat4 skip)
[B,  64, 448, 448]
         ↓  refine conv (no upsample)
[B,  32, 448, 448]
         ↓  head 1×1
[B,   2, 448, 448]  ← logits

Channel budget
--------------
  bottleneck  : 768 → 512
  up1 out     : 512 + 64  → 256
  up2 out     : 256 + 64  → 256  (wider for mid-range features)
  up3 out     : 256 + 64  → 256  (kept wide for high-res detail)
  up4 out     : 256 + 64  → 128
  refine      : 128 →  64
  head        :  64 →   2
  SKIP_CH     :  64 (all laterals)

Total trainable params ≈ 11–12 M.

Usage
-----
  from olmoearth_unet_decoder_extended import OlmoEarthUNetDecoderExtended

  model = OlmoEarthUNetDecoderExtended(embed_dim=768, num_classes=2)
  logits = model(tokens)   # tokens: [B, 28, 28, 768]
  # logits: [B, 2, 448, 448]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Building blocks
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class ConvBnRelu(nn.Module):
    """Conv2d → BatchNorm2d → ReLU.

    Preferred over ConvTranspose2d for upsampling because bilinear resize
    + regular conv avoids the checkerboard artefacts caused by uneven
    kernel overlap in stride-2 transposed convolutions.

    Args:
        in_ch:      Input channels.
        out_ch:     Output channels.
        kernel_size: Convolutional kernel size (default 3).
        stride:     Convolution stride (default 1).
    """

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
    """Bilinear upsample ×2 → concat skip → double conv.

    The double-conv (two back-to-back ConvBnRelu) acts as a local refinement
    stage at the new scale, analogous to the encoder block it mirrors in a
    classic UNet.

    Args:
        in_ch:   Channels coming from the *upsampled* decoder stream.
        skip_ch: Channels of the lateral skip connection.
        out_ch:  Output channels after both conv layers.
    """

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = nn.Sequential(
            ConvBnRelu(in_ch + skip_ch, out_ch),
            ConvBnRelu(out_ch, out_ch),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:    Decoder feature map [B, in_ch, H, W].
            skip: Lateral skip feature [B, skip_ch, 2H, 2W].

        Returns:
            Refined feature map [B, out_ch, 2H, 2W].
        """
        x = self.up(x)
        # Gracefully handle any off-by-one rounding from integer division
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:],
                              mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class LateralProject(nn.Module):
    """Project the token grid to a target spatial size and channel width.

    The same frozen encoder token map (28×28) is bilinearly interpolated to
    every decoder scale and then passed through a 1×1 conv to produce the
    skip connection features.  Using 1×1 convs keeps the lateral pathway
    cheap: for a 448×448 target the interpolation is the expensive step, not
    the conv.

    Args:
        embed_dim:   Encoder token dimensionality (e.g. 768).
        out_ch:      Number of output channels for the skip connection.
        target_size: (H, W) tuple giving the desired spatial resolution.
    """

    def __init__(self, embed_dim: int, out_ch: int,
                 target_size: tuple[int, int]) -> None:
        super().__init__()
        self.target_size = target_size
        # 1×1 conv — fast and avoids spatial smearing of the projection
        self.conv = ConvBnRelu(embed_dim, out_ch, kernel_size=1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tokens: [B, D, H_p, W_p]  (already permuted to NCHW).

        Returns:
            Skip features [B, out_ch, H_target, W_target].
        """
        x = F.interpolate(tokens, size=self.target_size,
                          mode='bilinear', align_corners=False)
        return self.conv(x)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Extended decoder — 4 upsampling levels, 448×448 output
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class OlmoEarthUNetDecoderExtended(nn.Module):
    """UNet-style decoder for river segmentation at native 3 m resolution.

    Extends ``OlmoEarthUNetDecoder`` from 3 upsampling levels (28→224) to
    4 levels (28→448), matching the native spatial resolution of the
    PlanetScope tiles (448×448 pixels at 3 m GSD).

    Input:  [B, H_p, W_p, D]  — frozen OlmoEarth tokens (channel-last).
    Output: [B, num_classes, 448, 448]  — raw logits.

    Upsampling path
    ---------------
      28×28  ──bottleneck──► [B, 512, 28,  28]
              ──up1──►       [B, 256, 56,  56]   (+ lat1 skip @ 56)
              ──up2──►       [B, 256, 112, 112]  (+ lat2 skip @ 112)
              ──up3──►       [B, 256, 224, 224]  (+ lat3 skip @ 224)
              ──up4──►       [B, 128, 448, 448]  (+ lat4 skip @ 448)
              ──refine──►    [B,  64, 448, 448]
              ──head──►      [B,   2, 448, 448]

    Parameters
    ----------
    embed_dim : int
        Dimensionality of the frozen encoder tokens (default 768).
    num_classes : int
        Number of output segmentation classes (default 2: water / land).
    bottleneck_ch : int
        Channel width after the bottleneck projection (default 512).
    decoder_chs : tuple[int, ...]
        Output channels for up1 … up4 + refine (default 256, 256, 256, 128, 64).

    Notes
    -----
    - All upsampling uses bilinear interpolation with align_corners=False.
    - Skip connections come from the same token grid interpolated to each scale.
    - Kaiming normal initialisation is applied to every Conv2d.
    - Total trainable parameters ≈ 11–12 M.
    """

    # Shared skip-connection channel width for all lateral projections
    SKIP_CH: int = 64

    def __init__(
        self,
        embed_dim: int = 768,
        num_classes: int = 2,
        bottleneck_ch: int = 512,
        decoder_chs: tuple[int, ...] = (256, 256, 256, 128, 64),
    ) -> None:
        super().__init__()

        d1, d2, d3, d4, d5 = decoder_chs   # up1…up4 out, refine out
        s = self.SKIP_CH

        # ── Bottleneck: embed_dim → 512 @ 28×28 ──────────────────────────────
        self.bottleneck = nn.Sequential(
            ConvBnRelu(embed_dim, bottleneck_ch),
            ConvBnRelu(bottleneck_ch, bottleneck_ch),
        )

        # ── Lateral projections — one per decoder scale ───────────────────────
        # All project the SAME 28×28 token grid; only the target size differs.
        self.lat1 = LateralProject(embed_dim, s, target_size=(56,  56))
        self.lat2 = LateralProject(embed_dim, s, target_size=(112, 112))
        self.lat3 = LateralProject(embed_dim, s, target_size=(224, 224))
        self.lat4 = LateralProject(embed_dim, s, target_size=(448, 448))

        # ── Decoder up-blocks ─────────────────────────────────────────────────
        # Level 1:  28 → 56   (bottleneck stream + lat1 skip)
        self.up1 = UNetUpBlock(bottleneck_ch, s, d1)   # 512+64  → 256
        # Level 2:  56 → 112  (d1 stream + lat2 skip)
        self.up2 = UNetUpBlock(d1, s, d2)              # 256+64  → 256
        # Level 3: 112 → 224  (d2 stream + lat3 skip)
        self.up3 = UNetUpBlock(d2, s, d3)              # 256+64  → 256
        # Level 4: 224 → 448  (d3 stream + lat4 skip)
        self.up4 = UNetUpBlock(d3, s, d4)              # 256+64  → 128

        # ── Refinement (no spatial upsample) ─────────────────────────────────
        self.refine = nn.Sequential(
            ConvBnRelu(d4, d5),
            ConvBnRelu(d5, d5),
        )

        # ── Segmentation head (raw logits — no activation) ───────────────────
        self.head = nn.Conv2d(d5, num_classes, kernel_size=1)

        self._init_weights()

    # ── Weight initialisation ─────────────────────────────────────────────────

    def _init_weights(self) -> None:
        """Kaiming-normal init for Conv2d; ones/zeros for BatchNorm2d."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight,
                                        mode='fan_out',
                                        nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    # ── Forward pass ──────────────────────────────────────────────────────────

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tokens: [B, H_p, W_p, D]  — OlmoEarth patch tokens (channel-last).
                    Typically [B, 28, 28, 768].

        Returns:
            logits: [B, num_classes, 448, 448]  — raw (pre-softmax) logits.
        """
        # Permute to NCHW for Conv2d operations
        x = tokens.permute(0, 3, 1, 2).contiguous()   # [B, D, 28, 28]

        # Build all lateral skip connections from the token grid.
        # Must happen BEFORE bottleneck modifies x.
        skip1 = self.lat1(x)    # [B, SKIP_CH,  56,  56]
        skip2 = self.lat2(x)    # [B, SKIP_CH, 112, 112]
        skip3 = self.lat3(x)    # [B, SKIP_CH, 224, 224]
        skip4 = self.lat4(x)    # [B, SKIP_CH, 448, 448]

        # Bottleneck
        x = self.bottleneck(x)  # [B, 512,  28,  28]

        # Four upsampling stages
        x = self.up1(x, skip1) # [B, 256,  56,  56]
        x = self.up2(x, skip2) # [B, 128, 112, 112]
        x = self.up3(x, skip3) # [B, 128, 224, 224]
        x = self.up4(x, skip4) # [B,  64, 448, 448]

        # Refinement + prediction
        x = self.refine(x)     # [B,  32, 448, 448]
        return self.head(x)    # [B,   2, 448, 448]


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Standalone test
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _run_tests() -> None:
    """Verify forward pass shape, parameter count, and no NaN outputs."""
    import sys

    EMBED_DIM   = 768
    NUM_CLASSES = 2
    BATCH_SIZE  = 2

    print("=" * 60)
    print("OlmoEarthUNetDecoderExtended — self-test")
    print("=" * 60)

    model = OlmoEarthUNetDecoderExtended(
        embed_dim=EMBED_DIM,
        num_classes=NUM_CLASSES,
    )
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total trainable parameters : {n_params:,}")

    # ── Shape test ────────────────────────────────────────────────────────────
    dummy = torch.zeros(BATCH_SIZE, 28, 28, EMBED_DIM)
    with torch.no_grad():
        out = model(dummy)

    print(f"Forward pass               : {list(dummy.shape)} → {list(out.shape)}")

    expected = (BATCH_SIZE, NUM_CLASSES, 448, 448)
    assert out.shape == expected, (
        f"Shape mismatch!  expected {expected}, got {tuple(out.shape)}"
    )
    print("Shape assertion            : PASSED ✓")

    # ── NaN / Inf sanity check ────────────────────────────────────────────────
    assert not torch.isnan(out).any(), "NaN values in output!"
    assert not torch.isinf(out).any(), "Inf values in output!"
    print("NaN / Inf check            : PASSED ✓")

    # ── Parameter count sanity check ─────────────────────────────────────────
    lo, hi = 8_000_000, 16_000_000           # expected ~12 M (±4 M tolerance)
    assert lo <= n_params <= hi, (
        f"Unexpected param count {n_params:,}  (expected {lo:,}–{hi:,})"
    )
    print(f"Parameter count in range   : PASSED ✓  (~{n_params/1e6:.1f}M)")

    # ── Module shape trace ────────────────────────────────────────────────────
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
