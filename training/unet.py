# training/unet.py
# ─────────────────────────────────────────────────────────────────────────────
# PURPOSE: Define the U-Net neural network architecture.
#
# WHAT IS U-NET?
#   U-Net was invented in 2015 specifically for medical image segmentation.
#   It takes an MRI slice as input and outputs a mask showing WHERE the
#   stroke lesion is — pixel by pixel.
#
# THE U-SHAPE:
#   LEFT SIDE  (Encoder) = zoom in  → understand WHAT is in the image
#   BOTTOM     (Bottleneck) = deepest understanding
#   RIGHT SIDE (Decoder) = zoom out → draw WHERE things are
#   SKIP CONNECTIONS = bridges between left and right sides
#                      (so the decoder remembers fine details)
#
# INPUT:  (batch, 3, 128, 128)  — 3 MRI channels, 128x128 pixels
# OUTPUT: (batch, 1, 128, 128)  — probability map (0=normal, 1=lesion)
# ─────────────────────────────────────────────────────────────────────────────

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─── BUILDING BLOCK: Double Convolution ──────────────────────────────────────
# Every level of the U uses this block.
# Conv2d → BatchNorm → ReLU → Conv2d → BatchNorm → ReLU
#
# Think of Conv2d as a "feature detector" — it learns to spot edges,
# textures, and eventually lesion patterns in the MRI.
class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            # First convolution
            nn.Conv2d(in_channels, out_channels,
                      kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),   # Stabilizes training
            nn.ReLU(inplace=True),          # Adds non-linearity

            # Second convolution
            nn.Conv2d(out_channels, out_channels,
                      kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


# ─── ENCODER BLOCK (Down-sampling) ───────────────────────────────────────────
# Each encoder block:
#   1. Applies DoubleConv to extract features (saved as skip connection)
#   2. MaxPool halves the spatial size: 128→64→32→16→8
#   3. Doubles the number of feature channels: 64→128→256→512
class EncoderBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = DoubleConv(in_ch, out_ch)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        features = self.conv(x)    # Save this for the skip connection
        pooled   = self.pool(features)   # Downsample for next level
        return features, pooled


# ─── DECODER BLOCK (Up-sampling) ─────────────────────────────────────────────
# Each decoder block:
#   1. ConvTranspose2d doubles the spatial size: 8→16→32→64→128
#   2. Concatenates with the matching encoder skip connection
#   3. Applies DoubleConv to refine the features
class DecoderBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        # Learnable upsampling (opposite of MaxPool)
        self.up   = nn.ConvTranspose2d(in_ch, out_ch,
                                        kernel_size=2, stride=2)
        # After concat with skip, channels double → need in_ch here
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # Handle potential 1-pixel size mismatch
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:])
        # Concatenate skip connection along channel dimension
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ─── FULL U-NET ───────────────────────────────────────────────────────────────
class UNet(nn.Module):
    def __init__(self,
                 in_channels: int = 3,    # DWI + FLAIR + ADC = 3 channels
                 out_channels: int = 1,   # Binary mask output
                 features: list = [64, 128, 256, 512]):
        super().__init__()

        # ── ENCODER (left side of U) ──
        self.encoders = nn.ModuleList([
            EncoderBlock(in_channels,  features[0]),  # 3   → 64
            EncoderBlock(features[0],  features[1]),  # 64  → 128
            EncoderBlock(features[1],  features[2]),  # 128 → 256
            EncoderBlock(features[2],  features[3]),  # 256 → 512
        ])

        # ── BOTTLENECK (bottom of U) ──
        # Deepest level — most abstract understanding of the image
        self.bottleneck = DoubleConv(features[3], features[3] * 2)  # 512 → 1024

        # ── DECODER (right side of U) ──
        self.decoders = nn.ModuleList([
            DecoderBlock(features[3] * 2, features[3]),  # 1024 → 512
            DecoderBlock(features[3],     features[2]),  # 512  → 256
            DecoderBlock(features[2],     features[1]),  # 256  → 128
            DecoderBlock(features[1],     features[0]),  # 128  → 64
        ])

        # ── OUTPUT LAYER ──
        # 1x1 conv collapses 64 channels → 1 channel (the lesion mask)
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        # ── Encoder pass ──
        skips = []
        for encoder in self.encoders:
            skip, x = encoder(x)
            skips.append(skip)        # Save for skip connections

        # ── Bottleneck ──
        x = self.bottleneck(x)

        # ── Decoder pass (use skips in reverse order) ──
        for decoder, skip in zip(self.decoders, reversed(skips)):
            x = decoder(x, skip)

        # ── Output ──
        # sigmoid squashes values to [0,1] → lesion probability per pixel
        return torch.sigmoid(self.final_conv(x))


# ─── Quick sanity check ───────────────────────────────────────────────────────
if __name__ == '__main__':
    model = UNet(in_channels=3, out_channels=1)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"U-Net created successfully!")
    print(f"Total parameters: {total_params:,}")

    # Test forward pass with fake input
    dummy_input = torch.randn(2, 3, 128, 128)   # batch=2, channels=3, 128x128
    output      = model(dummy_input)
    print(f"Input shape:  {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min():.3f}, {output.max():.3f}]")
    print("All good — model is working!")