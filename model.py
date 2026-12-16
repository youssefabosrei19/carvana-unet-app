"""Custom U-Net architecture implemented from scratch in PyTorch (no pre-trained backbones)."""

from typing import List, Tuple
import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Two consecutive 3x3 convolutions with 'same' padding, BatchNorm, and ReLU.

    Using kernel_size=3, padding=1, stride=1 keeps spatial size unchanged:
        Output = floor((N - 3 + 2*1) / 1) + 1 = N
    """

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        layers: List[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(p=dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNet(nn.Module):
    """4-level Encoder-Decoder U-Net with skip connections for binary segmentation.

    Design choices:
    - Padding: 'same' (padding=1 on 3x3 convs) so encoder/decoder feature maps align cleanly
      without center-cropping before concatenation.
    - Downsampling: 2x2 MaxPool (stride=2), halving H and W at each stage.
    - Upsampling: 2x2 Transposed Convolution (stride=2), learning spatial upsampling weights.
    - Output: 1 channel (logits) for binary segmentation (use sigmoid for probabilities).
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 1, base_filters: int = 32) -> None:
        super().__init__()
        f = base_filters  # Default: 32 -> 64 -> 128 -> 256 -> 512

        # Encoder
        self.enc1 = DoubleConv(in_channels, f)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc2 = DoubleConv(f, f * 2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc3 = DoubleConv(f * 2, f * 4)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc4 = DoubleConv(f * 4, f * 8, dropout=0.1)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck = DoubleConv(f * 8, f * 16, dropout=0.2)

        # Decoder
        self.up4 = nn.ConvTranspose2d(f * 16, f * 8, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(f * 16, f * 8)

        self.up3 = nn.ConvTranspose2d(f * 8, f * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(f * 8, f * 4)

        self.up2 = nn.ConvTranspose2d(f * 4, f * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(f * 4, f * 2)

        self.up1 = nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(f * 2, f)

        # Final 1x1 projection to 1 logit channel
        self.out_conv = nn.Conv2d(f, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder path
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))

        # Bottleneck
        b = self.bottleneck(self.pool4(e4))

        # Decoder path + skip connections
        d4 = self.dec4(torch.cat([e4, self.up4(b)], dim=1))
        d3 = self.dec3(torch.cat([e3, self.up3(d4)], dim=1))
        d2 = self.dec2(torch.cat([e2, self.up2(d3)], dim=1))
        d1 = self.dec1(torch.cat([e1, self.up1(d2)], dim=1))

        return self.out_conv(d1)


def get_layer_summary(model: nn.Module, input_size: Tuple[int, int, int, int] = (1, 3, 256, 256)) -> List[dict]:
    """Run a dummy forward pass to capture block-by-block output shapes and param counts."""
    summary: List[dict] = []
    hooks = []
    device = next(model.parameters()).device

    named_blocks = [
        ("Input Image", None),
        ("Encoder Block 1 (DoubleConv)", model.enc1),
        ("Downsample 1 (MaxPool2d 2x2)", model.pool1),
        ("Encoder Block 2 (DoubleConv)", model.enc2),
        ("Downsample 2 (MaxPool2d 2x2)", model.pool2),
        ("Encoder Block 3 (DoubleConv)", model.enc3),
        ("Downsample 3 (MaxPool2d 2x2)", model.pool3),
        ("Encoder Block 4 (DoubleConv)", model.enc4),
        ("Downsample 4 (MaxPool2d 2x2)", model.pool4),
        ("Bottleneck (DoubleConv)", model.bottleneck),
        ("Upsample 4 (ConvTranspose2d)", model.up4),
        ("Decoder Block 4 (Cat + DoubleConv)", model.dec4),
        ("Upsample 3 (ConvTranspose2d)", model.up3),
        ("Decoder Block 3 (Cat + DoubleConv)", model.dec3),
        ("Upsample 2 (ConvTranspose2d)", model.up2),
        ("Decoder Block 2 (Cat + DoubleConv)", model.dec2),
        ("Upsample 1 (ConvTranspose2d)", model.up1),
        ("Decoder Block 1 (Cat + DoubleConv)", model.dec1),
        ("Output Layer (Conv2d 1x1)", model.out_conv),
    ]

    records = {}

    def make_hook(label: str, mod: nn.Module):
        def hook(_m, inp, out):
            in_shape = tuple(inp[0].shape) if isinstance(inp, tuple) else tuple(inp.shape)
            out_shape = tuple(out.shape)
            params = sum(p.numel() for p in mod.parameters())
            records[label] = {
                "Block": label,
                "Input Shape": str(in_shape),
                "Output Shape": str(out_shape),
                "Params": params,
            }
        return hook

    for label, mod in named_blocks:
        if mod is not None:
            hooks.append(mod.register_forward_hook(make_hook(label, mod)))

    x = torch.zeros(input_size, device=device)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        _ = model(x)
    if was_training:
        model.train()

    for h in hooks:
        h.remove()

    summary.append({
        "Block": "Input Image",
        "Input Shape": str(input_size),
        "Output Shape": str(input_size),
        "Params": 0,
    })
    for label, mod in named_blocks[1:]:
        summary.append(records[label])

    return summary
