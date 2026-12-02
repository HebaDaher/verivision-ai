"""Model A: a compact CNN trained from scratch on 32x32 CIFAR-10 images.

Architecture (input 3x32x32):

    [Conv3x3 -> BN -> ReLU] x2 -> MaxPool2 -> Dropout2d   (32 ch, 16x16)
    [Conv3x3 -> BN -> ReLU] x2 -> MaxPool2 -> Dropout2d   (64 ch,  8x8)
    [Conv3x3 -> BN -> ReLU] x2 -> MaxPool2 -> Dropout2d   (128 ch, 4x4)
    Flatten -> Linear(2048, 256) -> ReLU -> Dropout -> Linear(256, 10)

Role of each component:
* Convolution: learns local filters shared across positions (translation
  equivariance) with far fewer parameters than a dense layer.
* Batch normalisation: normalises activations per channel, stabilising and
  speeding up optimisation.
* ReLU: the non-linearity max(0, x); without it the stack would collapse into a
  single linear map.
* Max pooling: halves spatial resolution, enlarging the receptive field and
  giving some invariance to small shifts.
* Dropout: randomly zeros activations during training (regularisation). Kept
  active at test time, it also gives the Monte Carlo Dropout approximation.
* Linear layers: map the learned features to one logit per class.
"""

from __future__ import annotations

import torch
from torch import nn


def _conv_block(in_ch: int, out_ch: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Dropout2d(dropout),
    )


class CustomCNN(nn.Module):
    def __init__(
        self,
        num_classes: int = 10,
        channels: tuple[int, int, int] = (32, 64, 128),
        conv_dropout: float = 0.1,
        fc_dropout: float = 0.5,
        hidden: int = 256,
    ) -> None:
        super().__init__()
        c1, c2, c3 = channels
        self.features = nn.Sequential(
            _conv_block(3, c1, conv_dropout),
            _conv_block(c1, c2, conv_dropout),
            _conv_block(c2, c3, conv_dropout),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c3 * 4 * 4, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(fc_dropout),
            nn.Linear(hidden, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    @property
    def gradcam_layer(self) -> nn.Module:
        """Last convolutional block's final conv, used as the Grad-CAM target."""
        return self.features[-1][3]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))
