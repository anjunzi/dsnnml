"""ResNet-18 CIFAR image classifier, independent of the grid regression CNN."""

import torch
from torch import nn


class _ResidualBlock(nn.Module):
    def __init__(self, input_channels, channels, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.shortcut = (nn.Identity() if stride == 1 and input_channels == channels else nn.Sequential(
            nn.Conv2d(input_channels, channels, 1, stride=stride, bias=False), nn.BatchNorm2d(channels),
        ))

    def forward(self, x):
        residual = self.shortcut(x)
        x = torch.relu(self.bn1(self.conv1(x)))
        return torch.relu(self.bn2(self.conv2(x)) + residual)


class ResNet18ImageClassifier(nn.Module):
    """RGB NCHW [N,3,32,32] values 0..255 -> 100 fine-label logits."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU())
        layers = []
        previous = 64
        for i, channels in enumerate((64, 128, 256, 512)):
            layers.extend((_ResidualBlock(previous, channels, 1 if i == 0 else 2),
                           _ResidualBlock(channels, channels, 1)))
            previous = channels
        self.layers = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(512, 100)

    def forward(self, images):
        features = self.layers(self.stem(images.to(torch.float32) / 255.0))
        return self.head(self.pool(features).flatten(1))
