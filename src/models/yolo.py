from typing import Tuple

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1, padding: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TinyYolo(nn.Module):
    def __init__(self, grid_size: int = 7, num_bboxes: int = 1):
        super().__init__()
        self.grid_size = grid_size
        self.num_bboxes = num_bboxes
        self.out_dim = num_bboxes * 5

        self.backbone = nn.Sequential(
            ConvBlock(1, 16),
            nn.MaxPool2d(2),
            ConvBlock(16, 32),
            nn.MaxPool2d(2),
            ConvBlock(32, 64),
            nn.MaxPool2d(2),
            ConvBlock(64, 128),
            nn.MaxPool2d(2),
            ConvBlock(128, 256),
        )

        self.projection = nn.Sequential(
            nn.AdaptiveAvgPool2d((grid_size, grid_size)),
            ConvBlock(256, 256),
            nn.Conv2d(256, self.out_dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        grid = self.projection(feats)
        grid = grid.permute(0, 2, 3, 1)
        return grid

    @property
    def output_spec(self) -> Tuple[int, int]:
        return self.grid_size, self.out_dim
