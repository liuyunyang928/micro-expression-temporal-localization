"""Part 5 模型：基于 1D 时序卷积的滑窗帧级分类器 + 可选 MS-TCN 全卷积分割。"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class WindowCNN(nn.Module):
    """以帧为中心、长度为 W 的特征窗口 → 中心帧类别（background/micro/macro）。"""

    def __init__(self, in_channels: int = 72, num_classes: int = 3, base: int = 128, dropout: float = 0.3):
        super().__init__()
        layers = []
        c_in = in_channels
        for dilation in (1, 2, 4, 8):
            layers += [
                nn.Conv1d(c_in, base, kernel_size=3, padding=dilation, dilation=dilation),
                nn.BatchNorm1d(base),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ]
            c_in = base
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(base, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B, C, W]
        return self.head(self.backbone(x))


class DilatedResidualLayer(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float = 0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.relu(self.conv1(x))
        out = self.dropout(out)
        out = self.conv2(out)
        out = self.dropout(out)
        return self.relu(out + x)


class MSTCN(nn.Module):
    """MS-TCN（Farha & Gall, CVPR2019）简化版：全序列逐帧分类。"""

    def __init__(self, in_channels: int = 72, num_classes: int = 3, channels: int = 64,
                 num_layers: int = 6, num_stages: int = 3, dropout: float = 0.2):
        super().__init__()
        self.input_conv = nn.Conv1d(in_channels, channels, 1)
        self.stages = nn.ModuleList()
        for _ in range(num_stages):
            layers = [DilatedResidualLayer(channels, 2 ** i, dropout) for i in range(num_layers)]
            layers.append(nn.Conv1d(channels, num_classes, 1))
            self.stages.append(nn.Sequential(*layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B, C, T]
        out = self.input_conv(x)
        outputs = []
        for stage in self.stages:
            out = stage(out)
            outputs.append(out)
        return outputs  # list of [B, K, T]


def ms_tcn_loss(outputs, targets, class_weights=None, smoothing: float = 0.15, ignore_index: int = -100):
    """多阶段 CE + MS-TCN 平滑损失。"""
    losses = []
    for logits in outputs:
        loss = F.cross_entropy(logits, targets, weight=class_weights, ignore_index=ignore_index)
        # 平滑损失：相邻帧 log 概率差
        logp = F.log_softmax(logits, dim=1).transpose(1, 2)  # [B,T,K]
        diff = (logp[:, 1:] - logp[:, :-1]) ** 2
        smooth = diff.mean()
        losses.append(loss + smoothing * smooth)
    return sum(losses) / len(losses)
