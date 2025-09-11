# -*- coding: utf-8 -*-
"""
Created on Mon Dec 30 11:14:57 2024

@author: 87182
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import h5py
import numpy as np
from sklearn.model_selection import train_test_split
from torch.cuda.amp import autocast, GradScaler

# ==========================
# 轻量级时序卷积网络（LTCN）模块
# ==========================
class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding, stride=1):
        super(DepthwiseSeparableConv1d, self).__init__()
        self.depthwise = nn.Conv1d(in_channels, in_channels, kernel_size=kernel_size, 
                                   padding=padding, stride=stride, groups=in_channels, bias=False)
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=False)  # 设置为非原地操作

    def forward(self, x):
        out = self.depthwise(x)
        out = self.pointwise(out)
        out = self.bn(out)
        out = self.relu(out)
        return out

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding):
        super(ResidualBlock, self).__init__()
        self.conv1 = DepthwiseSeparableConv1d(in_channels, out_channels, kernel_size, padding)
        self.conv2 = DepthwiseSeparableConv1d(out_channels, out_channels, kernel_size, padding)
        self.downsample = None
        if in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_channels)
            )
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.conv2(out)

        if self.downsample:
            identity = self.downsample(identity)

        out = out + identity  # 改为非原地操作
        out = self.relu(out)
        return out

# ==========================
# 自适应时序注意力机制（ATAM）模块
# ==========================
class LocalAttention(nn.Module):
    def __init__(self, in_channels, kernel_size=7):
        super(LocalAttention, self).__init__()
        self.attn = nn.Conv1d(in_channels, in_channels, kernel_size=kernel_size, padding=kernel_size//2, groups=in_channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        attn_weights = self.sigmoid(self.attn(x))
        return x * attn_weights

class GlobalAttention(nn.Module):
    def __init__(self, in_channels):
        super(GlobalAttention, self).__init__()
        self.query = nn.Conv1d(in_channels, in_channels // 8, kernel_size=1)
        self.key = nn.Conv1d(in_channels, in_channels // 8, kernel_size=1)
        self.value = nn.Conv1d(in_channels, in_channels, kernel_size=1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        batch, C, T = x.size()
        Q = self.query(x).view(batch, -1, T).permute(0, 2, 1)  # (batch, T, C//8)
        K = self.key(x).view(batch, -1, T)  # (batch, C//8, T)
        attn_scores = torch.bmm(Q, K)  # (batch, T, T)
        attn_weights = self.softmax(attn_scores)  # (batch, T, T)
        V = self.value(x).view(batch, -1, T)  # (batch, C, T)
        out = torch.bmm(V, attn_weights.permute(0, 2, 1))  # (batch, C, T)
        return out

class AdaptiveTemporalAttention(nn.Module):
    def __init__(self, in_channels):
        super(AdaptiveTemporalAttention, self).__init__()
        self.local_attn = LocalAttention(in_channels)
        self.global_attn = GlobalAttention(in_channels)
        self.conv = nn.Conv1d(in_channels * 2, in_channels, kernel_size=1)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        local = self.local_attn(x)
        global_ = self.global_attn(x)
        out = torch.cat([local, global_], dim=1)  # 在通道维度拼接
        out = self.conv(out)
        out = self.relu(out)
        return out

# ==========================
# 轻量级时序卷积与自适应注意力模型
# ==========================
class SeismoWavePredictor(nn.Module):
    def __init__(self, input_channels=3, num_residual_blocks=4, kernel_size=7, hidden_channels=64):
        super(SeismoWavePredictor, self).__init__()
        # 初始化卷积（保持长度）
        self.initial_conv = DepthwiseSeparableConv1d(
            input_channels, hidden_channels,
            kernel_size=kernel_size,
            padding=kernel_size//2,
            stride=1  # 显式设置stride=1
        )

        # 残差块（保持长度）
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(
                hidden_channels, hidden_channels,
                kernel_size=kernel_size,
                padding=kernel_size//2
            ) for _ in range(num_residual_blocks)
        ])

        # 自适应时序注意力（保持长度）
        self.attention = AdaptiveTemporalAttention(hidden_channels)

        # 多尺度特征提取（保持长度）
        self.multi_scale_convs = nn.ModuleList([
            DepthwiseSeparableConv1d(hidden_channels, hidden_channels, 3, padding=1),
            DepthwiseSeparableConv1d(hidden_channels, hidden_channels, 5, padding=2),
            DepthwiseSeparableConv1d(hidden_channels, hidden_channels, 7, padding=3)
        ])

        # 输出层调整
        self.output_conv = nn.Sequential(
            nn.Conv1d(hidden_channels * 3, 64, 1),  # 通道压缩
            nn.ReLU(),
            nn.Conv1d(64, 3, 1),                    # 最终输出通道
            nn.Softmax(dim=1)                       # 与UNet保持一致
        )

    def forward(self, x):
        # 输入形状验证
        if x.dim() != 3 or x.size(1) != 3:
            raise ValueError(f"输入形状应为(batch, 3, seq_len)，实际得到{x.shape}")

        # 特征提取
        out = self.initial_conv(x)  # (B,3,6144) → (B,64,6144)
        
        # 残差网络
        for block in self.residual_blocks:
            out = block(out)        # 保持(B,64,6144)
        
        # 注意力机制
        out = self.attention(out)   # (B,64,6144)
        
        # 多尺度特征融合
        features = []
        for conv in self.multi_scale_convs:
            features.append(conv(out))  # 每个分支保持(B,64,6144)
        
        # 拼接多尺度特征
        fused = torch.cat(features, dim=1)  # (B,64*3=192,6144)
        
        # 最终输出
        output = self.output_conv(fused)    # (B,3,6144)
        return output
class Loss(nn.Module):
    def __init__(self) -> None:
        super().__init__() 
    def forward(self, x, d):
        loss = - (d * torch.log(x+1e-9)).sum()
        return loss 
