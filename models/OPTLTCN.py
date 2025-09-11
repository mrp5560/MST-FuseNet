# models/OPTLTCN.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding, stride=1):
        super().__init__()
        self.depthwise = nn.Conv1d(in_channels, in_channels, kernel_size=kernel_size, 
                                 padding=padding, stride=stride, groups=in_channels, bias=False)
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.relu(x)

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding):
        super().__init__()
        self.conv1 = DepthwiseSeparableConv1d(in_channels, out_channels, kernel_size, padding)
        self.conv2 = DepthwiseSeparableConv1d(out_channels, out_channels, kernel_size, padding)
        self.downsample = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm1d(out_channels)
        ) if in_channels != out_channels else nn.Identity()
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        identity = self.downsample(x)
        out = self.conv1(x)
        out = self.conv2(out)
        out = out+identity
        return self.relu(out)

class LocalAttention(nn.Module):
    def __init__(self, in_channels, kernel_size=7):
        super().__init__()
        self.attn = nn.Conv1d(in_channels, in_channels, kernel_size=kernel_size,
                             padding=kernel_size//2, groups=in_channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return x * self.sigmoid(self.attn(x))

class SparseGlobalAttention(nn.Module):
    def __init__(self, in_channels, num_heads=2, topk=64):  # 减少参数
        super().__init__()
        assert in_channels % num_heads == 0, "channels必须能被num_heads整除"
        self.num_heads = num_heads
        self.topk = topk
        self.head_dim = in_channels // num_heads
        
        # 使用更节省内存的线性层
        self.q_proj = nn.Conv1d(in_channels, in_channels, 1, bias=False)
        self.k_proj = nn.Conv1d(in_channels, in_channels, 1, bias=False)
        self.v_proj = nn.Conv1d(in_channels, in_channels, 1, bias=False)
        self.out = nn.Conv1d(in_channels, in_channels, 1)
        self.norm = nn.BatchNorm1d(in_channels)

    def forward(self, x):
        B, C, T = x.shape
        # 分步计算避免大矩阵
        q = self.q_proj(x).view(B, self.num_heads, self.head_dim, T)
        k = self.k_proj(x).view(B, self.num_heads, self.head_dim, T)
        v = self.v_proj(x).view(B, self.num_heads, self.head_dim, T)
        
        # 分块计算注意力
        chunk_size = 512  # 根据内存调整
        scores = []
        for i in range(0, T, chunk_size):
            end = min(i+chunk_size, T)
            q_chunk = q[..., i:end]
            attn_logits = torch.einsum('bhct,bhcs->bhts', 
                                     q_chunk / (self.head_dim**0.5), 
                                     k)
            scores.append(attn_logits)
        
        attn_logits = torch.cat(scores, dim=2)
        topk_val, topk_idx = torch.topk(attn_logits, k=self.topk, dim=-1)
        
        # 稀疏化处理
        sparse_attn = torch.zeros_like(attn_logits, device=x.device).scatter(-1, topk_idx, topk_val)
        attn = F.softmax(sparse_attn, dim=-1)
        
        # 分块计算输出
        out = []
        for i in range(0, T, chunk_size):
            end = min(i+chunk_size, T)
            attn_chunk = attn[..., i:end, :]
            out_chunk = torch.einsum('bhts,bhcs->bhct', attn_chunk, v)
            out.append(out_chunk)
        
        out = torch.cat(out, dim=-1).reshape(B, C, T)
        return self.norm(self.out(out) + x)

class OptimizedAdaptiveAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.local_attn = LocalAttention(in_channels)
        self.enable_checkpoint = True  # 新增开关
        self.global_attn = SparseGlobalAttention(in_channels)
        self.fusion = nn.Sequential(
            nn.Conv1d(2*in_channels, in_channels, 1),
            nn.BatchNorm1d(in_channels),
            nn.ReLU()
        )

    def forward(self, x):
        # 优化检查点使用
        local = checkpoint(self.local_attn, x)
        global_ = checkpoint(self.global_attn, x)
        return self.fusion(torch.cat([local, global_], dim=1)) + x

class OptimizedSeismoPredictor(nn.Module):
    def __init__(self, input_channels=3, num_residual_blocks=4, 
                 kernel_size=7, hidden_channels=32):  # 减小通道数
        super().__init__()
        self.initial_conv = DepthwiseSeparableConv1d(
            input_channels, hidden_channels, 
            kernel_size, padding=kernel_size//2
        )
        
        self.res_blocks = nn.ModuleList([
            ResidualBlock(hidden_channels, hidden_channels, kernel_size, kernel_size//2)
            for _ in range(num_residual_blocks)
        ])
        
        self.attention = OptimizedAdaptiveAttention(hidden_channels)
        self.attention.enable_checkpoint = True  # 初始化开启
        
        self.multi_scale = nn.ModuleList([
            DepthwiseSeparableConv1d(hidden_channels, hidden_channels, 3, padding=1),
            DepthwiseSeparableConv1d(hidden_channels, hidden_channels, 5, padding=2)
        ])
        
        self.output_conv = nn.Sequential(
            nn.Conv1d(3*hidden_channels, 128, 1),  # 减少中间通道
            nn.ELU(),
            nn.Conv1d(128, 3, 1),
            nn.Softmax(dim=1)
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x):
        # 启用混合精度
        with torch.cuda.amp.autocast():
            x = self.initial_conv(x)
            
            for block in self.res_blocks:
                if self.enable_checkpoint:  # 根据标志选择路径
                    x = checkpoint(block, x)
                else:
                    x = block(x)
                #x = checkpoint(block, x)  # 优化检查点
            
            x = self.attention(x)
            
            branches = [conv(x) for conv in self.multi_scale]
            branches.append(x)
            fused = torch.cat(branches, dim=1)
            
            return self.output_conv(fused)

class Loss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        
    def forward(self, x, d):
        return F.kl_div(F.log_softmax(x, dim=1), d, reduction='batchmean')