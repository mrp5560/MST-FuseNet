import torch
import torch.nn as nn
import torch.nn.functional as F

class Conv1dBlock(nn.Module):
    """下采样基础模块"""
    def __init__(self, in_channels, out_channels, kernel_size=7, stride=1, padding=3):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding=padding),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True))
        
    def forward(self, x):
        return self.layers(x)

class TransposeConv1dBlock(nn.Module):
    """上采样基础模块"""
    def __init__(self, in_channels, out_channels, kernel_size=7, stride=4, padding=3):
        super().__init__()
        self.layers = nn.Sequential(
            nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride, padding=padding),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True))
    
    def forward(self, x):
        return self.layers(x)

class PhaseNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=3, base_filters=8, depth=5):
        super().__init__()
        self.depth = depth
        
        # 下采样路径
        self.down_blocks = nn.ModuleList()
        current_channels = base_filters
        
        # 输入层
        self.input_conv = Conv1dBlock(in_channels, base_filters, stride=1)
        
        # 构建下采样模块
        for i in range(depth):
            block = Conv1dBlock(current_channels, current_channels*2, stride=4 if i<depth-1 else 1)
            self.down_blocks.append(block)
            current_channels *= 2

        # 上采样路径
        self.up_blocks = nn.ModuleList()
        for i in range(depth-1):
            tconv = TransposeConv1dBlock(current_channels, current_channels//2)
            conv = Conv1dBlock(current_channels, current_channels//2)  # 含跳跃连接
            self.up_blocks.extend([tconv, conv])
            current_channels = current_channels // 2

        # 输出层
        self.final_conv = nn.Conv1d(base_filters, num_classes, kernel_size=1)
        
    def forward(self, x):
        # 下采样过程
        skip_connections = []
        x = self.input_conv(x)
        
        for i, block in enumerate(self.down_blocks):
            x = block(x)
            if i % 2 == 0:  # 在池化前保存特征
                skip_connections.append(x)

        # 上采样过程
        for i in range(0, len(self.up_blocks), 2):
            tconv = self.up_blocks[i]
            conv = self.up_blocks[i+1]
            
            x = tconv(x)
            
            # 对齐尺寸并拼接跳跃连接
            skip = skip_connections.pop()
            diff = x.size(2) - skip.size(2)
            x = x[:, :, :-diff] if diff != 0 else x
            x = torch.cat([skip, x], dim=1)
            x = conv(x)

        # 最终输出
        x = self.final_conv(x)
        return F.softmax(x, dim=1)


class Loss(nn.Module):
    def __init__(self) -> None:
        super().__init__() 
    def forward(self, x, d):
        loss = - (d * torch.log(x+1e-9)).sum()
        return loss 
'''
if __name__ == "__main__":
    model = UNet() 
    x = torch.randn([10, 3, 6144]) 
    y = model(x) 
    print(y.shape)
'''