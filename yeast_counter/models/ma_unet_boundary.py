"""
MA-UNet with Boundary Head
双输出模型：同时预测细胞区域和细胞边界
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .attention import AttentionGate, ASPP


class DoubleConv(nn.Module):
    """双卷积模块"""
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super(DoubleConv, self).__init__()
        if mid_channels is None:
            mid_channels = out_channels
        
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """下采样模块"""
    def __init__(self, in_channels, out_channels):
        super(Down, self).__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )
    
    def forward(self, x):
        return self.maxpool_conv(x)


class AttentionUp(nn.Module):
    """带注意力机制的上采样模块"""
    def __init__(self, in_channels, out_channels, bilinear=True):
        super(AttentionUp, self).__init__()
        
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)
        
        self.attention = AttentionGate(
            F_g=in_channels // 2,
            F_l=in_channels // 2,
            F_int=in_channels // 4
        )
    
    def forward(self, x1, x2):
        x1 = self.up(x1)
        
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        
        x2 = self.attention(g=x1, x=x2)
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class MAUNetBoundary(nn.Module):
    """
    MA-UNet with Boundary Head
    双输出：细胞区域 + 细胞边界
    """
    def __init__(self, n_channels=1, n_classes=1, bilinear=True, base_features=64):
        super(MAUNetBoundary, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        
        # 共享编码器
        self.inc = DoubleConv(n_channels, base_features)
        self.down1 = Down(base_features, base_features * 2)
        self.down2 = Down(base_features * 2, base_features * 4)
        self.down3 = Down(base_features * 4, base_features * 8)
        
        factor = 2 if bilinear else 1
        self.down4 = Down(base_features * 8, base_features * 16 // factor)
        
        # ASPP模块
        self.aspp = ASPP(
            in_channels=base_features * 16 // factor,
            out_channels=base_features * 16 // factor,
            dilations=[1, 6, 12, 18]
        )
        
        # 细胞区域解码器
        self.up1_cell = AttentionUp(base_features * 16, base_features * 8 // factor, bilinear)
        self.up2_cell = AttentionUp(base_features * 8, base_features * 4 // factor, bilinear)
        self.up3_cell = AttentionUp(base_features * 4, base_features * 2 // factor, bilinear)
        self.up4_cell = AttentionUp(base_features * 2, base_features, bilinear)
        self.outc_cell = nn.Conv2d(base_features, n_classes, kernel_size=1)
        
        # 边界解码器（轻量级）
        self.up1_boundary = AttentionUp(base_features * 16, base_features * 8 // factor, bilinear)
        self.up2_boundary = AttentionUp(base_features * 8, base_features * 4 // factor, bilinear)
        self.up3_boundary = AttentionUp(base_features * 4, base_features * 2 // factor, bilinear)
        self.up4_boundary = AttentionUp(base_features * 2, base_features, bilinear)
        self.outc_boundary = nn.Conv2d(base_features, n_classes, kernel_size=1)
    
    def forward(self, x):
        # 共享编码器
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x5 = self.aspp(x5)
        
        # 细胞区域解码器
        cell = self.up1_cell(x5, x4)
        cell = self.up2_cell(cell, x3)
        cell = self.up3_cell(cell, x2)
        cell = self.up4_cell(cell, x1)
        cell_out = self.outc_cell(cell)
        
        # 边界解码器
        boundary = self.up1_boundary(x5, x4)
        boundary = self.up2_boundary(boundary, x3)
        boundary = self.up3_boundary(boundary, x2)
        boundary = self.up4_boundary(boundary, x1)
        boundary_out = self.outc_boundary(boundary)
        
        return cell_out, boundary_out
    
    def get_num_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
