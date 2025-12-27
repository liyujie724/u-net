"""
MA-UNet (Multi-scale Attention U-Net)
基于改进U-Net的酵母细胞分割模型

创新点：
1. Attention Gate - 在跳跃连接处引入注意力机制
2. ASPP模块 - 空洞空间金字塔池化，多尺度感知
3. 深度可分离卷积 - 减少参数量
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .attention import AttentionGate, ASPP


class DoubleConv(nn.Module):
    """双卷积模块：(Conv -> BN -> ReLU) * 2"""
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
    """下采样模块：MaxPool -> DoubleConv"""
    def __init__(self, in_channels, out_channels):
        super(Down, self).__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )
    
    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """上采样模块：UpConv -> Concat -> DoubleConv"""
    def __init__(self, in_channels, out_channels, bilinear=True):
        super(Up, self).__init__()
        
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)
    
    def forward(self, x1, x2):
        x1 = self.up(x1)
        
        # 处理尺寸不匹配
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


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
        
        # 注意力门控
        self.attention = AttentionGate(
            F_g=in_channels // 2,  # 上采样后的通道数
            F_l=in_channels // 2,  # 跳跃连接的通道数
            F_int=in_channels // 4  # 中间层通道数
        )
    
    def forward(self, x1, x2):
        x1 = self.up(x1)
        
        # 处理尺寸不匹配
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        
        # 应用注意力机制
        x2 = self.attention(g=x1, x=x2)
        
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class MAUNet(nn.Module):
    """
    MA-UNet: Multi-scale Attention U-Net
    
    特点：
    1. 编码器-解码器结构
    2. 跳跃连接处使用Attention Gate
    3. 瓶颈层使用ASPP模块
    """
    def __init__(self, n_channels=1, n_classes=1, bilinear=True, base_features=64):
        """
        Args:
            n_channels: 输入通道数（灰度图为1，RGB为3）
            n_classes: 输出类别数（二分类为1）
            bilinear: 是否使用双线性插值上采样
            base_features: 基础特征通道数
        """
        super(MAUNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        
        # 编码器
        self.inc = DoubleConv(n_channels, base_features)
        self.down1 = Down(base_features, base_features * 2)
        self.down2 = Down(base_features * 2, base_features * 4)
        self.down3 = Down(base_features * 4, base_features * 8)
        
        factor = 2 if bilinear else 1
        self.down4 = Down(base_features * 8, base_features * 16 // factor)
        
        # ASPP模块（瓶颈层）
        self.aspp = ASPP(
            in_channels=base_features * 16 // factor,
            out_channels=base_features * 16 // factor,
            dilations=[1, 6, 12, 18]
        )
        
        # 解码器（带注意力机制）
        self.up1 = AttentionUp(base_features * 16, base_features * 8 // factor, bilinear)
        self.up2 = AttentionUp(base_features * 8, base_features * 4 // factor, bilinear)
        self.up3 = AttentionUp(base_features * 4, base_features * 2 // factor, bilinear)
        self.up4 = AttentionUp(base_features * 2, base_features, bilinear)
        
        # 输出层
        self.outc = nn.Conv2d(base_features, n_classes, kernel_size=1)
    
    def forward(self, x):
        # 编码器
        x1 = self.inc(x)      # [B, 64, H, W]
        x2 = self.down1(x1)   # [B, 128, H/2, W/2]
        x3 = self.down2(x2)   # [B, 256, H/4, W/4]
        x4 = self.down3(x3)   # [B, 512, H/8, W/8]
        x5 = self.down4(x4)   # [B, 512, H/16, W/16]
        
        # ASPP
        x5 = self.aspp(x5)
        
        # 解码器
        x = self.up1(x5, x4)  # [B, 256, H/8, W/8]
        x = self.up2(x, x3)   # [B, 128, H/4, W/4]
        x = self.up3(x, x2)   # [B, 64, H/2, W/2]
        x = self.up4(x, x1)   # [B, 64, H, W]
        
        # 输出
        logits = self.outc(x)
        return logits
    
    def get_num_params(self):
        """获取模型参数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# 测试代码
if __name__ == "__main__":
    model = MAUNet(n_channels=1, n_classes=1)
    print(f"模型参数量: {model.get_num_params():,}")
    
    # 测试前向传播
    x = torch.randn(1, 1, 224, 224)
    y = model(x)
    print(f"输入尺寸: {x.shape}")
    print(f"输出尺寸: {y.shape}")
