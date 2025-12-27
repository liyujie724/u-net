"""
注意力机制模块
包含 Attention Gate 和 ASPP (空洞空间金字塔池化)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionGate(nn.Module):
    """
    注意力门控模块
    用于在跳跃连接处对编码器特征进行加权
    通过解码器的深层语义信息，自动抑制背景区域，增强细胞区域关注
    """
    def __init__(self, F_g, F_l, F_int):
        """
        Args:
            F_g: 门控信号（解码器）的通道数
            F_l: 输入特征（编码器）的通道数
            F_int: 中间层通道数
        """
        super(AttentionGate, self).__init__()
        
        # 门控信号的1x1卷积
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        # 输入特征的1x1卷积
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        # 注意力系数
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, g, x):
        """
        Args:
            g: 门控信号（来自解码器的上采样特征）
            x: 输入特征（来自编码器的跳跃连接）
        Returns:
            加权后的特征
        """
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        
        # 如果尺寸不匹配，调整g1的尺寸
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode='bilinear', align_corners=True)
        
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        
        return x * psi


class ASPPConv(nn.Module):
    """ASPP中的空洞卷积模块"""
    def __init__(self, in_channels, out_channels, dilation):
        super(ASPPConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.conv(x)


class ASPPPooling(nn.Module):
    """ASPP中的全局平均池化模块"""
    def __init__(self, in_channels, out_channels):
        super(ASPPPooling, self).__init__()
        # 分开定义，避免 BatchNorm 在 1x1 特征图上出错
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        size = x.shape[2:]
        x = self.pool(x)
        x = self.conv(x)
        # 先上采样到原始尺寸，再做 BatchNorm（避免 1x1 尺寸问题）
        x = F.interpolate(x, size=size, mode='bilinear', align_corners=True)
        x = self.bn(x)
        x = self.relu(x)
        return x


class ASPP(nn.Module):
    """
    空洞空间金字塔池化 (Atrous Spatial Pyramid Pooling)
    通过并行使用不同膨胀率的空洞卷积，扩大感受野
    使模型能够同时捕获不同大小细胞的特征
    """
    def __init__(self, in_channels, out_channels=256, dilations=[1, 6, 12, 18]):
        super(ASPP, self).__init__()
        
        modules = []
        
        # 1x1卷积
        modules.append(nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ))
        
        # 不同膨胀率的空洞卷积
        for dilation in dilations[1:]:
            modules.append(ASPPConv(in_channels, out_channels, dilation))
        
        # 全局平均池化
        modules.append(ASPPPooling(in_channels, out_channels))
        
        self.convs = nn.ModuleList(modules)
        
        # 融合层
        self.project = nn.Sequential(
            nn.Conv2d(len(self.convs) * out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )
    
    def forward(self, x):
        res = []
        for conv in self.convs:
            res.append(conv(x))
        res = torch.cat(res, dim=1)
        return self.project(res)
