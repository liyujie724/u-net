# Yeast Cell Counter

基于改进 U-Net 的酵母细胞密度检测系统

## 项目简介

本项目实现了一个基于深度学习的酵母细胞自动计数系统，使用边界感知的 MA-UNet 模型进行细胞分割和计数。

## 模型性能

| 指标 | 数值 |
|------|------|
| IoU | 94.19% |
| MAE | 2.76 cells |
| MAPE | 5.8% |
| 相关系数 | 0.998 |

## 项目结构

```
├── yeast_counter/          # 核心模块
│   ├── models/             # 模型定义
│   │   ├── ma_unet.py      # MA-UNet 模型
│   │   ├── ma_unet_boundary.py  # 边界感知模型
│   │   └── attention.py    # 注意力模块
│   ├── data/               # 数据处理
│   │   ├── dataset.py      # 数据集加载
│   │   └── transforms.py   # 数据增强
│   └── utils/              # 工具函数
│       ├── losses.py       # 损失函数
│       └── metrics.py      # 评估指标
├── train.py                # 基础模型训练
├── train_boundary.py       # 边界感知模型训练
├── evaluate.py             # 模型评估
├── evaluate_boundary.py    # 边界感知模型评估
└── app.py                  # Web 应用
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 训练模型

```bash
# 训练边界感知模型
python train_boundary.py --epochs 80 --batch_size 4 --image_size 256
```

## 评估模型

```bash
python evaluate_boundary.py
```

## 技术特点

1. **MA-UNet 架构**: 多尺度注意力 U-Net，包含 Attention Gate 和 ASPP 模块
2. **边界感知训练**: 同时学习细胞区域和细胞边界，提高粘连细胞分离能力
3. **优化的后处理**: 使用边界减除法分离粘连细胞，提高计数精度

## 数据集

使用 YeaZ gold-standard-BF-V-1 数据集进行训练和评估。
