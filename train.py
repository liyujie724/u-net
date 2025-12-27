"""
MA-UNet 训练脚本
基于改进U-Net的酵母细胞密度检测系统

训练参数（根据开题报告）：
- 学习率：0.0008，余弦退火调度
- 训练轮数：120 epoch，早停
- batch_size：4（配合梯度累积）
- 输入尺寸：224×224
"""
import os
import argparse
import json
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp import GradScaler, autocast

from yeast_counter.models import MAUNet
from yeast_counter.data.dataset import YeastDataset
from yeast_counter.data.transforms import get_train_transforms, get_val_transforms
from yeast_counter.utils.losses import BCEDiceLoss
from yeast_counter.utils.metrics import calculate_iou, calculate_dice, count_cells_from_mask


def parse_args():
    parser = argparse.ArgumentParser(description='训练 MA-UNet 模型')
    
    # 数据参数
    parser.add_argument('--data_dir', type=str, default='data/gold-standard-BF-V-1',
                        help='数据集目录')
    parser.add_argument('--image_size', type=int, default=224,
                        help='输入图像尺寸')
    parser.add_argument('--val_split', type=float, default=0.15,
                        help='验证集比例')
    
    # 模型参数
    parser.add_argument('--n_channels', type=int, default=1,
                        help='输入通道数')
    parser.add_argument('--n_classes', type=int, default=1,
                        help='输出类别数')
    parser.add_argument('--base_features', type=int, default=64,
                        help='基础特征通道数')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=120,
                        help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='批次大小')
    parser.add_argument('--lr', type=float, default=0.0008,
                        help='初始学习率')
    parser.add_argument('--grad_accum_steps', type=int, default=4,
                        help='梯度累积步数')
    parser.add_argument('--early_stop_patience', type=int, default=20,
                        help='早停耐心值')
    
    # 其他参数
    parser.add_argument('--device', type=str, default='cuda',
                        help='训练设备')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='数据加载线程数')
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                        help='模型保存目录')
    parser.add_argument('--resume', type=str, default=None,
                        help='恢复训练的检查点路径')
    
    return parser.parse_args()


def train_one_epoch(model, dataloader, criterion, optimizer, scaler, device, grad_accum_steps):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    total_iou = 0
    total_dice = 0
    num_batches = 0
    
    optimizer.zero_grad()
    
    for batch_idx, batch in enumerate(dataloader):
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)
        
        # 混合精度训练
        with autocast('cuda'):
            outputs = model(images)
            loss = criterion(outputs, masks) / grad_accum_steps
        
        # 反向传播
        scaler.scale(loss).backward()
        
        # 梯度累积
        if (batch_idx + 1) % grad_accum_steps == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        
        # 计算指标
        with torch.no_grad():
            total_loss += loss.item() * grad_accum_steps
            total_iou += calculate_iou(outputs, masks)
            total_dice += calculate_dice(outputs, masks)
            num_batches += 1
    
    return {
        'loss': total_loss / num_batches,
        'iou': total_iou / num_batches,
        'dice': total_dice / num_batches
    }


def validate(model, dataloader, criterion, device):
    """验证"""
    model.eval()
    total_loss = 0
    total_iou = 0
    total_dice = 0
    num_batches = 0
    
    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            
            outputs = model(images)
            loss = criterion(outputs, masks)
            
            total_loss += loss.item()
            total_iou += calculate_iou(outputs, masks)
            total_dice += calculate_dice(outputs, masks)
            num_batches += 1
    
    return {
        'loss': total_loss / num_batches,
        'iou': total_iou / num_batches,
        'dice': total_dice / num_batches
    }


def main():
    args = parse_args()
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建数据集
    print(f"\n加载数据集: {args.data_dir}")
    full_dataset = YeastDataset(
        data_dir=args.data_dir,
        transform=None,  # 先不应用变换
        image_size=args.image_size
    )
    
    # 划分训练集和验证集
    val_size = int(len(full_dataset) * args.val_split)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(
        full_dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # 应用数据增强
    train_dataset.dataset.transform = get_train_transforms(args.image_size)
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    print(f"训练集: {len(train_dataset)} 样本")
    print(f"验证集: {len(val_dataset)} 样本")
    
    # 创建模型
    model = MAUNet(
        n_channels=args.n_channels,
        n_classes=args.n_classes,
        base_features=args.base_features
    ).to(device)
    
    print(f"\n模型参数量: {model.get_num_params():,}")
    
    # 损失函数
    criterion = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5)
    
    # 优化器
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # 学习率调度器（余弦退火）
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    
    # 混合精度训练
    scaler = GradScaler()
    
    # 训练历史
    history = {
        'train_loss': [], 'train_iou': [], 'train_dice': [],
        'val_loss': [], 'val_iou': [], 'val_dice': [],
        'lr': []
    }
    
    # 早停
    best_val_iou = 0
    patience_counter = 0
    
    # 恢复训练
    start_epoch = 0
    if args.resume:
        checkpoint = torch.load(args.resume)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_iou = checkpoint['best_val_iou']
        history = checkpoint['history']
        print(f"从 epoch {start_epoch} 恢复训练")
    
    # 开始训练
    print(f"\n开始训练...")
    print(f"{'='*60}")
    
    for epoch in range(start_epoch, args.epochs):
        start_time = time.time()
        
        # 训练
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, args.grad_accum_steps
        )
        
        # 验证
        val_metrics = validate(model, val_loader, criterion, device)
        
        # 更新学习率
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        
        # 记录历史
        history['train_loss'].append(train_metrics['loss'])
        history['train_iou'].append(train_metrics['iou'])
        history['train_dice'].append(train_metrics['dice'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_iou'].append(val_metrics['iou'])
        history['val_dice'].append(val_metrics['dice'])
        history['lr'].append(current_lr)
        
        # 打印进度
        epoch_time = time.time() - start_time
        print(f"Epoch [{epoch+1}/{args.epochs}] ({epoch_time:.1f}s) | "
              f"Train Loss: {train_metrics['loss']:.4f}, IoU: {train_metrics['iou']:.4f} | "
              f"Val Loss: {val_metrics['loss']:.4f}, IoU: {val_metrics['iou']:.4f} | "
              f"LR: {current_lr:.6f}")
        
        # 保存最佳模型
        if val_metrics['iou'] > best_val_iou:
            best_val_iou = val_metrics['iou']
            patience_counter = 0
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_iou': best_val_iou,
                'history': history,
                'args': vars(args)
            }, os.path.join(args.save_dir, 'best_model.pth'))
            
            print(f"  ✓ 保存最佳模型 (IoU: {best_val_iou:.4f})")
        else:
            patience_counter += 1
        
        # 定期保存检查点
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_iou': best_val_iou,
                'history': history,
                'args': vars(args)
            }, os.path.join(args.save_dir, f'checkpoint_epoch_{epoch+1}.pth'))
        
        # 早停
        if patience_counter >= args.early_stop_patience:
            print(f"\n早停: 验证IoU在 {args.early_stop_patience} 个epoch内没有提升")
            break
    
    # 保存训练历史
    with open(os.path.join(args.save_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"训练完成!")
    print(f"最佳验证 IoU: {best_val_iou:.4f}")
    print(f"模型保存至: {args.save_dir}")


if __name__ == '__main__':
    main()
