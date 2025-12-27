"""
边界感知 MA-UNet 训练脚本
同时学习细胞区域和细胞边界，提高计数精度
"""
import os
import argparse
import json
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp import GradScaler, autocast

from yeast_counter.models.ma_unet_boundary import MAUNetBoundary
from yeast_counter.data.dataset import YeastDataset
from yeast_counter.data.transforms import get_train_transforms_boundary, get_val_transforms_boundary
from yeast_counter.utils.losses import BCEDiceLoss
from yeast_counter.utils.metrics import calculate_iou, calculate_dice


def parse_args():
    parser = argparse.ArgumentParser(description='训练边界感知 MA-UNet')
    parser.add_argument('--data_dir', type=str, default='data/gold-standard-BF-V-1')
    parser.add_argument('--image_size', type=int, default=256)
    parser.add_argument('--val_split', type=float, default=0.15)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=0.0008)
    parser.add_argument('--grad_accum_steps', type=int, default=4)
    parser.add_argument('--early_stop_patience', type=int, default=25)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--save_dir', type=str, default='checkpoints_boundary')
    parser.add_argument('--boundary_weight', type=float, default=0.5,
                        help='边界损失权重')
    return parser.parse_args()


class BoundaryAwareLoss(nn.Module):
    """边界感知损失函数"""
    def __init__(self, cell_weight=1.0, boundary_weight=0.5):
        super().__init__()
        self.cell_loss = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5)
        self.boundary_loss = BCEDiceLoss(bce_weight=0.7, dice_weight=0.3)  # 边界用更多BCE
        self.cell_weight = cell_weight
        self.boundary_weight = boundary_weight
    
    def forward(self, cell_pred, boundary_pred, cell_target, boundary_target):
        loss_cell = self.cell_loss(cell_pred, cell_target)
        loss_boundary = self.boundary_loss(boundary_pred, boundary_target)
        return self.cell_weight * loss_cell + self.boundary_weight * loss_boundary


def train_one_epoch(model, dataloader, criterion, optimizer, scaler, device, grad_accum_steps):
    model.train()
    total_loss = 0
    total_iou = 0
    num_batches = 0
    
    optimizer.zero_grad()
    
    for batch_idx, batch in enumerate(dataloader):
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)
        boundaries = batch['boundary'].to(device)
        
        with autocast('cuda'):
            cell_out, boundary_out = model(images)
            loss = criterion(cell_out, boundary_out, masks, boundaries) / grad_accum_steps
        
        scaler.scale(loss).backward()
        
        if (batch_idx + 1) % grad_accum_steps == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        
        with torch.no_grad():
            total_loss += loss.item() * grad_accum_steps
            total_iou += calculate_iou(cell_out, masks)
            num_batches += 1
    
    return {'loss': total_loss / num_batches, 'iou': total_iou / num_batches}


def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    total_iou = 0
    total_boundary_iou = 0
    num_batches = 0
    
    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            boundaries = batch['boundary'].to(device)
            
            cell_out, boundary_out = model(images)
            loss = criterion(cell_out, boundary_out, masks, boundaries)
            
            total_loss += loss.item()
            total_iou += calculate_iou(cell_out, masks)
            total_boundary_iou += calculate_iou(boundary_out, boundaries)
            num_batches += 1
    
    return {
        'loss': total_loss / num_batches,
        'iou': total_iou / num_batches,
        'boundary_iou': total_boundary_iou / num_batches
    }


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建数据集（启用边界生成）
    print(f"\n加载数据集: {args.data_dir}")
    full_dataset = YeastDataset(
        data_dir=args.data_dir,
        transform=None,
        image_size=args.image_size,
        with_boundary=True
    )
    
    # 划分数据集
    val_size = int(len(full_dataset) * args.val_split)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # 应用数据增强
    train_dataset.dataset.transform = get_train_transforms_boundary(args.image_size)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, 
                              shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers, pin_memory=True)
    
    print(f"训练集: {len(train_dataset)} 样本")
    print(f"验证集: {len(val_dataset)} 样本")
    
    # 创建模型
    model = MAUNetBoundary(n_channels=1, n_classes=1, base_features=64).to(device)
    print(f"\n模型参数量: {model.get_num_params():,}")
    
    # 损失函数
    criterion = BoundaryAwareLoss(cell_weight=1.0, boundary_weight=args.boundary_weight)
    
    # 优化器和调度器
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = GradScaler()
    
    # 训练历史
    history = {'train_loss': [], 'train_iou': [], 'val_loss': [], 'val_iou': [], 
               'val_boundary_iou': [], 'lr': []}
    
    best_val_iou = 0
    patience_counter = 0
    
    print(f"\n开始训练...")
    print("=" * 70)
    
    for epoch in range(args.epochs):
        start_time = time.time()
        
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, args.grad_accum_steps
        )
        val_metrics = validate(model, val_loader, criterion, device)
        
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        
        # 记录历史
        history['train_loss'].append(train_metrics['loss'])
        history['train_iou'].append(train_metrics['iou'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_iou'].append(val_metrics['iou'])
        history['val_boundary_iou'].append(val_metrics['boundary_iou'])
        history['lr'].append(current_lr)
        
        epoch_time = time.time() - start_time
        print(f"Epoch [{epoch+1}/{args.epochs}] ({epoch_time:.1f}s) | "
              f"Train Loss: {train_metrics['loss']:.4f}, IoU: {train_metrics['iou']:.4f} | "
              f"Val IoU: {val_metrics['iou']:.4f}, Boundary IoU: {val_metrics['boundary_iou']:.4f}")
        
        # 保存最佳模型
        if val_metrics['iou'] > best_val_iou:
            best_val_iou = val_metrics['iou']
            patience_counter = 0
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_iou': best_val_iou,
                'history': history,
                'args': vars(args)
            }, os.path.join(args.save_dir, 'best_model.pth'))
            print(f"  ✓ 保存最佳模型 (IoU: {best_val_iou:.4f})")
        else:
            patience_counter += 1
        
        if patience_counter >= args.early_stop_patience:
            print(f"\n早停: 验证IoU在 {args.early_stop_patience} 个epoch内没有提升")
            break
    
    # 保存历史
    with open(os.path.join(args.save_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\n{'='*70}")
    print(f"训练完成! 最佳验证 IoU: {best_val_iou:.4f}")


if __name__ == '__main__':
    main()
