"""
MA-UNet 模型评估脚本
评估分割性能和细胞计数精度
"""
import os
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from yeast_counter.models import MAUNet
from yeast_counter.data.dataset import YeastDatasetWithCellCount
from yeast_counter.utils.metrics import calculate_iou, calculate_dice, count_cells_from_mask


def load_model(checkpoint_path, device):
    """加载训练好的模型"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    args = checkpoint.get('args', {})
    model = MAUNet(
        n_channels=args.get('n_channels', 1),
        n_classes=args.get('n_classes', 1),
        base_features=args.get('base_features', 64)
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, checkpoint


def evaluate_segmentation(model, dataloader, device):
    """评估分割性能"""
    total_iou = 0
    total_dice = 0
    num_samples = 0
    
    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            
            outputs = model(images)
            
            total_iou += calculate_iou(outputs, masks) * images.size(0)
            total_dice += calculate_dice(outputs, masks) * images.size(0)
            num_samples += images.size(0)
    
    return {
        'iou': total_iou / num_samples,
        'dice': total_dice / num_samples
    }


def evaluate_cell_counting(model, dataloader, device):
    """评估细胞计数精度"""
    pred_counts = []
    true_counts = []
    
    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            true_count = batch['cell_count'].numpy()
            
            outputs = model(images)
            pred_masks = (torch.sigmoid(outputs) > 0.5).cpu().numpy()
            
            for i in range(pred_masks.shape[0]):
                pred_count = count_cells_from_mask(pred_masks[i, 0])
                pred_counts.append(pred_count)
                true_counts.append(true_count[i])
    
    pred_counts = np.array(pred_counts)
    true_counts = np.array(true_counts)
    
    # 计算误差指标
    abs_errors = np.abs(pred_counts - true_counts)
    rel_errors = abs_errors / (true_counts + 1e-8)
    
    return {
        'mae': np.mean(abs_errors),
        'rmse': np.sqrt(np.mean((pred_counts - true_counts) ** 2)),
        'mape': np.mean(rel_errors) * 100,
        'correlation': np.corrcoef(pred_counts, true_counts)[0, 1],
        'pred_counts': pred_counts,
        'true_counts': true_counts
    }


def plot_training_history(history, save_path='checkpoints/training_curves.png'):
    """绘制训练曲线"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train')
    axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Val')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # IoU
    axes[0, 1].plot(epochs, history['train_iou'], 'b-', label='Train')
    axes[0, 1].plot(epochs, history['val_iou'], 'r-', label='Val')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('IoU')
    axes[0, 1].set_title('Training and Validation IoU')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Dice
    axes[1, 0].plot(epochs, history['train_dice'], 'b-', label='Train')
    axes[1, 0].plot(epochs, history['val_dice'], 'r-', label='Val')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Dice')
    axes[1, 0].set_title('Training and Validation Dice')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Learning Rate
    axes[1, 1].plot(epochs, history['lr'], 'g-')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Learning Rate')
    axes[1, 1].set_title('Learning Rate Schedule')
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"训练曲线已保存: {save_path}")


def plot_count_comparison(true_counts, pred_counts, save_path='checkpoints/count_comparison.png'):
    """绘制计数对比图"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 散点图
    max_count = max(max(true_counts), max(pred_counts))
    axes[0].scatter(true_counts, pred_counts, alpha=0.6)
    axes[0].plot([0, max_count], [0, max_count], 'r--', label='Perfect')
    axes[0].set_xlabel('True Count')
    axes[0].set_ylabel('Predicted Count')
    axes[0].set_title('Cell Count: Predicted vs True')
    axes[0].legend()
    axes[0].grid(True)
    
    # 误差分布
    errors = pred_counts - true_counts
    axes[1].hist(errors, bins=30, edgecolor='black')
    axes[1].axvline(x=0, color='r', linestyle='--')
    axes[1].set_xlabel('Count Error (Pred - True)')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title(f'Count Error Distribution (Mean: {np.mean(errors):.2f})')
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"计数对比图已保存: {save_path}")


def main():
    # 设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint_path = 'checkpoints/best_model.pth'
    data_dir = 'data/gold-standard-BF-V-1'
    
    print("=" * 60)
    print("MA-UNet 模型评估")
    print("=" * 60)
    
    # 加载模型
    print(f"\n加载模型: {checkpoint_path}")
    model, checkpoint = load_model(checkpoint_path, device)
    print(f"最佳验证 IoU: {checkpoint['best_val_iou']:.4f}")
    print(f"训练轮数: {checkpoint['epoch'] + 1}")
    
    # 加载数据集
    print(f"\n加载数据集: {data_dir}")
    dataset = YeastDatasetWithCellCount(data_dir=data_dir, image_size=224)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)
    
    # 评估分割性能
    print("\n评估分割性能...")
    seg_metrics = evaluate_segmentation(model, dataloader, device)
    print(f"  IoU:  {seg_metrics['iou']:.4f}")
    print(f"  Dice: {seg_metrics['dice']:.4f}")
    
    # 评估细胞计数
    print("\n评估细胞计数精度...")
    count_metrics = evaluate_cell_counting(model, dataloader, device)
    print(f"  MAE (平均绝对误差):  {count_metrics['mae']:.2f} cells")
    print(f"  RMSE (均方根误差):   {count_metrics['rmse']:.2f} cells")
    print(f"  MAPE (平均百分比误差): {count_metrics['mape']:.2f}%")
    print(f"  相关系数:            {count_metrics['correlation']:.4f}")
    
    # 绘制训练曲线
    print("\n生成可视化...")
    with open('checkpoints/history.json', 'r') as f:
        history = json.load(f)
    plot_training_history(history)
    
    # 绘制计数对比
    plot_count_comparison(count_metrics['true_counts'], count_metrics['pred_counts'])
    
    # 保存评估结果
    results = {
        'segmentation': seg_metrics,
        'counting': {
            'mae': count_metrics['mae'],
            'rmse': count_metrics['rmse'],
            'mape': count_metrics['mape'],
            'correlation': count_metrics['correlation']
        },
        'best_val_iou': checkpoint['best_val_iou'],
        'epochs_trained': checkpoint['epoch'] + 1
    }
    
    with open('checkpoints/evaluation_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("\n评估结果已保存: checkpoints/evaluation_results.json")
    
    print("\n" + "=" * 60)
    print("评估完成!")
    print("=" * 60)


if __name__ == '__main__':
    main()
