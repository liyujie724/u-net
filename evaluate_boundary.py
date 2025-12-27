"""
边界感知模型评估脚本
利用边界信息改进细胞计数
"""
import os
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from scipy.ndimage import distance_transform_edt, label
from skimage import segmentation, measure
from skimage.feature import peak_local_max

from yeast_counter.models.ma_unet_boundary import MAUNetBoundary
from yeast_counter.data.dataset import YeastDatasetWithCellCount
from yeast_counter.utils.metrics import calculate_iou, calculate_dice


def load_model(checkpoint_path, device):
    """加载边界感知模型"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    args = checkpoint.get('args', {})
    
    model = MAUNetBoundary(
        n_channels=args.get('n_channels', 1),
        n_classes=args.get('n_classes', 1),
        base_features=args.get('base_features', 64)
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model, checkpoint


def count_cells_with_boundary(cell_mask, boundary_mask, min_size=10):
    """
    使用边界信息改进细胞计数
    边界用于分离粘连细胞
    """
    # 二值化
    cell_mask = (cell_mask > 0.5).astype(np.uint8)
    boundary_mask = (boundary_mask > 0.3).astype(np.uint8)  # 优化后的阈值
    
    # 从细胞区域中减去边界，分离粘连细胞
    separated = cell_mask.copy()
    separated[boundary_mask > 0] = 0
    
    # 连通域分析
    labeled, num_features = label(separated)
    
    # 过滤小区域
    regions = measure.regionprops(labeled)
    count = sum(1 for r in regions if r.area >= min_size)
    
    return count


def count_cells_watershed_boundary(cell_mask, boundary_mask, min_size=30):
    """
    结合边界和分水岭的计数方法
    """
    cell_mask = (cell_mask > 0.5).astype(np.uint8)
    boundary_mask = (boundary_mask > 0.3).astype(np.float32)
    
    # 距离变换，但在边界处降低距离值
    distance = distance_transform_edt(cell_mask)
    distance = distance * (1 - 0.8 * boundary_mask)  # 边界处距离降低
    
    # 找局部最大值
    coords = peak_local_max(distance, min_distance=4, labels=cell_mask)
    
    if len(coords) == 0:
        return 0
    
    # 创建标记
    markers = np.zeros_like(cell_mask, dtype=np.int32)
    for i, (y, x) in enumerate(coords):
        markers[y, x] = i + 1
    
    # 分水岭
    labels = segmentation.watershed(-distance, markers, mask=cell_mask)
    
    # 过滤小区域
    regions = measure.regionprops(labels)
    count = sum(1 for r in regions if r.area >= min_size)
    
    return count


def evaluate(model, dataloader, device, method='boundary'):
    """评估模型"""
    total_iou = 0
    total_boundary_iou = 0
    pred_counts = []
    true_counts = []
    num_samples = 0
    
    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            true_count = batch['cell_count'].numpy()
            
            cell_out, boundary_out = model(images)
            
            # 分割指标
            total_iou += calculate_iou(cell_out, masks) * images.size(0)
            num_samples += images.size(0)
            
            # 计数
            cell_masks = torch.sigmoid(cell_out).cpu().numpy()
            boundary_masks = torch.sigmoid(boundary_out).cpu().numpy()
            
            for i in range(cell_masks.shape[0]):
                cell_m = cell_masks[i, 0]
                boundary_m = boundary_masks[i, 0]
                
                if method == 'boundary':
                    pred_count = count_cells_with_boundary(cell_m, boundary_m)
                else:
                    pred_count = count_cells_watershed_boundary(cell_m, boundary_m)
                
                pred_counts.append(pred_count)
                true_counts.append(true_count[i])
    
    pred_counts = np.array(pred_counts)
    true_counts = np.array(true_counts)
    
    # 计算指标
    abs_errors = np.abs(pred_counts - true_counts)
    rel_errors = abs_errors / (true_counts + 1e-8)
    
    return {
        'iou': total_iou / num_samples,
        'mae': np.mean(abs_errors),
        'rmse': np.sqrt(np.mean((pred_counts - true_counts) ** 2)),
        'mape': np.mean(rel_errors) * 100,
        'correlation': np.corrcoef(pred_counts, true_counts)[0, 1] if len(pred_counts) > 1 else 0,
        'pred_counts': pred_counts,
        'true_counts': true_counts
    }


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint_path = 'checkpoints_boundary/best_model.pth'
    data_dir = 'data/gold-standard-BF-V-1'
    
    if not os.path.exists(checkpoint_path):
        print(f"模型文件不存在: {checkpoint_path}")
        print("请先运行 train_boundary.py 训练模型")
        return
    
    print("=" * 60)
    print("边界感知 MA-UNet 模型评估")
    print("=" * 60)
    
    # 加载模型
    print(f"\n加载模型: {checkpoint_path}")
    model, checkpoint = load_model(checkpoint_path, device)
    print(f"最佳验证 IoU: {checkpoint['best_val_iou']:.4f}")
    
    # 加载数据
    print(f"\n加载数据集: {data_dir}")
    dataset = YeastDatasetWithCellCount(data_dir=data_dir, image_size=256, with_boundary=False)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)
    
    # 评估两种计数方法
    print("\n评估计数方法...")
    
    print("\n方法1: 边界减除法")
    results1 = evaluate(model, dataloader, device, method='boundary')
    print(f"  IoU:  {results1['iou']:.4f}")
    print(f"  MAE:  {results1['mae']:.2f} cells")
    print(f"  MAPE: {results1['mape']:.2f}%")
    print(f"  相关系数: {results1['correlation']:.4f}")
    
    print("\n方法2: 边界引导分水岭")
    results2 = evaluate(model, dataloader, device, method='watershed')
    print(f"  IoU:  {results2['iou']:.4f}")
    print(f"  MAE:  {results2['mae']:.2f} cells")
    print(f"  MAPE: {results2['mape']:.2f}%")
    print(f"  相关系数: {results2['correlation']:.4f}")
    
    # 选择更好的方法
    best_method = 'boundary' if results1['mae'] < results2['mae'] else 'watershed'
    best_results = results1 if best_method == 'boundary' else results2
    
    print(f"\n最佳方法: {best_method}")
    
    # 保存结果
    save_results = {
        'iou': best_results['iou'],
        'mae': best_results['mae'],
        'rmse': best_results['rmse'],
        'mape': best_results['mape'],
        'correlation': best_results['correlation'],
        'best_method': best_method
    }
    
    with open('checkpoints_boundary/evaluation_results.json', 'w') as f:
        json.dump(save_results, f, indent=2)
    
    print("\n" + "=" * 60)
    print("评估完成!")


if __name__ == '__main__':
    main()
