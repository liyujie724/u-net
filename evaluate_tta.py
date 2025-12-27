"""
测试时增强 (TTA) 评估
"""
import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.ndimage import label
from skimage import measure

from yeast_counter.models.ma_unet_boundary import MAUNetBoundary
from yeast_counter.data.dataset import YeastDatasetWithCellCount


def predict_with_tta(model, image, device):
    """TTA: 多角度预测取平均"""
    cell_preds = []
    boundary_preds = []
    
    with torch.no_grad():
        # 原图
        c, b = model(image)
        cell_preds.append(torch.sigmoid(c))
        boundary_preds.append(torch.sigmoid(b))
        
        # 水平翻转
        img_flip = torch.flip(image, [3])
        c, b = model(img_flip)
        cell_preds.append(torch.flip(torch.sigmoid(c), [3]))
        boundary_preds.append(torch.flip(torch.sigmoid(b), [3]))
        
        # 垂直翻转
        img_flip = torch.flip(image, [2])
        c, b = model(img_flip)
        cell_preds.append(torch.flip(torch.sigmoid(c), [2]))
        boundary_preds.append(torch.flip(torch.sigmoid(b), [2]))
        
        # 180度旋转
        img_rot = torch.flip(image, [2, 3])
        c, b = model(img_rot)
        cell_preds.append(torch.flip(torch.sigmoid(c), [2, 3]))
        boundary_preds.append(torch.flip(torch.sigmoid(b), [2, 3]))
    
    # 平均
    cell_avg = torch.stack(cell_preds).mean(0)
    boundary_avg = torch.stack(boundary_preds).mean(0)
    
    return cell_avg, boundary_avg


def count_cells(cell_mask, boundary_mask, min_size=10):
    cell_mask = (cell_mask > 0.5).astype(np.uint8)
    boundary_mask = (boundary_mask > 0.3).astype(np.uint8)
    
    separated = cell_mask.copy()
    separated[boundary_mask > 0] = 0
    
    labeled_arr, _ = label(separated)
    regions = measure.regionprops(labeled_arr)
    return sum(1 for r in regions if r.area >= min_size)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    checkpoint = torch.load('checkpoints_boundary/best_model.pth', map_location=device)
    model = MAUNetBoundary(n_channels=1, n_classes=1, base_features=64).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    dataset = YeastDatasetWithCellCount(data_dir='data/gold-standard-BF-V-1', image_size=256)
    
    print("评估 TTA 效果...")
    
    errors_normal = []
    errors_tta = []
    
    for i in range(len(dataset)):
        batch = dataset[i]
        image = batch['image'].unsqueeze(0).to(device)
        true_count = batch['cell_count']
        
        # 普通预测
        with torch.no_grad():
            c, b = model(image)
            cell_normal = torch.sigmoid(c).cpu().numpy()[0, 0]
            boundary_normal = torch.sigmoid(b).cpu().numpy()[0, 0]
        
        # TTA 预测
        cell_tta, boundary_tta = predict_with_tta(model, image, device)
        cell_tta = cell_tta.cpu().numpy()[0, 0]
        boundary_tta = boundary_tta.cpu().numpy()[0, 0]
        
        pred_normal = count_cells(cell_normal, boundary_normal)
        pred_tta = count_cells(cell_tta, boundary_tta)
        
        errors_normal.append(abs(pred_normal - true_count))
        errors_tta.append(abs(pred_tta - true_count))
    
    print(f"\n普通预测 MAE: {np.mean(errors_normal):.2f}")
    print(f"TTA 预测 MAE: {np.mean(errors_tta):.2f}")
    print(f"提升: {(np.mean(errors_normal) - np.mean(errors_tta)) / np.mean(errors_normal) * 100:.1f}%")


if __name__ == '__main__':
    main()
