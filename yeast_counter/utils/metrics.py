"""
评估指标
"""
import numpy as np
import torch
from scipy import ndimage


def calculate_iou(pred, target, threshold=0.5):
    """
    计算 IoU (Intersection over Union)
    
    Args:
        pred: 预测结果 (logits)
        target: 真实标签
        threshold: 二值化阈值
    
    Returns:
        IoU 值
    """
    pred = torch.sigmoid(pred) > threshold
    target = target > threshold
    
    intersection = (pred & target).float().sum()
    union = (pred | target).float().sum()
    
    iou = (intersection + 1e-8) / (union + 1e-8)
    
    return iou.item()


def calculate_dice(pred, target, threshold=0.5):
    """
    计算 Dice 系数
    
    Args:
        pred: 预测结果 (logits)
        target: 真实标签
        threshold: 二值化阈值
    
    Returns:
        Dice 系数
    """
    pred = torch.sigmoid(pred) > threshold
    target = target > threshold
    
    intersection = (pred & target).float().sum()
    dice = (2. * intersection + 1e-8) / (pred.float().sum() + target.float().sum() + 1e-8)
    
    return dice.item()


def calculate_precision_recall(pred, target, threshold=0.5):
    """
    计算精确率和召回率
    """
    pred = torch.sigmoid(pred) > threshold
    target = target > threshold
    
    tp = (pred & target).float().sum()
    fp = (pred & ~target).float().sum()
    fn = (~pred & target).float().sum()
    
    precision = (tp + 1e-8) / (tp + fp + 1e-8)
    recall = (tp + 1e-8) / (tp + fn + 1e-8)
    
    return precision.item(), recall.item()


def count_cells_from_mask(mask, min_size=50, use_watershed=True):
    """
    从二值掩码中计数细胞
    使用分水岭算法分离粘连细胞
    
    Args:
        mask: 二值掩码 (numpy array)
        min_size: 最小细胞面积（像素）
        use_watershed: 是否使用分水岭算法分离粘连细胞
    
    Returns:
        细胞数量
    """
    from skimage import morphology, segmentation, measure
    from scipy.ndimage import distance_transform_edt
    
    if isinstance(mask, torch.Tensor):
        mask = mask.cpu().numpy()
    
    # 确保是二值图像
    mask = (mask > 0.5).astype(np.uint8)
    
    # 如果有batch维度，取第一个
    if mask.ndim == 4:
        mask = mask[0, 0]
    elif mask.ndim == 3:
        mask = mask[0]
    
    if not use_watershed:
        # 简单连通域分析
        labeled, num_features = ndimage.label(mask)
        return num_features
    
    # 使用分水岭算法分离粘连细胞
    # 1. 距离变换
    distance = distance_transform_edt(mask)
    
    # 2. 找局部最大值作为种子点
    from skimage.feature import peak_local_max
    coords = peak_local_max(distance, min_distance=4, labels=mask)
    
    # 3. 创建标记
    markers = np.zeros_like(mask, dtype=np.int32)
    for i, (y, x) in enumerate(coords):
        markers[y, x] = i + 1
    
    # 4. 分水岭分割
    labels = segmentation.watershed(-distance, markers, mask=mask)
    
    # 5. 过滤小区域
    regions = measure.regionprops(labels)
    count = sum(1 for r in regions if r.area >= min_size)
    
    return count


def calculate_mae(pred_count, true_count):
    """
    计算平均绝对误差 (MAE)
    
    Args:
        pred_count: 预测的细胞数量
        true_count: 真实的细胞数量
    
    Returns:
        MAE
    """
    return abs(pred_count - true_count)


def calculate_mre(pred_count, true_count):
    """
    计算平均相对误差 (MRE)
    
    Args:
        pred_count: 预测的细胞数量
        true_count: 真实的细胞数量
    
    Returns:
        MRE (百分比)
    """
    if true_count == 0:
        return 0.0 if pred_count == 0 else 100.0
    
    return abs(pred_count - true_count) / true_count * 100


class MetricTracker:
    """指标追踪器"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.iou_sum = 0
        self.dice_sum = 0
        self.mae_sum = 0
        self.mre_sum = 0
        self.count = 0
    
    def update(self, pred, target, pred_count=None, true_count=None):
        self.iou_sum += calculate_iou(pred, target)
        self.dice_sum += calculate_dice(pred, target)
        
        if pred_count is not None and true_count is not None:
            self.mae_sum += calculate_mae(pred_count, true_count)
            self.mre_sum += calculate_mre(pred_count, true_count)
        
        self.count += 1
    
    def get_metrics(self):
        return {
            'iou': self.iou_sum / max(self.count, 1),
            'dice': self.dice_sum / max(self.count, 1),
            'mae': self.mae_sum / max(self.count, 1),
            'mre': self.mre_sum / max(self.count, 1)
        }
