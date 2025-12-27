"""检查数据集质量的脚本"""
import os
import numpy as np
import tifffile
from collections import defaultdict

def analyze_dataset(data_dir):
    """分析数据集质量"""
    stats = {
        'image_sizes': [],
        'image_dtypes': [],
        'image_min_max': [],
        'mask_unique_values': [],
        'cell_counts': [],
        'mask_dtypes': []
    }
    
    # 获取所有图像文件
    image_files = [f for f in os.listdir(data_dir) if f.endswith('_im.tif')]
    
    print(f"\n{'='*60}")
    print(f"数据集: {data_dir}")
    print(f"图像数量: {len(image_files)}")
    print(f"{'='*60}")
    
    for i, img_file in enumerate(image_files[:10]):  # 检查前10个样本
        mask_file = img_file.replace('_im.tif', '_mask.tif')
        
        img_path = os.path.join(data_dir, img_file)
        mask_path = os.path.join(data_dir, mask_file)
        
        if not os.path.exists(mask_path):
            print(f"警告: 缺少掩码文件 {mask_file}")
            continue
            
        # 读取图像和掩码
        img = tifffile.imread(img_path)
        mask = tifffile.imread(mask_path)
        
        stats['image_sizes'].append(img.shape)
        stats['image_dtypes'].append(str(img.dtype))
        stats['image_min_max'].append((img.min(), img.max()))
        stats['mask_dtypes'].append(str(mask.dtype))
        
        # 统计掩码中的唯一值（每个值代表一个细胞）
        unique_vals = np.unique(mask)
        stats['mask_unique_values'].append(len(unique_vals))
        # 细胞数量 = 唯一值数量 - 1（减去背景0）
        cell_count = len(unique_vals) - 1 if 0 in unique_vals else len(unique_vals)
        stats['cell_counts'].append(cell_count)
        
        if i < 3:  # 打印前3个样本的详细信息
            print(f"\n样本 {i+1}: {img_file}")
            print(f"  图像尺寸: {img.shape}")
            print(f"  图像类型: {img.dtype}")
            print(f"  像素范围: [{img.min()}, {img.max()}]")
            print(f"  掩码类型: {mask.dtype}")
            print(f"  掩码唯一值: {unique_vals[:10]}{'...' if len(unique_vals) > 10 else ''}")
            print(f"  细胞数量: {cell_count}")
    
    # 汇总统计
    print(f"\n{'='*60}")
    print("汇总统计 (基于前10个样本):")
    print(f"{'='*60}")
    
    sizes = stats['image_sizes']
    print(f"图像尺寸范围: {min(sizes)} ~ {max(sizes)}")
    print(f"图像数据类型: {set(stats['image_dtypes'])}")
    print(f"掩码数据类型: {set(stats['mask_dtypes'])}")
    print(f"细胞数量范围: {min(stats['cell_counts'])} ~ {max(stats['cell_counts'])}")
    print(f"平均细胞数量: {np.mean(stats['cell_counts']):.1f}")
    
    return stats

# 分析两个数据集
print("\n" + "="*60)
print("YeaZ 酵母细胞分割数据集质量检查")
print("="*60)

bf_stats = analyze_dataset('data/gold-standard-BF-V-1')
phc_stats = analyze_dataset('data/gold-standard-PhC-plus-2')

print("\n" + "="*60)
print("数据集质量评估")
print("="*60)
print("""
✅ 优点:
- 来自 YeaZ 官方，是经过专家标注的金标准数据集
- 包含两种显微镜类型（明场和相差），覆盖面广
- 掩码是实例分割格式（每个细胞有唯一ID），可用于训练

⚠️ 注意事项:
- 明场数据集(306张)比相差数据集(43张)大很多
- 建议使用数据增强来扩充训练数据
- 可能需要统一图像尺寸进行训练
""")
