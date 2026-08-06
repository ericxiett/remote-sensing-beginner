"""
遥感数据处理全流程 - 本地 Python 版本
研究区：武汉市东湖区域
数据源：Sentinel-2 Level-2A（手动下载的 GeoTIFF）

运行环境：本地 Python 3.10+
安装：pip install rasterio numpy scikit-learn matplotlib matplotlib-scalebar

使用前修改 DATA_DIR_2024 和 DATA_DIR_2023 为你的实际数据路径
"""

import rasterio
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 配置：修改为你的实际路径
# ============================================================

# Sentinel-2 数据目录（解压后的 R10m 文件夹）
# 文件名格式：T49RGS_YYYYMMDDTHHMMSS_BXX.tif
DATA_DIR_2024 = "/path/to/sentinel2_2024/R10m/"
DATA_DIR_2023 = "/path/to/sentinel2_2023/R10m/"

# 输出目录
OUTPUT_DIR = "./output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 工具函数
# ============================================================

def read_band(data_dir, band_name, date_str):
    """读取 Sentinel-2 单波段 GeoTIFF"""
    # 尝试多种文件名格式
    patterns = [
        f"T49RGS_{date_str}_B{band_name}.tif",
        f"T49RGS_{date_str}_B0{band_name}.tif",
    ]
    for pattern in patterns:
        path = os.path.join(data_dir, pattern)
        if os.path.exists(path):
            with rasterio.open(path) as src:
                data = src.read(1).astype(np.float32)
                profile = src.profile
            return data, profile
    raise FileNotFoundError(
        f"未找到波段文件，尝试过: {patterns}\n"
        f"请检查路径和文件名。实际目录内容:\n"
        f"{os.listdir(data_dir) if os.path.exists(data_dir) else '目录不存在'}"
    )


def calculate_ndvi(nir, red):
    """计算 NDVI = (NIR - Red) / (NIR + Red)"""
    with np.errstate(divide='ignore', invalid='ignore'):
        ndvi = (nir - red) / (nir + red + 1e-10)
    ndvi = np.where((nir == 0) & (red == 0), np.nan, ndvi)
    return ndvi


def calculate_ndwi(green, nir):
    """计算 NDWI = (Green - NIR) / (Green + NIR)"""
    with np.errstate(divide='ignore', invalid='ignore'):
        ndwi = (green - nir) / (green + nir + 1e-10)
    ndwi = np.where((green == 0) & (nir == 0), np.nan, ndwi)
    return ndwi


def stretch_percentile(img, p2=2, p98=98):
    """百分位拉伸，用于可视化"""
    valid = img[img > 0]
    if len(valid) == 0:
        return img
    lo, hi = np.percentile(valid, (p2, p98))
    return np.clip((img - lo) / (hi - lo + 1e-10), 0, 1)


def save_geotiff(filepath, data, profile):
    """保存为 GeoTIFF"""
    prof = profile.copy()
    if data.dtype == np.float32:
        prof.update(dtype=rasterio.float32, count=1, nodata=-9999)
    else:
        prof.update(dtype=rasterio.uint8, count=1, nodata=255)
    with rasterio.open(filepath, 'w', **prof) as dst:
        dst.write(data, 1)
    print(f"  已保存: {filepath}")


# ============================================================
# Step 1 + 2: 数据读取（Level-2A 已完成大气校正）
# ============================================================
print("=" * 60)
print("Step 1-2: 读取 Sentinel-2 Level-2A 数据")
print("=" * 60)

# 修改日期字符串为你的实际影像日期
date_2024 = "20240815T024551"
date_2023 = "20230810T024551"

bands_2024 = {}
bands_2023 = {}
profile_ref = None

band_names = {'02': 'Blue', '03': 'Green', '04': 'Red', '08': 'NIR'}

for band_id, band_name in band_names.items():
    data, profile = read_band(DATA_DIR_2024, band_id, date_2024)
    bands_2024[band_name] = data
    if profile_ref is None:
        profile_ref = profile
    print(f"  2024 {band_name} (B{band_id}): {data.shape}, range=[{data.min():.0f}, {data.max():.0f}]")

for band_id, band_name in band_names.items():
    data, _ = read_band(DATA_DIR_2023, band_id, date_2023)
    bands_2023[band_name] = data
    print(f"  2023 {band_name} (B{band_id}): {data.shape}")

# ============================================================
# Step 3: 波段组合 & 指数计算
# ============================================================
print("\n" + "=" * 60)
print("Step 3: 计算 NDVI 和 NDWI")
print("=" * 60)

ndvi_2024 = calculate_ndvi(bands_2024['NIR'], bands_2024['Red'])
ndvi_2023 = calculate_ndvi(bands_2023['NIR'], bands_2023['Red'])
ndwi_2024 = calculate_ndwi(bands_2024['Green'], bands_2024['NIR'])

print(f"  NDVI 2024: mean={np.nanmean(ndvi_2024):.3f}, "
      f"min={np.nanmin(ndvi_2024):.3f}, max={np.nanmax(ndvi_2024):.3f}")
print(f"  NDWI 2024: mean={np.nanmean(ndwi_2024):.3f}, "
      f"min={np.nanmin(ndwi_2024):.3f}, max={np.nanmax(ndwi_2024):.3f}")

# 保存
save_geotiff(os.path.join(OUTPUT_DIR, "ndvi_2024.tif"), ndvi_2024, profile_ref)
save_geotiff(os.path.join(OUTPUT_DIR, "ndvi_2023.tif"), ndvi_2023, profile_ref)
save_geotiff(os.path.join(OUTPUT_DIR, "ndwi_2024.tif"), ndwi_2024, profile_ref)

# ============================================================
# Step 4: 监督分类
# ============================================================
print("\n" + "=" * 60)
print("Step 4: Random Forest 监督分类")
print("=" * 60)

# 构建特征矩阵
rows, cols = bands_2024['Red'].shape
n_pixels = rows * cols
feature_stack = np.column_stack([
    bands_2024['Blue'].ravel(),
    bands_2024['Green'].ravel(),
    bands_2024['Red'].ravel(),
    bands_2024['NIR'].ravel(),
])

# 添加 NDVI 和 NDWI 作为额外特征
ndvi_flat = np.nan_to_num(ndvi_2024.ravel(), nan=-1)
ndwi_flat = np.nan_to_num(ndwi_2024.ravel(), nan=-1)
feature_stack = np.column_stack([feature_stack, ndvi_flat, ndwi_flat])

print(f"  特征矩阵: {feature_stack.shape} (像素数 x 特征数)")
print(f"  特征: Blue, Green, Red, NIR, NDVI, NDWI")

# --- 训练样本选取 ---
# 提示：在实际操作中，你需要在 QGIS 中目视解译选取训练像素
# 这里使用 NDVI/NDWI 自动种子点作为示例（不推荐用于正式研究）

# 自动种子点：基于 NDVI/NDWI 阈值选取"确信"像素作为训练样本
# 这只是示例，正式分类请手动选样本！
np.random.seed(42)
sample_size = 500  # 每类采样数

# 水体：NDWI > 0.3
water_mask = (ndwi_2024 > 0.3) & ~np.isnan(ndwi_2024)
water_idx = np.argwhere(water_mask.ravel())
if len(water_idx) > sample_size:
    water_idx = water_idx[np.random.choice(len(water_idx), sample_size, replace=False)]

# 城市：NDVI < 0.1 且 NDWI < 0
urban_mask = (ndvi_2024 < 0.1) & (ndwi_2024 > -0.1) & (ndwi_2024 > -0.3) & ~np.isnan(ndvi_2024)
urban_idx = np.argwhere(urban_mask.ravel())
if len(urban_idx) > sample_size:
    urban_idx = urban_idx[np.random.choice(len(urban_idx), sample_size, replace=False)]

# 稀疏植被：0.2 < NDVI < 0.45
sparse_mask = (ndvi_2024 > 0.2) & (ndvi_2024 < 0.45) & ~np.isnan(ndvi_2024)
sparse_idx = np.argwhere(sparse_mask.ravel())
if len(sparse_idx) > sample_size:
    sparse_idx = sparse_idx[np.random.choice(len(sparse_idx), sample_size, replace=False)]

# 茂密植被：NDVI > 0.5
dense_mask = (ndvi_2024 > 0.5) & ~np.isnan(ndvi_2024)
dense_idx = np.argwhere(dense_mask.ravel())
if len(dense_idx) > sample_size:
    dense_idx = dense_idx[np.random.choice(len(dense_idx), sample_size, replace=False)]

# 合并训练数据
train_indices = np.vstack([water_idx, urban_idx, sparse_idx, dense_idx]).ravel()
train_labels = np.concatenate([
    np.zeros(len(water_idx)),
    np.ones(len(urban_idx)),
    np.full(len(sparse_idx), 2),
    np.full(len(dense_idx), 3),
]).astype(int)

train_X = feature_stack[train_indices]
train_y = train_labels

print(f"  训练样本: Water={len(water_idx)}, Urban={len(urban_idx)}, "
     "Sparse={len(sparse_idx)}, Dense={len(dense_idx)}")

# 划分训练/验证
X_train, X_test, y_train, y_test = train_test_split(
    train_X, train_y, test_size=0.3, random_state=42, stratify=train_y
)

# 训练
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

# 精度评估
y_pred = rf.predict(X_test)
class_names = ['Water', 'Urban', 'Sparse Veg', 'Dense Veg']
print("\n  分类精度报告:")
print(classification_report(y_test, y_pred, target_names=class_names))

# 分类整幅影像
print("  正在分类整幅影像...")
# 分块处理防止内存溢出
block_size = 500000  # 每块 50 万像素
predicted = np.zeros(n_pixels, dtype=np.uint8)

for i in range(0, n_pixels, block_size):
    end = min(i + block_size, n_pixels)
    block = feature_stack[i:end]
    predicted[i:end] = rf.predict(block)
    if (i // block_size) % 5 == 0:
        print(f"    进度: {end}/{n_pixels} ({end/n_pixels*100:.0f}%)")

classified = predicted.reshape(rows, cols)

# 保存
save_geotiff(os.path.join(OUTPUT_DIR, "classification_2024.tif"), classified, profile_ref)

# ============================================================
# Step 5: 变化检测
# ============================================================
print("\n" + "=" * 60)
print("Step 5: NDVI 变化检测 (2023 -> 2024)")
print("=" * 60)

ndvi_diff = ndvi_2024 - ndvi_2023

# 统计
total_valid = np.sum(~np.isnan(ndvi_diff))
increase_pct = np.sum(ndvi_diff > 0.1) / total_valid * 100
decrease_pct = np.sum(ndvi_diff < -0.1) / total_valid * 100
stable_pct = 100 - increase_pct - decrease_pct

print(f"  植被增加 (NDVI上升>0.1): {increase_pct:.1f}%")
print(f"  植被减少 (NDVI下降>0.1): {decrease_pct:.1f}%")
print(f"  基本稳定: {stable_pct:.1f}%")

# 保存
save_geotiff(os.path.join(OUTPUT_DIR, "ndvi_change.tif"),
             ndvi_diff.astype(np.float32), profile_ref)

# ============================================================
# Step 6: 可视化出图
# ============================================================
print("\n" + "=" * 60)
print("Step 6: 生成专题图")
print("=" * 60)

# --- 图 1: NDVI 专题图 ---
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

# 真彩色
rgb = np.dstack([
    stretch_percentile(bands_2024['Red']),
    stretch_percentile(bands_2024['Green']),
    stretch_percentile(bands_2024['Blue']),
])
axes[0].imshow(rgb)
axes[0].set_title("True Color (R=B4, G=B3, B=B2)", fontsize=13)
axes[0].axis('off')

# NDVI
ndvi_cmap = mcolors.LinearSegmentedColormap.from_list('ndvi',
    ['#4A1B0C', '#854F0B', '#FAC775', '#97C459', '#085041'])
im1 = axes[1].imshow(ndvi_2024, cmap=ndvi_cmap, vmin=-0.5, vmax=0.8)
axes[1].set_title("NDVI 2024", fontsize=13)
axes[1].axis('off')
plt.colorbar(im1, ax=axes[1], shrink=0.6, label='NDVI')

# NDWI
ndwi_cmap = mcolors.LinearSegmentedColormap.from_list('ndwi',
    ['#D3D1C7', '#B5D4F4', '#185FA5', '#042C53'])
im2 = axes[2].imshow(ndwi_2024, cmap=ndwi_cmap, vmin=-0.5, vmax=0.5)
axes[2].set_title("NDWI 2024", fontsize=13)
axes[2].axis('off')
plt.colorbar(im2, ax=axes[2], shrink=0.6, label='NDWI')

plt.suptitle("Wuhan East Lake Area - Sentinel-2 (2024)", fontsize=15, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "ndvi_2024.png"), dpi=200, bbox_inches='tight')
plt.close()
print(f"  已保存: {os.path.join(OUTPUT_DIR, 'ndvi_2024.png')}")

# --- 图 2: 分类图 ---
fig, ax = plt.subplots(figsize=(10, 8))
cls_cmap = mcolors.ListedColormap(['#185FA5', '#888780', '#FAC775', '#085041'])
ax.imshow(classified, cmap=cls_cmap, vmin=0, vmax=3)
ax.set_title("Land Cover Classification (2024)", fontsize=14, fontweight='bold')
ax.axis('off')

legend_patches = [
    mpatches.Patch(color='#185FA5', label='Water'),
    mpatches.Patch(color='#888780', label='Urban / Built-up'),
    mpatches.Patch(color='#FAC775', label='Sparse Vegetation'),
    mpatches.Patch(color='#085041', label='Dense Vegetation'),
]
ax.legend(handles=legend_patches, loc='lower left', fontsize=11,
          framealpha=0.9, title='Land Cover', title_fontsize=12)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "classification_2024.png"), dpi=200, bbox_inches='tight')
plt.close()
print(f"  已保存: {os.path.join(OUTPUT_DIR, 'classification_2024.png')}")

# --- 图 3: 变化检测 ---
fig, ax = plt.subplots(figsize=(10, 8))
change_cmap = mcolors.LinearSegmentedColormap.from_list('change',
    ['#A32D2D', '#F7C1C1', '#FFFFFF', '#C0DD97', '#27500A'])
im = ax.imshow(ndvi_diff, cmap=change_cmap, vmin=-0.3, vmax=0.3)
ax.set_title("NDVI Change Detection (2024 - 2023)", fontsize=14, fontweight='bold')
ax.axis('off')
cbar = plt.colorbar(im, ax=ax, shrink=0.6, label='NDVI Difference')
cbar.set_ticks([-0.3, -0.1, 0, 0.1, 0.3])

ax.text(0.02, 0.02,
    f'Increase: {increase_pct:.1f}%\n'
    f'Decrease: {decrease_pct:.1f}%\n'
    f'Stable: {stable_pct:.1f}%',
    transform=ax.transAxes, fontsize=11, va='bottom',
    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "ndvi_change.png"), dpi=200, bbox_inches='tight')
plt.close()
print(f"  已保存: {os.path.join(OUTPUT_DIR, 'ndvi_change.png')}")

# ============================================================
# 完成
# ============================================================
print("\n" + "=" * 60)
print("全流程完成！")
print("=" * 60)
print(f"\n输出文件目录: {os.path.abspath(OUTPUT_DIR)}")
print(f"  ndvi_2024.tif        - NDVI 栅格数据")
print(f"  ndvi_2023.tif        - NDVI 栅格数据")
print(f"  ndwi_2024.tif        - NDWI 栅格数据")
print(f"  classification_2024.tif - 分类结果栅格")
print(f"  ndvi_change.tif      - 变化检测栅格")
print(f"  ndvi_2024.png        - NDVI 专题图")
print(f"  classification_2024.png - 分类专题图")
print(f"  ndvi_change.png      - 变化检测专题图")
print(f"\n提示：用 QGIS 打开 .tif 文件可进一步制作正式地图")
