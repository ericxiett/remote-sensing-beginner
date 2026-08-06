#!/usr/bin/env python3
"""
遥感数据处理统一脚本 — 一次运行处理 2023 + 2024 两期 Sentinel-2 数据
输出：NDVI/NDWI GeoTIFF + 变化检测 + 全部专题图 PNG

运行前请确认：
1. 2023 和 2024 的 .jp2 已按步骤 1.2b 转换为 .tif
2. 已安装依赖：rasterio numpy scikit-learn matplotlib geopandas

运行方式：
    cd ~/rs_project
    source ~/remote_sensing_env/bin/activate
    python rs_unified_workflow.py
"""

import rasterio
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 无界面环境也能保存图片
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import os
import glob
import sys

# ============================================================
# 配置区（按需修改路径）
# ============================================================
PROJECT_DIR = os.path.expanduser("~/rs_project")
DATA_DIRS = {
    '2023': os.path.join(PROJECT_DIR, "data/2023"),
    '2024': os.path.join(PROJECT_DIR, "data/2024"),
}
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output")
TRAINING_SHP = os.path.join(PROJECT_DIR, "training_points.shp")  # 可选，没有则用阈值种子点

os.makedirs(OUTPUT_DIR, exist_ok=True)

# 是否同时做监督分类（需要训练样本 .shp 或启用阈值种子点）
DO_CLASSIFICATION = True
# 没有训练样本时是否用阈值种子点（仅用于快速测试）
USE_THRESHOLD_SEEDS = True


# ============================================================
# 工具函数
# ============================================================
def find_band(data_dir, band_id):
    """在目录中查找指定波段文件，兼容 _10m.tif / .jp2 等多种命名"""
    patterns = [
        f"*B0{band_id}_10m.tif", f"*B{band_id}_10m.tif",
        f"*B0{band_id}_20m.tif", f"*B{band_id}_20m.tif",
        f"*B0{band_id}.tif",    f"*B{band_id}.tif",
        f"*B0{band_id}_10m.jp2", f"*B{band_id}_10m.jp2",
        f"*B0{band_id}.jp2",    f"*B{band_id}.jp2",
    ]
    for pattern in patterns:
        matches = glob.glob(os.path.join(data_dir, pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        f"在 {data_dir} 中未找到波段 B{band_id} 的文件（.tif / .jp2）\n"
        f"请确认已按步骤 1.2b 将 .jp2 转换为 .tif"
    )


def read_bands(data_dir):
    """读取 B2/B3/B4/B8 四个波段，返回数据和 profile"""
    band_map = {'B2': '02', 'B3': '03', 'B4': '04', 'B8': '08'}
    bands = {}
    profile = None
    for name, bid in band_map.items():
        path = find_band(data_dir, bid)
        with rasterio.open(path) as src:
            bands[name] = src.read(1).astype(np.float32)
            if profile is None:
                profile = src.profile
        print(f"    {name}: {os.path.basename(path)}")
    return bands, profile


def compute_ndvi(nir, red):
    """NDVI = (NIR - Red) / (NIR + Red)"""
    ndvi = (nir - red) / (nir + red + 1e-10)
    ndvi = np.where((nir == 0) & (red == 0), np.nan, ndvi)
    return ndvi


def compute_ndwi(green, nir):
    """NDWI = (Green - NIR) / (Green + NIR)"""
    ndwi = (green - nir) / (green + nir + 1e-10)
    ndwi = np.where((green == 0) & (nir == 0), np.nan, ndwi)
    return ndwi


def save_geotiff(path, data, profile, nodata=-9999):
    """保存单波段 GeoTIFF"""
    prof = profile.copy()
    prof.update(dtype=rasterio.float32, count=1, nodata=nodata,
                compress='lzw', tiled=True)
    with rasterio.open(path, 'w', **prof) as dst:
        dst.write(np.nan_to_num(data, nan=nodata).astype(np.float32), 1)
    print(f"    已保存: {path}")


def save_uint8_geotiff(path, data, profile, nodata=255):
    """保存 uint8 分类结果 GeoTIFF"""
    prof = profile.copy()
    prof.update(dtype=rasterio.uint8, count=1, nodata=nodata,
                compress='lzw', tiled=True)
    with rasterio.open(path, 'w', **prof) as dst:
        dst.write(data.astype(np.uint8), 1)
    print(f"    已保存: {path}")


# ============================================================
# 专题图色表
# ============================================================
NDVI_CMAP = mcolors.LinearSegmentedColormap.from_list('ndvi',
    ['#4A1B0C', '#854F0B', '#FAC775', '#97C459', '#085041'])
NDWI_CMAP = mcolors.LinearSegmentedColormap.from_list('ndwi',
    ['#D3D1C7', '#85B7EB', '#185FA5', '#042C53'])
CHANGE_CMAP = mcolors.LinearSegmentedColormap.from_list('change',
    ['#A32D2D', '#F7C1C1', '#FFFFFF', '#C0DD97', '#27500A'])
CLASS_CMAP = mcolors.ListedColormap(['#185FA5', '#888780', '#FAC775', '#085041'])
CLASS_NAMES = ['Water', 'Urban', 'Sparse Veg', 'Dense Veg']


# ============================================================
# 主流程
# ============================================================
def main():
    years_data = {}  # {year: {bands, ndvi, ndwi, profile}}

    # ----------------------------------------------------------
    # 阶段 1：逐期读取 + NDVI/NDWI 计算 + 保存
    # ----------------------------------------------------------
    for year, data_dir in DATA_DIRS.items():
        print(f"\n{'='*60}")
        print(f"  处理 {year} 年数据")
        print(f"  数据目录: {data_dir}")
        print(f"{'='*60}")

        if not os.path.isdir(data_dir):
            print(f"  ⚠️  目录不存在，跳过 {year}：{data_dir}")
            continue

        print("  [1/3] 读取波段...")
        bands, profile = read_bands(data_dir)
        print(f"    影像尺寸: {bands['B4'].shape}")

        print("  [2/3] 计算指数...")
        ndvi = compute_ndvi(bands['B8'], bands['B4'])
        ndwi = compute_ndwi(bands['B3'], bands['B8'])
        print(f"    NDVI: mean={np.nanmean(ndvi):.3f}, "
              f"range=[{np.nanmin(ndvi):.3f}, {np.nanmax(ndvi):.3f}]")
        print(f"    NDWI: mean={np.nanmean(ndwi):.3f}, "
              f"range=[{np.nanmin(ndwi):.3f}, {np.nanmax(ndwi):.3f}]")

        print("  [3/3] 保存 GeoTIFF...")
        save_geotiff(
            os.path.join(OUTPUT_DIR, f"ndvi_{year}.tif"), ndvi, profile)
        save_geotiff(
            os.path.join(OUTPUT_DIR, f"ndwi_{year}.tif"), ndwi, profile)

        # 存入字典供后续使用
        years_data[year] = {
            'bands': bands,
            'ndvi': ndvi,
            'ndwi': ndwi,
            'profile': profile,
        }

    available_years = sorted(years_data.keys())
    if len(available_years) < 2:
        print(f"\n⚠️  只有 {len(available_years)} 期数据 ({available_years})，"
              f"无法做变化检测。请确保 2023 和 2024 两期数据都已准备好。")
        if len(available_years) == 1:
            year = available_years[0]
            _plot_single_year(year, years_data[year])
        return

    # ----------------------------------------------------------
    # 阶段 2：变化检测（NDVI 差值）
    # ----------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"  变化检测 ({available_years[1]} - {available_years[0]})")
    print(f"{'='*60}")

    y_old, y_new = available_years[0], available_years[1]
    ndvi_old = years_data[y_old]['ndvi']
    ndvi_new = years_data[y_new]['ndvi']
    profile = years_data[y_new]['profile']

    # 检查两期影像尺寸是否一致
    if ndvi_old.shape != ndvi_new.shape:
        print(f"  ⚠️  两期影像尺寸不一致：{y_old}={ndvi_old.shape}, "
              f"{y_new}={ndvi_new.shape}")
        print(f"  可能下载了不同 Tile，请确保两次下载同一 Tile 编号")
        # 尝试取交集（裁剪到共同范围）
        min_rows = min(ndvi_old.shape[0], ndvi_new.shape[0])
        min_cols = min(ndvi_old.shape[1], ndvi_new.shape[1])
        ndvi_old = ndvi_old[:min_rows, :min_cols]
        ndvi_new = ndvi_new[:min_rows, :min_cols]
        print(f"  已裁剪到共同范围: {ndvi_old.shape}")

    ndvi_diff = ndvi_new - ndvi_old

    save_geotiff(
        os.path.join(OUTPUT_DIR, "ndvi_change.tif"), ndvi_diff, profile)

    # 变化统计
    total_valid = np.sum(~np.isnan(ndvi_diff))
    pixel_area_m2 = 100  # 10m x 10m

    increase_pct = np.sum(ndvi_diff > 0.1) / total_valid * 100
    decrease_pct = np.sum(ndvi_diff < -0.1) / total_valid * 100
    stable_pct = 100 - increase_pct - decrease_pct

    increase_km2 = np.sum(ndvi_diff > 0.1) * pixel_area_m2 / 1e6
    decrease_km2 = np.sum(ndvi_diff < -0.1) * pixel_area_m2 / 1e6

    print(f"  植被增加 (NDVI↑>0.1): {increase_pct:.1f}%, 面积 {increase_km2:.2f} km²")
    print(f"  植被减少 (NDVI↓>0.1): {decrease_pct:.1f}%, 面积 {decrease_km2:.2f} km²")
    print(f"  基本稳定: {stable_pct:.1f}%")

    # ----------------------------------------------------------
    # 阶段 3：生成专题图 PNG
    # ----------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"  生成专题图")
    print(f"{'='*60}")

    _plot_results(y_old, y_new, years_data, ndvi_diff,
                  increase_pct, decrease_pct, stable_pct,
                  increase_km2, decrease_km2)

    # ----------------------------------------------------------
    # 阶段 4（可选）：监督分类
    # ----------------------------------------------------------
    if DO_CLASSIFICATION and y_new in years_data:
        print(f"\n{'='*60}")
        print(f"  监督分类 ({y_new})")
        print(f"{'='*60}")
        _run_classification(y_new, years_data[y_new])

    # ----------------------------------------------------------
    # 汇总
    # ----------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"  全部完成！输出文件清单：")
    print(f"{'='*60}")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        if f.endswith(('.tif', '.png')):
            size = os.path.getsize(os.path.join(OUTPUT_DIR, f))
            print(f"  {f:40s} {size/1024/1024:.1f} MB")
    print(f"\n输出目录: {OUTPUT_DIR}")


# ============================================================
# 绘图函数
# ============================================================
def _plot_single_year(year, data):
    """单期数据出图"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    bands = data['bands']
    rgb = np.dstack([bands['B4'], bands['B3'], bands['B2']])
    p2, p98 = np.percentile(rgb[rgb > 0], (2, 98))
    axes[0].imshow(np.clip((rgb - p2) / (p98 - p2 + 1e-10), 0, 1))
    axes[0].set_title(f"True Color {year}")
    axes[0].axis('off')

    im1 = axes[1].imshow(data['ndvi'], cmap=NDVI_CMAP, vmin=-0.5, vmax=0.8)
    axes[1].set_title(f"NDVI {year}")
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[1], shrink=0.6)

    im2 = axes[2].imshow(data['ndwi'], cmap=NDWI_CMAP, vmin=-0.5, vmax=0.5)
    axes[2].set_title(f"NDWI {year}")
    axes[2].axis('off')
    plt.colorbar(im2, ax=axes[2], shrink=0.6)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"indices_{year}.png")
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"    已保存: {path}")


def _plot_results(y_old, y_new, years_data, ndvi_diff,
                  inc_pct, dec_pct, sta_pct, inc_km2, dec_km2):
    """两期对比 + 变化检测出图（一张 2x3 大图）"""
    fig, axes = plt.subplots(2, 3, figsize=(20, 13))

    # --- 第一行：两期 NDVI + 变化检测 ---
    im1 = axes[0, 0].imshow(years_data[y_old]['ndvi'],
                            cmap=NDVI_CMAP, vmin=-0.5, vmax=0.8)
    axes[0, 0].set_title(f"NDVI {y_old}", fontsize=13, fontweight='bold')
    axes[0, 0].axis('off')
    plt.colorbar(im1, ax=axes[0, 0], shrink=0.6)

    im2 = axes[0, 1].imshow(years_data[y_new]['ndvi'],
                            cmap=NDVI_CMAP, vmin=-0.5, vmax=0.8)
    axes[0, 1].set_title(f"NDVI {y_new}", fontsize=13, fontweight='bold')
    axes[0, 1].axis('off')
    plt.colorbar(im2, ax=axes[0, 1], shrink=0.6)

    im3 = axes[0, 2].imshow(ndvi_diff, cmap=CHANGE_CMAP, vmin=-0.3, vmax=0.3)
    axes[0, 2].set_title(f"NDVI Change ({y_new} - {y_old})",
                         fontsize=13, fontweight='bold')
    axes[0, 2].axis('off')
    cbar = plt.colorbar(im3, ax=axes[0, 2], shrink=0.6, label='NDVI Diff')
    cbar.set_ticks([-0.3, -0.1, 0, 0.1, 0.3])

    # 变化统计框
    axes[0, 2].text(0.02, 0.02,
        f'Increase: {inc_pct:.1f}% ({inc_km2:.2f} km²)\n'
        f'Decrease: {dec_pct:.1f}% ({dec_km2:.2f} km²)\n'
        f'Stable:   {sta_pct:.1f}%',
        transform=axes[0, 2].transAxes, fontsize=10, va='bottom',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))

    # --- 第二行：两期真彩色 + NDWI ---
    for i, year in enumerate([y_old, y_new]):
        bands = years_data[year]['bands']
        rgb = np.dstack([bands['B4'], bands['B3'], bands['B2']])
        p2, p98 = np.percentile(rgb[rgb > 0], (2, 98))
        axes[1, i].imshow(np.clip((rgb - p2) / (p98 - p2 + 1e-10), 0, 1))
        axes[1, i].set_title(f"True Color {year}", fontsize=13)
        axes[1, i].axis('off')

    im5 = axes[1, 2].imshow(years_data[y_new]['ndwi'],
                            cmap=NDWI_CMAP, vmin=-0.5, vmax=0.5)
    axes[1, 2].set_title(f"NDWI {y_new}", fontsize=13)
    axes[1, 2].axis('off')
    plt.colorbar(im5, ax=axes[1, 2], shrink=0.6)

    plt.suptitle(
        f"Wuhan East Lake Area - Sentinel-2 Change Detection ({y_old} vs {y_new})",
        fontsize=15, y=1.01)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "ndvi_change.png")
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"    已保存: {path}")

    # 单独保存两期 NDVI 图
    for year in [y_old, y_new]:
        _plot_single_year(year, years_data[year])


# ============================================================
# 分类函数
# ============================================================
def _run_classification(year, data):
    """对指定年份做 Random Forest 监督分类"""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report
    import geopandas as gpd
    from rasterio.transform import rowcol

    bands = data['bands']
    profile = data['profile']
    ndvi = data['ndvi']
    ndwi = data['ndwi']

    rows, cols = bands['B4'].shape
    n_pixels = rows * cols
    print(f"  影像尺寸: {rows} x {cols} = {n_pixels} 像素")

    # 构建特征矩阵
    feature_stack = np.column_stack([
        bands['B2'].ravel(), bands['B3'].ravel(),
        bands['B4'].ravel(), bands['B8'].ravel(),
        np.nan_to_num(ndvi.ravel(), nan=0),
        np.nan_to_num(ndwi.ravel(), nan=0),
    ])
    print(f"  特征: B2, B3, B4, B8, NDVI, NDWI ({feature_stack.shape})")

    # 获取训练样本
    if os.path.exists(TRAINING_SHP):
        print(f"  读取训练样本: {TRAINING_SHP}")
        gdf = gpd.read_file(TRAINING_SHP)
        print(f"  样本数: {len(gdf)}, 类别分布:")
        print(gdf['class'].value_counts().sort_index())

        sample_rows, sample_cols = rowcol(
            profile['transform'], gdf.geometry.x, gdf.geometry.y)
        train_indices = np.array([r * cols + c
                                  for r, c in zip(sample_rows, sample_cols)])
        train_indices = train_indices[
            (train_indices >= 0) & (train_indices < n_pixels)]
        train_X = feature_stack[train_indices]
        train_y = gdf['class'].values

    elif USE_THRESHOLD_SEEDS:
        print("  未找到 training_points.shp，使用阈值种子点（仅限快速测试）")
        train_X, train_y = _threshold_seeds(ndvi, ndwi, feature_stack)

    else:
        print("  ⚠️  无训练样本且未启用阈值种子点，跳过分类")
        return

    print(f"  有效训练样本: {len(train_y)} 个")

    # 划分训练/验证集
    X_train, X_test, y_train, y_test = train_test_split(
        train_X, train_y, test_size=0.3, random_state=42, stratify=train_y)

    # 训练 Random Forest
    print("  训练 Random Forest (n_estimators=100)...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)
    print("\n  分类精度报告:")
    print(classification_report(y_test, y_pred,
                               target_names=CLASS_NAMES, zero_division=0))

    # 分类整幅影像（分块）
    print("  正在分类整幅影像...")
    block_size = 500000
    predicted = np.zeros(n_pixels, dtype=np.uint8)
    for i in range(0, n_pixels, block_size):
        end = min(i + block_size, n_pixels)
        predicted[i:end] = rf.predict(feature_stack[i:end])
        print(f"    进度: {end}/{n_pixels} ({end/n_pixels*100:.0f}%)")

    classified = predicted.reshape(rows, cols)
    save_uint8_geotiff(
        os.path.join(OUTPUT_DIR, f"classification_{year}.tif"),
        classified, profile)

    # 可视化
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(classified, cmap=CLASS_CMAP, vmin=0, vmax=3)
    ax.set_title(f"Land Cover Classification {year}",
                fontsize=14, fontweight='bold')
    ax.axis('off')
    legend = [mpatches.Patch(color=c, label=n)
              for c, n in zip(['#185FA5', '#888780', '#FAC775', '#085041'],
                              CLASS_NAMES)]
    ax.legend(handles=legend, loc='lower right', fontsize=11,
              framealpha=0.9, title='Land Cover')
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"classification_{year}.png")
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"    已保存: {path}")


def _threshold_seeds(ndvi, ndwi, feature_stack):
    """基于 NDVI/NDWI 阈值自动生成训练种子点"""
    np.random.seed(42)
    sample_size = 500

    def sample_mask(mask):
        idx = np.argwhere(mask.ravel())
        if len(idx) > sample_size:
            idx = idx[np.random.choice(len(idx), sample_size, replace=False)]
        return idx.ravel()

    water_idx  = sample_mask((ndwi > 0.3) & ~np.isnan(ndwi))
    urban_idx  = sample_mask((ndvi < 0.1) & (ndvi > -0.3) & (ndwi < 0) & ~np.isnan(ndvi))
    sparse_idx = sample_mask((ndvi > 0.2) & (ndvi < 0.45) & ~np.isnan(ndvi))
    dense_idx  = sample_mask((ndvi > 0.5) & ~np.isnan(ndvi))

    all_idx = np.concatenate([water_idx, urban_idx, sparse_idx, dense_idx])
    all_y = np.concatenate([
        np.zeros(len(water_idx)),
        np.ones(len(urban_idx)),
        np.full(len(sparse_idx), 2),
        np.full(len(dense_idx), 3),
    ]).astype(int)

    print(f"    种子点: Water={len(water_idx)}, Urban={len(urban_idx)}, "
          f"Sparse={len(sparse_idx)}, Dense={len(dense_idx)}")

    return feature_stack[all_idx], all_y


# ============================================================
if __name__ == '__main__':
    main()
