"""
遥感数据处理全流程 - Google Earth Engine 版本
研究区：武汉市东湖区域
数据源：Sentinel-2 Level-2A (Surface Reflectance)

运行环境：Google Colab 或本地 Python（需已认证 GEE）
安装：pip install earthengine-api geemap
"""

import ee
import geemap

# ============================================================
# Step 0: 初始化
# ============================================================
ee.Initialize()

# 研究区：武汉市东湖区域
roi = ee.Geometry.Rectangle([114.33, 30.50, 114.45, 30.60])

# ============================================================
# Step 1: 数据获取
# ============================================================
print("=" * 50)
print("Step 1: 加载 Sentinel-2 数据")
print("=" * 50)

# 2024 年夏季
s2_2024 = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(roi)
    .filterDate('2024-06-01', '2024-09-30')
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
    .select(['B2', 'B3', 'B4', 'B8', 'B11', 'B12'])
    .median())

# 2023 年同期（用于变化检测）
s2_2023 = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(roi)
    .filterDate('2023-06-01', '2023-09-30')
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
    .select(['B2', 'B3', 'B4', 'B8', 'B11', 'B12'])
    .median())

img_count_2024 = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(roi)
    .filterDate('2024-06-01', '2024-09-30')
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
    .size().getInfo())
print(f"2024 年可用影像数: {img_count_2024}")

# ============================================================
# Step 2: 辐射定标 & 大气校正
# ============================================================
print("\n" + "=" * 50)
print("Step 2: 大气校正（已由 Level-2A 产品完成，无需额外操作）")
print("=" * 50)
print("使用 COPERNICUS/S2_SR_HARMONIZED = 表面反射率（已校正）")

# ============================================================
# Step 3: 波段组合 & 指数计算
# ============================================================
print("\n" + "=" * 50)
print("Step 3: 计算 NDVI 和 NDWI")
print("=" * 50)

# NDVI = (NIR - Red) / (NIR + Red) = (B8 - B4) / (B8 + B4)
ndvi_2024 = s2_2024.normalizedDifference(['B8', 'B4']).rename('NDVI')
ndvi_2023 = s2_2023.normalizedDifference(['B8', 'B4']).rename('NDVI')

# NDWI = (Green - NIR) / (Green + NIR) = (B3 - B8) / (B3 + B8)
ndwi_2024 = s2_2024.normalizedDifference(['B3', 'B8']).rename('NDWI')

# NDVI 统计
ndvi_stats = ndvi_2024.reduceRegion(
    reducer=ee.Reducer.mean().combine(
        ee.Reducer.minMax(), sharedInputs=True
    ).combine(
        ee.Reducer.stdDev(), sharedInputs=True
    ),
    geometry=roi,
    scale=10,
    maxPixels=1e9
).getInfo()
print(f"2024 NDVI 统计: {ndvi_stats}")

# ============================================================
# Step 4: 监督分类（Random Forest）
# ============================================================
print("\n" + "=" * 50)
print("Step 4: 监督分类")
print("=" * 50)

# 训练样本（手动选取的坐标点）
# 0=水体, 1=城市, 2=稀疏植被, 3=茂密植被
sample_points = {
    0: [  # 水体 - 东湖湖面
        [114.38, 30.55], [114.39, 30.54], [114.37, 30.56],
        [114.40, 30.53], [114.36, 30.55], [114.41, 30.52],
        [114.35, 30.54], [114.42, 30.56],
    ],
    1: [  # 城市/建筑
        [114.35, 30.52], [114.43, 30.58], [114.34, 30.51],
        [114.44, 30.59], [114.33, 30.53], [114.42, 30.59],
        [114.34, 30.58], [114.43, 30.51],
    ],
    2: [  # 稀疏植被
        [114.36, 30.58], [114.42, 30.52], [114.35, 30.57],
        [114.41, 30.51], [114.43, 30.55], [114.36, 30.51],
        [114.44, 30.56], [114.34, 30.56],
    ],
    3: [  # 茂密植被 - 公园
        [114.38, 30.57], [114.39, 30.58], [114.37, 30.53],
        [114.40, 30.56], [114.41, 30.54], [114.38, 30.52],
        [114.37, 30.57], [114.39, 30.55],
    ],
}

# 构建 FeatureCollection
features = []
for class_id, points in sample_points.items():
    for pt in points:
        features.append(ee.Feature(ee.Geometry.Point(pt), {'class': class_id}))
training_data = ee.FeatureCollection(features)

# 从影像中提取训练数据
training = s2_2024.sampleRegions(
    collection=training_data,
    properties=['class'],
    scale=10
)

# 训练分类器
classifier = ee.Classifier.smileRandomForest(50).train(
    features=training,
    classProperty='class',
    inputProperties=['B2', 'B3', 'B4', 'B8', 'B11', 'B12']
)

# 执行分类
classified_2024 = s2_2024.classify(classifier)

print("分类完成（4 类：水体/城市/稀疏植被/茂密植被）")

# 分类面积统计
class_names = ['Water', 'Urban', 'Sparse Veg', 'Dense Veg']
for i in range(4):
    area = classified_2024.eq(i).multiply(ee.Image.pixelArea()).reduceRegion(
        reducer=ee.Reducer.sum(),
        geometry=roi,
        scale=10,
        maxPixels=1e9
    ).getInfo()
    print(f"  {class_names[i]}: {list(area.values())[0]/1e6:.2f} km²")

# ============================================================
# Step 5: 变化检测
# ============================================================
print("\n" + "=" * 50)
print("Step 5: NDVI 变化检测（2023 -> 2024）")
print("=" * 50)

ndvi_diff = ndvi_2024.subtract(ndvi_2023).rename('NDVI_Change')

# 统计变化
pixel_area = ee.Image.pixelArea()
increase_area = ndvi_diff.gt(0.1).multiply(pixel_area).reduceRegion(
    reducer=ee.Reducer.sum(), geometry=roi, scale=10, maxPixels=1e9
).getInfo()
decrease_area = ndvi_diff.lt(-0.1).multiply(pixel_area).reduceRegion(
    reducer=ee.Reducer.sum(), geometry=roi, scale=10, maxPixels=1e9
).getInfo()

print(f"植被增加面积: {list(increase_area.values())[0]/1e6:.2f} km²")
print(f"植被减少面积: {list(decrease_area.values())[0]/1e6:.2f} km²")

# ============================================================
# Step 6: 可视化出图
# ============================================================
print("\n" + "=" * 50)
print("Step 6: 可视化")
print("=" * 50)

Map = geemap.Map(center=[30.55, 114.40], zoom=12)

# 真彩色
Map.addLayer(s2_2024, {
    'bands': ['B4', 'B3', 'B2'], 'min': 0, 'max': 3000
}, 'True Color 2024')

# NDVI
Map.addLayer(ndvi_2024, {
    'min': -0.5, 'max': 0.8,
    'palette': ['brown', 'yellow', 'green', 'darkgreen']
}, 'NDVI 2024')

# 分类结果
Map.addLayer(classified_2024, {
    'min': 0, 'max': 3,
    'palette': ['#185FA5', '#888780', '#FAC775', '#085041']
}, 'Classification 2024')

# 变化检测
Map.addLayer(ndvi_diff, {
    'min': -0.3, 'max': 0.3,
    'palette': ['#A32D2D', '#F7C1C1', '#FFFFFF', '#C0DD97', '#27500A']
}, 'NDVI Change (2023-2024)', False)

print("地图已生成，在 Jupyter/Colab 中直接显示 Map 变量即可查看")
print("\n全流程完成！")

# 在 Jupyter/Colab 中取消下面这行的注释来显示地图
# Map

# ============================================================
# 导出结果到 Google Drive（可选）
# ============================================================
# 取消注释以下代码将结果导出到 Google Drive

# export_ndvi = ee.batch.Export.image.toDrive(
#     image=ndvi_2024,
#     description='ndvi_2024',
#     region=roi,
#     scale=10,
#     fileFormat='GeoTIFF'
# )
# export_ndvi.start()
# print("NDVI 结果正在导出到 Google Drive...")

# export_cls = ee.batch.Export.image.toDrive(
#     image=classified_2024,
#     description='classification_2024',
#     region=roi,
#     scale=10,
#     fileFormat='GeoTIFF'
# )
# export_cls.start()
# print("分类结果正在导出到 Google Drive...")
