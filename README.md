# 遥感入门学习 | Remote Sensing Beginner Guide

从零开始，用免费卫星数据和开源工具跑通遥感数据处理全流程。

## 项目简介

本项目以 **武汉市东湖区域** 为研究区，使用 **Sentinel-2 Level-2A** 免费卫星影像，演示遥感数据处理的完整流程：数据获取 → 格式转换 → 指数计算（NDVI/NDWI）→ 监督分类 → 变化检测 → 结果出图。

所有代码基于 **Python + Rasterio + scikit-learn + QGIS** 技术栈，无需商业软件，适合遥感初学者跟着实操。

## 核心功能

**多期数据处理**：一次运行同时处理 2023 + 2024 两期影像，自动完成对比分析

**遥感指数计算**：NDVI（植被覆盖）、NDWI（水体提取），支持自定义扩展

**监督分类**：Random Forest 分类器，支持 QGIS 矢量样本输入或阈值种子点自动生成

**变化检测**：NDVI 差值法，自动统计植被增加/减少面积（km²）

**可视化出图**：真彩色合成、指数专题图、分类图、变化检测图，全部输出 GeoTIFF + PNG

## 目录结构

```
remote-sensing-beginner/
├── README.md                          # 本文件
├── requirements.txt                   # Python 依赖
├── .gitignore
├── scripts/
│   ├── rs_unified_workflow.py         # 统一脚本（推荐，一次跑完两期数据）
│   ├── local_rasterio_workflow.py     # 分步脚本（逐步骤执行，适合学习）
│   ├── gee_remote_sensing_workflow.py # Google Earth Engine 版本（备选路线）
│   └── spark_ray_benchmark/           # 进阶：Spark / Ray 遥感预处理加速验证
└── docs/
    └── 遥感数据处理全流程实操指南.md      # 完整图文教程（含常见问题解答）
```

## 快速开始

### 1. 环境准备

```bash
# 创建虚拟环境
python3 -m venv ~/remote_sensing_env
source ~/remote_sensing_env/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### 2. 下载数据

从 [Copernicus Data Space](https://dataspace.copernicus.eu/) 下载 Sentinel-2 Level-2A 产品：

**搜索条件：**
- 位置：武汉东湖（经纬度 114.33°—114.45°E, 30.50°—30.60°N）
- 时间：2024 年 6—9 月（夏季，云量 < 20%）
- 产品类型：S2MSI2A（Level-2A 表面反射率）

下载两期数据（2023 年同期 + 2024 年），解压后将 `R10m/` 目录下的波段文件放到：

```
~/rs_project/data/2023/   ← 2023 年波段文件
~/rs_project/data/2024/   ← 2024 年波段文件
```

### 3. 格式转换（.jp2 → .tif）

Sentinel-2 原始波段是 `.jp2` 格式，需转换为 `.tif`。使用 QGIS 自带的 GDAL 工具：

```bash
# 定位 QGIS 的 gdal_translate
GDAL_TRANSLATE=$(find /Applications/QGIS.app -name gdal_translate 2>/dev/null | head -1)

# 设置 PROJ 环境（解决 proj.db 找不到问题）
export PROJ_LIB=$(dirname $GDAL_TRANSLATE)/../share/proj

# 批量转换（带压缩，输出文件约 50-80MB）
cd ~/rs_project/data/2024
for f in *.jp2; do
    $GDAL_TRANSLATE -of GTiff -ot UInt16 \
        -co COMPRESS=LZW -co TILED=YES \
        "$f" "${f%.jp2}.tif"
done
```

### 4. 运行脚本

```bash
# 复制统一脚本到项目目录
cp scripts/rs_unified_workflow.py ~/rs_project/

# 运行（一次处理两期数据）
cd ~/rs_project
source ~/remote_sensing_env/bin/activate
python rs_unified_workflow.py
```

### 5. 查看结果

输出文件在 `~/rs_project/output/` 目录：

| 文件 | 说明 |
|------|------|
| `ndvi_2023.tif` / `ndvi_2024.tif` | NDVI 栅格数据 |
| `ndwi_2023.tif` / `ndwi_2024.tif` | NDWI 栅格数据 |
| `ndvi_change.tif` | NDVI 变化检测栅格 |
| `classification_2024.tif` | 土地覆盖分类结果 |
| `ndvi_change.png` | 两期对比专题图（2×3 大图） |
| `indices_2023.png` / `indices_2024.png` | 单期三联图（真彩色+NDVI+NDWI） |
| `classification_2024.png` | 分类专题图 |

用 QGIS 打开 `.tif` 文件可进一步制作正式地图。

## 技术栈

| 工具 | 用途 |
|------|------|
| Sentinel-2 Level-2A | 免费卫星数据源（10m 分辨率，已大气校正） |
| Copernicus Data Space | 数据下载平台 |
| Python 3.10+ | 主编程语言 |
| Rasterio | 栅格数据读写 |
| NumPy | 数组运算 |
| scikit-learn | Random Forest 监督分类 |
| Matplotlib | 可视化出图 |
| GeoPandas | 矢量训练样本读取 |
| QGIS | 数据查看、样本选取、正式出图 |

## 研究区与数据

**研究区**：武汉市东湖区域（114.33°—114.45°E, 30.50°—30.60°N）

该区域包含水体（东湖）、城市建筑、稀疏植被（草地/农田）、茂密植被（公园/林地）四种典型地物类型，适合初学者练习分类和变化检测。

**数据源**：Sentinel-2 Level-2A（表面反射率，已大气校正），10m 空间分辨率，4 个波段（Blue/Green/Red/NIR）。

## 学习路线

**第一步**：阅读 `docs/遥感数据处理全流程实操指南.md`，了解完整流程和原理

**第二步**：下载 Sentinel-2 数据，完成 .jp2 → .tif 转换

**第三步**：运行 `rs_unified_workflow.py`，跑通全流程

**第四步**：在 QGIS 中选取训练样本，替换阈值种子点，提升分类精度

**第五步**：尝试 `local_rasterio_workflow.py` 逐步骤执行，理解每步原理

## 常见问题

详细的问题排查指南见 `docs/遥感数据处理全流程实操指南.md` 的「常见问题」章节，涵盖：

- .jp2 格式处理与 PROJ.db 报错
- 文件过大（216MB → 50-80MB 优化）
- QGIS 多波段颜色设置
- Rasterio 无法打开文件
- NDVI 全零或异常值
- 分类精度低
- 两期影像范围不一致

## 进阶：分布式加速验证（Spark / Ray）

当你处理的栅格数据量变大、单机跑不动时，会自然想到 Spark / Ray 这类分布式框架。
`scripts/spark_ray_benchmark/` 用「合成栅格 + NDVI 计算」的小例子，在真实多核服务器上
实测两者到底能不能加速、什么时候能加速、加速多少，并附可复现脚本与真实验证结果
（Ray 64 核 17.63×、Sedona 8 核 12.52×、I/O 轻量负载并行反而 0.7×）。

- 新手先看 `scripts/spark_ray_benchmark/README.md` 的结论与踩坑：并行不是"加速按钮"，
  要先判断负载是 I/O 受限还是计算受限，且数据必须正确分片。
- 远程执行辅助脚本（`remote_*.py`）已脱敏，连接参数全部走环境变量，不泄露内网拓扑。

## License

MIT License - 自由使用、修改、分发。

## 致谢

- 卫星数据由 European Union Copernicus Programme 提供（免费开放）
- 本项目使用 Sentinel-2 Level-2A 数据，产品类型 S2MSI2A
