import os, time, json, traceback
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from scipy.ndimage import gaussian_filter, median_filter

DATA = "/root/rsval/data"
OUT = "/root/rsval/out_sedona"
N_TILES = 400
SIZE = 1024
DT = "float32"
JAVA_HOME = "/usr/lib/jvm/java-17-openjdk-amd64"
os.environ["JAVA_HOME"] = JAVA_HOME


def gen():
    for i in range(N_TILES):
        red = np.random.rand(SIZE, SIZE).astype(np.float32)
        nir = np.random.rand(SIZE, SIZE).astype(np.float32)
        t = from_bounds(0, SIZE, SIZE, 0, 1, 1)
        with rasterio.open(f"{DATA}/red_{i}.tif", "w", driver="GTiff", height=SIZE,
                           width=SIZE, count=1, dtype=DT, crs="EPSG:4326",
                           transform=t) as d:
            d.write(red, 1)
        with rasterio.open(f"{DATA}/nir_{i}.tif", "w", driver="GTiff", height=SIZE,
                           width=SIZE, count=1, dtype=DT, crs="EPSG:4326",
                           transform=t) as d:
            d.write(nir, 1)


def heavy_proc_arr(red, nir):
    # 与 Ray 验证完全一致的预处理链路：高斯平滑 x2 -> 中值去噪 x1 -> NDVI
    rs = gaussian_filter(red, 1.5)
    ns = gaussian_filter(nir, 1.5)
    rs = gaussian_filter(rs, 1.5)
    ns = gaussian_filter(ns, 1.5)
    rm = median_filter(rs, size=3)
    nm = median_filter(ns, size=3)
    return (nm - rm) / (nm + rm + 1e-6)


def heavy_proc_mean(red, nir):
    return float(heavy_proc_arr(red, nir).mean())


def baseline():
    t0 = time.time()
    tot = 0.0
    for i in range(N_TILES):
        with rasterio.open(f"{DATA}/red_{i}.tif") as r, \
             rasterio.open(f"{DATA}/nir_{i}.tif") as n:
            red = r.read(1).astype(np.float32)
            nir = n.read(1).astype(np.float32)
        tot += heavy_proc_mean(red, nir)
    return time.time() - t0, tot / N_TILES


def sedona_run():
    from pyspark.sql import SparkSession
    from sedona.spark import SedonaContext
    from sedona.spark.sql.types import RasterType
    from pyspark.sql.functions import col, udf

    spark = (SparkSession.builder.master("local[8]").appName("sedona_ndvi")
             .config("spark.jars.packages",
                     "org.apache.sedona:sedona-spark-shaded-3.5_2.12:1.9.1,"
                     "org.datasyslab:geotools-wrapper:1.9.1-33.5")
             .config("spark.driver.memory", "8g")
             .config("spark.executor.memory", "8g")
             .getOrCreate())
    sedona = SedonaContext.create(spark)
    reader = sedona.read.format("raster").option("tileWidth", "256").option("tileHeight", "256")
    red_df = reader.load(f"{DATA}/red_*.tif")
    nir_df = reader.load(f"{DATA}/nir_*.tif")
    tiles = (red_df.select(col("rast").alias("red"), "x", "y")
             .join(nir_df.select(col("rast").alias("nir"), "x", "y"), ["x", "y"]))

    @udf(returnType=RasterType())
    def ndvi(red_tile, nir_tile):
        red = red_tile.as_numpy_masked()[0].astype(np.float32)
        nir = nir_tile.as_numpy_masked()[0].astype(np.float32)
        out = heavy_proc_arr(red, nir)
        return red_tile.with_bands(out, nodata=-9999.0)

    res = tiles.withColumn("ndvi", ndvi(col("red"), col("nir")))
    t0 = time.time()
    cnt = res.count()
    dt = time.time() - t0
    spark.stop()
    return dt, cnt


if __name__ == "__main__":
    if not os.path.exists(f"{DATA}/red_0.tif"):
        print("generating data...", flush=True)
        gen()
        print("data ready", flush=True)
    b_dt, b_mean = baseline()
    print(f"SEDONA_BASELINE time={b_dt:.2f}s mean_ndvi={b_mean:.4f}", flush=True)
    try:
        dt, cnt = sedona_run()
        print(f"SEDONA time={dt:.2f}s tiles={cnt} "
              f"throughput={cnt/dt:.2f} tiles/s speedup={b_dt/dt:.2f}x", flush=True)
        print("SEDONA_RESULT_JSON=" + json.dumps({
            "n_tiles": N_TILES,
            "variant": "compute_heavy (gaussian x2 + median x1 + ndvi)",
            "baseline_s": round(b_dt, 2),
            "sedona_s": round(dt, 2),
            "tiles_processed": cnt,
            "tiles_per_s": round(cnt / dt, 2),
            "speedup_x": round(b_dt / dt, 2),
        }))
        print("SEDONA_DONE")
    except Exception:
        traceback.print_exc()
        print("SEDONA_FAILED")
