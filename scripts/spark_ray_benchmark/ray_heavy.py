import os, time, json, threading
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from scipy.ndimage import gaussian_filter, median_filter

DATA = "/root/rsval/data"
N_TILES = 400
SIZE = 1024
DT = "float32"


def gen():
    os.makedirs(DATA, exist_ok=True)
    for i in range(N_TILES):
        red = np.random.rand(SIZE, SIZE).astype(np.float32)
        nir = np.random.rand(SIZE, SIZE).astype(np.float32)
        transform = from_bounds(0, SIZE, SIZE, 0, 1, 1)
        with rasterio.open(f"{DATA}/red_{i}.tif", "w", driver="GTiff", height=SIZE,
                           width=SIZE, count=1, dtype=DT, crs="EPSG:4326",
                           transform=transform) as dst:
            dst.write(red, 1)
        with rasterio.open(f"{DATA}/nir_{i}.tif", "w", driver="GTiff", height=SIZE,
                           width=SIZE, count=1, dtype=DT, crs="EPSG:4326",
                           transform=transform) as dst:
            dst.write(nir, 1)


def heavy_proc(red, nir):
    # 模拟真实遥感预处理链路：平滑(高斯) -> 去噪(中值) -> NDVI
    rs = gaussian_filter(red, sigma=1.5)
    ns = gaussian_filter(nir, sigma=1.5)
    rs = gaussian_filter(rs, sigma=1.5)
    ns = gaussian_filter(ns, sigma=1.5)
    rm = median_filter(rs, size=3)
    nm = median_filter(ns, size=3)
    return float(((nm - rm) / (nm + rm + 1e-6)).mean())


def baseline():
    t0 = time.time()
    tot = 0.0
    for i in range(N_TILES):
        with rasterio.open(f"{DATA}/red_{i}.tif") as r, \
             rasterio.open(f"{DATA}/nir_{i}.tif") as n:
            red = r.read(1).astype(np.float32)
            nir = n.read(1).astype(np.float32)
        tot += heavy_proc(red, nir)
    return time.time() - t0, tot / N_TILES


def ray_run(num_cpus):
    import ray
    import ray.data as rd
    import psutil
    import pandas as pd
    ray.init(num_cpus=num_cpus, include_dashboard=False, logging_level="ERROR")

    paths = [{"red": f"{DATA}/red_{i}.tif", "nir": f"{DATA}/nir_{i}.tif"}
             for i in range(N_TILES)]
    # 关键修正：把数据集切成 num_cpus 个数据块，Ray 才能真正并行
    ds = rd.from_pandas(pd.DataFrame(paths)).repartition(num_cpus)

    def proc(batch):
        means = []
        for rp, np_ in zip(batch["red"], batch["nir"]):
            with rasterio.open(rp) as r, rasterio.open(np_) as n:
                red = r.read(1).astype(np.float32)
                nir = n.read(1).astype(np.float32)
            means.append(heavy_proc(red, nir))
        return pd.DataFrame({"m": means})

    samples = []
    stop = False

    def sampler():
        while not stop:
            samples.append(psutil.cpu_percent(interval=0.2))

    th = threading.Thread(target=sampler)
    th.start()
    t0 = time.time()
    out = ds.map_batches(proc, batch_size=max(1, N_TILES // num_cpus),
                         num_cpus=1).take_all()
    dt = time.time() - t0
    stop = True
    th.join()
    ray.shutdown()
    mean_cpu = sum(samples) / len(samples) if samples else 0.0
    mean_ndvi = float(np.mean([b["m"] for b in out]))
    return dt, mean_cpu, mean_ndvi


if __name__ == "__main__":
    if not os.path.exists(f"{DATA}/red_0.tif"):
        print("generating data...", flush=True)
        gen()
        print("data ready", flush=True)
    total_bytes = N_TILES * 2 * SIZE * SIZE * 4
    b_dt, b_mean = baseline()
    print(f"HEAVY_BASELINE time={b_dt:.2f}s throughput={N_TILES/b_dt:.2f} tiles/s "
          f"[{total_bytes/1e6/b_dt:.1f} MB/s] mean_ndvi={b_mean:.4f}", flush=True)
    results = {
        "n_tiles": N_TILES,
        "tile_size": SIZE,
        "variant": "compute_heavy (gaussian x2 + median x1 + ndvi)",
        "baseline": {
            "time_s": round(b_dt, 2),
            "tiles_per_s": round(N_TILES / b_dt, 2),
            "mb_per_s": round(total_bytes / 1e6 / b_dt, 1),
            "mean_ndvi": round(b_mean, 4),
        },
    }
    for k in [1, 8, 32, 64]:
        dt, cpu, mean = ray_run(k)
        sp = b_dt / dt
        print(f"HEAVY_RAY num_cpus={k} time={dt:.2f}s throughput={N_TILES/dt:.2f} "
              f"tiles/s speedup={sp:.2f}x cpu_mean={cpu:.0f}% mean_ndvi={mean:.4f}",
              flush=True)
        results[f"ray_ncpu_{k}"] = {
            "time_s": round(dt, 2),
            "tiles_per_s": round(N_TILES / dt, 2),
            "speedup_x": round(sp, 2),
            "cpu_mean_pct": round(cpu, 0),
            "mean_ndvi": round(mean, 4),
        }
    print("HEAVY_RESULT_JSON=" + json.dumps(results))
    print("HEAVY_DONE")
