# Spark vs Ray 遥感预处理加速验证脚本

零基础视角下，用「合成栅格 + NDVI 计算」这个小例子，在真实多核服务器上实测
**Apache Spark/Sedona** 与 **Ray Data** 到底能不能加速遥感预处理、什么时候能加速、加速多少。

配套公众号文章：《Spark vs Ray：遥感预处理实战与选型》。

> 本目录所有脚本均不依赖外网数据：运行时会自动生成 400 个 1024×1024 的双波段
> （Red / NIR）合成切片，可复现。

---

## 一、文件说明

| 文件 | 作用 | 是否含凭证 |
|---|---|---|
| `ray_ndvi.py` | Ray Data 基准（I/O 轻量型：读盘 + 一次 NDVI 除法） | 否 |
| `ray_heavy.py` | Ray Data 基准（计算密集：高斯×2 + 中值×1 + NDVI，含 `.repartition` 关键修正） | 否 |
| `sedona_ndvi.py` | PySpark + Apache Sedona raster UDF 基准（与 `ray_heavy` 同款负载公平对照） | 否 |
| `remote_run.py` | 两跳 SSH 在远端执行命令（连接参数走环境变量） | 否（已脱敏） |
| `remote_put.py` | 两跳 SSH 上传脚本到远端 | 否（已脱敏） |
| `remote_probe.py` | 两跳 SSH 探测远端环境（CPU/内存/Java/Spark/Ray 版本） | 否（已脱敏） |
| `.env.example` | 连接参数模板（复制为 `.env` 后填写，`.env` 已被忽略） | 模板 |
| `requirements.txt` | 依赖清单 | — |

三个基准脚本里的数据路径是常量 `DATA`（默认 `/root/rsval/data`），按需改顶部常量即可。

---

## 二、本地直接跑（单机多核）

无需任何远程配置，在本机即可体验：

```bash
pip install -r requirements.txt
python ray_ndvi.py      # I/O 轻量对照
python ray_heavy.py     # 计算密集，看 Ray 真实加速
python sedona_ndvi.py   # Sedona 对照（需 Java 17）
```

脚本会先生成数据，再跑单线程基线 + 多核并行，最后打印 `RAY_RESULT_JSON=...` /
`HEAVY_RESULT_JSON=...` / `SEDONA_RESULT_JSON=...`，含耗时、吞吐、加速比、CPU 占用。

---

## 三、在远端服务器跑（可选）

如果你的执行机需要通过「跳板机 → 内网机」两跳 SSH 访问，用本目录的
`remote_*.py` 辅助脚本：

```bash
cp .env.example .env          # 填入真实主机/端口/用户名/密码
export $(grep -v '^#' .env | xargs)

python remote_probe.py                          # 先看清楚远端环境
python remote_put.py ray_heavy.py /root/rsval/  # 上传脚本
python remote_run.py "cd /root/rsval && python ray_heavy.py" 600
```

> 安全说明：`remote_*.py` 里**不写任何主机 IP / 密码**，全部从 `RS_*` 环境变量读取；
> 真实值只存在你本地的 `.env`（已被 `.gitignore` 忽略），不会进版本库。

---

## 四、验证环境（本次实测）

- 系统：Ubuntu 22.04 x86_64；CPU **96 核**；内存 188 GB
- Java：OpenJDK 17（Spark/Sedona 必需）
- Ray 路径：`ray[data]==2.58.0`；Spark 路径：`pyspark==3.5.4` + `apache-sedona==1.9.1`
- 运行模式：Spark `local[*]`（单机多核）；Ray 本地集群
- 安装加速：官方 PyPI 在此节点约 21 kB/s，换阿里云镜像约 1.7 MB/s（约 80×）

测试负载：400 个 1024×1024 双波段切片，合计约 3.4 GB；对照「I/O 轻量」与「计算密集」两种。

---

## 五、真实结果（可信版）

### 5.1 Ray Data · I/O 轻量型（教学对照：并行反而更慢）

| 配置 | 耗时 | 加速比 | CPU 均值 |
|---|---|---|---|
| 单线程基线 | 4.58 s | 1.00× | 读盘打满 |
| Ray 1 cpu | 5.10 s | 0.90× | 2% |
| Ray 8 cpu | 6.47 s | 0.71× | 2% |
| Ray 32 cpu | 5.70 s | 0.80× | 2% |
| Ray 64 cpu | 6.21 s | 0.74× | 2% |

读盘 + 一次除法的负载，单线程已把磁盘读吞吐打满，CPU 才 2%。再加 worker 只是增加
调度开销。这不是 Ray 不行，是负载选错了——并行框架不是"加速按钮"。

### 5.2 Ray Data · 计算密集型（真实加速）

| 配置 | 耗时 | 加速比 | CPU 均值 |
|---|---|---|---|
| 单线程基线 | 98.69 s | 1.00× | 单核饱和 |
| Ray 1 cpu | 108.36 s | 0.91× | 3% |
| Ray 8 cpu | 17.56 s | 5.62× | 8% |
| Ray 32 cpu | 7.19 s | 13.72× | 29% |
| Ray 64 cpu | 5.60 s | **17.63×** | 48% |

计算成为瓶颈、且数据**正确分片**（`.repartition(num_cpus)`）后，64 核拿到 17.63×，
接近线性（理论上限 64×，剩余是 I/O + 调度开销）。

### 5.3 Apache Sedona · 同一计算密集负载（公平对照）

| 配置 | 耗时 | 加速比 |
|---|---|---|
| 单线程基线（同款 scipy 计算） | 100.51 s | 1.00× |
| Spark + Sedona raster UDF（8 核） | 8.03 s | **12.52×** |

两边单线程基线（98.69s vs 100.51s）几乎一致，证明负载等价、加速比可直接横比。

---

## 六、给初学者的铁律（用真数字背书）

1. **先看负载是 I/O 受限还是计算受限**：计算受限才上并行；I/O 受限（如轻计算 + 读盘）单线程最优。
2. **上并行先确认数据被分片**：`rd.from_pandas(df)` 默认只有 1 个数据块，Ray 无法切分，
   会退化成「假串行、越加越慢」。必须 `.repartition(num_cpus)` 让数据真正分片。
3. **并行框架有固定开销**：1 worker 必然慢于单线程，小数据量不值得起框架。
4. **API 版本会漂移**：Ray 2.58 已移除 `from_items`/`from_pylist`，改用 `from_pandas`；
   Sedona shaded jar 需与 Spark 大版本对齐（本例 pyspark 3.5 配 `sedona-spark-shaded-3.5`）。

---

## 七、结论

Spark/Sedona（数据工程 / ETL / SQL 强）与 Ray（任务并行 / 异构 CPU+GPU / ML 原生强）
不是替代关系，常串联；在「单框架内能否加速预处理」这一点上，两者都能——
**前提是计算够重、数据正确分片**。
