# kitsune-rs 🦊

[English](https://github.com/vibschdin/kitsune-rs/blob/main/README.md) | **简体中文**

[![CI](https://github.com/vibschdin/kitsune-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/vibschdin/kitsune-rs/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/kitsune-rs.svg)](https://crates.io/crates/kitsune-rs)
[![Docs.rs](https://docs.rs/kitsune-rs/badge.svg)](https://docs.rs/kitsune-rs)
[![PyPI](https://img.shields.io/pypi/v/kitsune-rs.svg)](https://pypi.org/project/kitsune-rs/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vibschdin/kitsune-rs/blob/main/examples/quickstart.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/vibschdin/kitsune-rs/blob/main/LICENSE)

**[Kitsune](https://github.com/ymirsky/Kitsune-py)** 的高性能纯 Rust 实现 —— 基于自编码器集成（**AfterImage** 增量特征提取 + **KitNET** 无监督异常检测）的轻量级在线网络入侵检测系统（NIDS），源自 **NDSS 2018** 论文：

> Yisroel Mirsky, Tomer Doitshman, Yuval Elovici, and Asaf Shabtai,
> "Kitsune: An Ensemble of Autoencoders for Online Network Intrusion Detection,"
> in _Proceedings of the 25th Annual Network and Distributed System Security Symposium (NDSS)_, 2018.
> ([DOI: 10.14722/ndss.2018.23204](https://doi.org/10.14722/ndss.2018.23204) · [arXiv:1802.09089](https://arxiv.org/abs/1802.09089))

`kitsune-rs` 提供三种使用形态：

- **Rust 原生库（`kitsune-rs`）**：零 `unsafe`、零外部 C 库依赖，可直接嵌入 Rust 网关、网络探针、边缘安全设备与流式分析服务。
- **Python 高性能包（`kitsune_rs`）**：基于 PyO3 与 `rust-numpy` 构建，**无缝兼容原版 `Kitsune-py` API**，并额外提供释放 GIL 的批量加速接口（`process_all()`、`process_batch()`）。
- **命令行工具（`kitsune`）**：直接扫描 `.pcap`、`.pcapng`、`.tsv` 或 `stdin` 实时流量管道（`-`），支持自适应阈值告警（`--beta` / `--alpha`）、模型与热重启状态持久化（`--save-model` / `--load-model`、`--save-state` / `--load-state`）及特征 CSV 导出。

---

## 算法架构

![Kitsune 架构图](https://raw.githubusercontent.com/vibschdin/kitsune-rs/main/assets/Kitsune_fig.png)

```text
原始流量文件或字节流 (.pcap / .pcapng / .tsv / stdin)
        │  纯 Rust 零堆分配流式协议解析（IPv4/IPv6, TCP/UDP, ARP, ICMP 及内嵌报文, VLAN, Linux SLL）
        ▼
   AfterImage (NetStat / IncStatDB)
        │  在可配置的时间衰减窗口（默认 L = 5，λ ∈ {5, 3, 1, 0.1, 0.01}）上维护 1D 与 2D 指数衰减增量统计量
        │  ──► 提取 20×L 维（compat，默认 100 维）或 23×L 维（paper，默认 115 维）特征向量 + O(1) 抗 DoS 内存驱逐
        ▼
   CorClust (增量相关性特征映射)
        │  在特征映射宽限期（FM Grace Period）内增量计算特征相关性矩阵并进行单链接层次聚类
        ▼
   KitNET (双层自编码器集成网络)
        │  在线 SGD 训练“成员自编码器层 + 投票输出层”（支持可选冻结权重校准与抗污染训练过滤）
        ▼
   异常分数输出 (RMSE) + 自适应阈值告警 (φ·β 与在线对数正态 p-value)
```

---

## 核心特性与原版 `Kitsune-py` 对比

原版 `ymirsky/Kitsune-py` 依赖外部 `tshark`（先转换生成大型 `.tsv` 文件落盘）或慢速 `scapy` 解析流量，并在纯 Python 中逐包更新统计量与神经网络。`kitsune-rs` 用安全 Rust 重构了完整数据链路：

| 特性维度              | 原版 `ymirsky/Kitsune-py`                                  | `kitsune-rs`                                                                                                |
| :-------------------- | :--------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------- |
| **核心计算引擎**      | 纯 Python + NumPy + SciPy                                  | **100% 安全 Rust**（Arena 连续内存索引 + 零热路径堆内存分配）                                               |
| **流量解析依赖**      | 依赖外部 `tshark` 进程落盘转换或 `scapy`                   | **纯 Rust 原生流式解析 `.pcap` / `.pcapng` / `.tsv` / `stdin`**（无需 `libpcap` 或 `tshark`）               |
| **特征模式**          | 仅 `20×L` 维（默认 100 维，未裁剪 `pcc`，扫描时 `O(deg)`） | `compat`（`20×L`，默认 100 维严格对齐）、`paper`（严格 NDSS'18 `23×L`，默认 115 维、裁剪 `pcc`、真 `O(1)`） |
| **处理吞吐量**        | ~647 – 2,762 包/秒（读取预解析 TSV）                       | **28.3k – 272.8k 包/秒**（`paper` 全量跑完 76.4 万 Mirai 包仅需 **2.8–3.2 秒**）                            |
| **阈值与校准**        | 依赖外部离线脚本（`example.py`）                           | 内置收敛预热 `φ·β`、在线 `LogNormalCalibrator`（`p-value`/`alpha`）及 `--cal-grace` 冻结权重校准            |
| **安全加固 (Sec VI)** | 内存无上限（`cleanOutOldRecords` 存在缺陷）                | 硬上限 `--max-entries` + 大表 `O(1)` 时钟驱逐（`--evict-on-full`）+ 抗污染过滤（`--train-threshold`）       |
| **状态持久化**        | 不支持保存训练好的模型                                     | 原生支持模型保存（`--save-model`）与全量热重启快照（`--save-state` = `KitNET` + `NetStat`）                 |
| **多线程并发**        | 受限于 Python GIL                                          | `Send + Sync`，批处理自动释放 GIL，训练后支持 `&self` 多线程无锁并发推理                                    |
| **Python 生态兼容**   | 原始接口                                                   | 完整兼容 `Kitsune` / `KitNET` / `FE` / `netStat` 接口 + NumPy 零拷贝批处理                                  |

---

## 性能基准与数值精度对比

测试环境：**12th Gen Intel Core i5-1240P**（Linux，Rust `1.100.1 --release`），`Kitsune-py` 与 `kitsune-rs` Python 扩展**统一运行在完全相同的 Python `3.12.9` + NumPy `1.26.4` 环境**下（独立原生 `kitsune` CLI 单独列示），数据集为 NDSS'18 官方 **Mirai 僵尸网络流量**（`mirai.pcap`，共 **764,137 个数据包**，62.9 MB，默认 5 个 λ 窗口，`max_ae = 10`）：

![kitsune-rs 与 Kitsune-py 性能及内存对比](https://raw.githubusercontent.com/vibschdin/kitsune-rs/main/assets/benchmark_comparison_zh.png)

### 全量 Mirai 汇总与 NDSS'18 检测质量（执行期 709,136 包，攻击起始 `#121,621`）⁵

| 引擎 / 模式                     |   耗时（Py / CLI）    | 峰值内存（Py / CLI） |   ROC-AUC   |     EER     |   TPR@FPR=0 / 0.001   |
| :------------------------------ | :-------------------: | :------------------: | :---------: | :---------: | :-------------------: |
| `Kitsune-py`（`.tsv`, 100 维）¹ |    1,181.07 s / —     |     417.2 MB / —     |   0.94204   |   0.10598   |   0.87272 / 0.88152   |
| `kitsune-rs` `compat`（100 维） | **25.10 s** / 26.99 s | 136.6 / **89.3 MB**  |   0.94204   |   0.10597   |   0.87272 / 0.88152   |
| `kitsune-rs` `compat` + 限容⁴   | **14.49 s** / 15.69 s |  69.6 / **23.3 MB**  |   0.94193   |   0.10603   | **0.88115** / 0.88143 |
| `kitsune-rs` `paper`（115 维）  |  **2.85 s** / 3.23 s  | 152.6 / **108.7 MB** | **0.94905** |   0.09526   |   0.80642 / 0.88172   |
| `kitsune-rs` `paper` + 限容⁴    |  3.14 s / **2.80 s**  |  66.3 / **20.8 MB**  |   0.94900   | **0.09467** | 0.80642 / **0.88189** |

<details>
<summary>展开查看多规模（10k / 100k / 150k / 764k）原始吞吐、内存与数值对齐明细</summary>

| 测试规模（`compat` 对比原版）        |     吞吐（Py / CLI）      | 加速比（Py / CLI） | 峰值内存（`py` → `rs` / CLI） | 数值对齐摘要                                                                 |
| :----------------------------------- | :-----------------------: | :----------------: | :---------------------------: | :--------------------------------------------------------------------------- |
| **10,000 包** (`fm=500, ad=1500`)    | **206.2k** / 200.7k pkt/s | **73.9×** / 72.7×  |  167.4 → 47.7 / **17.0 MB**   | 14/14 聚类一致；`r = 0.999999999998`；隔离 `KitNET` MAE `4.58e-17`²          |
| **100,000 包** (`fm=5000, ad=50000`) |  **51.7k** / 49.3k pkt/s  | **56.5×** / 53.9×  |  282.0 → 88.3 / **48.6 MB**   | 16/16 聚类一致；`mean_rmse` `0.014678` vs `0.014677`；中位绝对误差 `2.31e-6` |
| **150,000 包** (`fm=5000, ad=50000`) |  **40.2k** / 38.8k pkt/s  | **52.0×** / 50.2×  |  314.9 → 105.1 / **62.9 MB**  | 16/16 聚类一致；`AUC` `0.92198` vs `0.92198`；`r = 0.9999999996`             |
| **764,137 包** (`fm=5000, ad=50000`) |  **30.4k** / 28.3k pkt/s  | **47.1×** / 43.8×  |  417.2 → 136.6 / **89.3 MB**  | 16/16 聚类一致；`max_rmse` `99,328.12` 完全一致；`r = 0.99999999999999`³     |

> 攻击期最大 RMSE：`Kitsune-py` 与 `compat` 均为 `99,328.12`，`compat` + 限容为 `15.53`，`paper` 与 `paper` + 限容均为 `7.24`（已裁剪近零方差 `pcc` 毛刺）。

</details>

- ¹ `Kitsune-py` 耗时未计入 `tshark` 将 `.pcap` 转为 `.tsv` 的预处理开销（单此一步即需 **7.71 秒**、峰值内存 **288.0 MB**、落盘 97.9 MB；若回退至 `scapy` 则需数小时）。`kitsune-rs` 全程直接流式读取原始 `.pcap`（`paper` 模式端到端总耗时比单跑 `tshark` 最高快 **2.75×**，`2.80 s` vs `7.71 s`）；Python 接口耗时为 `process_all()` 多次运行中位数，峰值内存为单次运行 `VmHWM`（仅导入 Python 3.12 + NumPy 1.26.4 基础占用即 `42.2 MB`，这正是 Python 接口与原生 CLI 约 45 MB 内存差的来源）。
- ² 数值对齐（`compat`）：全量 764k 包 16 个自编码器聚类完全一致，`mean_rmse` `15.43033` vs `15.43025`，中位相对误差 `7.27e-6`，Pearson `r = 0.99999999999999`。前 10,000 包共 1,000,000 个特征值中 **96.25%** 比特级完全一致（`0.0`），**99.9975%** 绝对误差 `≤ 1e-9`（非 `pcc` 特征最大误差 `2.91e-11`；仅 25 个近零方差 `pcc` 受浮点相消影响，在 `--mode paper` 下已裁剪保护），隔离 `KitNET` RMSE 平均绝对误差仅 `4.58e-17`（最大 `2.27e-13`）。
- ³ 协议解析零差异：`kitsune-rs` 直接读取原始 `mirai.pcap` 与读取 `tshark` 生成的 `mirai.pcap.tsv`，全部 764,137 个数据包逐包 RMSE 差值全为 `0.0`（`nonzero = 0`）。
- ⁴ 抗 DoS 限容配置为 `--max-entries 100000 --cleanup-interval 50000 --evict-on-full`。Rust 内置微基准（`cargo bench`）：`NetStat` **1.33M – 1.51M ops/s**（`662–754 ns/op`），`KitNET` AD 训练 **42.5k ops/s**，`KitNET` 推理评分 **118.5k ops/s**。
- ⁵ **为什么表内 Mirai 指标与 NDSS'18 论文 Fig. 9（`AUC = 0.99919`、`EER = 0.00317`、`TPR@FPR=0.001 = 0.997`）不同**：上表采用 UCI 官方 `Mirai_labels.csv` 的时间切分标签（`#121,621` 之前全为 `0`，之后全为 `1`），攻击期中 `76,225` 个非攻击源包（占 `11.86%`，含未受感染设备的 `63,257` 个正常背景包与 `12,968` 个扫描应答包）会被一并标为攻击，导致即使直接跑 UCI 官方预提取的 115 维 `Mirai_dataset.csv`（`AUC = 0.94816`），`TPR@FPR=0.001` 也会被锁在 `~0.882`；若按真实受感染攻击主机（`src == 192.168.2.110` 且 `≥ #121,621`）标注，`kitsune-rs --mode paper` 在对应论文 Table III 52 分钟训练窗口的配置（如 `10k+75k`）下可达 **`ROC-AUC = 0.99995`**、**`EER = 0.00030`**、**`TPR@FPR=0.001 = 0.99972`**。详见[为什么 Mirai 实测指标与 NDSS 2018 论文不同](https://github.com/vibschdin/kitsune-rs/blob/main/docs/guide_zh.md#8-%E4%B8%BA%E4%BB%80%E4%B9%88-mirai-%E5%AE%9E%E6%B5%8B%E6%8C%87%E6%A0%87%E4%B8%8E-ndss-2018-%E8%AE%BA%E6%96%87%E4%B8%8D%E5%90%8C)。

---

## 安装方式

### Python 安装（`PyPI`）

```bash
uv add kitsune-rs
# 或使用 pip：
pip install kitsune-rs
```

### Rust 库引入（`crates.io`）

```bash
cargo add kitsune-rs

# 仅引入核心算法库（不含 CLI 依赖）：
cargo add kitsune-rs --no-default-features --features serde
```

### 命令行工具安装

零依赖的预编译原生二进制（Linux `x86_64` / `aarch64` 静态 `musl`、macOS `x86_64` / `aarch64`、Windows `x86_64` / `aarch64`）可在 [GitHub Releases](https://github.com/vibschdin/kitsune-rs/releases) 直接下载，每个版本均附带 `SHA256SUMS.txt`，自 `v0.2.0` 起同时附带 GitHub SLSA 构建来源证明（可通过 `gh attestation verify <archive> --owner vibschdin` 校验）。

```bash
# 通过 cargo-binstall 直接安装预编译原生二进制（无需本地编译）
cargo binstall kitsune-rs

# 通过 uvx 免安装临时运行（预编译 wheel，无需 Rust 工具链）
uvx --from kitsune-rs kitsune run mirai.pcap

# 通过 uv 全局安装 CLI（预编译 wheel）
uv tool install kitsune-rs

# 或通过 Cargo 从 crates.io 编译安装纯 Rust 原生二进制
cargo install kitsune-rs
```

---

## 快速上手

### 示例数据与 NDSS'18 完整数据集

下文示例均使用原版 `ymirsky/Kitsune-py` 附带的官方 **Mirai 僵尸网络**流量包（共 `764,137` 个数据包，解压后 `62.9 MB`，攻击自 0-based 索引 `#121,621` 开始）：

```bash
curl -LO https://github.com/ymirsky/Kitsune-py/raw/master/mirai.zip && unzip mirai.zip
```

NDSS'18 论文中的全部 9 组带标签 Kitsune 攻击数据集（含原始 `.pcap` 抓包、提取特征与逐包标签）可通过 [UCI 机器学习数据集仓库](https://archive.ics.uci.edu/dataset/516/kitsune+network+attack+dataset) 或 [Kaggle](https://www.kaggle.com/datasets/ymirsky/network-attack-dataset-kitsune) 下载。

> **宽限期与核心参数说明**：Kitsune 属于无监督检测算法，初期宽限期（`fm_grace_period` 用于学习特征聚类，`ad_grace_period` 用于训练自编码器集成）**必须输入正常无攻击流量**。宽限期内 `process()` / `proc_next_packet()` 固定返回 `0.0`；为与原版 `Kitsune-py` 的 `n_trained <= FM + AD` 边界保持一致，执行期异常评分从 0-based 索引 `fm_grace + ad_grace + 1` 开始（下例中即 `55,001`，对应 CLI 输出中的 1-based `packet_index = 55002`）。将 `max_autoencoder_size`（`m`，默认 `10`）控制在较小值可显著降低单个子自编码器的二次方 `O(m²)` 计算开销，仅伴随轻微的检测精度权衡（但过小会反向增大输出投票层的维度）。

### 1. Python 使用示例

> 可直接在浏览器中在线运行完整示例（Mirai 76.4 万包端到端检测、NDSS'18 指标与可视化）：[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vibschdin/kitsune-rs/blob/main/examples/quickstart.ipynb)

#### 高性能批处理模式（推荐）

`process_all()` 会在释放 Python GIL 的情况下，在 Rust 内部一次性完成全部数据包解析、AfterImage 特征提取以及 KitNET 在线训练与异常评分，返回一维 `numpy.ndarray`（`float64`）：

```python
import numpy as np
from kitsune_rs import KitNET, Kitsune

k = Kitsune(
    "mirai.pcap",  # 直接支持 .pcap、.pcapng 或 .tsv，无需安装 tshark 或 scapy
    limit=None,  # 支持 None、整数或 np.inf
    max_autoencoder_size=10,
    fm_grace_period=5_000,
    ad_grace_period=50_000,
    mode="paper",  # "compat"（默认，100 维对齐原版）或 "paper"（NDSS'18 115 维，最快）
)

rmses = k.process_all()  # 返回一维 numpy.ndarray (float64)
exec_scores = rmses[55_001:]  # 跳过 fm_grace + ad_grace + 1 个宽限期训练包
# 在线对数正态阈值（亦可使用 k.threshold_phi(1.0)）
cutoff = k.threshold_for_alpha(0.001)
cutoff_str = f"{cutoff:.4f}" if cutoff is not None else "n/a"
print(
    f"共处理 {len(rmses):,} 个数据包 | 执行期最大 RMSE = {np.max(exec_scores):.4f} | "
    f"阈值(α=1e-3) = {cutoff_str}"
)

# 保存“仅模型权重”或“完整热重启状态快照（KitNET + NetStat）”
k.save_model("kitnet_mirai.json")
k.save_state("kitsune_state.json")

# 在后续流量上加载推理：
# - 仅加载模型（NetStat 统计表会冷启动）：
k_cold = Kitsune("next.pcap", mode="paper", model=KitNET.load("kitnet_mirai.json"))
# - 加载完整状态快照（同时恢复 KitNET 与 NetStat 流量统计，避免冷启动误报）：
k_warm = Kitsune.from_state("next.pcap", "kitsune_state.json")
```

#### 原版 `Kitsune-py` 无缝替换模式

针对原版 `ymirsky/Kitsune-py` 编写的脚本只需替换导入语句即可直接运行：

```python
import numpy as np
from kitsune_rs import Kitsune  # 替换原版: from Kitsune import Kitsune

K = Kitsune("mirai.pcap", np.inf, 10, FM_grace_period=5000, AD_grace_period=50000)

RMSEs = []
while True:
    rmse = K.proc_next_packet()
    if rmse == -1:
        break
    RMSEs.append(rmse)
```

#### 独立使用 `KitNET` 处理自定义特征流

`KitNET` 也可单独作为通用的在线无监督表格/流数据异常检测器使用：

```python
import numpy as np
from kitsune_rs import KitNET

detector = KitNET(
    n=100,
    max_autoencoder_size=10,
    fm_grace_period=1_000,
    ad_grace_period=5_000,
)

# 二维 NumPy 矩阵零拷贝批处理（自动释放 GIL）
X_stream = np.random.normal(0.0, 1.0, size=(10_000, 100)).astype(np.float64)
scores = detector.process_batch(X_stream)

# 单条样本在线推理评分
single_score = detector.execute(X_stream[-1])
```

---

### 2. Rust 使用示例

```rust
use kitsune_rs::{AfterImageMode, Kitsune, KitsuneConfig, KitsuneSnapshot};

fn main() -> kitsune_rs::Result<()> {
    let config = KitsuneConfig {
        limit: None,
        max_autoencoder_size: 10,
        fm_grace_period: Some(5_000),
        ad_grace_period: 50_000,
        learning_rate: 0.1,
        hidden_ratio: 0.75,
        feature_mode: AfterImageMode::Paper, // 或 AfterImageMode::Compat（默认）
        ..Default::default()
    };

    let mut kitsune = Kitsune::from_path("mirai.pcap", config)?;

    while let Some(rmse) = kitsune.proc_next_packet()? {
        if kitsune.anom_detector().is_anomaly_phi(rmse, 1.5) {
            let pkt = kitsune.feature_extractor().last_packet();
            println!(
                "[告警] 数据包 #{}: {}:{} -> {}:{} | RMSE = {rmse:.6}",
                kitsune.packets_processed(),
                pkt.src_ip,
                pkt.src_proto,
                pkt.dst_ip,
                pkt.dst_proto
            );
        }
    }

    // 仅保存模型权重（KitNET::to_json）或保存完整热重启快照（KitNET + NetStat）
    std::fs::write("kitnet_model.json", kitsune.anom_detector().to_json()?)?;
    std::fs::write("kitsune_state.json", kitsune.snapshot().to_json()?)?;

    // 在新流量文件上无缝热重启，避免统计表冷启动误报：
    let snap = KitsuneSnapshot::from_json(&std::fs::read_to_string("kitsune_state.json")?)?;
    let mut resumed = Kitsune::from_path_with_snapshot("next.pcap", snap, None)?;
    let _next_scores = resumed.process_all()?;
    Ok(())
}
```

> **Model 与 State 快照的区别**：`save_model` / `KitNET::to_json` 仅保存自编码器权重（重新加载后 AfterImage `NetStat` 会从空表冷启动）；而 `save_state` / `KitsuneSnapshot` 会同时持久化 `KitNET` 与实时 `NetStat` 通道统计表，适合分段抓包或网关热重启场景，可有效避免冷启动误报。

---

### 3. 命令行工具（`kitsune`）

```bash
# 以严格 NDSS'18 paper 模式（默认 5 个 λ 下 115 维）运行，开启冻结权重校准、JSONL 告警（α=0.001）、硬上限抗 DoS 内存保护与全量热重启快照
kitsune run mirai.pcap \
    --mode paper \
    --max-ae 10 \
    --fm-grace 5000 \
    --ad-grace 50000 \
    --cal-grace 10000 \
    --alpha 0.001 \
    --alert-format jsonl \
    --max-entries 100000 \
    --cleanup-interval 50000 \
    --evict-on-full \
    --output scores.csv \
    --save-state kitsune_state.json

# 加载全量热重启快照（KitNET + NetStat），通过 stdin（'-'）直接对接 tcpdump 进行实时检测
tcpdump -i eth0 -w - -U | kitsune run - --load-state kitsune_state.json --beta 1.5 --alert-format jsonl

# 导出 AfterImage 特征 CSV 文件（默认 5 个 λ 下 compat 为 100 维、paper 为 115 维，可通过 --lambdas 自定义）
kitsune extract mirai.pcap --mode paper --limit 10000 --output features.csv
```

> **特征模式选型建议**：需要与原版 `Kitsune-py` 严格 1:1 数值复现时使用默认的 `--mode compat`（`20×L` 维，默认 5 个 λ 下为 100 维）；生产实时检测或需要严格还原 NDSS'18 论文特征定义（`23×L` 维，默认 5 个 λ 下为 115 维）、消除 `pcc` 浮点毛刺与最高吞吐量时推荐使用 `--mode paper`（该模式下推荐直接输入 `.pcap`/`.pcapng`，因旧版 19 列 `tshark` `.tsv` 不包含 `icmpv6.type` 字段）。通过 Python 包安装后也可使用 `python -m kitsune_rs` 调用完全一致的 CLI；运行 `kitsune run --help` 或 `kitsune extract --help` 可查看全部参数。

---

## 进阶文档与示例脚本

- **[进阶使用与参考指南（`docs/guide_zh.md`）](https://github.com/vibschdin/kitsune-rs/blob/main/docs/guide_zh.md)**：深入介绍 `compat` 与 `paper` 特征分组明细、自适应阈值（`φ·β` 与在线 `LogNormalCalibrator`）、抗污染训练过滤、抗 DoS 内存驱逐调优、`Kitsune-py` 迁移与兼容边界、CLI CSV/JSONL 输出规范、支持协议列表与 Cargo 特性开关。
- **[`examples/quickstart.ipynb`](https://github.com/vibschdin/kitsune-rs/blob/main/examples/quickstart.ipynb)**：Mirai 76.4 万包端到端检测、NDSS'18 指标与可视化 Notebook（支持 Google Colab 在线运行）。
- **[`examples/evaluate_metrics.py`](https://github.com/vibschdin/kitsune-rs/blob/main/examples/evaluate_metrics.py)**：纯 NumPy 评估脚本，计算 NDSS'18 `ROC-AUC`、`EER`、`TPR@FPR=0` 与 `TPR@FPR=0.001`（运行方式：`uv run --no-sync examples/evaluate_metrics.py mirai.pcap --attack-start 121621`）。
- **[`examples/detect_pcap.rs`](https://github.com/vibschdin/kitsune-rs/blob/main/examples/detect_pcap.rs)**：Rust 最小端到端流量检测示例（运行方式：`cargo run --release --example detect_pcap -- mirai.pcap`）。

---

## 源码开发与构建

环境要求：Rust `1.85+`；若构建 Python 绑定需 Python `3.11+` 与 [`uv`](https://docs.astral.sh/uv/)。

```bash
# 运行全部 Rust 单元测试、集成测试与文档测试
cargo test

# 运行 Rust 格式化、Clippy 静态检查与 Rustdoc 文档检查
cargo fmt --all -- --check
cargo clippy --all-targets --features cli,serde,python -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --features cli,serde

# 运行内置 Rust 吞吐量基准测试套件
cargo bench

# 编译优化后的 Release 命令行程序
cargo build --release

# 使用 uv 构建 Python 扩展并运行 pytest、ruff 与 ty 检查
uv sync --no-install-project
uv run --no-sync maturin develop --release
uv run --no-sync pytest
uv run --no-sync ruff check && uv run --no-sync ruff format --check
uv run --no-sync ty check
```

---

## 学术引用

如果你在学术研究中使用了 Kitsune、AfterImage 或 KitNET，请引用原版 NDSS'18 论文：

```bibtex
@inproceedings{mirsky2018kitsune,
  author    = {Mirsky, Yisroel and Doitshman, Tomer and Elovici, Yuval and Shabtai, Asaf},
  title     = {{Kitsune}: An Ensemble of Autoencoders for Online Network Intrusion Detection},
  booktitle = {Proceedings of the 25th Annual Network and Distributed System Security Symposium ({NDSS})},
  year      = {2018},
  month     = feb,
  address   = {San Diego, CA, USA},
  publisher = {Internet Society},
  doi       = {10.14722/ndss.2018.23204}
}
```

## 开源许可证

本项目基于 [MIT License](https://github.com/vibschdin/kitsune-rs/blob/main/LICENSE) 开源，并保留原作者 Yisroel Mirsky（2017–2018）的版权声明与致谢。
