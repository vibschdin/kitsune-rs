# `kitsune-rs` 进阶使用与参考指南

[English](guide.md) | **简体中文** · [返回 README](../README_zh.md)

本文档详细介绍 `kitsune-rs` 的特征模式差异、生命周期与自适应阈值、状态持久化、抗 DoS 内存保护、`Kitsune-py` 迁移边界、CLI 输出规范、协议支持范围及 Rust Cargo 特性开关。

## 目录

1. [AfterImage 特征模式详解（`compat` 与 `paper`）](#1-afterimage-特征模式详解compat-与-paper)
2. [生命周期阶段、自适应阈值与抗污染训练](#2-生命周期阶段自适应阈值与抗污染训练)
3. [状态持久化：纯模型（`KitNET`）与热重启快照（`KitsuneSnapshot`）](#3-状态持久化纯模型kitnet与热重启快照kitsunesnapshot)
4. [抗 DoS 内存上限与驱逐调优（NDSS'18 Section VI）](#4-抗-dos-内存上限与驱逐调优ndss18-section-vi)
5. [从原版 `ymirsky/Kitsune-py` 迁移](#5-从原版-ymirskykitsune-py-迁移)
6. [CLI 参数、输出格式规范与协议支持清单](#6-cli-参数输出格式规范与协议支持清单)
7. [Rust Cargo 特性开关、线程安全与示例脚本](#7-rust-cargo-特性开关线程安全与示例脚本)
8. [为什么 Mirai 实测指标与 NDSS 2018 论文不同](#8-为什么-mirai-实测指标与-ndss-2018-论文不同)

---

## 1. AfterImage 特征模式详解（`compat` 与 `paper`）

AfterImage 在 `L` 个可配置的指数衰减窗口（`lambdas`，默认 `[5.0, 3.0, 1.0, 0.1, 0.01]`，覆盖约 100 ms 至 1 分钟尺度）上按 `2^(-λ Δt)` 维护 1D 与 2D 增量统计量。

`kitsune-rs` 提供两种工作模式（`AfterImageMode::Compat` / `mode="compat"` 与 `AfterImageMode::Paper` / `mode="paper"`）：

| 对比维度                       | `compat`（默认，严格对齐 `Kitsune-py`）                                                            | `paper`（严格还原 NDSS'18 Table II）                                     |
| :----------------------------- | :------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------- |
| **特征维度**                   | `20 × L`（默认 5 个 λ 下 **100 维**）                                                              | `23 × L`（默认 5 个 λ 下 **115 维**）                                    |
| **通道特征分组**               | `MI` (3), `HH` (7), `HH_jit` (3), `HpHp` (7)                                                       | `MI` (3), `H` (3), `HH` (7), `HH_jit` (3), `HpHp` (7)                    |
| **1D 离散度统计量**            | 方差（`σ²`，为对齐原版表头列名仍为 `*_std`）                                                       | 标准差（`σ`）                                                            |
| **2D 通道键（`HH` / `HpHp`）** | 按主机 `srcIP` ↔ `dstIP` 关联（端口/IP 扫描时退化为 `O(deg)`）                                     | 定向通道 `srcIP->dstIP` / `src:port->dst:port` ↔ 反向（**严格 `O(1)`**） |
| **2D 协方差更新**              | 复刻 `AfterImage.py` 历史 `w3` 双次更新逻辑                                                        | 论文单次更新公式 `SR_ij / (w_i + w_j)`                                   |
| **非 TCP/UDP 的 `HpHp`**       | ARP 用 MAC 对、IPv4 ICMP 用 `IP+"icmp"`（内嵌 TCP/UDP 的 ICMP 差错包用 `IP+port`），其余回退 IP 键 | 非 TCP/UDP 流量（ARP、ICMP/ICMPv6 等）置零                               |
| **皮尔逊相关系数（`pcc`）**    | 不裁剪（保留与原版一致的近零方差毛刺）                                                             | 裁剪至 `[-1, 1]` 并增加近零方差数值保护                                  |
| **适用场景**                   | 需要与原版 `ymirsky/Kitsune-py` 逐包 1:1 复现                                                      | 生产实时检测、扫描/洪泛流量、严格 NDSS'18 论文实验                       |

### 特征向量布局

特征向量按通道分组依次排列，每个分组内部按 `lambdas` 顺序连续展开全部 `L` 个时间窗口：

- **`MI`（`3 × L`）**：源 MAC–IP 带宽统计（`srcMAC + srcIP`）—— 包长 `[weight, mean, var/std]`。
- **`H`（`3 × L`，仅 `paper` 模式）**：源主机外发带宽统计（`srcIP`）—— 包长 `[weight, mean, std]`。
- **`HH`（`7 × L`）**：主机到主机双向带宽与相关性 —— 1D `[weight, mean, var/std]` + 2D `[radius, magnitude, cov, pcc]`。
- **`HH_jit`（`3 × L`）**：主机对包到达间隔抖动（`compat` 为 `srcIP + dstIP`，`paper` 为 `srcIP->dstIP`）—— `Δt` 的 `[weight, mean, var/std]`。
- **`HpHp`（`7 × L`）**：Socket 级（`srcIP:srcPort` ↔ `dstIP:dstPort`）1D + 2D 流量统计。

> **`paper` 模式输入建议**：优先直接输入原始 `.pcap` / `.pcapng`，避免使用旧版 19 列 `tshark` `.tsv`（该格式缺少 `icmpv6.type` 字段，无法区分内嵌 TCP/UDP 报头的 ICMPv6 差错报文）。

### 自定义衰减窗口（`lambdas`）

每个 λ 必须为严格正数、有限浮点且互不重复：

- **CLI**：`kitsune run mirai.pcap --mode paper --lambdas 5,1,0.1`
- **Python**：`Kitsune("mirai.pcap", mode="paper", lambdas=[5.0, 1.0, 0.1])`
- **Rust**：`KitsuneConfig { feature_mode: AfterImageMode::Paper, lambdas: Some(vec![5.0, 1.0, 0.1]), ..Default::default() }`

---

## 2. 生命周期阶段、自适应阈值与抗污染训练

### 生命周期阶段（`KitNetPhase` / `phase`）

`KitNET` 依次经历最多四个阶段：

1. **`feature_mapping`**（`FM_grace_period`）：增量统计特征两两相关性（`CorClust`），通过单链接层次聚类将特征划分为若干输入维度 `<= max_autoencoder_size`（`m`）的子自编码器。此阶段返回 `0.0`。
2. **`ad_training`**（`AD_grace_period`）：使用在线 SGD 训练成员自编码器层与输出投票层。此阶段返回 `0.0`。
   - 为严格对齐原版 `Kitsune-py` 的 `n_trained <= FM_grace_period + AD_grace_period` 判断边界，前 `fm_grace + ad_grace + 1` 个数据包返回 `0.0`（例如 `fm=5000, ad=50000` 时索引 `0..=55_000` 均为 `0.0`）。
   - 若手动传入了 `feature_map` 且未显式指定 `fm_grace_period`，将自动跳过特征映射阶段（`fm_grace_period = 0`）。
3. **`calibrating`**（可选，当 `cal_grace_period > 0`）：冻结全部自编码器权重，对接下来 `cal_grace_period` 个正常包打分，完全基于未见过的冻结权重正常分数重新校准 `φ`（`max_train_rmse`）与 `LogNormalCalibrator`。此阶段返回每个包的 RMSE。
4. **`executing`**：冻结权重进行在线异常评分，输出每个包的 RMSE。

### 自适应阈值（`φ·β` 与在线 `LogNormalCalibrator`）

无需像原版 `example.py` 那样依赖离线 SciPy 脚本，`kitsune-rs` 内置两套自适应阈值机制：

1. **论文阈值 `φ · β`（NDSS'18 Section III-E / IV-A）**：
   - `φ`（`max_train_rmse`）默认记录 AD 训练后半段收敛期（`ad_step > ad_grace_period / 2`）的最大输出 RMSE；若启用了 `cal_grace_period > 0`，则改用冻结权重校准期的最大正常 RMSE。
   - `threshold_phi(beta)` 返回 `φ * beta`；`is_anomaly_phi(rmse, beta)` 在 `φ > 0` 且 `rmse >= φ * beta` 时判定为异常（`beta` 通常取 `>= 1.0`）。
2. **在线对数正态校准器（`LogNormalCalibrator`，NDSS'18 Section IV-D-4）**：
   - 使用 Welford `O(1)` 内存增量算法在线拟合 `ln(RMSE)` 的均值与总体标准差 `σ`（与 `numpy.std` 及 `scipy.stats.norm.logsf` 完全一致）。
   - `anomaly_p_value(rmse)` 返回上尾生存概率 `P(S >= rmse) ∈ [0, 1]`，当 `p_value <= α`（如 `α = 0.001`）时触发告警。
   - `anomaly_log_prob(rmse)` 返回对数生存概率 `ln(P(S >= rmse))`。
   - `threshold_for_alpha(alpha)` 返回显著性水平 `α` 对应的精确 RMSE 截断阈值。
   - `calibrate_benign(rmse)` 支持运行期继续补充已确认的正常样本（Python 的 `Kitsune` 与 `KitNET` 均提供该方法；Rust 中定义在 `Kitsune` 上，独立 `KitNET` 可调用 `log_normal_calibrator_mut().update(rmse)`）；`LogNormalCalibrator.fit(scores)`（Rust 中为 `LogNormalCalibrator::fit(&scores)`）也可独立使用。

### 抗污染训练过滤（NDSS'18 Section VI）

若训练窗口内可能混入零星异常突发流量，可开启训练期抗污染保护：

- **`train_threshold`（`--train-threshold`）**：在完成 `clamp(ad_grace_period / 4, 1, 500)` 次初始预热更新后，每次训练前先以冻结权重预打分；若 `pre_score >= train_threshold`，则跳过本次 SGD 权重与归一化器更新（`n_skipped_contaminated` 计数加一），防止攻击包污染模型。
- **`extend_grace_on_skip`（`--extend-grace-on-skip`）**：设为 `true` 时，被跳过的污染包**不消耗** `ad_grace_period`，确保模型完成足额的正常流量更新后再进入检测阶段。
- **持续在线安全自适应**：在执行阶段可通过 `KitNET.train_guarded(x, max_rmse)`（返回 `(pre_update_score, did_train)`）仅对正常漂移流量进行增量更新。

#### Python 示例（校准期、抗污染训练与自适应告警）

```python
from kitsune_rs import Kitsune

k = Kitsune(
    "mirai.pcap",
    mode="paper",
    fm_grace_period=5_000,
    ad_grace_period=50_000,
    cal_grace_period=10_000,  # 冻结权重正常流量校准窗口
    train_threshold=2.0,  # AD 训练期过滤高 RMSE 污染包
    extend_grace_on_skip=True,  # 污染包不消耗 AD 宽限期
)

pkt_idx = 0
while True:
    # 先读取 phase 再推进数据包，避免把最后一个宽限期/校准包误判为执行期样本
    was_executing = k.phase == "executing"
    rmse = k.next_packet()
    if rmse is None:
        break
    pkt_idx += 1
    if was_executing:
        p_val = k.anomaly_p_value(rmse)
        if k.is_anomaly_phi(rmse, beta=1.2) or (p_val is not None and p_val <= 1e-3):
            p_str = f"{p_val:.3e}" if p_val is not None else "n/a"
            print(f"[告警] pkt #{pkt_idx} rmse={rmse:.4f} p={p_str}")
```

#### Rust 示例（校准期、抗污染训练与自适应告警）

```rust
use kitsune_rs::{AfterImageMode, KitNetPhase, Kitsune, KitsuneConfig};

fn run() -> kitsune_rs::Result<()> {
    let config = KitsuneConfig {
        feature_mode: AfterImageMode::Paper,
        fm_grace_period: Some(5_000),
        ad_grace_period: 50_000,
        cal_grace_period: 10_000,
        train_threshold: Some(2.0),
        extend_grace_on_skip: true,
        ..Default::default()
    };
    let mut k = Kitsune::from_path("mirai.pcap", config)?;

    loop {
        let was_executing = k.anom_detector().phase() == KitNetPhase::Executing;
        let Some(rmse) = k.proc_next_packet()? else {
            break;
        };
        if was_executing {
            let ad = k.anom_detector();
            let p_val = ad.anomaly_p_value(rmse);
            if ad.is_anomaly_phi(rmse, 1.2) || p_val.is_some_and(|p| p <= 1e-3) {
                println!(
                    "[告警] pkt #{} rmse={rmse:.4} p={p_val:?}",
                    k.packets_processed()
                );
            }
        }
    }
    Ok(())
}
```

---

## 3. 状态持久化：纯模型（`KitNET`）与热重启快照（`KitsuneSnapshot`）

`kitsune-rs` 提供两种 JSON 持久化粒度（需开启默认启用的 `serde` 特性）：

| 持久化格式                        | 保存内容                                                                           | 重载行为                              | 典型体积                                | 适用场景                                              |
| :-------------------------------- | :--------------------------------------------------------------------------------- | :------------------------------------ | :-------------------------------------- | :---------------------------------------------------- |
| **纯模型（`KitNET`）**            | 特征映射、自编码器权重、归一化器、`φ`、`LogNormalCalibrator`                       | AfterImage `NetStat` 从**空表冷启动** | 较小（数十 KB）                         | 将训练好的模型部署到新网段，或用于通用表格/特征流推理 |
| **完整快照（`KitsuneSnapshot`）** | `KitNET` **+ 实时 AfterImage `NetStat` 统计表**（含 `mode`、`lambdas` 及活跃条目） | 保留**热态**历史统计，避免冷启动误报  | 较大（随活跃 `NetStat` 条目数线性增长） | 网关重启、分段抓包文件续检、实时 `tcpdump` 管道热重启 |

### 三端保存与加载方式

- **Python**：
  - 纯模型：`k.save_model("model.json")` / `k.to_model_json()` → 使用 `Kitsune("next.pcap", mode="paper", model=KitNET.load("model.json"))` 重载（需保证 `mode` 和 `lambdas` 与训练时一致）。
  - 完整快照：`k.save_state("state.json")` / `k.to_state_json()` → 使用 `Kitsune.from_state("next.pcap", "state.json")` 或 `Kitsune.from_state_json(...)` 重载。
- **Rust**：
  - 纯模型：`kitsune.anom_detector().to_json()?` → 使用 `KitNET::from_json(&json)?` 配合 `Kitsune::from_path_with_model` / `from_bytes_with_model` 重载。
  - 完整快照：`kitsune.snapshot().to_json()?` → 使用 `KitsuneSnapshot::from_json(&json)?` 配合 `Kitsune::from_path_with_snapshot` / `from_bytes_with_snapshot` 重载。
- **CLI**：
  - 纯模型：`--save-model model.json` / `--load-model model.json`
  - 完整快照：`--save-state state.json` / `--load-state state.json`
  - 使用 `--load-state` 时，`--mode` 与 `--lambdas` 会从快照继承（若显式传入冲突值将报错），不可与 `--host-limit`/`--session-limit` 混用，但允许覆盖 `--max-entries`、`--cleanup-interval` 与 `--cutoff-weight`，或开启 `--evict-on-full`（Python 端 `Kitsune.from_state(..., evict_on_full=...)` 支持双向开关）。

---

## 4. 抗 DoS 内存上限与驱逐调优（NDSS'18 Section VI）

原版 `ymirsky/Kitsune-py` 的 `cleanOutOldRecords` 存在缺陷，且 `HostLimit` 的多项式容量公式（`HostSimplexLimit * HostLimit^2`）在遭遇随机 IP/端口洪泛攻击时极易导致内存耗尽。

`kitsune-rs` 提供了严格可控的内存边界机制：

- **`max_entries`（`--max-entries`，推荐，最小为 `7`）**：在所有活跃 AfterImage 子表之间分配全局硬上限，严格保证 `NetStat::total_entries() <= max_entries`：
  - `paper` 模式配额占比：`MI 15%`、`H 10%`、`HH 25%`、`HH_jit 15%`、`HpHp 35%`。
  - `compat` 模式配额占比：`MI 15%`、`HH 25%`、`HH_jit 20%`、`HpHp 40%`。
- **`evict_on_full`（`--evict-on-full`）**：任意子表满额时先回收衰减权重 `<= cutoff_weight` 的过期条目；若仍满，则驱逐权重最低的条目（小表精确扫描，大表 `O(1)` 时钟采样驱逐），而非抛出 `CapacityExceeded` 错误。
- **`cleanup_interval`（`--cleanup-interval`）** 与 **`cutoff_weight`（`--cutoff-weight`，默认 `1e-3`）**：每隔 `N` 个包将所有子表衰减至当前时间戳并回收权重 `<= cutoff_weight` 的记录。
- **传统限额（`host_limit` / `host_simplex_limit` / `--session-limit`）**：保留用于兼容 `Kitsune-py`；当未设置 `--max-entries` 但设置了 `--host-limit H --evict-on-full` 且未指定 `--session-limit` 时，`kitsune-rs` 会自动换算受控子表上限，避免 `O(H²)` 爆炸。
- **运行期动态调整**：Python 与 Rust 均支持在运行中调用 `set_max_entries(...)`、`set_eviction(...)` 与 `clean_old_records(cutoff_weight, cur_time)`。

**生产网关 / 扫描洪泛场景推荐基线配置：**

```bash
kitsune run mirai.pcap --mode paper --max-entries 100000 --cleanup-interval 50000 --evict-on-full
```

在 76.4 万包 Mirai 数据集上，该配置可将原生 CLI 峰值内存稳定压在 **20.8 MB**，同时保持 `ROC-AUC = 0.94900`、`EER = 0.09467`。

---

## 5. 从原版 `ymirsky/Kitsune-py` 迁移

### 兼容接口一览

`kitsune_rs`（及 `kitsune_rs.compat`）导出了常用的原版类名、驼峰参数/方法别名与实时子对象视图：

| 原版 `Kitsune-py` 符号                 | `kitsune_rs` 对应接口 / 别名                                      | 说明                                                                                                 |
| :------------------------------------- | :---------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------- |
| `Kitsune.Kitsune`                      | `kitsune_rs.Kitsune`                                              | 兼容 `FM_grace_period`、`AD_grace_period`、`limit=np.inf`；`proc_next_packet()` 到达 EOF 返回 `-1.0` |
| `K.FE` / `K.AnomDetector` / `FE.nstat` | `Kitsune` / `FeatureExtractor` 实时视图                           | 属性访问与修改直接作用于底层 Rust 实时状态                                                           |
| `FeatureExtractor.FE`                  | `kitsune_rs.FE`（`FeatureExtractor`）                             | 兼容 `get_next_vector()`、`get_num_features()`、`curPacketIndx`                                      |
| `netStat.netStat`                      | `kitsune_rs.netStat`（`NetStat`）                                 | 兼容 `updateGetStats(...)`、`getNetStatHeaders()`、`Lambdas`                                         |
| `AfterImage.incStatDB`                 | `kitsune_rs.incStatDB`（`IncStatDB`）                             | 兼容 `update_get_1D_Stats`、`update_get_1D2D_Stats`、`cleanOutOldRecords`                            |
| `KitNET.KitNET`                        | `kitsune_rs.KitNET`                                               | 兼容 `FM_grace_period`、`AD_grace_period`、`v`、`lr`、`hr`、`process`、`train`、`execute`            |
| `KitNET.corClust.corClust`             | `kitsune_rs.corClust`（`CorClust`）                               | 兼容 `update`、`corrDist`、`cluster`、`N`                                                            |
| `KitNET.dA.dA` / `dA_params`           | `kitsune_rs.dA`（`DenoisingAutoencoder`）、`kitsune_rs.dA_params` | 兼容 `inGrace`、`train`、`execute`、`reconstruct`                                                    |

`kitsune_rs` 额外提供的 Python 便利特性：

- 上下文管理器（`with Kitsune("mirai.pcap") as k:`）与 `k.close()`，可即时释放系统文件句柄。
- 原生迭代器（`for rmse in k:`）与 `k.next_packet()`（EOF 返回 `None` 而非 `-1.0`）。
- 释放 GIL 的批处理接口：`Kitsune.process_all()`、`Kitsune.process_batch(batch_size)`、`FeatureExtractor.extract_all()`、`KitNET.process_batch(X)`、`KitNET.execute_batch(X)`。
- 通过 Python 模块调用 CLI：`python -m kitsune_rs run ...`。

### 与原版的有意差异

- **不依赖 `tshark` / `scapy`、静默流式解析且严格遵守 `limit`**：`.pcap` / `.pcapng` 全程在内存中流式解析，不会拉起外部进程、不会在同目录生成 `<file>.pcap.tsv` 临时文件，库接口也不会向 `stdout` 打印冗余日志，且 `limit` 始终严格生效（原版 `scapy` 分支会忽略 `limit` 并将整包读入内存）。
- **可配置随机种子 `seed`**：默认保持 `seed=1234`（对齐原版硬编码的 `RandomState(1234)`），同时暴露了 `seed` 参数以便按需调整权重初始化。
- **训练返回值、`feature_map` 宽限期与可用清理方法**：`KitNET.train(x)` 会返回输出层训练 RMSE（FM 期返回 `0.0`，而原版漏写 `return` 实际返回 `None`）；传入预定义 `feature_map` 且 `FM_grace_period=None` 时自动将 `fm_grace_period` 置 `0`（避免原版宽限期翻倍）；`incStatDB.cleanOutOldRecords` 已修复可用（原版会抛出 `TypeError`）。
- **`FE.get_next_vector()` 的 EOF 返回类型**：到达 EOF 时返回长度为 `0` 的一维 `numpy.ndarray`（原版返回空 Python `list` `[]`）。建议沿用原版 `Kitsune.py` 的 `len(x) == 0` 判断方式，避免使用 `x == []` 或 `not x`。
- **不暴露原版内部属性**：原版 Python 的底层可变结构与未用辅助接口（如 `netStat.HT_*` / `findDirection()`、`KitNET.ensembleLayer` / `outputLayer`、`dA.W` / `hbias` / `vbias` 以及 `incStatDB.HT` / `get_nD_Stats`）封装在 Rust 内部，未直接作为 Python 属性暴露。
- **不包含实验性插值模块**：原版 README 提及的实验性 Cython 拉格朗日多项式外推（`AfterImage_extrapolate.pyx`）未移植。
- **严格输入校验**：非有限浮点值（`NaN` / `±Inf`）、非法衰减因子（`<= 0` 或重复值）与越界配置会立即抛出 `ValueError` / `KitsuneError::InvalidParameter`，避免静默传播 `NaN`。

---

## 6. CLI 参数、输出格式规范与协议支持清单

原生 `kitsune` 二进制与 Python 入口（`kitsune` / `python -m kitsune_rs`）共用同一套 Rust CLI 实现（`src/cli.rs`），包含两个子命令：

- `kitsune run <INPUT>`：运行在线异常检测（输入 `-` 从 `stdin` 读取，可配合 `--format pcap|pcapng|tsv` 显式指定格式）。
- `kitsune extract <INPUT>`：将 AfterImage 特征向量导出为 CSV（同样支持 `-` 从 `stdin` 读取，以及 `--format`、`--output`、`--no-header`、`--mode`、`--lambdas`、`--limit`、`--max-entries`、`--evict-on-full`）。

运行 `kitsune run --help` 或 `kitsune extract --help` 可查看全部参数及默认值。

### 评分 CSV 输出格式（`kitsune run --output scores.csv`）

每个已处理数据包均会写入一行，其中 `packet_index` 从 **1 开始计数**（宽限期内 `1..=55001` 的 `rmse` 为 `0.0000000000`，当 `fm=5000, ad=50000` 时执行期评分从 `55002` 开始）：

```csv
packet_index,timestamp,frame_len,src_ip,src_proto,dst_ip,dst_proto,rmse
55002,1540446383.123456000,60,192.168.2.108,54321,192.168.2.1,80,0.0123456789
```

### 告警输出格式（`--threshold`、`--beta`、`--alpha`）

进入 `executing` 阶段后，只要满足**任意一个**已启用条件（`rmse >= threshold`、`rmse >= φ * beta` 或 `p_value <= alpha`），告警即实时输出至 `stdout`；进度与统计摘要输出至 `stderr`（可通过 `-q` / `--quiet` 关闭）。当启用 `--alpha` 且可计算出有限的 `p_value` 时，告警中会附带 `p` / `p_value` 字段。

- **`--alert-format text`**（默认，人类可读，`pkt` 从 1 开始计数）：
  ```text
  [ALERT] pkt=#121622 ts=1540446495.123456 192.168.2.108:49152 -> 192.168.2.1:23 len=74 rmse=2.418392 p=1.234e-8
  ```
- **`--alert-format jsonl`**（每条告警为单行 JSON，适合直接接入 SIEM，`packet_index` 从 1 开始计数）：
  ```json
  {"event":"alert","packet_index":121622,"timestamp":1540446495.123456000,"src_ip":"192.168.2.108","src_proto":"49152","dst_ip":"192.168.2.1","dst_proto":"23","frame_len":74,"rmse":2.4183920000,"p_value":1.234000e-8}
  ```

### 支持的抓包格式、链路层与协议

- **抓包格式**：`.pcap`（微秒/纳秒、大端/小端）、`.pcapng`、以及 19 列 Wireshark/`tshark` `.tsv`（默认按魔数/内容自动识别，也可用 `--format` 强制指定）。
- **链路层封装**：IEEE 802.3 Ethernet（`DLT_EN10MB`）、IEEE 802.1Q / 802.1ad QinQ VLAN（最多 3 层嵌套标签）、Linux cooked capture SLL v1（`113`）与 SLL v2（`276`）、Raw IP（`12` / `14` / `101`）、BSD/OpenBSD Loopback（`0` / `108`）。
- **网络层与传输层协议**：IPv4、IPv6（含扩展头）、TCP、UDP、ARP、ICMP 与 ICMPv6（支持提取 ICMP 差错报文中引用的内层 TCP/UDP 端口，与 `tshark`/`scapy` 行为一致）。
- **19 列 Wireshark/`tshark` `.tsv` 列规范**（自动处理表头与 UTF-8 BOM）：
  `frame.time_epoch`, `frame.len`, `eth.src`, `eth.dst`, `ip.src`, `ip.dst`, `tcp.srcport`, `tcp.dstport`, `udp.srcport`, `udp.dstport`, `icmp.type`, `icmp.code`, `arp.opcode`, `arp.src.hw_mac`, `arp.src.proto_ipv4`, `arp.dst.hw_mac`, `arp.dst.proto_ipv4`, `ipv6.src`, `ipv6.dst`。

---

## 7. Rust Cargo 特性开关、线程安全与示例脚本

### Cargo Feature Flags

| 特性（Feature）    | 默认启用 | 说明                                                                    |
| :----------------- | :------: | :---------------------------------------------------------------------- |
| `cli`              |    是    | 编译独立 `kitsune` 命令行二进制（引入 `clap`）。                        |
| `serde`            |    是    | 为 `KitNET`、`NetStat` 与 `KitsuneSnapshot` 启用 JSON 序列化/反序列化。 |
| `python`           |    否    | 启用 PyO3 + `rust-numpy` Python 绑定（`kitsune_rs`）。                  |
| `extension-module` |    否    | 以独立扩展模块形式链接 Python wheel（供 `maturin` 使用）。              |
| `abi3`             |    否    | 面向 CPython 3.11+ 稳定 ABI 构建（`abi3-py311`）。                      |

未开启 `python` 特性时，整个 crate 强制启用 `#![forbid(unsafe_code)]`。

### 线程安全与并发推理

- 核心类型（`KitNET`、`NetStat`、`IncStatDB`、`LogNormalCalibrator`、`Kitsune`）均实现 `Send + Sync`。
- 训练完成后，`KitNET::score(&self, x)` 为纯只读方法，支持在多线程中无锁并发评分（如配合 `rayon` 或 `std::thread::scope`）；若需要维护 `n_executed` 计数，可使用 `KitNET::execute(&mut self, x)`。

### 内置示例脚本与全部 9 组 Kitsune 数据集用法

[UCI](https://archive.ics.uci.edu/dataset/516/kitsune+network+attack+dataset) 与 [Kaggle（`ymirsky/network-attack-dataset-kitsune`）](https://www.kaggle.com/datasets/ymirsky/network-attack-dataset-kitsune) 发布的全部 9 组 NDSS'18 攻击数据集（`Active Wiretap`、`ARP MitM`、`Fuzzing`、`Mirai Botnet`、`OS Scan`、`SSDP Flood`、`SSL Renegotiation`、`SYN DoS`、`Video Injection`）每个子目录均包含三类文件，均可直接配合 `kitsune-rs` 使用：

- **`*_pcap.pcap` / `*_pcap.pcapng`**（4 组 `.pcap` + 5 组 `.pcapng`）：直接传给 `Kitsune` 或 `kitsune run`，无需 `tshark` 预处理。
- **`*_labels.csv`**：逐包 `0/1` 标签文件，可直接传给 `examples/evaluate_metrics.py --labels` 计算完整指标。
- **`*_dataset.csv`**：预提取的 115 维 NDSS'18 特征表，可直接传给独立的 `KitNET(n=115, ...).process_batch(X)` 进行批处理训练与评分。

```bash
# Rust：端到端 PCAP / PCAPNG 异常检测示例
cargo run --release --example detect_pcap -- mirai.pcap

# Python：对比 compat 与 paper 模式的 NDSS'18 指标（ROC-AUC、EER、TPR@FPR=0 / 0.001）
uv run --no-sync examples/evaluate_metrics.py mirai.pcap --attack-start 121621

# Python：直接评测 Kaggle/UCI 任意攻击子集（支持 .pcap/.pcapng 与 *_labels.csv）
uv run --no-sync examples/evaluate_metrics.py \
    "ARP MitM/ARP_MitM_pcap.pcapng" \
    --labels "ARP MitM/ARP_MitM_labels.csv" \
    --modes compat,paper
```

如需带交互式图表的完整演示，请打开 [`examples/quickstart.ipynb`](../examples/quickstart.ipynb)。

---

## 8. 为什么 Mirai 实测指标与 NDSS 2018 论文不同

使用常见的演示参数（`fm=5,000, ad=50,000`）配合公开 UCI `Mirai_labels.csv`（`attack_start = 121,621`）运行 `mirai.pcap` 时，无论是 `kitsune-rs` 还是原版 `ymirsky/Kitsune-py`，测得的结果均为 `ROC-AUC ≈ 0.942–0.949`、`EER ≈ 0.095–0.106`、`TPR@FPR=0.001 ≈ 0.882`；而 NDSS'18 论文 **Fig. 9**（`Kitsune m=10`）报告的值为 `ROC-AUC = 0.99919`、`EER = 0.00317`、`TPR@FPR=0 = 0.32237`、`TPR@FPR=0.001 = 0.997`（`FNR = 0.00329`）。

将原始 `mirai.pcap`（其中 `compat` 模式与原版 `Kitsune-py` 指标精确对齐）与 UCI 官方预提取的 115 维 `Mirai_dataset.csv` 放在同一套评测脚本下对比（均取 `max_ae = 10`），可以直接定位原因：

| 输入源 / 模式                 | `FM + AD`       | 标签口径                                                 |   ROC-AUC   |     EER     |  TPR@FPR=0  | TPR@FPR=0.001 |
| :---------------------------- | :-------------- | :------------------------------------------------------- | :---------: | :---------: | :---------: | :-----------: |
| **NDSS'18 论文 Fig. 9**       | 52.0 min (~85k) | 论文内部逐包真值                                         | **0.99919** | **0.00317** |   0.32237   |   **0.997**   |
| UCI `Mirai_dataset.csv` (115) | `5k + 50k`      | 公开 `Mirai_labels.csv`（`≥ #121,621`）                  |   0.94816   |   0.09668   |   0.87670   |    0.88178    |
| UCI `Mirai_dataset.csv` (115) | `10k + 75k`     | 公开 `Mirai_labels.csv`（`≥ #121,621`）                  |   0.94872   |   0.09427   |   0.88124   |    0.88173    |
| `kitsune-rs` `paper` (pcap)   | `5k + 50k`      | 公开 `Mirai_labels.csv`（`≥ #121,621`）                  |   0.94905   |   0.09526   |   0.80642   |    0.88172    |
| `kitsune-rs` `paper` (pcap)   | `10k + 75k`     | 公开 `Mirai_labels.csv`（`≥ #121,621`）                  |   0.95145   |   0.08995   |   0.88113   |    0.88146    |
| `kitsune-rs` `compat` (pcap)  | `5k + 50k`      | 公开 `Mirai_labels.csv`（`≥ #121,621`）                  |   0.94204   |   0.10597   |   0.87272   |    0.88152    |
| **UCI `Mirai_dataset.csv`**   | `10k + 75k`     | 受感染主机（`src == 192.168.2.110` 且 `≥ #121,621`）     | **0.99996** | **0.00029** | **0.99966** |  **0.99975**  |
| **`kitsune-rs` `paper`**      | `5k + 50k`      | 受感染主机（`src == 192.168.2.110` 且 `≥ #121,621`）     | **0.99995** | **0.00043** |   0.91496   |  **0.99968**  |
| **`kitsune-rs` `paper`**      | `10k + 75k`     | 受感染主机（`src == 192.168.2.110` 且 `≥ #121,621`）     | **0.99995** | **0.00030** | **0.99951** |  **0.99972**  |
| **`kitsune-rs` `paper`**      | `10k + 75k`     | 含双向应答（`src/dst == 192.168.2.110` 且 `≥ #121,621`） | **0.99908** |   0.01603   |   0.97736   |    0.97760    |
| `kitsune-rs` `compat` (pcap)  | `5k + 50k`      | 受感染主机（`src == 192.168.2.110` 且 `≥ #121,621`）     |   0.99867   |   0.00132   | **0.00000** |  **0.00000**  |

造成差异的三个具体原因如下：

1. **公开 `Mirai_labels.csv` 采用粗粒度时间一刀切（决定性原因）**：
   - UCI 公开的 `Mirai_labels.csv` 全文件仅有唯一一次 `0 → 1` 跳变（`0..=121,620` 全为 `0`，`121,621..=764,136` 全为 `1`）。
   - 逐包解析 `mirai.pcap` 可知：自 `#121,621` 起（位于第 `74.31 min`，持续 `44.64 min`，共 `642,516` 包），真正发起 Mirai ARP/Telnet 扫描的只有被感染设备 **`192.168.2.110`**（`566,291` 包，占 **`88.14%`**）；其余 **`76,225` 个非攻击源包（占 `11.86%`，合计 `28.46 pkt/s`）** 由两类流量组成：局域网内其他未受感染设备的 **`63,257` 个持续正常背景包（`9.85%`，`23.62 pkt/s`）**——涵盖 DNS、云端心跳、路由器通信等，与攻击前含 `192.168.2.110` 在内的 `27.28 pkt/s` 背景速率吻合——以及 **`12,968` 个扫描应答包（`2.02%`，`dst == 192.168.2.110`）**。
   - 由于 Kitsune 正确地给这些正常背景包打出了接近 `0` 的 RMSE，一刀切标签会把这批正常背景包强行计为漏报（FN），导致哪怕直接用 UCI 预提取的 `Mirai_dataset.csv` 跑 `KitNET`，`TPR@FPR=0.001` 同样会被锁死在 `~0.882`（`FNR ≈ 0.118`）。一旦改按真实攻击主机标注，`kitsune-rs --mode paper` 立刻达到 **`ROC-AUC = 0.99995`**（含双向应答 `0.99908`），与 UCI `Mirai_dataset.csv`（`0.99996`）和论文 Fig. 9（`0.99919`）完全吻合。
2. **训练窗口长度差异（演示 `55k` vs 论文 Table III 的 `52.0 min ≈ 85,380` 包）**：
   - `mirai.pcap` 总时长为 `118.95 min`，对应论文 Table III 的 `52.0 min` 训练 + `66.9 min` 执行划分（第 `52.0 min` 位于第 `#85,380` 包）。
   - 第 `#74,148–74,285` 包（约第 45 分钟，正好落在 `5k + 50k` 之后、`52.0 min` 之前）包含一段正常设备 `192.168.2.105` 的 mDNS（`224.0.0.251:5353`）突发流量。在 `5k + 50k` 训练下该突发包最高打分 `4.40`，将 `paper` 模式的 `TPR@FPR=0` 压低至 `0.80642`（时间切分）/ `0.91496`（按攻击主机）；将训练窗口扩展至论文的 `52.0 min`（如 `10k + 75k` 或 `5k + 80k`）后，该正常行为被充分学习，`TPR@FPR=0` 立即提升至 `0.88113`（时间切分）/ **`0.99951`**（按攻击主机）。
3. **`compat` / 原版 `Kitsune-py` 未裁剪 `pcc` 导致的正常 DNS 极值毛刺**：
   - `Kitsune-py` 与 `--mode compat` 中高达 `99,328.12` 的最大 RMSE（以及 `173` 个 RMSE `> 5.0` 的异常高分包）全部出现在正常 DNS 查询包 `192.168.2.115 -> 192.168.2.1:53` 上，根源是原版未对近零方差 `pcc` 做裁剪保护。在粗粒度 `#121,621` 时间切分下，这些 DNS 包因落在攻击期被错标为 `1`，掩盖了该问题；还原真实攻击主机标签后，这批高分误报会使 `compat` 的 `TPR@FPR=0.001` 跌至 `0.00000`。而 `--mode paper` 对同一批 DNS 包仅打出 `0.010–0.060` 的正常分数，彻底消除了此类误报。
