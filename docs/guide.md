# `kitsune-rs` User & Reference Guide

**English** | [简体中文](guide_zh.md) · [Back to README](../README.md)

This guide covers the advanced features, mathematical modes, operational hardening options, `Kitsune-py` migration details, CLI schemas, and Rust crate features of `kitsune-rs`.

## Table of Contents

1. [AfterImage Feature Modes (`compat` vs. `paper`)](#1-afterimage-feature-modes-compat-vs-paper)
2. [Lifecycle Phases, Adaptive Thresholding & Contamination Guard](#2-lifecycle-phases-adaptive-thresholding--contamination-guard)
3. [Persistence: Model (`KitNET`) vs. Warm State (`KitsuneSnapshot`)](#3-persistence-model-kitnet-vs-warm-state-kitsunesnapshot)
4. [Anti-DoS Memory Bounding & Eviction (NDSS'18 Section VI)](#4-anti-dos-memory-bounding--eviction-ndss18-section-vi)
5. [Migrating from `ymirsky/Kitsune-py`](#5-migrating-from-ymirskykitsune-py)
6. [CLI Reference, Output Schemas & Supported Formats](#6-cli-reference-output-schemas--supported-formats)
7. [Rust Cargo Features, Thread Safety & Examples](#7-rust-cargo-features-thread-safety--examples)
8. [Mirai Benchmark vs. NDSS 2018 Paper](#8-mirai-benchmark-vs-ndss-2018-paper)

---

## 1. AfterImage Feature Modes (`compat` vs. `paper`)

AfterImage tracks damped incremental 1D and 2D statistics with exponential time decay `2^(-λ Δt)` across `L` configurable decay factors (`lambdas`, default `[5.0, 3.0, 1.0, 0.1, 0.01]`, spanning ~100 ms to ~1 minute).

`kitsune-rs` provides two operating modes (`AfterImageMode::Compat` / `mode="compat"` and `AfterImageMode::Paper` / `mode="paper"`):

| Aspect                              | `compat` (Default — `Kitsune-py` Parity)                                                                      | `paper` (Strict NDSS'18 Table II)                                          |
| :---------------------------------- | :------------------------------------------------------------------------------------------------------------ | :------------------------------------------------------------------------- |
| **Feature dimensionality**          | `20 × L` (**100-dim** for 5 λ)                                                                                | `23 × L` (**115-dim** for 5 λ)                                             |
| **Channel groups**                  | `MI` (3), `HH` (7), `HH_jit` (3), `HpHp` (7)                                                                  | `MI` (3), `H` (3), `HH` (7), `HH_jit` (3), `HpHp` (7)                      |
| **1D spread statistic**             | Variance (`σ²`; header still `*_std` for `Kitsune-py` parity)                                                 | Standard deviation (`σ`)                                                   |
| **2D channel keys (`HH` / `HpHp`)** | Per-host `srcIP` ↔ `dstIP` (`O(deg)` under port/IP scans)                                                     | Directed `srcIP->dstIP` / `src:port->dst:port` ↔ reverse (**true `O(1)`**) |
| **2D covariance update**            | Legacy `w3` double-update matching `AfterImage.py`                                                            | Single-update paper covariance `SR_ij / (w_i + w_j)`                       |
| **Non-TCP/UDP `HpHp`**              | MAC-to-MAC for ARP; `IP+"icmp"` for IPv4 ICMP (`IP+port` on ICMP errors quoting inner TCP/UDP); IP for others | Zeroed on non-TCP/UDP packets (ARP, ICMP/ICMPv6, etc.)                     |
| **Pearson correlation (`pcc`)**     | Unguarded (matches `Kitsune-py` near-zero-variance spikes)                                                    | Clamped to `[-1, 1]` with near-zero-variance numerical guard               |
| **Best use case**                   | Strict 1:1 reproduction of `ymirsky/Kitsune-py` results                                                       | Production NIDS, scan/flood workloads, strict NDSS'18 paper experiments    |

### Feature Vector Layout

Features are ordered by channel group first, with all `L` decay windows (`lambdas`) laid out contiguously within each group:

- **`MI` (`3 × L`)**: Source MAC–IP bandwidth (`srcMAC + srcIP`) — `[weight, mean, var/std]` of frame size.
- **`H` (`3 × L`, `paper` only)**: Source host outbound bandwidth (`srcIP`) — `[weight, mean, std]` of frame size.
- **`HH` (`7 × L`)**: Host-to-Host bandwidth & cross-stream correlation — 1D `[weight, mean, var/std]` + 2D `[radius, magnitude, cov, pcc]`.
- **`HH_jit` (`3 × L`)**: Host-to-Host inter-packet arrival jitter (`srcIP + dstIP` in `compat`, `srcIP->dstIP` in `paper`) — `[weight, mean, var/std]` of `Δt`.
- **`HpHp` (`7 × L`)**: Socket-to-Socket (`srcIP:srcPort` ↔ `dstIP:dstPort`) 1D + 2D traffic statistics.

> **Input recommendation for `paper` mode:** Prefer raw `.pcap` / `.pcapng` over legacy 19-column `tshark` `.tsv` exports. Legacy 19-column `.tsv` exports omit `icmpv6.type`, which prevents distinguishing ICMPv6 error packets that quote inner TCP/UDP headers.

### Custom Decay Windows (`lambdas`)

Every λ must be strictly positive, finite, and unique:

- **CLI**: `kitsune run mirai.pcap --mode paper --lambdas 5,1,0.1`
- **Python**: `Kitsune("mirai.pcap", mode="paper", lambdas=[5.0, 1.0, 0.1])`
- **Rust**: `KitsuneConfig { feature_mode: AfterImageMode::Paper, lambdas: Some(vec![5.0, 1.0, 0.1]), ..Default::default() }`

---

## 2. Lifecycle Phases, Adaptive Thresholding & Contamination Guard

### Lifecycle Phases (`KitNetPhase` / `phase`)

A `KitNET` instance progresses through up to four phases:

1. **`feature_mapping`** (`FM_grace_period`): Incrementally builds pairwise feature correlations (`CorClust`) and runs single-linkage hierarchical clustering into sub-autoencoders of size `<= max_autoencoder_size` (`m`). Returns `0.0`.
2. **`ad_training`** (`AD_grace_period`): Trains the ensemble-layer and output-layer tied-weight denoising autoencoders online via SGD. Returns `0.0`.
   - Matching `Kitsune-py`'s `n_trained <= FM_grace_period + AD_grace_period` condition, the first `fm_grace + ad_grace + 1` packets return `0.0` (e.g., indices `0..=55_000` when `fm=5000, ad=50000`).
   - If `feature_map` is pre-supplied and `fm_grace_period` is `None`, feature mapping is skipped (`fm_grace_period = 0`).
3. **`calibrating`** (optional, when `cal_grace_period > 0`): Freezes autoencoder weights, scores the next `cal_grace_period` benign packets, and calibrates both `φ` (`max_train_rmse`) and `LogNormalCalibrator` purely on unseen frozen-weight benign scores. Returns each packet's RMSE.
4. **`executing`**: Scores all subsequent packets online with frozen weights and returns their RMSE anomaly scores.

### Adaptive Thresholding (`φ·β` and Online `LogNormalCalibrator`)

Rather than requiring a separate offline SciPy script like `Kitsune-py/example.py`, `kitsune-rs` maintains two built-in adaptive thresholds:

1. **Paper Cutoff `φ · β` (NDSS'18 Section III-E / IV-A)**:
   - `φ` (`max_train_rmse`) tracks the largest output-layer RMSE observed during the converged second half of AD training (`ad_step > ad_grace_period / 2`), or over the frozen-weight `cal_grace_period` window when enabled.
   - `threshold_phi(beta)` returns `φ * beta`; `is_anomaly_phi(rmse, beta)` returns `true` when `φ > 0` and `rmse >= φ * beta` (typically `beta >= 1.0`).
2. **Online Log-Normal Distribution (`LogNormalCalibrator`, NDSS'18 Section IV-D-4)**:
   - Uses Welford's `O(1)`-memory online algorithm on `ln(RMSE)` (population `σ`, matching `numpy.std` and `scipy.stats.norm.logsf`).
   - `anomaly_p_value(rmse)` returns the upper-tail survival probability `P(S >= rmse) ∈ [0, 1]`; flag an anomaly when `p_value <= α` (e.g. `α = 0.001`).
   - `anomaly_log_prob(rmse)` returns `ln(P(S >= rmse))`.
   - `threshold_for_alpha(alpha)` returns the exact RMSE cutoff corresponding to significance level `α`.
   - `calibrate_benign(rmse)` lets you feed additional verified benign execution scores into the calibrator at runtime (available on both `Kitsune` and `KitNET` in Python, and on `Kitsune` in Rust; standalone Rust `KitNET` exposes `log_normal_calibrator_mut().update(rmse)`). `LogNormalCalibrator.fit(scores)` (`LogNormalCalibrator::fit(&scores)` in Rust) can also be used standalone.

### Contamination-Guarded Training (NDSS'18 Section VI)

If benign training traffic may contain occasional anomalous bursts, enable contamination filtering:

- **`train_threshold` (`--train-threshold`)**: After an automatic bootstrap of `clamp(ad_grace_period / 4, 1, 500)` effective AD updates, each incoming training packet is pre-scored with frozen weights. If `pre_score >= train_threshold`, its SGD update is skipped (`n_skipped_contaminated` increments) so anomalous spikes cannot poison weights or min-max normalizers.
- **`extend_grace_on_skip` (`--extend-grace-on-skip`)**: When `true`, skipped packets do **not** consume `ad_grace_period`, guaranteeing that `ad_grace_period` clean benign updates complete before exiting training.
- **Continual online adaptation**: During execution, call `KitNET.train_guarded(x, max_rmse)` (returns `(pre_update_score, did_train)`) to keep adapting on normal drift while ignoring anomalies.

#### Python Example (Calibration, Guarded Training & Thresholding)

```python
from kitsune_rs import Kitsune

k = Kitsune(
    "mirai.pcap",
    mode="paper",
    fm_grace_period=5_000,
    ad_grace_period=50_000,
    cal_grace_period=10_000,  # frozen-weight benign calibration window
    train_threshold=2.0,  # skip contaminated bursts during AD training
    extend_grace_on_skip=True,  # keep training until 50k clean updates finish
)

pkt_idx = 0
while True:
    # Check phase BEFORE advancing so the final grace/calibration packet is not treated as executing
    was_executing = k.phase == "executing"
    rmse = k.next_packet()
    if rmse is None:
        break
    pkt_idx += 1
    if was_executing:
        p_val = k.anomaly_p_value(rmse)
        if k.is_anomaly_phi(rmse, beta=1.2) or (p_val is not None and p_val <= 1e-3):
            p_str = f"{p_val:.3e}" if p_val is not None else "n/a"
            print(f"[ALERT] pkt #{pkt_idx} rmse={rmse:.4f} p={p_str}")
```

#### Rust Example (Calibration, Guarded Training & Thresholding)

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
                    "[ALERT] pkt #{} rmse={rmse:.4} p={p_val:?}",
                    k.packets_processed()
                );
            }
        }
    }
    Ok(())
}
```

---

## 3. Persistence: Model (`KitNET`) vs. Warm State (`KitsuneSnapshot`)

`kitsune-rs` supports two JSON persistence formats (`serde` feature, enabled by default):

| Format                             | What is Saved                                                                                      | Reload Behavior                                                       | Typical Size                                  | When to Use                                                                            |
| :--------------------------------- | :------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------- | :-------------------------------------------- | :------------------------------------------------------------------------------------- |
| **Model (`KitNET`)**               | Feature map, autoencoder weights, normalizers, `φ`, `LogNormalCalibrator`                          | AfterImage `NetStat` starts **empty** (cold start)                    | Small (tens of KB)                            | Deploying a trained model to a new network segment or scoring offline tabular features |
| **Warm State (`KitsuneSnapshot`)** | Both `KitNET` **and** live AfterImage `NetStat` channel tables (`mode`, `lambdas`, active entries) | Resumes with **warm** traffic history (no cold-start false positives) | Larger (scales with active `NetStat` entries) | Gateway restarts, rolling capture splits, or resuming live `tcpdump` streams           |

### Save & Load Across Interfaces

- **Python**:
  - Model: `k.save_model("model.json")` / `k.to_model_json()` → reload with `Kitsune("next.pcap", mode="paper", model=KitNET.load("model.json"))` (ensure `mode` and `lambdas` match training).
  - Warm state: `k.save_state("state.json")` / `k.to_state_json()` → reload with `Kitsune.from_state("next.pcap", "state.json")` or `Kitsune.from_state_json(...)`.
- **Rust**:
  - Model: `kitsune.anom_detector().to_json()?` → reload with `KitNET::from_json(&json)?` + `Kitsune::from_path_with_model` / `from_bytes_with_model`.
  - Warm state: `kitsune.snapshot().to_json()?` → reload with `KitsuneSnapshot::from_json(&json)?` + `Kitsune::from_path_with_snapshot` / `from_bytes_with_snapshot`.
- **CLI**:
  - Model: `--save-model model.json` / `--load-model model.json`
  - Warm state: `--save-state state.json` / `--load-state state.json`
  - When using `--load-state`, `--mode` and `--lambdas` are inherited from the snapshot (passing conflicting values returns an error), `--host-limit` and `--session-limit` are disallowed, and you may override `--max-entries`, `--cleanup-interval`, or `--cutoff-weight`, or enable `--evict-on-full` (Python's `Kitsune.from_state(..., evict_on_full=...)` can toggle it either way).

---

## 4. Anti-DoS Memory Bounding & Eviction (NDSS'18 Section VI)

In `ymirsky/Kitsune-py`, `cleanOutOldRecords` is broken and polynomial `HostLimit` formulas (`HostSimplexLimit * HostLimit^2`) allow random-IP/port floods to exhaust RAM.

`kitsune-rs` provides strict, predictable memory bounds:

- **`max_entries` (`--max-entries`, recommended, minimum `7`)**: Enforces a hard global cap so `NetStat::total_entries() <= max_entries` across all active sub-tables:
  - `paper` mode partitions the budget as `MI 15%`, `H 10%`, `HH 25%`, `HH_jit 15%`, `HpHp 35%`.
  - `compat` mode partitions the budget as `MI 15%`, `HH 25%`, `HH_jit 20%`, `HpHp 40%`.
- **`evict_on_full` (`--evict-on-full`)**: When a table reaches capacity, first reclaims decayed entries (`w <= cutoff_weight`); if still full, evicts a lowest-weight entry (exact scan on small tables, `O(1)` clock-sampled eviction on large tables) instead of returning `CapacityExceeded`.
- **`cleanup_interval` (`--cleanup-interval`)** & **`cutoff_weight` (`--cutoff-weight`, default `1e-3`)**: Every `N` packets, decays tables to the current timestamp and deletes records with `w <= cutoff_weight`.
- **Legacy limits (`host_limit` / `host_simplex_limit` / `--session-limit`)**: Retained for `Kitsune-py` compatibility; when `--max-entries` is omitted and `--host-limit H --evict-on-full` is set without `--session-limit`, `kitsune-rs` automatically derives bounded per-table caps to avoid `O(H²)` blow-up.
- **Runtime control**: Call `set_max_entries(...)`, `set_eviction(...)`, or `clean_old_records(cutoff_weight, cur_time)` dynamically in Python or Rust.

**Starting point for production gateways / flood workloads:**

```bash
kitsune run mirai.pcap --mode paper --max-entries 100000 --cleanup-interval 50000 --evict-on-full
```

On the 764k-packet Mirai capture, this bounds native CLI peak RSS to **20.8 MB** while achieving `ROC-AUC = 0.94900` and `EER = 0.09467`.

---

## 5. Migrating from `ymirsky/Kitsune-py`

### Drop-in Compatibility Surface

`kitsune_rs` (and `kitsune_rs.compat`) exposes legacy class names, camelCase parameters/methods, and live sub-object views:

| `Kitsune-py` Symbol                    | `kitsune_rs` Equivalent / Alias                                  | Notes                                                                                                       |
| :------------------------------------- | :--------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------- |
| `Kitsune.Kitsune`                      | `kitsune_rs.Kitsune`                                             | Accepts `FM_grace_period`, `AD_grace_period`, `limit=np.inf`; returns `-1.0` on EOF in `proc_next_packet()` |
| `K.FE` / `K.AnomDetector` / `FE.nstat` | Live views on `Kitsune` / `FeatureExtractor`                     | Mutations and inspections reflect the live Rust state                                                       |
| `FeatureExtractor.FE`                  | `kitsune_rs.FE` (`FeatureExtractor`)                             | `get_next_vector()`, `get_num_features()`, `curPacketIndx`                                                  |
| `netStat.netStat`                      | `kitsune_rs.netStat` (`NetStat`)                                 | `updateGetStats(...)`, `getNetStatHeaders()`, `Lambdas`                                                     |
| `AfterImage.incStatDB`                 | `kitsune_rs.incStatDB` (`IncStatDB`)                             | `update_get_1D_Stats`, `update_get_1D2D_Stats`, `cleanOutOldRecords`                                        |
| `KitNET.KitNET`                        | `kitsune_rs.KitNET`                                              | `FM_grace_period`, `AD_grace_period`, `v`, `lr`, `hr`, `process`, `train`, `execute`                        |
| `KitNET.corClust.corClust`             | `kitsune_rs.corClust` (`CorClust`)                               | `update`, `corrDist`, `cluster`, `N`                                                                        |
| `KitNET.dA.dA` / `dA_params`           | `kitsune_rs.dA` (`DenoisingAutoencoder`), `kitsune_rs.dA_params` | `inGrace`, `train`, `execute`, `reconstruct`                                                                |

Additional Pythonic conveniences in `kitsune_rs`:

- Context managers (`with Kitsune("mirai.pcap") as k:`) and `k.close()` to release OS file handles deterministically.
- Direct iteration (`for rmse in k:`) and `k.next_packet()` (returns `None` on EOF instead of `-1.0`).
- GIL-free batch APIs: `Kitsune.process_all()`, `Kitsune.process_batch(batch_size)`, `FeatureExtractor.extract_all()`, `KitNET.process_batch(X)`, `KitNET.execute_batch(X)`.
- CLI via Python module: `python -m kitsune_rs run ...`.

### Intentional Differences from `Kitsune-py`

- **No `tshark` / `scapy` dependency, silent streaming, and strict `limit`**: `.pcap` and `.pcapng` are streamed directly in memory without spawning external processes, writing `<file>.pcap.tsv`, or printing status chatter to `stdout`, and `limit` is always enforced (unlike `Kitsune-py`'s `scapy` fallback, which loaded the entire capture into RAM and ignored `limit`).
- **Configurable PRNG `seed`**: Defaults to `seed=1234` (matching `Kitsune-py`'s hardcoded `RandomState(1234)`), while exposing a `seed` parameter so you can vary initialization when needed.
- **Training return value, `feature_map` grace & working cleanup**: `KitNET.train(x)` returns the output-layer training RMSE (`0.0` during FM, whereas `Kitsune-py` returned `None`); passing a pre-computed `feature_map` with `FM_grace_period=None` sets `fm_grace_period = 0` instead of doubling the training grace period; and `incStatDB.cleanOutOldRecords` works without raising `TypeError`.
- **`FE.get_next_vector()` EOF return type**: Returns an empty 1D `numpy.ndarray` at EOF (whereas `Kitsune-py` returned an empty Python `list` `[]`). Check EOF with `len(x) == 0` (matching `Kitsune.py`) rather than `x == []` or `not x`.
- **Internal Python attributes omitted**: Low-level mutable internals and unused helpers from `Kitsune-py` (such as `netStat.HT_*` / `findDirection()`, `KitNET.ensembleLayer` / `outputLayer`, `dA.W` / `hbias` / `vbias`, and `incStatDB.HT` / `get_nD_Stats`) stay encapsulated in Rust rather than being exposed as Python attributes.
- **Experimental extrapolation omitted**: `AfterImage_extrapolate.pyx` (the experimental Cython Lagrange extrapolation variant mentioned in `Kitsune-py`'s README) is not included.
- **Strict input validation**: Non-finite (`NaN` / `±Inf`) feature values, invalid decay factors (`<= 0` or duplicates), and malformed configurations raise explicit `ValueError` / `KitsuneError::InvalidParameter` errors rather than silently propagating `NaN`.

---

## 6. CLI Reference, Output Schemas & Supported Formats

Both the native `kitsune` binary and Python's `kitsune` / `python -m kitsune_rs` share the exact same Rust CLI engine (`src/cli.rs`) with two subcommands:

- `kitsune run <INPUT>` — run online anomaly detection (pass `-` for `stdin`, optionally with `--format pcap|pcapng|tsv`).
- `kitsune extract <INPUT>` — export AfterImage feature vectors to CSV (also supports `-` for `stdin`, `--format`, `--output`, `--no-header`, `--mode`, `--lambdas`, `--limit`, `--max-entries`, `--evict-on-full`).

Run `kitsune run --help` or `kitsune extract --help` for the complete flag list.

### Score CSV Schema (`kitsune run --output scores.csv`)

Every processed packet is written with a **1-based** `packet_index` (grace-period packets `1..=55001` have `rmse = 0.0000000000`; execution scores start at `55002` when `fm=5000, ad=50000`):

```csv
packet_index,timestamp,frame_len,src_ip,src_proto,dst_ip,dst_proto,rmse
55002,1540446383.123456000,60,192.168.2.108,54321,192.168.2.1,80,0.0123456789
```

### Alert Output Formats (`--threshold`, `--beta`, `--alpha`)

Alerts are emitted to `stdout` during the `executing` phase whenever **any** configured rule triggers (`rmse >= threshold`, `rmse >= φ * beta`, or `p_value <= alpha`), while progress and summary lines go to `stderr` (suppressible via `-q` / `--quiet`). The `p` / `p_value` field is included whenever `--alpha` is enabled and a finite `p_value` is available.

- **`--alert-format text`** (default, 1-based `pkt`):
  ```text
  [ALERT] pkt=#121622 ts=1540446495.123456 192.168.2.108:49152 -> 192.168.2.1:23 len=74 rmse=2.418392 p=1.234e-8
  ```
- **`--alert-format jsonl`** (one single-line JSON object per alert, SIEM-ready, 1-based `packet_index`):
  ```json
  {"event":"alert","packet_index":121622,"timestamp":1540446495.123456000,"src_ip":"192.168.2.108","src_proto":"49152","dst_ip":"192.168.2.1","dst_proto":"23","frame_len":74,"rmse":2.4183920000,"p_value":1.234000e-8}
  ```

### Supported Capture Formats, Link Layers & Protocols

- **Capture formats**: `.pcap` (microsecond & nanosecond, little/big endian), `.pcapng`, and 19-column Wireshark/`tshark` `.tsv` (auto-detected by magic bytes/content or forced via `--format`).
- **Link-layer encapsulations**: IEEE 802.3 Ethernet (`DLT_EN10MB`), IEEE 802.1Q / 802.1ad QinQ VLAN (up to 3 stacked tags), Linux cooked capture SLL v1 (`113`) & SLL v2 (`276`), Raw IP (`12` / `14` / `101`), BSD/OpenBSD Loopback (`0` / `108`).
- **Network & transport protocols**: IPv4, IPv6 (with extension headers), TCP, UDP, ARP, ICMP, and ICMPv6 (including extracting quoted inner TCP/UDP ports on ICMP error packets to match `tshark`/`scapy` behavior).
- **19-column Wireshark/`tshark` `.tsv` schema** (UTF-8 BOM and header line handled automatically):
  `frame.time_epoch`, `frame.len`, `eth.src`, `eth.dst`, `ip.src`, `ip.dst`, `tcp.srcport`, `tcp.dstport`, `udp.srcport`, `udp.dstport`, `icmp.type`, `icmp.code`, `arp.opcode`, `arp.src.hw_mac`, `arp.src.proto_ipv4`, `arp.dst.hw_mac`, `arp.dst.proto_ipv4`, `ipv6.src`, `ipv6.dst`.

---

## 7. Rust Cargo Features, Thread Safety & Examples

### Cargo Feature Flags

| Feature            | Default | Description                                                                                |
| :----------------- | :-----: | :----------------------------------------------------------------------------------------- |
| `cli`              |   Yes   | Builds the standalone `kitsune` CLI binary (`clap`).                                       |
| `serde`            |   Yes   | Enables JSON serialization/deserialization for `KitNET`, `NetStat`, and `KitsuneSnapshot`. |
| `python`           |   No    | Enables PyO3 + `rust-numpy` Python bindings (`kitsune_rs`).                                |
| `extension-module` |   No    | Links Python bindings as a standalone wheel extension module (`maturin`).                  |
| `abi3`             |   No    | Targets the CPython 3.11+ stable ABI (`abi3-py311`).                                       |

When built without the `python` feature, the crate enforces `#![forbid(unsafe_code)]`.

### Thread Safety & Concurrency

- Core types (`KitNET`, `NetStat`, `IncStatDB`, `LogNormalCalibrator`, `Kitsune`) are `Send + Sync`.
- Once trained, `KitNET::score(&self, x)` is strictly read-only (`&self`), enabling lock-free concurrent inference across threads (for example with `rayon` or `std::thread::scope`) while keeping `KitNET::execute(&mut self, x)` for sequential execution with `n_executed` counting.

### Bundled Examples & Full 9-Attack Kitsune Dataset

All 9 NDSS'18 Kitsune datasets from [UCI](https://archive.ics.uci.edu/dataset/516/kitsune+network+attack+dataset) and [Kaggle (`ymirsky/network-attack-dataset-kitsune`)](https://www.kaggle.com/datasets/ymirsky/network-attack-dataset-kitsune) ship three files per attack:

- **`*_pcap.pcap` / `*_pcap.pcapng`** (4 `.pcap` + 5 `.pcapng`: `Active Wiretap`, `ARP MitM`, `Fuzzing`, `Mirai Botnet`, `OS Scan`, `SSDP Flood`, `SSL Renegotiation`, `SYN DoS`, `Video Injection`) — pass directly to `Kitsune` or `kitsune run` with no `tshark` conversion.
- **`*_labels.csv`** — per-packet binary labels compatible directly with `examples/evaluate_metrics.py --labels`.
- **`*_dataset.csv`** — pre-extracted 115-dim NDSS'18 feature tables that can be scored directly with standalone `KitNET(n=115, ...).process_batch(X)`.

```bash
# Rust: end-to-end PCAP / PCAPNG scanning
cargo run --release --example detect_pcap -- mirai.pcap

# Python: NDSS'18 metrics (ROC-AUC, EER, TPR@FPR=0 / 0.001) comparing compat vs. paper
uv run --no-sync examples/evaluate_metrics.py mirai.pcap --attack-start 121621

# Python: evaluate any Kaggle/UCI Kitsune attack using its .pcap/.pcapng and *_labels.csv
uv run --no-sync examples/evaluate_metrics.py \
    "ARP MitM/ARP_MitM_pcap.pcapng" \
    --labels "ARP MitM/ARP_MitM_labels.csv" \
    --modes compat,paper
```

For an interactive walkthrough with plots, open [`examples/quickstart.ipynb`](../examples/quickstart.ipynb).

---

## 8. Mirai Benchmark vs. NDSS 2018 Paper

Running `kitsune-rs` (or the original `ymirsky/Kitsune-py`) on `mirai.pcap` with the standard `fm=5,000, ad=50,000` demo settings and the public UCI `Mirai_labels.csv` (`attack_start = 121,621`) yields `ROC-AUC ≈ 0.942–0.949`, `EER ≈ 0.095–0.106`, and `TPR@FPR=0.001 ≈ 0.882`, whereas NDSS'18 **Fig. 9** (`Kitsune m=10`) reports `ROC-AUC = 0.99919`, `EER = 0.00317`, `TPR@FPR=0 = 0.32237`, and `TPR@FPR=0.001 = 0.997` (`FNR = 0.00329`).

Empirical comparison across raw `mirai.pcap` (where `compat` matches `Kitsune-py` to 5 decimal places) and UCI's own pre-extracted 115-dim `Mirai_dataset.csv` (`max_ae = 10` for all runs) shows why:

| Input / Mode                  | `FM + AD`       | Ground-Truth Label Definition                            |   ROC-AUC   |     EER     |  TPR@FPR=0  | TPR@FPR=0.001 |
| :---------------------------- | :-------------- | :------------------------------------------------------- | :---------: | :---------: | :---------: | :-----------: |
| **NDSS'18 Paper Fig. 9**      | 52.0 min (~85k) | Paper internal per-packet labels                         | **0.99919** | **0.00317** |   0.32237   |   **0.997**   |
| UCI `Mirai_dataset.csv` (115) | `5k + 50k`      | Public `Mirai_labels.csv` (`≥ #121,621`)                 |   0.94816   |   0.09668   |   0.87670   |    0.88178    |
| UCI `Mirai_dataset.csv` (115) | `10k + 75k`     | Public `Mirai_labels.csv` (`≥ #121,621`)                 |   0.94872   |   0.09427   |   0.88124   |    0.88173    |
| `kitsune-rs` `paper` (pcap)   | `5k + 50k`      | Public `Mirai_labels.csv` (`≥ #121,621`)                 |   0.94905   |   0.09526   |   0.80642   |    0.88172    |
| `kitsune-rs` `paper` (pcap)   | `10k + 75k`     | Public `Mirai_labels.csv` (`≥ #121,621`)                 |   0.95145   |   0.08995   |   0.88113   |    0.88146    |
| `kitsune-rs` `compat` (pcap)  | `5k + 50k`      | Public `Mirai_labels.csv` (`≥ #121,621`)                 |   0.94204   |   0.10597   |   0.87272   |    0.88152    |
| **UCI `Mirai_dataset.csv`**   | `10k + 75k`     | Infected host (`src == 192.168.2.110`, `≥ #121,621`)     | **0.99996** | **0.00029** | **0.99966** |  **0.99975**  |
| **`kitsune-rs` `paper`**      | `5k + 50k`      | Infected host (`src == 192.168.2.110`, `≥ #121,621`)     | **0.99995** | **0.00043** |   0.91496   |  **0.99968**  |
| **`kitsune-rs` `paper`**      | `10k + 75k`     | Infected host (`src == 192.168.2.110`, `≥ #121,621`)     | **0.99995** | **0.00030** | **0.99951** |  **0.99972**  |
| **`kitsune-rs` `paper`**      | `10k + 75k`     | Bidirectional (`src/dst == 192.168.2.110`, `≥ #121,621`) | **0.99908** |   0.01603   |   0.97736   |    0.97760    |
| `kitsune-rs` `compat` (pcap)  | `5k + 50k`      | Infected host (`src == 192.168.2.110`, `≥ #121,621`)     |   0.99867   |   0.00132   | **0.00000** |  **0.00000**  |

Three concrete factors account for the gap:

1. **Coarse step-function labeling in public `Mirai_labels.csv` (primary cause)**:
   - The public `Mirai_labels.csv` has a single `0 → 1` transition at packet `#121,621` (`0..=121,620` = `0`; `121,621..=764,136` = `1`).
   - Packet-level inspection of `mirai.pcap` shows that from `#121,621` onward (at `74.31 min`, spanning `44.64 min` and `642,516` packets), only the infected camera **`192.168.2.110`** sends Mirai ARP/Telnet scan traffic (`566,291` packets, **`88.14%`**). The remaining **`76,225` non-attacker-source packets (`11.86%`, `28.46 pkt/s` combined)** consist of **`63,257` (`9.85%`, `23.62 pkt/s`)** ongoing benign background packets from unaffected LAN devices (DNS, cloud keepalives, router traffic — consistent with the pre-attack LAN rate of `27.28 pkt/s`, which also included `192.168.2.110` before infection) plus **`12,968` (`2.02%`)** scan responses (`dst == 192.168.2.110`).
   - Because Kitsune properly scores those benign background packets near zero, labeling every packet from `#121,621` onward as `1` counts all `76,225` non-attacker-source packets (`11.86%`) as attack and turns the benign background into false negatives — capping `TPR@FPR=0.001` at `~0.882` (`FNR ≈ 0.118`) even when scoring UCI's own pre-extracted `Mirai_dataset.csv` directly. Relabeling by the actual infected host immediately brings `kitsune-rs --mode paper` to **`ROC-AUC = 0.99995`** (`0.99908` bidirectional), matching UCI `Mirai_dataset.csv` (`0.99996`) and the NDSS'18 paper (`0.99919`).
2. **Training window length (`55k` demo vs. NDSS'18 Table III's `52.0 min ≈ 85,380` packets)**:
   - `mirai.pcap` spans `118.95 min`, matching Table III's `52.0 min` train + `66.9 min` execute split (`52.0 min` occurs at packet `#85,380`).
   - A benign mDNS burst from `192.168.2.105` (`224.0.0.251:5353`) occurs at packets `#74,148–74,285` (~45 min) — after the `5k + 50k` demo grace period, producing RMSE spikes up to `4.40` and depressing `paper` `TPR@FPR=0` to `0.80642` (time-cut) / `0.91496` (attacker host). Extending training to the paper's `52.0 min` window (e.g. `10k + 75k` or `5k + 80k`) absorbs that normal burst and raises `TPR@FPR=0` to `0.88113` (time-cut) / **`0.99951`** (attacker host).
3. **Unclamped `pcc` false-positive spikes in `compat` / `Kitsune-py`**:
   - In `Kitsune-py` and `--mode compat`, the `max_rmse = 99,328.12` spike (and `173` packets with RMSE `> 5.0`) all occur on benign DNS queries (`192.168.2.115 -> 192.168.2.1:53`) due to unclamped near-zero-variance `pcc`. Under the coarse `#121,621` step label those DNS packets are mislabeled `1`, masking the defect; under true attacker-host labels they become extreme false positives that collapse `compat`'s `TPR@FPR=0.001` to `0.00000`. `--mode paper` clamps `pcc` and scores those exact DNS packets at `0.010–0.060`.
