# kitsune-rs 🦊

**English** | [简体中文](https://github.com/vibschdin/kitsune-rs/blob/main/README_zh.md)

[![CI](https://github.com/vibschdin/kitsune-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/vibschdin/kitsune-rs/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/kitsune-rs.svg)](https://crates.io/crates/kitsune-rs)
[![Docs.rs](https://docs.rs/kitsune-rs/badge.svg)](https://docs.rs/kitsune-rs)
[![PyPI](https://img.shields.io/pypi/v/kitsune-rs.svg)](https://pypi.org/project/kitsune-rs/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vibschdin/kitsune-rs/blob/main/examples/quickstart.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/vibschdin/kitsune-rs/blob/main/LICENSE)

A high-performance, pure-Rust implementation of **[Kitsune](https://github.com/ymirsky/Kitsune-py)** — an online, unsupervised Network Intrusion Detection System (NIDS) based on an ensemble of autoencoders (**AfterImage** + **KitNET**), originally presented at **NDSS 2018**:

> Yisroel Mirsky, Tomer Doitshman, Yuval Elovici, and Asaf Shabtai,
> "Kitsune: An Ensemble of Autoencoders for Online Network Intrusion Detection,"
> in _Proceedings of the 25th Annual Network and Distributed System Security Symposium (NDSS)_, 2018.
> ([DOI: 10.14722/ndss.2018.23204](https://doi.org/10.14722/ndss.2018.23204) · [arXiv:1802.09089](https://arxiv.org/abs/1802.09089))

`kitsune-rs` can be used in three ways:

- **Rust Crate (`kitsune-rs`)**: Embed online network anomaly detection directly into Rust services, network probes, and edge gateways with zero `unsafe` code and zero C library dependencies.
- **Python Package (`kitsune_rs`)**: Built with PyO3 and `rust-numpy` — drop-in compatible with `ymirsky/Kitsune-py`, plus GIL-free batch processing (`process_all()`, `process_batch()`).
- **Standalone CLI (`kitsune`)**: Inspect `.pcap`, `.pcapng`, `.tsv`, or live `stdin` (`-`) captures from the terminal with adaptive thresholding (`--beta`, `--alpha`), model & warm-state persistence (`--save-model` / `--load-model`, `--save-state` / `--load-state`), and feature export to CSV.

---

## Architecture

![Kitsune Architecture](https://raw.githubusercontent.com/vibschdin/kitsune-rs/main/assets/Kitsune_fig.png)

```text
Raw Capture File or Byte Stream (.pcap / .pcapng / .tsv / stdin)
        │  Pure-Rust zero-allocation streaming decoder (IPv4/IPv6, TCP/UDP, ARP, ICMP incl. embedded errors, VLAN, Linux SLL)
        ▼
   AfterImage (NetStat / IncStatDB)
        │  Damped incremental 1D & 2D stream statistics across configurable decay windows (default L = 5: λ ∈ {5, 3, 1, 0.1, 0.01})
        │  ──► 20×L (compat, default 100-dim) or 23×L (paper, default 115-dim) temporal/spatial feature vector + O(1) anti-DoS eviction
        ▼
   CorClust (Feature Mapper)
        │  Online correlation tracking + single-linkage hierarchical clustering (FM grace period)
        ▼
   KitNET (Autoencoder Ensemble + Voting Output Layer)
        │  2-layer ensemble of tied-weight denoising autoencoders (AD grace + optional frozen-weight calibration & contamination guard)
        ▼
   Anomaly Score (RMSE) + Adaptive Thresholding (φ·β & online Log-Normal p-value)
```

---

## Highlights & Comparison with `Kitsune-py`

The reference Python implementation (`ymirsky/Kitsune-py`) relies on external `tshark` (Wireshark) subprocesses or `scapy` for packet parsing and executes incremental statistics and neural-network updates in pure Python. `kitsune-rs` re-implements the entire pipeline in safe Rust:

| Capability             | `ymirsky/Kitsune-py`                                          | `kitsune-rs`                                                                                                            |
| :--------------------- | :------------------------------------------------------------ | :---------------------------------------------------------------------------------------------------------------------- |
| **Core Engine**        | Pure Python + NumPy + SciPy                                   | 100% Safe Rust (arena-indexed, zero-alloc hot path)                                                                     |
| **Packet Parsing**     | Shells out to `tshark` (writes `.tsv` to disk) or `scapy`     | Built-in streaming `.pcap`, `.pcapng`, `.tsv`, & `stdin` (`-`) parser (no `libpcap` or `tshark` needed)                 |
| **Feature Modes**      | `20×L` only (default 100-dim, unguarded `pcc` & `O(deg)` cov) | `compat` (`20×L`, default 100-dim parity), `paper` (strict NDSS'18 `23×L`, default 115-dim, clamped `pcc`, true `O(1)`) |
| **Throughput**         | ~647 – 2,762 pkt/s (on pre-parsed TSV)                        | **28.3k – 272.8k pkt/s** directly from raw `.pcap` (`paper` processes all 764k Mirai packets in **2.8–3.2 s**)          |
| **Thresholding**       | External offline SciPy script (`example.py`)                  | Built-in converged `φ·β`, online `LogNormalCalibrator` (`p-value`/`alpha`), & `--cal-grace` calibration                 |
| **Hardening (Sec VI)** | Unbounded memory (`cleanOutOldRecords` broken)                | Hard `--max-entries` cap + `O(1)` clock eviction (`--evict-on-full`) & contamination guard (`--train-threshold`)        |
| **State Persistence**  | Not supported                                                 | JSON model (`--save-model`) & full warm-restart state (`--save-state` = `KitNET` + `NetStat`)                           |
| **Concurrency**        | Single-threaded Python GIL                                    | `Send + Sync`, GIL-detached batch execution & `&self` concurrent scoring                                                |
| **Python API**         | Original API                                                  | Drop-in `Kitsune`, `KitNET`, `FE`, `netStat` aliases + zero-copy NumPy batch APIs                                       |

---

## Benchmarks & Numerical Parity

Measured on **12th Gen Intel Core i5-1240P** (Linux, Rust `1.100.1 --release`), with **both** `Kitsune-py` and `kitsune-rs` Python bindings running on the **exact same Python `3.12.9` + NumPy `1.26.4` runtime** (plus standalone native `kitsune` CLI reported separately), on the NDSS'18 **Mirai Botnet** dataset (`mirai.pcap`, **764,137 packets**, 62.9 MB; default 5 λ windows, `max_ae = 10`):

![kitsune-rs vs. Kitsune-py Performance & Memory Benchmark](https://raw.githubusercontent.com/vibschdin/kitsune-rs/main/assets/benchmark_comparison.png)

### Full Mirai Summary & NDSS'18 Detection Quality (709,136 Execution Packets, Attack Onset `#121,621`)⁵

| Engine / Mode                   |    Time (Py / CLI)    | Peak RSS (Py / CLI)  |   ROC-AUC   |     EER     |   TPR@FPR=0 / 0.001   |
| :------------------------------ | :-------------------: | :------------------: | :---------: | :---------: | :-------------------: |
| `Kitsune-py` (`.tsv`, 100-dim)¹ |    1,181.07 s / —     |     417.2 MB / —     |   0.94204   |   0.10598   |   0.87272 / 0.88152   |
| `kitsune-rs` `compat` (100-dim) | **25.10 s** / 26.99 s | 136.6 / **89.3 MB**  |   0.94204   |   0.10597   |   0.87272 / 0.88152   |
| `kitsune-rs` `compat` + cap⁴    | **14.49 s** / 15.69 s |  69.6 / **23.3 MB**  |   0.94193   |   0.10603   | **0.88115** / 0.88143 |
| `kitsune-rs` `paper` (115-dim)  |  **2.85 s** / 3.23 s  | 152.6 / **108.7 MB** | **0.94905** |   0.09526   |   0.80642 / 0.88172   |
| `kitsune-rs` `paper` + cap⁴     |  3.14 s / **2.80 s**  |  66.3 / **20.8 MB**  |   0.94900   | **0.09467** | 0.80642 / **0.88189** |

<details>
<summary>Expand multi-scale raw throughput, peak RSS & numerical parity breakdown (10k / 100k / 150k / 764k)</summary>

| Workload (`compat` vs. `Kitsune-py`)   |   Throughput (Py / CLI)   | Speedup (Py / CLI) | Peak RSS (`py` → `rs` / CLI) | Numerical Parity Summary                                                           |
| :------------------------------------- | :-----------------------: | :----------------: | :--------------------------: | :--------------------------------------------------------------------------------- |
| **10,000 pkts** (`fm=500, ad=1500`)    | **206.2k** / 200.7k pkt/s | **73.9×** / 72.7×  |  167.4 → 47.7 / **17.0 MB**  | Exact 14/14 clusters; `r = 0.999999999998`; isolated `KitNET` MAE `4.58e-17`²      |
| **100,000 pkts** (`fm=5000, ad=50000`) |  **51.7k** / 49.3k pkt/s  | **56.5×** / 53.9×  |  282.0 → 88.3 / **48.6 MB**  | Exact 16/16 clusters; `mean_rmse` `0.014678` vs `0.014677`; med abs diff `2.31e-6` |
| **150,000 pkts** (`fm=5000, ad=50000`) |  **40.2k** / 38.8k pkt/s  | **52.0×** / 50.2×  | 314.9 → 105.1 / **62.9 MB**  | Exact 16/16 clusters; `AUC` `0.92198` vs `0.92198`; `r = 0.9999999996`             |
| **764,137 pkts** (`fm=5000, ad=50000`) |  **30.4k** / 28.3k pkt/s  | **47.1×** / 43.8×  | 417.2 → 136.6 / **89.3 MB**  | Exact 16/16 clusters; `max_rmse` `99,328.12` exact match; `r = 0.99999999999999`³  |

> Attack-Window Max RMSE: `99,328.12` for both `Kitsune-py` and `compat`, `15.53` for `compat` + cap, and `7.24` for both `paper` and `paper` + cap (clamped near-zero-variance `pcc`).

</details>

- ¹ `Kitsune-py` timings exclude `tshark` PCAP-to-TSV conversion (**7.71 s**, **288.0 MB** peak RSS, 97.9 MB `.tsv` output; falling back to `scapy` takes hours). `kitsune-rs` reads raw `.pcap` directly (`paper` finishes the entire NIDS pipeline **up to 2.75× faster than `tshark` alone**, `2.80 s` vs. `7.71 s`); `kitsune-rs` Py API timings report `process_all()` median wall time (2–3 runs) and single-run `VmHWM` peak RSS (Python 3.12 + NumPy 1.26.4 baseline import alone is `42.2 MB`, explaining the ~45 MB delta vs. native CLI).
- ² Numerical parity (`compat`): exact 16/16 cluster membership on the full 764k run, `mean_rmse` `15.43033` vs `15.43025`, median rel diff `7.27e-6`, Pearson `r = 0.99999999999999`. Across all 1,000,000 feature values in the 10k run, **96.25%** are bit-exact (`0.0`) and **99.9975%** match within `1e-9` (max non-PCC diff `2.91e-11`; only 25 degenerate near-zero-variance `pcc` entries diverge — guarded in `--mode paper`); isolated `KitNET` RMSE mean abs diff is `4.58e-17` (max `2.27e-13`).
- ³ Zero packet decode mismatches across all 764,137 frames: running `kitsune-rs` on raw `mirai.pcap` vs. `tshark`-generated `mirai.pcap.tsv` produces `0.0` RMSE difference on every packet (`nonzero = 0`).
- ⁴ Anti-DoS cap uses `--max-entries 100000 --cleanup-interval 50000 --evict-on-full`. Microbenchmarks (`cargo bench`): `NetStat` **1.33M – 1.51M ops/s** (`662–754 ns/op`), `KitNET` AD train **42.5k ops/s**, `KitNET` execute/score **118.5k ops/s**.
- ⁵ **Why these Mirai metrics differ from NDSS'18 Fig. 9 (`AUC = 0.99919`, `EER = 0.00317`, `TPR@FPR=0.001 = 0.997`)**: The table uses the official UCI `Mirai_labels.csv` step cut (`0` before `#121,621`, `1` from `#121,621` onward), which marks all `76,225` (`11.86%`) non-attacker-source packets during the attack window (`63,257` benign background packets from unaffected LAN devices plus `12,968` scan responses) as malicious — capping `TPR@FPR=0.001` around `0.882` even on UCI's own pre-extracted `Mirai_dataset.csv` (`AUC = 0.94816`). When evaluated against the actual infected host (`src == 192.168.2.110`, `≥ #121,621`), `kitsune-rs --mode paper` reaches **`ROC-AUC = 0.99995`**, **`EER = 0.00030`**, and **`TPR@FPR=0.001 = 0.99972`** (matching the paper's 52 min training window, e.g. `10k+75k`). See [Mirai Benchmark vs. NDSS 2018 Paper](https://github.com/vibschdin/kitsune-rs/blob/main/docs/guide.md#8-mirai-benchmark-vs-ndss-2018-paper) for the full breakdown.

---

## Installation

### Python (`PyPI`)

```bash
uv add kitsune-rs
# or with pip:
pip install kitsune-rs
```

### Rust Library (`crates.io`)

```bash
cargo add kitsune-rs

# Library-only (without CLI dependencies):
cargo add kitsune-rs --no-default-features --features serde
```

### Command-Line Tool

Prebuilt zero-dependency native binaries for Linux (`x86_64` / `aarch64` static `musl`), macOS (`x86_64` / `aarch64`), and Windows (`x86_64` / `aarch64`) are available on [GitHub Releases](https://github.com/vibschdin/kitsune-rs/releases), complete with `SHA256SUMS.txt` and, starting with `v0.2.0`, GitHub SLSA build provenance attestations (verifiable via `gh attestation verify <archive> --owner vibschdin`).

```bash
# Install prebuilt native binary via cargo-binstall (no local compilation)
cargo binstall kitsune-rs

# Run ephemerally with uvx (prebuilt wheel, no Rust toolchain required)
uvx --from kitsune-rs kitsune run mirai.pcap

# Install globally with uv (prebuilt wheel)
uv tool install kitsune-rs

# Or build & install the native Rust binary from crates.io
cargo install kitsune-rs
```

---

## Quick Start

### Sample & NDSS'18 Datasets

All examples below use the official **Mirai Botnet** capture bundled with `ymirsky/Kitsune-py` (`764,137` packets, `62.9 MB` uncompressed; attack onset at 0-based packet index `#121,621`):

```bash
curl -LO https://github.com/ymirsky/Kitsune-py/raw/master/mirai.zip && unzip mirai.zip
```

The complete suite of 9 labeled NDSS'18 Kitsune attack datasets (original `.pcap` captures, extracted features, and per-packet labels) is available on the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/516/kitsune+network+attack+dataset) and [Kaggle](https://www.kaggle.com/datasets/ymirsky/network-attack-dataset-kitsune).

> **Grace periods & key parameters:** Kitsune is unsupervised and must be trained on **normal (benign) traffic** during the initial grace periods (`fm_grace_period` learns the feature clusters; `ad_grace_period` trains the autoencoder ensemble). During these periods `process()` / `proc_next_packet()` returns `0.0`; matching `Kitsune-py`'s `n_trained <= FM + AD` boundary, execution scores begin at 0-based packet index `fm_grace + ad_grace + 1` (`55,001` in the examples below; 1-based `packet_index = 55002` in CLI CSV/alerts). Keeping `max_autoencoder_size` (`m`, default `10`) modest sharply cuts each member autoencoder's quadratic `O(m²)` cost with a modest trade-off in detection accuracy (setting `m` too small, however, enlarges the output voting autoencoder).

### 1. Python Usage

> Try it interactively in your browser (Mirai 764k packets end-to-end, NDSS'18 metrics & plots): [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vibschdin/kitsune-rs/blob/main/examples/quickstart.ipynb)

#### High-Performance Batch Mode (Recommended)

`process_all()` runs packet decoding, AfterImage feature extraction, and KitNET training/scoring in native Rust with the Python GIL released, returning a 1D `numpy.ndarray` (`float64`):

```python
import numpy as np
from kitsune_rs import KitNET, Kitsune

k = Kitsune(
    "mirai.pcap",  # .pcap, .pcapng, or .tsv (no tshark/scapy required)
    limit=None,  # None, int, or np.inf
    max_autoencoder_size=10,
    fm_grace_period=5_000,
    ad_grace_period=50_000,
    mode="paper",  # "compat" (default, 100-dim) or "paper" (NDSS'18 115-dim, fastest)
)

rmses = k.process_all()  # 1D numpy.ndarray of float64 RMSE scores
exec_scores = rmses[55_001:]  # skip fm_grace + ad_grace + 1 grace-period packets
# Online log-normal cutoff (or k.threshold_phi(1.0))
cutoff = k.threshold_for_alpha(0.001)
cutoff_str = f"{cutoff:.4f}" if cutoff is not None else "n/a"
print(
    f"Processed {len(rmses):,} packets | max RMSE = {np.max(exec_scores):.4f} | "
    f"cutoff(α=1e-3) = {cutoff_str}"
)

# Persist trained weights only vs. full warm-restart state (KitNET + NetStat)
k.save_model("kitnet_mirai.json")
k.save_state("kitsune_state.json")

# Reload on a subsequent capture:
# - model-only (cold-starts NetStat statistics):
k_cold = Kitsune("next.pcap", mode="paper", model=KitNET.load("kitnet_mirai.json"))
# - warm state (restores both KitNET and live NetStat tables to avoid cold-start false positives):
k_warm = Kitsune.from_state("next.pcap", "kitsune_state.json")
```

#### Drop-in `Kitsune-py` Compatibility Mode

Scripts written for `ymirsky/Kitsune-py` run directly by changing the import:

```python
import numpy as np
from kitsune_rs import Kitsune  # replaces: from Kitsune import Kitsune

K = Kitsune("mirai.pcap", np.inf, 10, FM_grace_period=5000, AD_grace_period=50000)

RMSEs = []
while True:
    rmse = K.proc_next_packet()
    if rmse == -1:
        break
    RMSEs.append(rmse)
```

#### Standalone `KitNET` on Tabular / Custom NumPy Streams

`KitNET` can also be used independently on arbitrary _n_-dimensional numerical streams:

```python
import numpy as np
from kitsune_rs import KitNET

detector = KitNET(
    n=100,
    max_autoencoder_size=10,
    fm_grace_period=1_000,
    ad_grace_period=5_000,
)

# Zero-copy 2D NumPy batch processing (GIL released)
X_stream = np.random.normal(0.0, 1.0, size=(10_000, 100)).astype(np.float64)
scores = detector.process_batch(X_stream)

# Single-instance online scoring
single_score = detector.execute(X_stream[-1])
```

---

### 2. Rust Usage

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
        feature_mode: AfterImageMode::Paper, // or AfterImageMode::Compat (default)
        ..Default::default()
    };

    let mut kitsune = Kitsune::from_path("mirai.pcap", config)?;

    while let Some(rmse) = kitsune.proc_next_packet()? {
        if kitsune.anom_detector().is_anomaly_phi(rmse, 1.5) {
            let pkt = kitsune.feature_extractor().last_packet();
            println!(
                "[ALERT] pkt #{}: {}:{} -> {}:{} | RMSE = {rmse:.6}",
                kitsune.packets_processed(),
                pkt.src_ip,
                pkt.src_proto,
                pkt.dst_ip,
                pkt.dst_proto
            );
        }
    }

    // Save weights only (`KitNET::to_json`) or a full warm-restart snapshot (`KitNET` + `NetStat`)
    std::fs::write("kitnet_model.json", kitsune.anom_detector().to_json()?)?;
    std::fs::write("kitsune_state.json", kitsune.snapshot().to_json()?)?;

    // Resume on a new capture without cold-start false positives:
    let snap = KitsuneSnapshot::from_json(&std::fs::read_to_string("kitsune_state.json")?)?;
    let mut resumed = Kitsune::from_path_with_snapshot("next.pcap", snap, None)?;
    let _next_scores = resumed.process_all()?;
    Ok(())
}
```

> **Model vs. Warm State:** `save_model` / `KitNET::to_json` saves only the trained autoencoder weights (AfterImage `NetStat` starts empty on reload), whereas `save_state` / `KitsuneSnapshot` persists both `KitNET` and live `NetStat` stream tables for seamless warm restarts across split captures or gateway restarts.

---

### 3. Command-Line Interface (`kitsune`)

```bash
# Run online anomaly detection in strict NDSS'18 paper mode (115-dim with default 5 λ) with frozen-weight calibration,
# adaptive log-normal alerting (α = 0.001, JSONL), hard anti-DoS entry cap, and warm-state export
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

# Stream live traffic from tcpdump via stdin ('-') resuming a warm KitNET + NetStat snapshot
tcpdump -i eth0 -w - -U | kitsune run - --load-state kitsune_state.json --beta 1.5 --alert-format jsonl

# Extract AfterImage feature vectors to CSV (default 5 λ: 100-dim in `compat`, 115-dim in `paper`; customizable via `--lambdas`)
kitsune extract mirai.pcap --mode paper --limit 10000 --output features.csv
```

> **Feature mode recommendation:** Use `--mode compat` (default; `20×L` features, 100-dim with the default 5 λ) for exact 1:1 numerical parity with `Kitsune-py`; use `--mode paper` (`23×L` features, 115-dim with the default 5 λ) for the strict NDSS'18 formulation, clamped `pcc`, and highest throughput under scan/flood workloads. For `--mode paper`, prefer direct `.pcap`/`.pcapng` input over legacy 19-column `tshark` `.tsv` exports (which omit `icmpv6.type` for ICMPv6 error packets). When installed via Python, the identical CLI is also invocable via `python -m kitsune_rs`; run `kitsune run --help` or `kitsune extract --help` for all flags.

---

## Documentation & Examples

- **[User & Reference Guide (`docs/guide.md`)](https://github.com/vibschdin/kitsune-rs/blob/main/docs/guide.md)**: Deep-dive reference covering `compat` vs. `paper` feature groups, adaptive thresholding (`φ·β` & online `LogNormalCalibrator`), contamination-guarded training, anti-DoS eviction tuning, `Kitsune-py` migration & compatibility notes, CLI CSV/JSONL schemas, supported protocols, and Rust Cargo feature flags.
- **[`examples/quickstart.ipynb`](https://github.com/vibschdin/kitsune-rs/blob/main/examples/quickstart.ipynb)**: End-to-end Mirai notebook with NDSS'18 metrics and plots (runnable in Google Colab).
- **[`examples/evaluate_metrics.py`](https://github.com/vibschdin/kitsune-rs/blob/main/examples/evaluate_metrics.py)**: NumPy-only script computing NDSS'18 `ROC-AUC`, `EER`, `TPR@FPR=0`, and `TPR@FPR=0.001` across feature modes (`uv run --no-sync examples/evaluate_metrics.py mirai.pcap --attack-start 121621`).
- **[`examples/detect_pcap.rs`](https://github.com/vibschdin/kitsune-rs/blob/main/examples/detect_pcap.rs)**: Minimal Rust capture-scanning example (`cargo run --release --example detect_pcap -- mirai.pcap`).

---

## Development & Building from Source

Prerequisites: Rust `1.85+` and (for Python bindings) Python `3.11+` with [`uv`](https://docs.astral.sh/uv/).

```bash
# Run Rust unit, integration, and doc tests
cargo test

# Run Rust formatting, Clippy lints, and Rustdoc checks
cargo fmt --all -- --check
cargo clippy --all-targets --features cli,serde,python -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --features cli,serde

# Run the built-in Rust throughput benchmark suite
cargo bench

# Build optimized CLI binary
cargo build --release

# Build Python extension in-place and run pytest + ruff + ty using uv
uv sync --no-install-project
uv run --no-sync maturin develop --release
uv run --no-sync pytest
uv run --no-sync ruff check && uv run --no-sync ruff format --check
uv run --no-sync ty check
```

---

## Citation

If you use Kitsune, AfterImage, or KitNET in academic research, please cite the original NDSS'18 paper:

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

## License

Released under the [MIT License](https://github.com/vibschdin/kitsune-rs/blob/main/LICENSE). Includes attribution to the original Kitsune/KitNET implementation by Yisroel Mirsky (2017–2018).
