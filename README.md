# kitsune-rs 🦊

**English** | [简体中文](https://github.com/vibschdin/kitsune-rs/blob/main/README_zh.md)

[![CI](https://github.com/vibschdin/kitsune-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/vibschdin/kitsune-rs/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/kitsune-rs.svg)](https://crates.io/crates/kitsune-rs)
[![Docs.rs](https://docs.rs/kitsune-rs/badge.svg)](https://docs.rs/kitsune-rs)
[![PyPI](https://img.shields.io/pypi/v/kitsune-rs.svg)](https://pypi.org/project/kitsune-rs/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/vibschdin/kitsune-rs/blob/main/LICENSE)

A high-performance, pure-Rust implementation of **[Kitsune](https://github.com/ymirsky/Kitsune-py)** — an online, unsupervised Network Intrusion Detection System (NIDS) based on an ensemble of autoencoders (**AfterImage** + **KitNET**), originally presented at **NDSS 2018**:

> Yisroel Mirsky, Tomer Doitshman, Yuval Elovici, and Asaf Shabtai,
> _"Kitsune: An Ensemble of Autoencoders for Online Network Intrusion Detection"_,
> Network and Distributed System Security Symposium (NDSS'18).

`kitsune-rs` can be used in three ways:

- **Rust Crate (`kitsune-rs`)**: Embed online network anomaly detection directly into Rust services, network probes, and edge gateways with zero `unsafe` code and zero C library dependencies.
- **Python Package (`kitsune_rs`)**: Built with PyO3 and `rust-numpy` — drop-in compatible with `ymirsky/Kitsune-py`, plus GIL-free batch processing (`process_all()`, `process_batch()`).
- **Standalone CLI (`kitsune`)**: Inspect `.pcap`, `.pcapng`, `.tsv`, or live `stdin` (`-`) captures from the terminal with adaptive thresholding (`--beta`, `--alpha`), model persistence (`--save-model` / `--load-model`), and feature export to CSV.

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
| **Throughput**         | ~647 – 2,762 pkt/s (on pre-parsed TSV)                        | **28.3k – 273k pkt/s** directly from raw `.pcap` (`paper` processes all 764k Mirai packets in **2.8–3.2 s**)            |
| **Thresholding**       | External offline SciPy script (`example.py`)                  | Built-in converged `φ·β`, online `LogNormalCalibrator` (`p-value`/`alpha`), & `--cal-grace` calibration                 |
| **Hardening (Sec VI)** | Unbounded memory (`cleanOutOldRecords` broken)                | Hard `--max-entries` cap + `O(1)` clock eviction (`--evict-on-full`) & contamination guard (`--train-threshold`)        |
| **State Persistence**  | Not supported                                                 | JSON model (`--save-model`) & full warm-restart state (`--save-state` = `KitNET` + `NetStat`)                           |
| **Concurrency**        | Single-threaded Python GIL                                    | `Send + Sync`, GIL-detached batch execution & `&self` concurrent scoring                                                |
| **Python API**         | Original API                                                  | Drop-in `Kitsune`, `KitNET`, `FE`, `netStat` aliases + zero-copy NumPy batch APIs                                       |

---

## Benchmarks & Numerical Parity

Measured on **12th Gen Intel Core i5-1240P** (Linux, Rust `1.100.1 --release`), with **both** `Kitsune-py` and `kitsune-rs` Python bindings running on the **exact same Python `3.12.9` + NumPy `1.26.4` runtime** (plus standalone native `kitsune` CLI reported separately), on the NDSS'18 **Mirai Botnet** dataset (`mirai.pcap`, **764,137 packets**, 62.9 MB; default 5 λ windows, `max_ae = 10`):

### End-to-End Throughput, Peak Memory & Numerical Parity

| Workload                                                 | `Kitsune-py` (`.tsv`, Py 3.12)¹  | `kitsune-rs` Py API (`.pcap`, Py 3.12) |  `kitsune` CLI (`.pcap`)   | Speedup (Py / CLI) | Peak RSS (Py 3.12: `py` → `rs` / CLI) | Numerical Parity (`compat` vs. `Kitsune-py`)                                                                                                       |
| :------------------------------------------------------- | :------------------------------: | :------------------------------------: | :------------------------: | :----------------: | :-----------------------------------: | :------------------------------------------------------------------------------------------------------------------------------------------------- |
| **10,000 packets** (`fm=500, ad=1500`)                   |      3.620 s (2,762 pkt/s)       |      **0.049 s (206,170 pkt/s)**       |  0.050 s (200,694 pkt/s)   | **73.9×** / 72.7×  |     167.4 → 47.7 MB / **17.0 MB**     | Exact 14 clusters; `mean_rmse` `0.251586` vs `0.251579`, Pearson `r = 0.999999999998`; isolated `KitNET` mean abs diff `4.58e-17`²                 |
| **100,000 packets** (`fm=5000, ad=50000`)                |       109.20 s (916 pkt/s)       |       **1.934 s (51,713 pkt/s)**       |   2.027 s (49,344 pkt/s)   | **56.5×** / 53.9×  |     282.0 → 88.3 MB / **48.6 MB**     | Exact 16 clusters; `mean_rmse` `0.014678` vs `0.014677`, `max_rmse` `0.97667` vs `0.97660`, median abs diff `2.31e-6`                              |
| **150,000 packets** (`fm=5000, ad=50000`)                |       193.95 s (773 pkt/s)       |       **3.729 s (40,223 pkt/s)**       |   3.865 s (38,806 pkt/s)   | **52.0×** / 50.2×  |    314.9 → 105.1 MB / **62.9 MB**     | Exact 16 clusters; `mean_rmse` `2.05046` vs `2.05043`, `AUC` `0.92198` vs `0.92198`, Pearson `r = 0.9999999996`                                    |
| **Full 764,137 packets** (`compat`, `fm=5000, ad=50000`) | 1,181.07 s / 19m 41s (647 pkt/s) |       **25.10 s (30,445 pkt/s)**       |   26.99 s (28,310 pkt/s)   | **47.1×** / 43.8×  |    417.2 → 136.6 MB / **89.3 MB**     | Exact 16 clusters; `mean_rmse` `15.43033` vs `15.43025`, `max_rmse` `99,328.12` vs `99,328.12`, median rel diff `7.27e-6`, `r = 0.99999999999999`³ |
| **Full 764,137 packets** (`compat` + anti-DoS cap⁴)      |                —                 |       **14.49 s (52,754 pkt/s)**       |   15.69 s (48,692 pkt/s)   | **81.5×** / 75.3×  |         69.6 MB / **23.3 MB**         | Bounded `--max-entries 100000 --evict-on-full` (**6.0×** Py / **17.9×** CLI lower RAM); `AUC` `0.94193`, `TPR@FPR=0` `0.88115`                     |
| **Full 764,137 packets** (`paper`, `fm=5000, ad=50000`)  |   — (not implemented in `py`)    |       **2.85 s (267,704 pkt/s)**       |   3.23 s (236,535 pkt/s)   |  **414×** / 366×   |        152.6 MB / **108.7 MB**        | Strict NDSS'18 115-dim (`MI, H, HH, HH_jit, HpHp`), true `O(1)` directional channels; faster than `tshark` PCAP→TSV alone (`7.71 s`)               |
| **Full 764,137 packets** (`paper` + anti-DoS cap⁴)       |   — (not implemented in `py`)    |         3.14 s (243,225 pkt/s)         | **2.80 s (272,795 pkt/s)** |  376× / **422×**   |         66.3 MB / **20.8 MB**         | **6.3×** Py / **20.0×** CLI lower RAM than `Kitsune-py`, **2.75×** faster than `tshark` alone; `AUC` `0.94900`, `EER` `0.09467`                    |

### Full-Dataset NDSS'18 Detection Quality (`mirai.pcap`, 709,136 Execution Packets, Attack Onset `#121,621`)

| Engine / Mode                                | Py 3.12 API (Time / Peak RSS) | Native CLI (Time / Peak RSS) | ROC-AUC |   EER   | TPR@FPR=0 | TPR@FPR=0.001 | Attack Max RMSE |
| :------------------------------------------- | :---------------------------: | :--------------------------: | :-----: | :-----: | :-------: | :-----------: | :-------------: |
| `Kitsune-py` (pre-parsed `.tsv`, 100-dim)    |     1,181.07 s / 417.2 MB     |              —               | 0.94204 | 0.10598 |  0.87272  |    0.88152    |    99,328.12    |
| `kitsune-rs` `compat` (raw `.pcap`, 100-dim) |      25.10 s / 136.6 MB       |      26.99 s / 89.3 MB       | 0.94204 | 0.10597 |  0.87272  |    0.88152    |    99,328.12    |
| `kitsune-rs` `compat` + anti-DoS cap⁴        |       14.49 s / 69.6 MB       |      15.69 s / 23.3 MB       | 0.94193 | 0.10603 |  0.88115  |    0.88143    |      15.53      |
| `kitsune-rs` `paper` (raw `.pcap`, 115-dim)  |       2.85 s / 152.6 MB       |      3.23 s / 108.7 MB       | 0.94905 | 0.09526 |  0.80642  |    0.88172    |      7.24       |
| `kitsune-rs` `paper` + anti-DoS cap⁴         |       3.14 s / 66.3 MB        |       2.80 s / 20.8 MB       | 0.94900 | 0.09467 |  0.80642  |    0.88189    |      7.24       |

- ¹ `Kitsune-py` timings exclude `tshark` PCAP-to-TSV conversion (**7.71 s**, **288.0 MB** peak RSS, 97.9 MB `.tsv` output; falling back to `scapy` takes hours). `kitsune-rs` reads raw `.pcap` directly; `kitsune-rs` Py API timings report `process_all()` median wall time (2–3 runs) and single-run `VmHWM` peak RSS (Python 3.12 + NumPy 1.26.4 baseline import alone is `42.2 MB`, explaining the ~45 MB delta vs. native CLI).
- ² Across all 1,000,000 feature values in the 10k run, **96.25%** are bit-exact (`0.0`), median abs diff is `0.0`, p99.9 abs diff is `3.64e-12`, all 900,000 non-PCC values have max abs diff `2.91e-11`, and **99.9975%** match within `1e-9` (only 25 degenerate near-zero-variance `pcc` entries diverge due to `CF2/w - μ²` floating-point cancellation — guarded in `--mode paper`). Feeding identical features into `KitNET` yields exact cluster membership and RMSE mean abs diff `4.58e-17` (max `2.27e-13`).
- ³ Zero packet decode mismatches across all 764,137 frames: running `kitsune-rs` on raw `mirai.pcap` vs. `tshark`-generated `mirai.pcap.tsv` produces `0.0` RMSE difference on every packet (`nonzero = 0`).
- ⁴ Anti-DoS cap uses `--max-entries 100000 --cleanup-interval 50000 --evict-on-full`. Microbenchmarks (`cargo bench`): `NetStat` **1.33M – 1.51M ops/s** (`662–754 ns/op`), `KitNET` AD train **42.5k ops/s**, `KitNET` execute/score **118.5k ops/s**.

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

Prebuilt zero-dependency native binaries for Linux (`x86_64` / `aarch64` static `musl`), macOS (`x86_64` / `aarch64`), and Windows (`x86_64` / `aarch64`) are available on [GitHub Releases](https://github.com/vibschdin/kitsune-rs/releases), complete with `SHA256SUMS.txt` and GitHub SLSA build provenance attestations (verifiable via `gh attestation verify <archive> --owner vibschdin`).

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

### 1. Python Usage

#### High-Performance Batch Mode (Recommended)

`process_all()` runs packet decoding, AfterImage feature extraction, and KitNET training/scoring in native Rust with the Python GIL released, returning a 1D `numpy.ndarray` (`float64`):

```python
import numpy as np
from kitsune_rs import Kitsune

k = Kitsune(
    "mirai.pcap",  # .pcap, .pcapng, or .tsv (no tshark/scapy required)
    limit=None,  # None, int, or np.inf
    max_autoencoder_size=10,
    fm_grace_period=5_000,
    ad_grace_period=50_000,
)

rmses = k.process_all()  # 1D numpy.ndarray of float64 RMSE scores
exec_scores = rmses[55_001:]  # skip fm_grace + ad_grace + 1 grace-period packets
print(f"Processed {len(rmses):,} packets | max RMSE = {np.max(exec_scores):.4f}")

# Persist and reload a trained KitNET anomaly detector
k.anom_detector.save("kitnet_mirai.json")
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
use kitsune_rs::{Kitsune, KitsuneConfig};

fn main() -> kitsune_rs::Result<()> {
    let config = KitsuneConfig {
        limit: None,
        max_autoencoder_size: 10,
        fm_grace_period: Some(5_000),
        ad_grace_period: 50_000,
        learning_rate: 0.1,
        hidden_ratio: 0.75,
        ..Default::default()
    };

    let mut kitsune = Kitsune::from_path("mirai.pcap", config)?;

    while let Some((pkt_idx, rmse, pkt)) = kitsune.proc_next_packet_with_meta()? {
        if rmse >= 1.0 {
            println!(
                "[ALERT] pkt #{pkt_idx}: {}:{} -> {}:{} | RMSE = {rmse:.6}",
                pkt.src_ip, pkt.src_proto, pkt.dst_ip, pkt.dst_proto
            );
        }
    }

    // Serialize trained KitNET model to JSON (`serde` feature, enabled by default)
    let model_json = kitsune.anom_detector().to_json()?;
    std::fs::write("kitnet_model.json", model_json)?;
    Ok(())
}
```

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

> **Feature mode recommendation:** Use `--mode compat` (default; `20×L` features, 100-dim with the default 5 λ) for exact 1:1 numerical parity with `Kitsune-py`; use `--mode paper` (`23×L` features, 115-dim with the default 5 λ) for the strict NDSS'18 formulation, clamped `pcc`, and highest throughput under scan/flood workloads. For `--mode paper`, prefer direct `.pcap`/`.pcapng` input over legacy 19-column `tshark` `.tsv` exports (which omit `icmpv6.type` for ICMPv6 error packets).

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
uv run --no-sync ruff check . && uv run --no-sync ruff format --check .
uv run --no-sync ty check
```

---

## Citation

If you use Kitsune, AfterImage, or KitNET in academic research, please cite the original NDSS'18 paper:

```bibtex
@inproceedings{mirsky2018kitsune,
  title={Kitsune: An Ensemble of Autoencoders for Online Network Intrusion Detection},
  author={Mirsky, Yisroel and Doitshman, Tomer and Elovici, Yuval and Shabtai, Asaf},
  booktitle={Network and Distributed System Security Symposium (NDSS)},
  year={2018}
}
```

## License

Released under the [MIT License](https://github.com/vibschdin/kitsune-rs/blob/main/LICENSE). Includes attribution to the original Kitsune/KitNET implementation by Yisroel Mirsky (2017–2018).
