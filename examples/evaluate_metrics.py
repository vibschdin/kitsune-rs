"""Evaluate Kitsune detection performance using the NDSS'18 Paper Fig. 9 metrics.

Computes:
  - ROC-AUC (Area Under ROC Curve)
  - EER (Equal Error Rate, where FPR == FNR)
  - TPR / FNR at FPR = 0
  - TPR / FNR at FPR = 0.001

Usage examples:
  # Prerequisite (from a fresh source checkout):
  uv sync --no-install-project
  uv run --no-sync maturin develop --release

  # Using an explicit attack onset packet index (0-based):
  uv run --no-sync examples/evaluate_metrics.py mirai.pcap \\
      --attack-start 121621 --fm-grace 5000 --ad-grace 50000

  # Using a per-packet binary label file (one 0/1 per line or single-column CSV):
  uv run --no-sync examples/evaluate_metrics.py dataset.pcap \\
      --labels labels.csv --fm-grace 5000 --ad-grace 50000
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from kitsune_rs import Kitsune


def compute_ndss18_metrics(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Compute exact ROC-AUC, EER, TPR@FPR=0, and TPR@FPR=0.001 using NumPy only."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int8)
    if scores.shape != labels.shape:
        raise ValueError(
            f"Shape mismatch: scores={scores.shape}, labels={labels.shape}"
        )

    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError(
            "Evaluation window must contain both benign "
            f"(n_neg={n_neg}) and attack (n_pos={n_pos}) packets"
        )

    # Sort descending by anomaly score (tie-safe ROC curve via distinct thresholds)
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]

    distinct_idx = np.where(np.diff(sorted_scores) != 0)[0]
    threshold_idx = np.r_[distinct_idx, sorted_labels.size - 1]

    tps = np.cumsum(sorted_labels)[threshold_idx].astype(np.float64)
    fps = (1 + threshold_idx - tps).astype(np.float64)

    tpr = np.r_[0.0, tps / n_pos]
    fpr = np.r_[0.0, fps / n_neg]
    fnr = 1.0 - tpr

    # ROC-AUC via trapezoidal rule
    auc = (
        float(np.trapezoid(tpr, fpr))
        if hasattr(np, "trapezoid")
        else float(np.trapz(tpr, fpr))
    )

    # Equal Error Rate (intersection of FPR and FNR)
    idx_eer = int(np.argmin(np.abs(fpr - fnr)))
    eer = float(0.5 * (fpr[idx_eer] + fnr[idx_eer]))

    # Maximum TPR with FPR == 0 and FPR <= 0.001
    tpr_at_fpr0 = float(np.max(tpr[fpr == 0.0]))
    tpr_at_fpr001 = float(np.max(tpr[fpr <= 0.001]))

    return {
        "auc": auc,
        "eer": eer,
        "tpr_fpr0": tpr_at_fpr0,
        "fnr_fpr0": 1.0 - tpr_at_fpr0,
        "tpr_fpr001": tpr_at_fpr001,
        "fnr_fpr001": 1.0 - tpr_at_fpr001,
        "n_benign": float(n_neg),
        "n_attack": float(n_pos),
    }


def load_labels(path: Path, expected_len: int) -> np.ndarray:
    """Load per-packet binary (0/1) labels from a text or CSV file."""
    vals: list[int] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            token = s.split(",")[-1].strip()
            if token in ("0", "1", "0.0", "1.0"):
                vals.append(int(float(token)))
    arr = np.asarray(vals[:expected_len], dtype=np.int8)
    if arr.size < expected_len:
        raise ValueError(
            f"Label file '{path}' has {arr.size} labels, "
            f"expected at least {expected_len}"
        )
    return arr


def main() -> None:
    """CLI entry point for computing NDSS'18 evaluation metrics across feature modes."""
    parser = argparse.ArgumentParser(
        description=(
            "Compute NDSS'18 Kitsune evaluation metrics "
            "(AUC, EER, TPR@FPR=0, TPR@FPR=0.001)"
        )
    )
    parser.add_argument("input", type=Path, help="Input .pcap, .pcapng, or .tsv file")
    parser.add_argument(
        "--modes",
        default="compat,stable,paper115",
        help="Comma-separated modes to evaluate (default: compat,stable,paper115)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional packet limit")
    parser.add_argument(
        "-m", "--max-ae", type=int, default=10, help="Max autoencoder size"
    )
    parser.add_argument("--fm-grace", type=int, default=5_000, help="FM grace period")
    parser.add_argument("--ad-grace", type=int, default=50_000, help="AD grace period")
    parser.add_argument("--seed", type=int, default=1234, help="PRNG seed")
    parser.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="Optional per-packet binary label file (0=benign, 1=attack)",
    )
    parser.add_argument(
        "--attack-start",
        type=int,
        default=None,
        help="0-based packet index where attack starts (used if --labels is omitted)",
    )
    args = parser.parse_args()

    if args.labels is None and args.attack_start is None:
        parser.error("Provide either --labels <file> or --attack-start <packet_index>")

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    exec_start = args.fm_grace + args.ad_grace + 1

    print(
        f"{'Mode':<10} | {'Time(s)':>7} | {'Rate(pkt/s)':>11} | "
        f"{'AUC':>8} | {'EER':>8} | {'TPR@0':>8} | "
        f"{'TPR@1e-3':>8} | {'FNR@1e-3':>8}"
    )
    print("-" * 88)

    labels_cache: np.ndarray | None = None
    for mode in modes:
        t0 = time.perf_counter()
        k = Kitsune(
            args.input,
            limit=args.limit,
            max_autoencoder_size=args.max_ae,
            fm_grace_period=args.fm_grace,
            ad_grace_period=args.ad_grace,
            seed=args.seed,
            mode=mode,
        )
        scores = k.process_all()
        dt = time.perf_counter() - t0
        rate = len(scores) / max(dt, 1e-9)

        if labels_cache is None:
            if args.labels is not None:
                labels_cache = load_labels(args.labels, len(scores))
            else:
                labels_cache = np.zeros(len(scores), dtype=np.int8)
                labels_cache[args.attack_start :] = 1

        m = compute_ndss18_metrics(scores[exec_start:], labels_cache[exec_start:])
        print(
            f"{mode:<10} | {dt:>7.2f} | {rate:>11,.0f} | "
            f"{m['auc']:>8.5f} | {m['eer']:>8.5f} | "
            f"{m['tpr_fpr0']:>8.5f} | {m['tpr_fpr001']:>8.5f} | {m['fnr_fpr001']:>8.5f}"
        )


if __name__ == "__main__":
    main()
