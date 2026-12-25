"""Shared smoke test for built PyPI wheels and source distributions."""

from __future__ import annotations

import argparse
from pathlib import Path

import kitsune_rs
import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke test kitsune-rs Python package")
    parser.add_argument("--label", default="wheel", help="Target label for log output")
    args = parser.parse_args()

    kn = kitsune_rs.KitNET(
        4, max_autoencoder_size=2, fm_grace_period=2, ad_grace_period=4, seed=42
    )
    scores = [
        kn.process(np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64)) for _ in range(8)
    ]
    assert len(scores) == 8 and scores[-1] >= 0.0

    sample_tsv = Path(__file__).resolve().with_name("smoke_sample.tsv")
    with kitsune_rs.Kitsune(
        sample_tsv,
        max_autoencoder_size=4,
        fm_grace_period=2,
        ad_grace_period=4,
        seed=42,
    ) as pipeline:
        pipeline_scores = pipeline.process_all()
    assert len(pipeline_scores) == 8
    assert np.all(np.isfinite(pipeline_scores))

    print(
        f"{args.label} smoke OK: kitsune_rs {kitsune_rs.__version__} "
        f"(kitnet_last_rmse={scores[-1]:.6f}, "
        f"pipeline_last_rmse={pipeline_scores[-1]:.6f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
