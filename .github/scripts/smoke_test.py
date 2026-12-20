"""Shared smoke test for built PyPI wheels and source distributions."""

from __future__ import annotations

import argparse
import os
import tempfile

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

    tsv_header = (
        "frame.time_epoch\tframe.len\teth.src\teth.dst\tip.src\tip.dst\t"
        "tcp.srcport\ttcp.dstport\tudp.srcport\tudp.dstport\ticmp.type\t"
        "icmp.code\tarp.opcode\tarp.src.hw_mac\tarp.src.proto_ipv4\t"
        "arp.dst.hw_mac\tarp.dst.proto_ipv4\tipv6.src\tipv6.dst\n"
    )
    rows = [
        f"{1700000000.0 + i * 0.1:.6f}\t64\t00:11:22:33:44:55\t"
        f"66:77:88:99:aa:bb\t10.0.0.2\t10.0.0.1\t50000\t443\t\t\t\t\t\t\t\t\t\t\t\n"
        for i in range(10)
    ]
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".tsv", encoding="utf-8", delete=False
    ) as tmp:
        tmp.write(tsv_header)
        tmp.writelines(rows)
        tsv_path = tmp.name

    try:
        with kitsune_rs.Kitsune(
            tsv_path,
            max_autoencoder_size=4,
            fm_grace_period=2,
            ad_grace_period=4,
            seed=42,
        ) as pipeline:
            pipeline_scores = pipeline.process_all()
        assert len(pipeline_scores) == 10
        assert np.all(np.isfinite(pipeline_scores))
    finally:
        os.unlink(tsv_path)

    print(
        f"{args.label} smoke OK: kitsune_rs {kitsune_rs.__version__} "
        f"(kitnet_last_rmse={scores[-1]:.6f}, "
        f"pipeline_last_rmse={pipeline_scores[-1]:.6f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
