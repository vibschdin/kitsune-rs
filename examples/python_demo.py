"""Drop-in faster replacement for Kitsune-py's example.py using kitsune_rs."""

from __future__ import annotations

import sys
import time

import numpy as np
from kitsune_rs import Kitsune


def main() -> None:
    """Run Kitsune on a capture file and report throughput and RMSE summary."""
    path = sys.argv[1] if len(sys.argv) > 1 else "mirai.pcap"
    packet_limit = int(sys.argv[2]) if len(sys.argv) > 2 else np.inf

    max_ae = 10
    fm_grace = 5_000
    ad_grace = 50_000

    print(f"Running kitsune_rs on {path} ...")
    t0 = time.perf_counter()
    k = Kitsune(path, packet_limit, max_ae, fm_grace, ad_grace)
    rmses = k.process_all()
    elapsed = time.perf_counter() - t0

    exec_scores = rmses[fm_grace + ad_grace + 1 :]
    print(
        f"Complete! Processed {len(rmses):,} packets in {elapsed:.3f}s "
        f"({len(rmses) / max(elapsed, 1e-9):,.0f} pkt/s)"
    )
    if len(exec_scores) > 0:
        print(
            f"Execution phase packets: {len(exec_scores):,} | "
            f"mean RMSE: {np.mean(exec_scores):.6f} | "
            f"max RMSE: {np.max(exec_scores):.6f}"
        )


if __name__ == "__main__":
    main()
