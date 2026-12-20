"""Python console-script wrapper (`kitsune` / `python -m kitsune_rs`)."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Sequence
from contextlib import nullcontext

import numpy as np

from . import FeatureExtractor, KitNET, Kitsune, __version__

_VALID_MODES = frozenset(
    {
        "compat",
        "legacy",
        "kitsune-py",
        "stable",
        "compat_stable",
        "compat-stable",
        "paper",
        "paper115",
        "paper_115",
        "paper-115",
        "strict",
    }
)


def _non_negative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid int value: {value!r}") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError(
            f"must be a non-negative integer, got {parsed}"
        )
    return parsed


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and dispatch the ``kitsune`` console command."""
    parser = argparse.ArgumentParser(
        prog="kitsune",
        description=(
            "High-performance online unsupervised network intrusion detection "
            "system (AfterImage + KitNET)"
        ),
    )
    parser.add_argument(
        "-V", "--version", action="version", version=f"kitsune {__version__}"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser(
        "run",
        help=(
            "Run Kitsune anomaly detection on a .pcap, .pcapng, .tsv file, "
            "or '-' for stdin"
        ),
    )
    run_p.add_argument(
        "input", help="Input .pcap, .pcapng, or .tsv file ('-' reads from stdin)"
    )
    run_p.add_argument(
        "--format",
        default=None,
        help="Explicit capture format override (pcap, pcapng, tsv)",
    )
    run_p.add_argument(
        "--mode",
        default="compat",
        help=(
            "AfterImage feature mode: compat (100-dim), stable (100-dim), "
            "or paper115 (115-dim)"
        ),
    )
    run_p.add_argument(
        "-o", "--output", help="Optional CSV output path for per-packet RMSE scores"
    )
    run_p.add_argument(
        "-l", "--limit", type=_non_negative_int, default=None, help="Packet limit"
    )
    run_p.add_argument(
        "-m",
        "--max-ae",
        type=_non_negative_int,
        default=10,
        help="Max autoencoder size",
    )
    run_p.add_argument(
        "--fm-grace",
        type=_non_negative_int,
        default=5000,
        help="Feature-mapping grace period",
    )
    run_p.add_argument(
        "--ad-grace",
        type=_non_negative_int,
        default=50000,
        help="Anomaly-detector grace period",
    )
    run_p.add_argument(
        "--cal-grace",
        type=_non_negative_int,
        default=0,
        help=(
            "Post-training frozen-weight calibration window for φ and "
            "log-normal thresholds"
        ),
    )
    run_p.add_argument(
        "--train-threshold",
        type=float,
        default=None,
        help=(
            "Contamination-guard RMSE threshold during AD training (NDSS'18 Section VI)"
        ),
    )
    run_p.add_argument(
        "--extend-grace-on-skip",
        action="store_true",
        help="Do not count skipped contaminated packets toward --ad-grace",
    )
    run_p.add_argument(
        "--learning-rate", type=float, default=0.1, help="SGD learning rate"
    )
    run_p.add_argument(
        "--hidden-ratio", type=float, default=0.75, help="Hidden layer ratio"
    )
    run_p.add_argument(
        "--seed",
        type=_non_negative_int,
        default=1234,
        help="Deterministic PRNG seed for autoencoder weight initialization",
    )
    run_p.add_argument(
        "--lambdas",
        default=None,
        help=(
            "Comma-separated custom AfterImage decay factors λ "
            "(default: 5,3,1,0.1,0.01)"
        ),
    )
    run_p.add_argument(
        "--max-entries",
        type=_non_negative_int,
        default=None,
        help="Hard global entry cap across all AfterImage sub-tables (anti-DoS)",
    )
    run_p.add_argument(
        "--host-limit",
        type=_non_negative_int,
        default=None,
        help="AfterImage host table capacity limit",
    )
    run_p.add_argument(
        "--session-limit",
        type=_non_negative_int,
        default=None,
        help="AfterImage host-simplex session limit",
    )
    run_p.add_argument(
        "--cleanup-interval",
        type=_non_negative_int,
        default=None,
        help="Periodic decayed-record cleanup interval in packets",
    )
    run_p.add_argument(
        "--cutoff-weight",
        type=float,
        default=1e-3,
        help="Decayed weight cutoff below which old records are reclaimed",
    )
    run_p.add_argument(
        "--evict-on-full",
        action="store_true",
        help="Evict expired / lowest-weight records when a table reaches capacity",
    )
    run_p.add_argument(
        "-t", "--threshold", type=float, default=None, help="Alert RMSE threshold"
    )
    run_p.add_argument(
        "--beta",
        type=float,
        default=None,
        help="Paper sensitivity multiplier β: alert when RMSE >= φ * β",
    )
    run_p.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Log-normal significance level α in (0, 1): alert when p-value <= α",
    )
    run_p.add_argument(
        "--alert-format",
        default="text",
        help=(
            "Alert output format: text (human-readable) or jsonl "
            "(structured JSON Lines for SIEM) [default: text]"
        ),
    )
    run_p.add_argument(
        "--load-model",
        default=None,
        help="Load pre-trained KitNET JSON model and score immediately",
    )
    run_p.add_argument(
        "--save-model", default=None, help="Save trained KitNET model JSON"
    )
    run_p.add_argument(
        "--load-state",
        default=None,
        help="Load full warm-restart state snapshot (KitNET + NetStat)",
    )
    run_p.add_argument(
        "--save-state",
        default=None,
        help="Save full warm-restart state snapshot (KitNET + NetStat)",
    )
    run_p.add_argument(
        "-q", "--quiet", action="store_true", help="Suppress progress logs"
    )

    ext_p = sub.add_parser(
        "extract",
        help=(
            "Extract AfterImage network feature vectors to CSV (supports '-' for stdin)"
        ),
    )
    ext_p.add_argument(
        "input", help="Input .pcap, .pcapng, or .tsv file ('-' reads from stdin)"
    )
    ext_p.add_argument(
        "--format",
        default=None,
        help="Explicit capture format override (pcap, pcapng, tsv)",
    )
    ext_p.add_argument(
        "--mode",
        default="compat",
        help=(
            "AfterImage feature mode: compat (100-dim), stable (100-dim), "
            "or paper115 (115-dim)"
        ),
    )
    ext_p.add_argument(
        "--lambdas",
        default=None,
        help="Comma-separated custom AfterImage decay factors λ",
    )
    ext_p.add_argument(
        "--max-entries",
        type=_non_negative_int,
        default=None,
        help="Hard global entry cap across all AfterImage sub-tables",
    )
    ext_p.add_argument(
        "--evict-on-full",
        action="store_true",
        help="Evict expired / lowest-weight records when capacity is reached",
    )
    ext_p.add_argument(
        "-o", "--output", default=None, help="Output CSV path (default: stdout)"
    )
    ext_p.add_argument(
        "-l", "--limit", type=_non_negative_int, default=None, help="Packet limit"
    )
    ext_p.add_argument("--no-header", action="store_true", help="Omit CSV header")

    args = parser.parse_args(argv)
    try:
        return _dispatch(args)
    except (OSError, ValueError, LookupError, RuntimeError, OverflowError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


def _parse_lambdas(raw: str | None) -> list[float] | None:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("--lambdas must contain at least one positive number")
    out: list[float] = []
    for part in parts:
        try:
            out.append(float(part))
        except ValueError as exc:
            raise ValueError(f"Invalid lambda value '{part}': {exc}") from exc
    return out


def _parse_alert_format(raw: str) -> str:
    norm = raw.strip().lower()
    if norm in ("text", "plain"):
        return "text"
    if norm in ("jsonl", "json"):
        return "jsonl"
    raise ValueError(f"Invalid --alert-format '{raw}' (expected 'text' or 'jsonl')")


def _validate_mode(raw: str) -> None:
    if raw.strip().lower() not in _VALID_MODES:
        raise ValueError(
            f"Invalid AfterImage mode '{raw}' "
            "(expected 'compat', 'stable', or 'paper115')"
        )


def _format_alert_jsonl(
    idx: int,
    ts: float,
    src_ip: str,
    src_proto: str,
    dst_ip: str,
    dst_proto: str,
    frame_len: int,
    rmse: float,
    p_val: float | None,
) -> str:
    ts_field = f"{ts:.9f}" if math.isfinite(ts) else "null"
    rmse_field = f"{rmse:.10f}" if math.isfinite(rmse) else "null"
    p_field = (
        f',"p_value":{p_val:.6e}'
        if (p_val is not None and math.isfinite(p_val))
        else ""
    )
    return (
        f'{{"event":"alert","packet_index":{idx},"timestamp":{ts_field},'
        f'"src_ip":{json.dumps(src_ip, ensure_ascii=False)},'
        f'"src_proto":{json.dumps(src_proto, ensure_ascii=False)},'
        f'"dst_ip":{json.dumps(dst_ip, ensure_ascii=False)},'
        f'"dst_proto":{json.dumps(dst_proto, ensure_ascii=False)},'
        f'"frame_len":{frame_len},"rmse":{rmse_field}{p_field}}}'
    )


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "run":
        if args.threshold is not None and not math.isfinite(args.threshold):
            raise ValueError(
                f"--threshold must be a finite number, got {args.threshold}"
            )
        if args.beta is not None and (not math.isfinite(args.beta) or args.beta <= 0.0):
            raise ValueError(
                f"--beta must be a positive finite number, got {args.beta}"
            )
        if args.alpha is not None and (
            not math.isfinite(args.alpha) or args.alpha <= 0.0 or args.alpha >= 1.0
        ):
            raise ValueError(f"--alpha must be in (0.0, 1.0), got {args.alpha}")
        if args.load_model is not None and args.load_state is not None:
            raise ValueError("Cannot specify both --load-model and --load-state")

        alert_format = _parse_alert_format(args.alert_format)
        parsed_lambdas = _parse_lambdas(args.lambdas)
        _validate_mode(args.mode)

        t0 = time.perf_counter()
        if args.load_state is not None:
            k = Kitsune.from_state(
                args.input,
                args.load_state,
                limit=args.limit,
                format=args.format,
            )
        else:
            pretrained = (
                KitNET.load(args.load_model) if args.load_model is not None else None
            )
            k = Kitsune(
                args.input,
                limit=args.limit,
                max_autoencoder_size=args.max_ae,
                fm_grace_period=args.fm_grace,
                ad_grace_period=args.ad_grace,
                cal_grace_period=args.cal_grace,
                train_threshold=args.train_threshold,
                extend_grace_on_skip=args.extend_grace_on_skip,
                learning_rate=args.learning_rate,
                hidden_ratio=args.hidden_ratio,
                lambdas=parsed_lambdas,
                seed=args.seed,
                mode=args.mode,
                format=args.format,
                model=pretrained,
                max_entries=args.max_entries,
                host_limit=args.host_limit,
                host_simplex_limit=args.session_limit,
                cleanup_interval=args.cleanup_interval,
                cutoff_weight=args.cutoff_weight,
                evict_on_full=args.evict_on_full,
            )
        input_label = "<stdin>" if args.input == "-" else args.input
        if not args.quiet:
            ad = k.anom_detector
            print(
                f"[kitsune] opened '{input_label}' (format={k.format}, mode={k.mode}, "
                f"features={k.num_features}, max_ae={ad.m}, "
                f"fm_grace={ad.fm_grace_period}, ad_grace={ad.ad_grace_period}, "
                f"cal_grace={ad.cal_grace_period}, phase={k.phase})",
                file=sys.stderr,
            )

        max_rmse = 0.0
        sum_exec_rmse = 0.0
        exec_count = 0
        alerts = 0
        need_streaming_alerts = (
            args.output is not None
            or args.threshold is not None
            or args.beta is not None
            or args.alpha is not None
        )

        if need_streaming_alerts:
            with (
                open(args.output, "w", encoding="utf-8", newline="\n")
                if args.output is not None
                else nullcontext()
            ) as csv_file:
                if csv_file is not None:
                    csv_file.write(
                        "packet_index,timestamp,frame_len,src_ip,src_proto,dst_ip,dst_proto,rmse\n"
                    )
                while True:
                    was_executing = k.phase == "executing"
                    rec = k.proc_next_packet_with_meta()
                    if rec is None:
                        break
                    idx, rmse, ts, frame_len, src_ip, src_proto, dst_ip, dst_proto = rec
                    if csv_file is not None:
                        csv_file.write(
                            f"{idx},{ts:.9f},{frame_len},{src_ip},{src_proto},{dst_ip},{dst_proto},{rmse:.10f}\n"
                        )
                    if was_executing:
                        exec_count += 1
                        sum_exec_rmse += rmse
                        if rmse > max_rmse:
                            max_rmse = rmse
                        triggered = False
                        if args.threshold is not None and rmse >= args.threshold:
                            triggered = True
                        if args.beta is not None and k.is_anomaly_phi(rmse, args.beta):
                            triggered = True
                        p_val = None
                        if args.alpha is not None:
                            p_val = k.anomaly_p_value(rmse)
                            if p_val is not None and p_val <= args.alpha:
                                triggered = True
                        if triggered:
                            alerts += 1
                            if alert_format == "jsonl":
                                print(
                                    _format_alert_jsonl(
                                        idx,
                                        ts,
                                        src_ip,
                                        src_proto,
                                        dst_ip,
                                        dst_proto,
                                        frame_len,
                                        rmse,
                                        p_val if args.alpha is not None else None,
                                    ),
                                    flush=True,
                                )
                            else:
                                p_suffix = (
                                    f" p={p_val:.3e}"
                                    if (
                                        args.alpha is not None
                                        and p_val is not None
                                        and math.isfinite(p_val)
                                    )
                                    else ""
                                )
                                print(
                                    f"[ALERT] pkt=#{idx} ts={ts:.6f} "
                                    f"{src_ip}:{src_proto} -> {dst_ip}:{dst_proto} "
                                    f"len={frame_len} rmse={rmse:.6f}{p_suffix}",
                                    flush=True,
                                )
                    if not args.quiet and idx % 50_000 == 0:
                        elapsed_so_far = time.perf_counter() - t0
                        rate_so_far = idx / max(elapsed_so_far, 1e-9)
                        print(
                            f"[kitsune] processed {idx} packets "
                            f"({rate_so_far:.0f} pkt/s)",
                            file=sys.stderr,
                        )
            total = k.packets_processed
            mean_r = sum_exec_rmse / exec_count if exec_count > 0 else 0.0
        else:
            batch_size = 50_000
            while True:
                before_exec = k.n_executed
                scores = k.process_batch(batch_size)
                n_batch = len(scores)
                if n_batch == 0:
                    break
                batch_exec = min(n_batch, max(0, k.n_executed - before_exec))
                if batch_exec > 0:
                    exec_slice = scores[n_batch - batch_exec :]
                    exec_count += batch_exec
                    sum_exec_rmse += float(np.sum(exec_slice))
                    batch_max = float(np.max(exec_slice))
                    if batch_max > max_rmse:
                        max_rmse = batch_max
                total_so_far = k.packets_processed
                if not args.quiet and total_so_far % 50_000 == 0:
                    elapsed_so_far = time.perf_counter() - t0
                    rate_so_far = total_so_far / max(elapsed_so_far, 1e-9)
                    print(
                        f"[kitsune] processed {total_so_far} packets "
                        f"({rate_so_far:.0f} pkt/s)",
                        file=sys.stderr,
                    )
                if n_batch < batch_size:
                    break
            total = k.packets_processed
            mean_r = sum_exec_rmse / exec_count if exec_count > 0 else 0.0

        if args.save_model is not None:
            k.anom_detector.save(args.save_model)
            if not args.quiet:
                print(
                    f"[kitsune] saved KitNET model to '{args.save_model}'",
                    file=sys.stderr,
                )

        if args.save_state is not None:
            k.save_state(args.save_state)
            if not args.quiet:
                print(
                    "[kitsune] saved full Kitsune state snapshot to "
                    f"'{args.save_state}'",
                    file=sys.stderr,
                )

        elapsed = time.perf_counter() - t0
        if not args.quiet:
            rate = total / max(elapsed, 1e-9)
            print(
                f"[kitsune] complete: {total} packets in {elapsed:.3f}s "
                f"({rate:.0f} pkt/s) | autoencoders={k.num_autoencoders} | "
                f"executed={exec_count} | phi={k.max_train_rmse:.6f} | "
                f"mean_rmse={mean_r:.6f} | max_rmse={max_rmse:.6f} | "
                f"alerts={alerts} | fe_entries={k.total_entries}",
                file=sys.stderr,
            )
        return 0

    if args.command == "extract":
        fe = FeatureExtractor(
            args.input,
            limit=args.limit,
            lambdas=_parse_lambdas(args.lambdas),
            mode=args.mode,
            format=args.format,
            max_entries=args.max_entries,
            evict_on_full=args.evict_on_full,
        )
        with (
            open(args.output, "w", encoding="utf-8", newline="\n")
            if args.output is not None
            else nullcontext(sys.stdout)
        ) as out_stream:
            if not args.no_header:
                out_stream.write(",".join(fe.get_headers()) + "\n")
            while True:
                vec = fe.get_next_vector()
                if len(vec) == 0:
                    break
                out_stream.write(",".join(repr(float(v)) for v in vec) + "\n")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
