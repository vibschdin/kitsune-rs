"""End-to-end tests for the ``kitsune_rs`` Python bindings and CLI."""

from __future__ import annotations

import ast
import importlib.metadata
import os
import struct
import sys
import tomllib
from pathlib import Path

import kitsune_rs
import numpy as np
import pytest
from kitsune_rs import (
    FE,
    CorClust,
    DenoisingAutoencoder,
    FeatureExtractor,
    IncStatDB,
    KitNET,
    Kitsune,
    LogNormalCalibrator,
    NetStat,
    compat,
    corClust,
    dA,
    dA_params,
    incStatDB,
    netStat,
)


def _make_synthetic_pcap(path: Path, n_benign: int = 120, n_attack: int = 20) -> Path:
    with open(path, "wb") as f:
        f.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
        t = 1700000000.0
        for i in range(n_benign + n_attack):
            is_attack = i >= n_benign
            t += 0.0001 if is_attack else 0.1
            payload_len = 1200 if is_attack else 24
            sport = (40000 + i) if is_attack else 50000
            dport = 8080 if is_attack else 443
            ip_len = 40 + payload_len
            frame = (
                b"\x00\xa0\xb0\xc0\xd0\xe0"
                b"\x00\x10\x20\x30\x40\x50"
                + struct.pack("!H", 0x0800)
                + struct.pack(
                    "!BBHHHBBH4s4s",
                    0x45,
                    0,
                    ip_len,
                    i & 0xFFFF,
                    0,
                    64,
                    6,
                    0,
                    bytes([10, 0, 0, 2]),
                    bytes([10, 0, 0, 1]),
                )
                + struct.pack("!HH", sport & 0xFFFF, dport)
                + b"\x00" * 16
                + b"\x41" * payload_len
            )
            sec = int(t)
            usec = round((t - sec) * 1_000_000)
            f.write(struct.pack("<IIII", sec, usec, len(frame), len(frame)))
            f.write(frame)
    return path


def test_version_and_legacy_aliases() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    with open(repo_root / "Cargo.toml", "rb") as f:
        cargo_version = tomllib.load(f)["package"]["version"]
    assert kitsune_rs.__version__ == cargo_version
    assert importlib.metadata.version("kitsune-rs") == cargo_version

    # Removed unsafe / misleading-clone APIs remain hidden
    assert not hasattr(NetStat, "set_table_limits")
    assert not hasattr(Kitsune, "anom_detector")
    assert not hasattr(Kitsune, "net_stat")

    # Top-level and kitsune_rs.compat aliases stay 1:1 with Kitsune-py
    assert FE is FeatureExtractor is compat.FE
    assert netStat is NetStat is compat.netStat
    assert incStatDB is IncStatDB is compat.incStatDB
    assert corClust is CorClust is compat.corClust
    assert dA is DenoisingAutoencoder is compat.dA
    assert dA_params is compat.dA_params

    p = dA_params(n_visible=6, hiddenRatio=0.5)
    assert p.gracePeriod == p.grace_period == 10_000
    assert p.hiddenRatio == p.hidden_ratio == 0.5
    p.gracePeriod = 123
    assert p.grace_period == 123
    ae = dA(p)
    assert ae.n_visible == 6
    assert ae.n_hidden == 3
    assert ae.n == 0
    assert ae.inGrace() is True

    cc = corClust(2)
    cc.update([1.0, 2.0])
    assert cc.N == cc.num_samples == 1
    assert cc.corrDist().shape == (2, 2)

    with pytest.raises(ValueError):
        DenoisingAutoencoder(n_visible=4, hidden_ratio=float("nan"))
    with pytest.raises(ValueError):
        DenoisingAutoencoder(n_visible=4, hidden_ratio=float("inf"))
    with pytest.raises(ValueError):
        DenoisingAutoencoder(n_visible=4, lr=0.0)


def test_pyi_stub_matches_extension_exports() -> None:
    import kitsune_rs._kitsune_rs as ext

    stub_path = (
        Path(__file__).resolve().parent.parent
        / "python"
        / "kitsune_rs"
        / "_kitsune_rs.pyi"
    )
    tree = ast.parse(stub_path.read_text(encoding="utf-8"))
    stub_classes = {
        node.name: {
            item.name for item in node.body if isinstance(item, ast.FunctionDef)
        }
        for node in tree.body
        if isinstance(node, ast.ClassDef)
    }

    runtime_public = {
        name for name in dir(ext) if not name.startswith("_") or name == "__version__"
    }
    stub_top = set(stub_classes) | {"__version__"}
    assert runtime_public == stub_top

    for cls_name, stub_members in stub_classes.items():
        cls = getattr(ext, cls_name)
        runtime_members = {name for name in dir(cls) if not name.startswith("_")}
        stub_public = {name for name in stub_members if not name.startswith("_")}
        assert runtime_members == stub_public, f"Stub mismatch for {cls_name}"


def test_kitsune_drop_in_and_batch_api(tmp_path: Path) -> None:
    pcap_path = _make_synthetic_pcap(
        tmp_path / "sample.pcap", n_benign=120, n_attack=25
    )

    # 1. Drop-in Kitsune-py usage: `import Kitsune` -> `import kitsune_rs`
    k1 = kitsune_rs.Kitsune(
        str(pcap_path), np.inf, 10, FM_grace_period=30, AD_grace_period=60
    )
    scores_loop = []
    while True:
        r = k1.proc_next_packet()
        if r == -1.0:
            break
        scores_loop.append(r)
    assert isinstance(k1.AnomDetector, KitNET)
    assert k1.AnomDetector.n_trained == 91
    assert k1.AnomDetector.FM_grace_period == 30
    assert k1.AnomDetector.AD_grace_period == 60
    assert k1.AnomDetector.v == k1.feature_map
    assert isinstance(k1.FE, FeatureExtractor)
    assert isinstance(k1.FE, FE)
    assert k1.FE.curPacketIndx == k1.packets_processed == 145
    assert k1.FE.get_num_features() == k1.num_features == 100
    assert k1.FE.get_headers() == k1.FE.nstat.getNetStatHeaders()

    # 2. High-speed zero-overhead Rust `process_all()`
    k2 = Kitsune(
        pcap_path,
        limit=None,
        max_autoencoder_size=10,
        fm_grace_period=30,
        ad_grace_period=60,
    )
    scores_all = k2.process_all()

    assert isinstance(scores_all, np.ndarray)
    assert len(scores_loop) == 145
    np.testing.assert_allclose(scores_all, np.array(scores_loop), rtol=0, atol=1e-15)

    # Grace period scores are 0.0, attack burst scores spike sharply
    assert np.all(scores_all[:91] == 0.0)
    benign_mean = float(np.mean(scores_all[91:120]))
    attack_max = float(np.max(scores_all[125:]))
    assert attack_max > benign_mean * 4.0

    # Context manager closes file handle on exit while keeping detector state intact
    with Kitsune(pcap_path, fm_grace_period=10, ad_grace_period=20) as k_ctx:
        assert k_ctx.next_packet() == 0.0
    assert k_ctx.next_packet() is None
    assert k_ctx.packets_processed == 1
    assert k_ctx.clone_anom_detector().n_trained == 1
    assert k_ctx.clone_net_stat().total_entries > 0


def test_kitnet_2d_batch_and_serialization(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    data = rng.normal(loc=5.0, scale=1.0, size=(120, 12)).astype(np.float64)

    kn1 = KitNET(12, max_autoencoder_size=5, fm_grace_period=25, ad_grace_period=50)
    s_batch = kn1.process_batch(data)

    kn2 = KitNET(12, max_autoencoder_size=5, FM_grace_period=25, AD_grace_period=50)
    s_single = np.array([kn2.process(row) for row in data])
    assert kn2.v == kn2.feature_map
    assert kn2.FM_grace_period == 25
    assert kn2.AD_grace_period == 50

    np.testing.assert_allclose(s_batch, s_single, rtol=0, atol=1e-15)

    model_file = tmp_path / "kitnet.json"
    kn1.save(model_file)
    restored = KitNET.load(model_file)

    probe = rng.normal(loc=20.0, scale=2.0, size=(5, 12)).astype(np.float64)
    np.testing.assert_allclose(
        kn1.execute_batch(probe), restored.execute_batch(probe), rtol=0, atol=1e-15
    )

    # Immutable score() does not increment n_executed
    before = restored.n_executed
    s_score = restored.score(probe[0])
    assert restored.n_executed == before
    assert np.isclose(s_score, restored.execute(probe[0]), rtol=0, atol=1e-15)

    # Untrained-after-FM roundtrip (norm_min=+inf, norm_max=-inf)
    kn_fm = KitNET(4, max_autoencoder_size=2, fm_grace_period=5, ad_grace_period=10)
    for i in range(6):
        kn_fm.process([float(i), float(i) * 2.0, 1.0, 2.0])
    assert kn_fm.phase == "ad_training"
    kn_fm_restored = KitNET.from_json(kn_fm.to_json())
    assert kn_fm_restored.num_autoencoders == kn_fm.num_autoencoders


def test_python_cli_parity(tmp_path: Path) -> None:
    from kitsune_rs._cli import main as cli_main

    pcap_path = _make_synthetic_pcap(tmp_path / "cli.pcap", n_benign=40, n_attack=10)
    scores_csv = tmp_path / "scores.csv"
    model_json = tmp_path / "model.json"
    feats_csv = tmp_path / "features.csv"

    rc = cli_main(
        [
            "run",
            str(pcap_path),
            "--fm-grace",
            "10",
            "--ad-grace",
            "20",
            "--threshold",
            "0.0",
            "--output",
            str(scores_csv),
            "--save-model",
            str(model_json),
            "--quiet",
        ]
    )
    assert rc == 0
    lines = scores_csv.read_text(encoding="utf-8").strip().splitlines()
    assert (
        lines[0]
        == "packet_index,timestamp,frame_len,src_ip,src_proto,dst_ip,dst_proto,rmse"
    )
    assert len(lines) == 51
    assert len(lines[1].split(",")) == 8
    assert KitNET.load(model_json).num_autoencoders > 0

    rc2 = cli_main(
        ["extract", str(pcap_path), "--limit", "5", "--output", str(feats_csv)]
    )
    assert rc2 == 0
    feat_lines = feats_csv.read_text(encoding="utf-8").strip().splitlines()
    assert len(feat_lines) == 6
    assert len(feat_lines[0].split(",")) == 100
    assert len(feat_lines[1].split(",")) == 100

    # Missing file returns exit code 1 cleanly without uncaught traceback
    rc_err = cli_main(["run", str(tmp_path / "does_not_exist.pcap")])
    assert rc_err == 1

    # Negative and out-of-usize-range CLI flags are rejected by clap (exit code 2)
    for bad_argv in (
        ["run", str(pcap_path), "--limit", "-1"],
        ["run", str(pcap_path), "--fm-grace", "-1"],
        ["run", str(pcap_path), "--max-ae", "-5"],
        ["extract", str(pcap_path), "--limit", "-1"],
        ["run", str(pcap_path), "--fm-grace", str(1 << 128), "--quiet"],
    ):
        assert cli_main(bad_argv) == 2


def test_fe_and_netstat_compat(tmp_path: Path) -> None:
    pcap_path = _make_synthetic_pcap(tmp_path / "fe.pcap", n_benign=15, n_attack=0)
    fe = FE(str(pcap_path), limit=10)
    assert fe.get_num_features() == 100
    assert len(fe.get_headers()) == 100

    first = fe.get_next_vector()
    assert first.shape == (100,)
    assert fe.curPacketIndx == fe.packets_processed == 1
    assert isinstance(fe.nstat, NetStat)
    assert (
        fe.nstat.total_entries == fe.clone_net_stat().total_entries == fe.total_entries
    )
    assert fe.nstat.getNetStatHeaders() == fe.get_headers()
    rest = fe.extract_all()
    assert rest.shape == (9, 100)
    assert fe.curPacketIndx == 10
    eof_vec = fe.get_next_vector()
    assert len(eof_vec) == 0

    ns = netStat(Lambdas=np.nan, HostLimit=255, HostSimplexLimit=1000)
    v = ns.updateGetStats(
        0,
        "00:11:22:33:44:55",
        "aa:bb:cc:dd:ee:ff",
        "1.1.1.1",
        "80",
        "2.2.2.2",
        "1234",
        60,
        100.0,
    )
    assert v.shape == (100,)
    assert len(ns.getNetStatHeaders()) == 100

    db = incStatDB(limit=2)
    s1 = db.update_get_1D_Stats("a", 1.0, 10.0, Lambda=1.0, isTypeDiff=False)
    assert len(s1) == 3
    assert db.get_1D_Stats("a", Lambda=1.0) == s1
    s12 = db.update_get_1D2D_Stats("a", "b", 1.1, 20.0, Lambda=1.0)
    assert len(s12) == 7
    assert len(db.get_2D_Stats("a", "b", Lambda=1.0)) == 2
    with pytest.raises(LookupError):
        db.update_get_1d_stats("c", 2.0, 10.0)
    assert db.cleanOutOldRecords(1e-3, 1000.0) == 2

    # Legacy np.nan default_lambda works, while invalid lambdas raise ValueError
    db_legacy = IncStatDB(np.inf, np.nan)
    assert len(db_legacy.update_get_1d_stats("x", 1.0, 5.0, lambda_val=1.0)) == 3
    for bad_lam_scalar in (0.0, -1.0, float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            IncStatDB(default_lambda=bad_lam_scalar)
    for bad_lam_scalar in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            db_legacy.update_get_1d_stats("y", 2.0, 5.0, lambda_val=bad_lam_scalar)

    # FeatureExtractor context manager closes cleanly
    with FE(str(pcap_path)) as fe_ctx:
        assert fe_ctx.get_next_vector().shape == (100,)


def test_kitsune_fe_live_view(tmp_path: Path) -> None:
    import gc
    import weakref

    pcap_path = _make_synthetic_pcap(tmp_path / "fe_view.pcap", n_benign=12, n_attack=0)

    k = Kitsune(pcap_path, fm_grace_period=4, ad_grace_period=4)
    fe_view = k.FE
    assert isinstance(fe_view, FeatureExtractor)
    assert isinstance(fe_view, FE)
    assert fe_view.format == k.format == "pcap"
    assert fe_view.mode == k.mode == "compat"
    assert fe_view.get_num_features() == k.num_features == 100
    assert fe_view.curPacketIndx == fe_view.packets_processed == 0

    # Advancing Kitsune updates the live FE view immediately
    assert k.proc_next_packet() == 0.0
    assert fe_view.curPacketIndx == fe_view.packets_processed == 1
    assert fe_view.total_entries == k.total_entries > 0
    assert isinstance(fe_view.nstat, NetStat)
    assert fe_view.nstat.total_entries == fe_view.clone_net_stat().total_entries
    assert fe_view.nstat.getNetStatHeaders() == fe_view.get_headers()

    # Advancing FE view directly reads from the exact same underlying packet stream
    vec = fe_view.get_next_vector()
    assert vec.shape == (100,)
    assert k.packets_processed == k.curPacketIndx == fe_view.curPacketIndx == 2

    # Draining remaining packets via FE.extract_all() exhausts Kitsune's stream too
    rest = fe_view.extract_all()
    assert rest.shape == (10, 100)
    assert k.packets_processed == fe_view.curPacketIndx == 12
    assert len(fe_view.get_next_vector()) == 0
    assert k.next_packet() is None
    assert k.proc_next_packet() == -1.0

    # Closing via FE view (including context manager) closes the Kitsune stream
    k2 = Kitsune(pcap_path, mode="paper", fm_grace_period=4, ad_grace_period=4)
    assert k2.FE.mode == "paper"
    assert k2.FE.get_num_features() == 115
    with k2.FE as fe_ctx:
        assert fe_ctx.get_next_vector().shape == (115,)
    assert k2.next_packet() is None
    assert k2.FE.curPacketIndx == k2.packets_processed == 1
    assert k2.FE.nstat.total_entries > 0

    # Cyclic reference between a Kitsune subclass and its FE view is GC-collected
    class SubKitsune(Kitsune):
        pass

    sub = SubKitsune(pcap_path, fm_grace_period=4, ad_grace_period=4)
    sub.cached_fe = sub.FE  # type: ignore[attr-defined]
    ref = weakref.ref(sub)
    del sub
    gc.collect()
    assert ref() is None
    assert len(fe_ctx.get_next_vector()) == 0

    for bad_lam in ([0.0], [-0.5], [float("nan")], [float("inf")]):
        with pytest.raises(ValueError):
            NetStat(lambdas=bad_lam)
    with pytest.raises(ValueError):
        CorClust(sys.maxsize)


def test_eviction_modes_thresholds_and_pretrained_model(tmp_path: Path) -> None:
    pcap_path = _make_synthetic_pcap(tmp_path / "full.pcap", n_benign=90, n_attack=20)

    # 1. Eviction & cleanup in IncStatDB and NetStat
    db = IncStatDB(limit=4, cutoff_weight=1e-3, evict_on_full=True)
    for i in range(10):
        db.update_get_1d_stats(f"host-{i}", float(i) * 10.0, 64.0, lambda_val=1.0)
    assert len(db) <= 4
    removed = db.clean_old_records(1e-3, 1000.0)
    assert removed == len(db) or len(db) == 0

    # 2. Paper (115 features) and rejection of removed mode names
    ns_paper = NetStat(
        mode="paper", cleanup_interval=5, cutoff_weight=1e-3, evict_on_full=True
    )
    assert ns_paper.num_features == 115
    assert ns_paper.mode == "paper"
    assert len(ns_paper.get_net_stat_headers()) == 115
    with pytest.raises(ValueError):
        NetStat(mode="stable")
    with pytest.raises(ValueError):
        NetStat(mode="paper115")
    vec = ns_paper.update_get_stats(
        0,
        "00:11:22:33:44:55",
        "aa:bb:cc:dd:ee:ff",
        "10.0.0.1",
        "arp",
        "10.0.0.2",
        "arp",
        42.0,
        1.0,
    )
    assert vec.shape == (115,)
    assert np.all(vec[80:] == 0.0)

    # 3. Custom feature_map defaults fm_grace_period to 0
    kn_custom = KitNET(
        4, max_autoencoder_size=2, ad_grace_period=8, feature_map=[[0, 1], [2, 3]]
    )
    assert kn_custom.fm_grace_period == 0
    assert kn_custom.phase == "ad_training"
    for i in range(9):
        assert kn_custom.process([float(i) * 0.1, 1.0, 2.0, 3.0]) == 0.0
    assert kn_custom.phase == "executing"
    assert kn_custom.max_train_rmse > 0.0
    assert kn_custom.threshold_phi(1.5) == pytest.approx(kn_custom.max_train_rmse * 1.5)

    # 4. LogNormalCalibrator standalone + embedded
    cal = LogNormalCalibrator.fit([0.01, 0.012, 0.015, 0.011, 0.014, 0.013])
    assert cal.count == 6
    th = cal.threshold_for_alpha(0.001)
    assert th is not None and th > 0.015
    p_spike = cal.p_value(2.0)
    assert p_spike is not None and p_spike < 1e-6

    # 5. Train, save, and reload via Kitsune(..., model=...) and CLI flags
    k_train = Kitsune(
        pcap_path,
        max_autoencoder_size=10,
        fm_grace_period=20,
        ad_grace_period=50,
        mode="compat",
        host_limit=64,
        cleanup_interval=25,
        evict_on_full=True,
    )
    assert k_train.mode == "compat"
    scores = k_train.process_all()
    assert len(scores) == 110
    assert k_train.max_train_rmse > 0.0
    trained_model = k_train.clone_anom_detector()
    assert trained_model.threshold_for_alpha(0.01) is not None

    k_score = Kitsune(pcap_path, mode="compat", model=trained_model)
    assert k_score.phase == "executing"
    first_score = k_score.next_packet()
    assert first_score is not None and first_score > 0.0

    # Dimension mismatch (100-dim model with 115-dim paper mode) raises ValueError
    with pytest.raises(ValueError):
        Kitsune(pcap_path, mode="paper", model=trained_model)

    # Python CLI --load-model, --mode, --beta, --alpha
    from kitsune_rs._cli import main as cli_main

    model_path = tmp_path / "trained.json"
    k_train.save_model(model_path)
    out_csv = tmp_path / "loaded_scores.csv"
    rc = cli_main(
        [
            "run",
            str(pcap_path),
            "--mode",
            "compat",
            "--load-model",
            str(model_path),
            "--beta",
            "1.5",
            "--alpha",
            "0.01",
            "--output",
            str(out_csv),
            "--quiet",
        ]
    )
    assert rc == 0
    rows = out_csv.read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 111
    # First packet scored immediately (non-zero RMSE)
    assert float(rows[1].split(",")[-1]) > 0.0


def test_calibration_phase_contamination_guard_and_channel_limit(
    tmp_path: Path,
) -> None:
    from kitsune_rs._cli import main as cli_main

    # 1. Paper scales HH channel_limit to host_limit^2
    ns_compat = NetStat(host_limit=16, mode="compat")
    assert ns_compat.channel_limit == 16
    ns_paper = NetStat(host_limit=16, mode="paper")
    assert ns_paper.channel_limit == 256

    # 2. Calibration phase (`cal_grace_period`) and contamination guard
    kn = KitNET(
        4,
        max_autoencoder_size=4,
        fm_grace_period=0,
        ad_grace_period=120,
        cal_grace_period=20,
        train_threshold=0.5,
        feature_map=[[0, 1, 2, 3]],
    )
    assert kn.cal_grace_period == 20
    assert kn.train_threshold == 0.5
    assert kn.remaining_grace_packets == 141

    for i in range(121):
        x = (
            [9999.0, -9999.0, 5000.0, 4000.0]
            if 80 <= i < 85
            else [1.0 + (i % 4) * 0.01, 2.0, 3.0, 4.0]
        )
        assert kn.process(x) == 0.0

    assert kn.phase == "calibrating"
    assert kn.remaining_grace_packets == 20
    assert kn.n_skipped_contaminated == 5

    for i in range(20):
        s = kn.process([1.0 + (i % 4) * 0.01, 2.0, 3.0, 4.0])
        assert s > 0.0

    assert kn.phase == "executing"
    assert kn.n_calibrated == 20
    assert kn.remaining_grace_packets == 0

    benign_s, did_train_benign = kn.train_guarded([1.01, 2.0, 3.0, 4.0], 0.5)
    spike_s, did_train_spike = kn.train_guarded([9999.0, -9999.0, 5000.0, 4000.0], 0.5)
    assert did_train_benign is True and benign_s < 0.5
    assert did_train_spike is False and spike_s >= 0.5

    # 3. CLI --cal-grace and partially-trained --load-model execution accounting
    pcap_path = _make_synthetic_pcap(tmp_path / "cal.pcap", n_benign=80, n_attack=10)
    partial_model = tmp_path / "partial.json"
    k_part = Kitsune(
        pcap_path,
        limit=35,
        fm_grace_period=10,
        ad_grace_period=40,
        cal_grace_period=10,
    )
    k_part.process_all()
    assert k_part.phase == "ad_training"
    assert k_part.remaining_grace_packets == 26  # (10 + 40 + 1 - 35) + 10
    k_part.save_model(partial_model)

    rc = cli_main(
        [
            "run",
            str(pcap_path),
            "--load-model",
            str(partial_model),
            "--quiet",
        ]
    )
    assert rc == 0


def test_hard_max_entries_nan_guards_direct_thresholds_and_warm_state(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    from kitsune_rs._cli import main as cli_main

    # 1. Verify DenoisingAutoencoder stub parity (no nonexistent train_guarded)
    assert not hasattr(DenoisingAutoencoder, "train_guarded")

    # 2. NaN / Inf rejection in CorClust, DenoisingAutoencoder, and KitNET
    cc = CorClust(3)
    with pytest.raises(ValueError):
        cc.update([1.0, float("nan"), 3.0])
    da = DenoisingAutoencoder(n_visible=3, n_hidden=2, grace_period=1)
    with pytest.raises(ValueError):
        da.train([1.0, float("inf"), 3.0])

    # 3. extend_grace_on_skip ensures ad_grace clean samples are trained despite spikes
    kn = KitNET(
        4,
        max_autoencoder_size=4,
        fm_grace_period=0,
        ad_grace_period=100,
        train_threshold=0.6,
        extend_grace_on_skip=True,
        feature_map=[[0, 1, 2, 3]],
    )
    assert kn.extend_grace_on_skip is True
    with pytest.raises(ValueError):
        kn.process([1.0, float("nan"), 3.0, 4.0])
    for i in range(101):
        x = (
            [9999.0, -9999.0, 5000.0, 4000.0]
            if 60 <= i < 70
            else [1.0 + (i % 4) * 0.01, 2.0, 3.0, 4.0]
        )
        assert kn.process(x) == 0.0
    assert kn.n_skipped_contaminated == 10
    assert kn.phase == "ad_training"
    assert kn.n_effective_ad_trained == 91
    for i in range(10):
        assert kn.process([1.0 + (i % 4) * 0.01, 2.0, 3.0, 4.0]) == 0.0
    assert kn.phase == "executing"
    assert kn.n_effective_ad_trained == 101

    # 4. Hard max_entries bound on NetStat + JSON persistence
    ns = NetStat(mode="paper", max_entries=100, evict_on_full=True)
    assert ns.max_entries == 100
    for i in range(400):
        ns.update_get_stats(
            0,
            "00:11:22:33:44:55",
            "aa:bb:cc:dd:ee:ff",
            f"10.1.{i >> 8}.{i & 0xFF}",
            str(10000 + i),
            "10.0.0.1",
            "443",
            64.0,
            i * 0.001,
        )
        assert ns.total_entries <= 100
    ns_path = tmp_path / "netstat.json"
    ns.save(ns_path)
    ns2 = NetStat.load(ns_path)
    assert ns2.num_features == 115
    assert ns2.max_entries == 100

    # 5. Zero-clone threshold methods on Kitsune + warm-restart save/from_state
    pcap_path = _make_synthetic_pcap(tmp_path / "warm.pcap", n_benign=70, n_attack=15)
    k = Kitsune(
        pcap_path,
        max_autoencoder_size=10,
        fm_grace_period=15,
        ad_grace_period=35,
        mode="paper",
        max_entries=200,
        evict_on_full=True,
    )
    assert k.max_entries == 200
    scores = k.process_all()
    assert len(scores) == 85
    assert k.total_entries <= 200
    assert k.threshold_phi(1.5) == pytest.approx(k.max_train_rmse * 1.5)
    assert k.threshold_for_alpha(0.01) is not None
    assert k.anomaly_p_value(float(scores[-1])) is not None
    assert k.anomaly_log_prob(float(scores[-1])) is not None
    k.calibrate_benign(0.02)
    assert k.log_normal_mean is not None
    assert k.log_normal_std is not None

    state_file = tmp_path / "kitsune_state.json"
    k.save_state(state_file)
    k_resumed = Kitsune.from_state(pcap_path, state_file)
    assert k_resumed.phase == "executing"
    assert k_resumed.num_features == 115
    resumed_score = k_resumed.next_packet()
    assert resumed_score is not None and resumed_score > 0.0
    assert k_resumed.to_model_json() == k_resumed.clone_anom_detector().to_json()
    k_resumed.set_max_entries(250)
    assert k_resumed.max_entries == 250
    assert k_resumed.clean_old_records(1e-3, 1e12) >= 0

    # 6. Python CLI: --alert-format jsonl, --lambdas, --seed, --max-entries, state I/O
    cli_state = tmp_path / "cli_state.json"
    rc = cli_main(
        [
            "run",
            str(pcap_path),
            "--mode",
            "paper",
            "--lambdas",
            "5,1,0.1",
            "--seed",
            "42",
            "--max-entries",
            "200",
            "--evict-on-full",
            "--fm-grace",
            "10",
            "--ad-grace",
            "30",
            "--threshold",
            "0.0",
            "--alert-format",
            "jsonl",
            "--save-state",
            str(cli_state),
            "--quiet",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out.strip().splitlines()
    assert len(captured) > 0
    alert_obj = json.loads(captured[0])
    assert alert_obj["event"] == "alert"
    assert alert_obj["src_ip"] == "10.0.0.2"

    rc2 = cli_main(
        [
            "run",
            str(pcap_path),
            "--load-state",
            str(cli_state),
            "--quiet",
        ]
    )
    assert rc2 == 0

    # 7. Verify KitNET stub parity (no Kitsune-only attributes, has train_guarded)
    assert hasattr(KitNET, "train_guarded")
    for non_kitnet_attr in ("max_entries", "to_state_json", "save_state", "net_stat"):
        assert not hasattr(KitNET, non_kitnet_attr)

    # 8. Fast-path CLI summary tracks executed packets under --extend-grace-on-skip
    rc3 = cli_main(
        [
            "run",
            str(pcap_path),
            "--fm-grace",
            "10",
            "--ad-grace",
            "20",
            "--train-threshold",
            "0.0001",
            "--extend-grace-on-skip",
        ]
    )
    assert rc3 == 0
    err_out = capsys.readouterr().err
    assert "executed=" in err_out
    # With an ultra-low train_threshold, packets after bootstrap are skipped
    # so fewer than 54 packets reach execution.
    exec_field = err_out.split("executed=")[1].split(" ")[0]
    assert int(exec_field) < (85 - 31)


def _find_rust_cli_binary(repo_root: Path) -> Path | None:
    bin_name = "kitsune.exe" if os.name == "nt" else "kitsune"
    env_bin = os.environ.get("KITSUNE_CLI_BIN")
    if env_bin:
        env_path = Path(env_bin)
        if env_path.is_file():
            return env_path
        checked = [str(env_path)]
        if not env_path.is_absolute():
            repo_rel = repo_root / env_path
            if repo_rel.is_file():
                return repo_rel
            checked.append(str(repo_rel))
        pytest.fail(f"KITSUNE_CLI_BIN={env_bin!r} not found (checked: {checked})")

    cargo_target_dir = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target_dir:
        raw_target = Path(cargo_target_dir)
        target_dir = (
            raw_target
            if raw_target.is_absolute() or raw_target.exists()
            else repo_root / raw_target
        )
    else:
        target_dir = repo_root / "target"

    candidates = [
        target_dir / "release" / bin_name,
        target_dir / "ci" / bin_name,
        target_dir / "debug" / bin_name,
    ]
    existing = [cand for cand in candidates if cand.is_file()]
    if existing:
        return max(existing, key=lambda p: p.stat().st_mtime_ns)

    if os.environ.get("KITSUNE_REQUIRE_CLI_PARITY") == "1":
        checked = [str(c) for c in candidates]
        pytest.fail(
            "Native Rust kitsune binary not found while "
            f"KITSUNE_REQUIRE_CLI_PARITY=1 (checked: {checked})"
        )
    return None


def test_find_rust_cli_binary_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_name = "kitsune.exe" if os.name == "nt" else "kitsune"
    monkeypatch.delenv("KITSUNE_CLI_BIN", raising=False)
    monkeypatch.delenv("CARGO_TARGET_DIR", raising=False)
    monkeypatch.delenv("KITSUNE_REQUIRE_CLI_PARITY", raising=False)

    # 1. Picks the newest binary across release/ci/debug rather than a stale release
    rel_bin = tmp_path / "target" / "release" / bin_name
    ci_bin = tmp_path / "target" / "ci" / bin_name
    dbg_bin = tmp_path / "target" / "debug" / bin_name
    for p, mtime in ((rel_bin, 100), (ci_bin, 200), (dbg_bin, 300)):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")
        os.utime(p, (mtime, mtime))
    assert _find_rust_cli_binary(tmp_path) == dbg_bin

    os.utime(ci_bin, (400, 400))
    assert _find_rust_cli_binary(tmp_path) == ci_bin

    # 2. Explicit KITSUNE_CLI_BIN fails fast instead of silently falling back
    monkeypatch.setenv("KITSUNE_CLI_BIN", str(tmp_path / "nonexistent-kitsune"))
    with pytest.raises(pytest.fail.Exception, match="KITSUNE_CLI_BIN"):
        _find_rust_cli_binary(tmp_path)

    # Relative KITSUNE_CLI_BIN resolves against repo_root when CWD differs
    monkeypatch.chdir(tmp_path / "target")
    monkeypatch.setenv("KITSUNE_CLI_BIN", str(Path("target") / "release" / bin_name))
    assert _find_rust_cli_binary(tmp_path) == rel_bin

    # 3. CARGO_TARGET_DIR is respected when KITSUNE_CLI_BIN is unset
    monkeypatch.delenv("KITSUNE_CLI_BIN", raising=False)
    custom_target = tmp_path / "custom-target"
    custom_bin = custom_target / "debug" / bin_name
    custom_bin.parent.mkdir(parents=True, exist_ok=True)
    custom_bin.write_bytes(b"")
    monkeypatch.setenv("CARGO_TARGET_DIR", str(custom_target))
    assert _find_rust_cli_binary(tmp_path) == custom_bin


def test_rust_and_python_cli_exact_parity(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    import subprocess

    from kitsune_rs._cli import main as cli_main

    pcap_path = _make_synthetic_pcap(tmp_path / "parity.pcap", n_benign=45, n_attack=15)

    # 1. -V / --version and --help output match Rust CLI (`kitsune <version>`)
    for ver_flag in ("-V", "--version"):
        assert cli_main([ver_flag]) == 0
        assert capsys.readouterr().out.strip() == f"kitsune {kitsune_rs.__version__}"

    assert cli_main(["--help"]) == 0
    py_help = capsys.readouterr().out
    assert "Usage: kitsune <COMMAND>" in py_help

    # 1b. Redirected Python stdin ('-') and `python -m kitsune_rs` subprocess stdin
    pcap_bytes = pcap_path.read_bytes()
    monkeypatch.setattr(sys, "stdin", io.BytesIO(pcap_bytes))
    assert cli_main(["extract", "-", "--limit", "3"]) == 0
    stdin_lines = capsys.readouterr().out.strip().splitlines()
    assert len(stdin_lines) == 4
    assert len(stdin_lines[0].split(",")) == 100
    monkeypatch.undo()

    mod_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "kitsune_rs",
            "run",
            "-",
            "--fm-grace",
            "10",
            "--ad-grace",
            "20",
        ],
        input=pcap_bytes,
        capture_output=True,
        check=True,
    )
    assert b"executed=29" in mod_proc.stderr

    # 2. --alert-format accepts case-insensitive aliases (plain, json) and rejects bad
    for fmt_alias in ("plain", "TEXT", "json", "JSONL"):
        rc = cli_main(
            [
                "run",
                str(pcap_path),
                "--fm-grace",
                "10",
                "--ad-grace",
                "20",
                "--threshold",
                "0.0",
                "--alert-format",
                fmt_alias,
                "--quiet",
            ]
        )
        assert rc == 0
        assert len(capsys.readouterr().out.strip().splitlines()) > 0

    assert cli_main(["run", str(pcap_path), "--alert-format", "yaml", "--quiet"]) == 1
    assert "Invalid --alert-format" in capsys.readouterr().err

    # 3. Direct zero-clone Kitsune.n_executed property
    k_chk = Kitsune(pcap_path, fm_grace_period=10, ad_grace_period=20)
    k_chk.process_all()
    assert k_chk.n_executed == k_chk.clone_anom_detector().n_executed == 29

    # 4. Byte-for-byte parity against native Rust `kitsune` binary when present
    repo_root = Path(__file__).resolve().parent.parent
    rust_bin = _find_rust_cli_binary(repo_root)
    if rust_bin is None:
        return

    # Version and help output parity
    rs_ver = subprocess.run(
        [str(rust_bin), "-V"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    assert rs_ver.stdout.strip() == f"kitsune {kitsune_rs.__version__}"

    rs_help = subprocess.run(
        [str(rust_bin), "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    assert rs_help.stdout == py_help

    # Text alerts + CSV + opened stderr header parity
    rs_csv = tmp_path / "rust.csv"
    py_csv = tmp_path / "py.csv"
    common_args = [
        "run",
        str(pcap_path),
        "--fm-grace",
        "10",
        "--ad-grace",
        "20",
        "--alpha",
        "0.5",
        "--threshold",
        "0.0",
    ]
    rs_run = subprocess.run(
        [str(rust_bin), *common_args, "--output", str(rs_csv)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    rc_py = cli_main([*common_args, "--output", str(py_csv)])
    assert rc_py == 0
    py_cap = capsys.readouterr()

    assert rs_run.stdout == py_cap.out
    assert rs_csv.read_text(encoding="utf-8") == py_csv.read_text(encoding="utf-8")
    assert rs_run.stderr.splitlines()[0] == py_cap.err.splitlines()[0]
    assert (
        rs_run.stderr.splitlines()[-1].split(" | ", 1)[1]
        == py_cap.err.splitlines()[-1].split(" | ", 1)[1]
    )

    # JSONL alerts byte-for-byte parity
    rs_jsonl = subprocess.run(
        [str(rust_bin), *common_args, "--alert-format", "json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    rc_py_j = cli_main([*common_args, "--alert-format", "json"])
    assert rc_py_j == 0
    py_jsonl = capsys.readouterr().out
    assert rs_jsonl.stdout == py_jsonl

    # Extract CSV byte-for-byte parity
    rs_ext = subprocess.run(
        [
            str(rust_bin),
            "extract",
            str(pcap_path),
            "--mode",
            "paper",
            "--limit",
            "5",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    rc_py_e = cli_main(["extract", str(pcap_path), "--mode", "paper", "--limit", "5"])
    assert rc_py_e == 0
    py_ext = capsys.readouterr().out
    assert rs_ext.stdout == py_ext


def test_cli_streaming_short_reads_broken_pipe_and_interrupts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import signal
    import subprocess
    import time

    from kitsune_rs._cli import main as cli_main

    pcap_path = _make_synthetic_pcap(tmp_path / "edge.pcap", n_benign=5, n_attack=0)
    pcap_bytes = pcap_path.read_bytes()

    # 1. Chunked 2-byte Python stdin works for both PCAP and TSV auto-detection
    class ChunkedReader:
        def __init__(self, data: bytes, step: int = 2) -> None:
            self._data = data
            self._pos = 0
            self._step = step

        def read(self, n: int = -1) -> bytes:
            if self._pos >= len(self._data):
                return b""
            size = self._step if n < 0 else min(self._step, n)
            end = min(len(self._data), self._pos + size)
            chunk = self._data[self._pos : end]
            self._pos = end
            return chunk

    monkeypatch.setattr(sys, "stdin", ChunkedReader(pcap_bytes, step=2))
    assert cli_main(["extract", "-", "--limit", "2"]) == 0
    assert len(capsys.readouterr().out.strip().splitlines()) == 3
    monkeypatch.undo()

    tsv_bytes = (
        b"frame.time_epoch\tframe.len\teth.src\teth.dst\tip.src\tip.dst\t"
        b"tcp.srcport\ttcp.dstport\tudp.srcport\tudp.dstport\ticmp.type\t"
        b"icmp.code\tarp.opcode\tarp.src.hw_mac\tarp.src.proto_ipv4\t"
        b"arp.dst.hw_mac\tarp.dst.proto_ipv4\tipv6.src\tipv6.dst\n"
        b"1700000000.1\t64\t00:11:22:33:44:55\t66:77:88:99:aa:bb\t"
        b"10.0.0.2\t10.0.0.1\t50000\t443\t\t\t\t\t\t\t\t\t\t\t\n"
    )
    monkeypatch.setattr(sys, "stdin", ChunkedReader(tsv_bytes, step=2))
    assert cli_main(["extract", "-"]) == 0
    assert len(capsys.readouterr().out.strip().splitlines()) == 2
    monkeypatch.undo()

    # 2. KeyboardInterrupt in redirected Python stdin returns 130 with empty stderr
    class InterruptingReader:
        def read(self, _n: int = -1) -> bytes:
            raise KeyboardInterrupt

    monkeypatch.setattr(sys, "stdin", InterruptingReader())
    assert cli_main(["extract", "-"]) == 130
    assert capsys.readouterr().err == ""
    monkeypatch.undo()

    # 3. BrokenPipeError on redirected Python stdout exits 0 cleanly without error text
    class BrokenPipeWriter:
        def write(self, _s: str) -> int:
            raise BrokenPipeError("broken pipe")

        def flush(self) -> None:
            pass

    monkeypatch.setattr(sys, "stdout", BrokenPipeWriter())
    assert cli_main(["extract", str(pcap_path)]) == 0
    assert capsys.readouterr().err == ""
    monkeypatch.undo()

    # 4. Non-UTF-8 surrogate-escaped argv on POSIX is passed cleanly as OsString
    if os.name == "posix":
        bad_arg = os.fsdecode(b"nonexistent_\xff_capture.pcap")
        assert cli_main(["run", bad_arg]) == 1
        assert "error:" in capsys.readouterr().err

        # 5. Live stdin subprocess exits cleanly on SIGINT both before and after header
        for send_header in (False, True):
            proc = subprocess.Popen(
                [sys.executable, "-m", "kitsune_rs", "run", "-"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            try:
                assert proc.stdin is not None
                if send_header:
                    proc.stdin.write(pcap_bytes[:24])
                    proc.stdin.flush()
                time.sleep(0.25)
                proc.send_signal(signal.SIGINT)
                rc = proc.wait(timeout=3.0)
                stderr_out = proc.stderr.read() if proc.stderr is not None else b""
                assert rc == 130
                assert b"error: I/O error:" not in stderr_out
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                for pipe in (proc.stdin, proc.stdout, proc.stderr):
                    if pipe is not None:
                        pipe.close()


def test_audit_regressions_lambdas_limits_fe_eviction_csv_and_signals(
    tmp_path: Path,
) -> None:
    import csv
    import math
    import signal

    from kitsune_rs._cli import main as cli_main

    pcap_path = _make_synthetic_pcap(tmp_path / "reg.pcap", n_benign=20, n_attack=0)

    # 1. Duplicate lambdas rejected in NetStat, FeatureExtractor, Kitsune, and CLI
    with pytest.raises(ValueError, match="duplicate"):
        NetStat(lambdas=[1.0, 1.0])
    with pytest.raises(ValueError, match="duplicate"):
        FeatureExtractor(pcap_path, lambdas=[5.0, 1.0, 5.0])
    with pytest.raises(ValueError, match="duplicate"):
        Kitsune(pcap_path, lambdas=[0.5, 0.5])
    assert cli_main(["extract", str(pcap_path), "--lambdas", "1,1"]) == 1

    # 2. Paper mode IncStatDB.get_2d_stats(A, A) does not alias (A, B)
    db_paper = IncStatDB(mode="paper")
    for i, val in enumerate([10.0, 20.0, 30.0, 40.0]):
        db_paper.update_get_1d2d_stats("A", "B", 1.0 + i * 0.1, val, 1.0)
        db_paper.update_get_1d2d_stats("B", "A", 1.05 + i * 0.1, val * 2.0, 1.0)
    ab = db_paper.get_2d_stats("A", "B", 1.0)
    assert math.isfinite(ab[0]) and ab[0] > 0.0
    aa = db_paper.get_2d_stats("A", "A", 1.0)
    assert math.isnan(aa[0]) and math.isnan(aa[1])

    # 3. NetStat(host_limit=H, evict_on_full=True) applies linear anti-DoS cap,
    #    while Kitsune-py netStat() / HostLimit / HostSimplexLimit defaults stay intact
    ns_lin = NetStat(host_limit=16, evict_on_full=True, mode="paper")
    for i in range(600):
        ns_lin.update_get_stats(
            0,
            "00:11:22:33:44:55",
            "aa:bb:cc:dd:ee:ff",
            f"10.0.{i >> 8}.{i & 0xFF}",
            str(10000 + i),
            "10.0.0.1",
            "80",
            64.0,
            i * 0.001,
        )
    assert ns_lin.total_entries <= 560

    ns_compat_default = netStat()
    assert ns_compat_default.channel_limit == 255
    ns_explicit_simplex = NetStat(
        host_limit=16, host_simplex_limit=1000, evict_on_full=True, mode="paper"
    )
    assert ns_explicit_simplex.channel_limit == 256
    # Consistent snake_case > CamelCase alias precedence
    assert NetStat(host_limit=10, HostLimit=20).channel_limit == 10
    assert NetStat(HostLimit=20).channel_limit == 20

    # 4. parse_limit rejects negative / NaN / -inf / fractional values,
    #    while preserving None, +inf, non-negative ints, and Kitsune-py 10**33 limits
    for bad_lim in (-1, -5.0, float("-inf"), float("nan"), 1.5):
        with pytest.raises(ValueError):
            IncStatDB(limit=bad_lim)
        with pytest.raises(ValueError):
            FeatureExtractor(pcap_path, limit=bad_lim)
        with pytest.raises(ValueError):
            Kitsune(pcap_path, limit=bad_lim)
    assert len(IncStatDB(limit=10**33)) == 0
    assert len(IncStatDB(limit=float("inf"))) == 0
    assert len(FeatureExtractor(pcap_path, limit=3.0).extract_all()) == 3

    # 5. FeatureExtractor (standalone & live Kitsune.FE) exposes max_entries & cleanup
    with FeatureExtractor(pcap_path, max_entries=100, evict_on_full=True) as fe_managed:
        assert fe_managed.max_entries == 100
        assert fe_managed.get_next_vector().shape == (100,)
        fe_managed.set_max_entries(150)
        assert fe_managed.max_entries == 150
        assert fe_managed.clean_old_records(1e-3, 1e12) > 0
        assert fe_managed.total_entries == 0

    with Kitsune(
        pcap_path, fm_grace_period=4, ad_grace_period=4, max_entries=120
    ) as k_managed:
        assert k_managed.FE.max_entries == k_managed.max_entries == 120
        assert k_managed.proc_next_packet() == 0.0
        k_managed.FE.set_max_entries(200)
        assert k_managed.max_entries == 200
        assert k_managed.FE.clean_old_records(1e-3, 1e12) > 0
        assert k_managed.total_entries == 0

    # 6. CLI --output CSV quotes TSV fields containing commas and quotes
    tsv_path = tmp_path / "special.tsv"
    csv_path = tmp_path / "special.csv"
    tsv_path.write_text(
        "frame.time_epoch\tframe.len\teth.src\teth.dst\tip.src\tip.dst\t"
        "tcp.srcport\ttcp.dstport\tudp.srcport\tudp.dstport\ticmp.type\t"
        "icmp.code\tarp.opcode\tarp.src.hw_mac\tarp.src.proto_ipv4\t"
        "arp.dst.hw_mac\tarp.dst.proto_ipv4\tipv6.src\tipv6.dst\n"
        "1700000000.1\t64\t00:11:22:33:44:55\t66:77:88:99:aa:bb\t"
        '10.0.0.1,10.0.0.2\t"10.0.0.3"\t50000\t443\t\t\t\t\t\t\t\t\t\t\t\n',
        encoding="utf-8",
    )
    assert (
        cli_main(
            [
                "run",
                str(tsv_path),
                "--fm-grace",
                "1",
                "--ad-grace",
                "1",
                "--output",
                str(csv_path),
                "--quiet",
            ]
        )
        == 0
    )
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        parsed_rows = list(csv.reader(f))
    assert len(parsed_rows) == 2
    assert len(parsed_rows[1]) == 8
    assert parsed_rows[1][3] == "10.0.0.1,10.0.0.2"
    assert parsed_rows[1][5] == '"10.0.0.3"'

    # 7. GIL-detached batch processing honors Python signals (Ctrl-C / SIGALRM)
    if hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer"):
        prev_handler = signal.getsignal(signal.SIGALRM)

        def _raise_interrupt(_signum: int, _frame: object) -> None:
            raise KeyboardInterrupt

        signal.signal(signal.SIGALRM, _raise_interrupt)
        try:
            kn_sig = KitNET(
                10,
                max_autoencoder_size=10,
                fm_grace_period=200,
                ad_grace_period=200_000,
                feature_map=[list(range(10))],
            )
            big_batch = np.ones((200_000, 10), dtype=np.float64)
            signal.setitimer(signal.ITIMER_REAL, 0.005)
            with pytest.raises(KeyboardInterrupt):
                kn_sig.process_batch(big_batch)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, prev_handler)


def test_fortran_batch_huge_m_overflow_and_load_state_overrides(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    from kitsune_rs._cli import main as cli_main

    # 1. KitNET.process_batch & execute_batch match exactly across C, Fortran,
    #    transposed, and strided 2D NumPy layouts
    rng = np.random.default_rng(7)
    x_c = rng.normal(size=(40, 4)).astype(np.float64)
    x_f = np.asfortranarray(x_c)
    x_t = np.ascontiguousarray(x_c.T).T
    x_strided = np.repeat(x_c, 2, axis=0)[::2]
    assert x_f.flags["F_CONTIGUOUS"] and not x_f.flags["C_CONTIGUOUS"]
    assert x_t.flags["F_CONTIGUOUS"] and not x_t.flags["C_CONTIGUOUS"]
    assert not x_strided.flags["C_CONTIGUOUS"] and not x_strided.flags["F_CONTIGUOUS"]

    def _run_batch(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        kn = KitNET(4, max_autoencoder_size=2, fm_grace_period=5, ad_grace_period=10)
        s_proc = kn.process_batch(arr)
        s_exec = kn.execute_batch(arr[:10])
        return s_proc, s_exec

    ref_proc, ref_exec = _run_batch(x_c)
    for alt in (x_f, x_t, x_strided):
        assert np.array_equal(alt, x_c)
        alt_proc, alt_exec = _run_batch(alt)
        np.testing.assert_allclose(alt_proc, ref_proc, rtol=0, atol=1e-15)
        np.testing.assert_allclose(alt_exec, ref_exec, rtol=0, atol=1e-15)

    # 2. Huge max_autoencoder_size (constructor & JSON) does not OOM/abort
    kn_huge_m = KitNET(
        4, max_autoencoder_size=10**18, fm_grace_period=2, ad_grace_period=4
    )
    for i in range(8):
        assert np.isfinite(kn_huge_m.process([float(i), 1.0, 2.0, 3.0]))
    d_huge = json.loads(kn_huge_m.to_json())
    d_huge["m"] = 10**18
    kn_huge_restored = KitNET.from_json(json.dumps(d_huge))
    assert kn_huge_restored.m == 10**18
    assert np.isfinite(kn_huge_restored.score([1.0, 1.0, 2.0, 3.0]))

    # 3. Overflow-safe autoencoder execution, extreme training range, and NetStat
    kn_ovf = KitNET(
        4,
        max_autoencoder_size=2,
        fm_grace_period=0,
        ad_grace_period=5,
        feature_map=[[0, 1], [2, 3]],
    )
    for _ in range(6):
        assert kn_ovf.process([1.0, 0.0, 2.0, 3.0]) == 0.0
    for spike in ([1.0, 1e150, 2.0, 3.0], [1e308, -1e308, 1e308, -1e308]):
        score = kn_ovf.execute(spike)
        assert np.isfinite(score) and score > 0.0

    kn_wide = KitNET(
        2,
        max_autoencoder_size=2,
        fm_grace_period=0,
        ad_grace_period=3,
        feature_map=[[0, 1]],
    )
    for row in ([-1e308, 0.0], [1e308, 1.0], [0.0, 0.5], [1e308, 0.25]):
        assert kn_wide.process(row) == 0.0
    assert np.isfinite(kn_wide.execute([0.0, 0.5]))

    ns = NetStat(mode="compat")
    v_big = ns.update_get_stats(
        0,
        "00:11:22:33:44:55",
        "aa:bb:cc:dd:ee:ff",
        "10.0.0.1",
        "80",
        "10.0.0.2",
        "443",
        1e200,
        1.0,
    )
    assert np.all(np.isfinite(v_big))

    # 4. Python CLI --load-state honors --max-entries / --evict-on-full and
    #    rejects conflicting or invalid flags
    tsv_path = tmp_path / "flood.tsv"
    state_path = tmp_path / "state.json"
    rows = [
        "frame.time_epoch\tframe.len\teth.src\teth.dst\tip.src\tip.dst\t"
        "tcp.srcport\ttcp.dstport\tudp.srcport\tudp.dstport\ticmp.type\t"
        "icmp.code\tarp.opcode\tarp.src.hw_mac\tarp.src.proto_ipv4\t"
        "arp.dst.hw_mac\tarp.dst.proto_ipv4\tipv6.src\tipv6.dst"
    ]
    for i in range(40):
        rows.append(
            f"{1700000000.0 + i * 0.001:.3f}\t64\t00:11:22:33:44:55\t"
            f"aa:bb:cc:dd:ee:ff\t10.0.0.{i + 1}\t10.0.1.1\t{10000 + i}\t443\t"
            "\t\t\t\t\t\t\t\t\t\t"
        )
    tsv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    assert (
        cli_main(
            [
                "run",
                str(tsv_path),
                "--mode",
                "paper",
                "--lambdas",
                "5,1",
                "--fm-grace",
                "2",
                "--ad-grace",
                "4",
                "--save-state",
                str(state_path),
                "--quiet",
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert (
        cli_main(
            [
                "run",
                str(tsv_path),
                "--load-state",
                str(state_path),
                "--max-entries",
                "20",
                "--evict-on-full",
                "--cleanup-interval",
                "10",
            ]
        )
        == 0
    )
    err_out = capsys.readouterr().err
    fe_entries = int(err_out.split("fe_entries=")[1].split()[0])
    assert fe_entries <= 20

    for bad_cli in (
        ["run", str(tsv_path), "--load-state", str(state_path), "--mode", "compat"],
        ["run", str(tsv_path), "--load-state", str(state_path), "--lambdas", "5,0.1"],
        ["run", str(tsv_path), "--load-state", str(state_path), "--max-entries", "5"],
        [
            "run",
            str(tsv_path),
            "--load-state",
            str(state_path),
            "--cleanup-interval",
            "0",
        ],
        ["run", str(tsv_path), "--load-state", str(state_path), "--host-limit", "32"],
    ):
        assert cli_main(bad_cli) == 1
        capsys.readouterr()


def test_paper_overflow_bom_tsv_bool_limit_and_state_eviction_apis(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io

    from kitsune_rs._cli import main as cli_main

    # 1. Paper & Compat NetStat remain finite on extreme bidirectional values + decay
    #    and roundtrip cleanly through JSON without null-float corruption
    for mode in ("compat", "paper"):
        ns = NetStat(mode=mode)
        for sip, sp, dip, dp, sz, ts in (
            ("10.0.0.1", "80", "10.0.0.2", "443", 1e200, 1.0),
            ("10.0.0.2", "443", "10.0.0.1", "80", 1e200, 1.1),
            ("10.0.0.1", "80", "10.0.0.2", "443", 2e200, 1.2),
            ("10.0.0.2", "443", "10.0.0.1", "80", 2e200, 1.3),
            ("10.0.0.1", "80", "10.0.0.2", "443", 100.0, 1000.0),
        ):
            vec = ns.update_get_stats(
                0,
                "00:11:22:33:44:55",
                "aa:bb:cc:dd:ee:ff",
                sip,
                sp,
                dip,
                dp,
                sz,
                ts,
            )
            assert np.all(np.isfinite(vec)), f"mode={mode} t={ts} non-finite"
        ns_round = NetStat.from_json(ns.to_json())
        assert ns_round.mode == mode

    # 2. CorClust and FM-phase KitNET handle extreme inputs without NaN or broken JSON
    cc = CorClust(3)
    cc.update([1e200, -1e200, 1.0])
    cc.update([-1e200, 1e200, 2.0])
    assert np.all(np.isfinite(cc.corr_dist()))
    assert sum(len(c) for c in cc.cluster(2)) == 3

    kn_fm = KitNET(3, max_autoencoder_size=2, fm_grace_period=4, ad_grace_period=2)
    kn_fm.process([1e200, -1e200, 1.0])
    kn_fm.process([-1e200, 1e200, 2.0])
    kn_restored = KitNET.from_json(kn_fm.to_json())
    assert kn_restored.process([0.5, 1.0, 1.5]) == 0.0

    # 3. UTF-8 BOM-prefixed TSV works from file and redirected stdin auto-detection
    tsv_rows = [
        "frame.time_epoch\tframe.len\teth.src\teth.dst\tip.src\tip.dst\t"
        "tcp.srcport\ttcp.dstport\tudp.srcport\tudp.dstport\ticmp.type\t"
        "icmp.code\tarp.opcode\tarp.src.hw_mac\tarp.src.proto_ipv4\t"
        "arp.dst.hw_mac\tarp.dst.proto_ipv4\tipv6.src\tipv6.dst"
    ]
    for i in range(25):
        tsv_rows.append(
            f"{1700000000.0 + i * 0.001:.3f}\t64\t00:11:22:33:44:55\t"
            f"aa:bb:cc:dd:ee:ff\t10.0.0.{i + 1}\t10.0.1.1\t{10000 + i}\t443\t"
            "\t\t\t\t\t\t\t\t\t\t"
        )
    bom_bytes = b"\xef\xbb\xbf" + ("\n".join(tsv_rows) + "\n").encode("utf-8")
    bom_tsv = tmp_path / "bom.tsv"
    bom_tsv.write_bytes(bom_bytes)

    with FeatureExtractor(bom_tsv) as fe_bom:
        assert fe_bom.format == "tsv"
        mat = fe_bom.extract_all()
        assert mat.shape == (25, 100)

    monkeypatch.setattr(sys, "stdin", io.BytesIO(bom_bytes))
    assert cli_main(["extract", "-", "--limit", "2"]) == 0
    assert len(capsys.readouterr().out.strip().splitlines()) == 3
    monkeypatch.undo()

    # 4. Boolean limit values are rejected cleanly
    for bad_bool in (True, False):
        with pytest.raises(ValueError):
            IncStatDB(limit=bad_bool)
        with pytest.raises(ValueError):
            FeatureExtractor(bom_tsv, limit=bad_bool)
        with pytest.raises(ValueError):
            Kitsune(bom_tsv, limit=bad_bool)

    # 5. Kitsune.from_state_json, from_state runtime overrides, and set_eviction
    k_src = Kitsune(
        bom_tsv,
        mode="paper",
        lambdas=[5.0, 1.0],
        fm_grace_period=2,
        ad_grace_period=4,
    )
    k_src.process_all()
    assert k_src.total_entries > 20
    state_json = k_src.to_state_json()
    state_file = tmp_path / "uncapped_state.json"
    k_src.save_state(state_file)

    with pytest.raises(ValueError):
        Kitsune.from_state_json(bom_tsv, state_json, limit=True)

    with Kitsune.from_state_json(
        bom_tsv,
        state_json,
        max_entries=20,
        cleanup_interval=10,
        cutoff_weight=0.01,
        evict_on_full=True,
    ) as k_mem:
        assert k_mem.phase == "executing"
        assert k_mem.max_entries == 20
        assert k_mem.total_entries <= 20
        scores = k_mem.process_all()
        assert len(scores) == 25 and np.all(np.isfinite(scores))
        assert k_mem.total_entries <= 20

    with Kitsune.from_state(
        bom_tsv,
        state_file,
        max_entries=20,
        evict_on_full=True,
    ) as k_disk:
        assert k_disk.total_entries <= 20
        k_disk.set_eviction(cleanup_interval=5, cutoff_weight=1e-2, evict_on_full=True)
        k_disk.FE.set_eviction(
            cleanup_interval=5, cutoff_weight=1e-2, evict_on_full=True
        )
        with pytest.raises(ValueError):
            k_disk.set_eviction(cleanup_interval=0)
        with pytest.raises(ValueError):
            k_disk.FE.set_eviction(cutoff_weight=-1.0)

    ns_ev = NetStat(mode="paper", max_entries=20)
    ns_ev.set_eviction(cleanup_interval=5, cutoff_weight=1e-3, evict_on_full=True)
    with pytest.raises(ValueError):
        ns_ev.set_eviction(cleanup_interval=0)
    for i in range(30):
        ns_ev.update_get_stats(
            0,
            "00:11:22:33:44:55",
            "aa:bb:cc:dd:ee:ff",
            f"10.2.0.{i + 1}",
            str(20000 + i),
            "10.0.0.1",
            "443",
            64.0,
            i * 0.001,
        )
        assert ns_ev.total_entries <= 20
