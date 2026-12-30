//! End-to-end integration tests for `kitsune-rs` (parsers, AfterImage, KitNET, CLI, and serde).

use kitsune_rs::{
    AfterImageMode, AutoencoderParams, CaptureFormat, CorClust, DenoisingAutoencoder,
    FeatureExtractor, IncStatDB, KitNetPhase, Kitsune, KitsuneConfig, LogNormalCalibrator, NetStat,
    PacketRecord, PacketSource,
};

#[cfg(feature = "serde")]
use kitsune_rs::{KitNET, KitsuneSnapshot};

/// Builds a synthetic IPv4 + TCP Ethernet frame.
fn build_ipv4_tcp_frame(
    src_mac: [u8; 6],
    dst_mac: [u8; 6],
    src_ip: [u8; 4],
    dst_ip: [u8; 4],
    sport: u16,
    dport: u16,
    payload_len: usize,
) -> Vec<u8> {
    let total_ip_len = (20 + 20 + payload_len) as u16;
    let mut frame = Vec::with_capacity(14 + total_ip_len as usize);
    // Ethernet header
    frame.extend_from_slice(&dst_mac);
    frame.extend_from_slice(&src_mac);
    frame.extend_from_slice(&0x0800u16.to_be_bytes());
    // IPv4 header (20 bytes)
    frame.push(0x45); // v4, IHL=5
    frame.push(0x00);
    frame.extend_from_slice(&total_ip_len.to_be_bytes());
    frame.extend_from_slice(&[0x00, 0x01, 0x00, 0x00]); // id, flags/frag=0
    frame.push(64); // TTL
    frame.push(6); // TCP
    frame.extend_from_slice(&[0x00, 0x00]); // checksum
    frame.extend_from_slice(&src_ip);
    frame.extend_from_slice(&dst_ip);
    // TCP header (20 bytes)
    frame.extend_from_slice(&sport.to_be_bytes());
    frame.extend_from_slice(&dport.to_be_bytes());
    frame.extend_from_slice(&[0u8; 16]);
    // Payload
    frame.resize(14 + total_ip_len as usize, 0x42);
    frame
}

/// Builds an ARP request Ethernet frame.
fn build_arp_frame(src_mac: [u8; 6], src_ip: [u8; 4], dst_ip: [u8; 4]) -> Vec<u8> {
    let mut frame = Vec::with_capacity(42);
    frame.extend_from_slice(&[0xff; 6]);
    frame.extend_from_slice(&src_mac);
    frame.extend_from_slice(&0x0806u16.to_be_bytes());
    // ARP payload (28 bytes)
    frame.extend_from_slice(&1u16.to_be_bytes()); // Ethernet
    frame.extend_from_slice(&0x0800u16.to_be_bytes()); // IPv4
    frame.push(6);
    frame.push(4);
    frame.extend_from_slice(&1u16.to_be_bytes()); // request
    frame.extend_from_slice(&src_mac);
    frame.extend_from_slice(&src_ip);
    frame.extend_from_slice(&[0u8; 6]);
    frame.extend_from_slice(&dst_ip);
    frame
}

/// Builds an ICMP Destination Unreachable frame quoting an inner IPv4+TCP packet.
fn build_icmp_unreach_with_inner_tcp(
    src_mac: [u8; 6],
    dst_mac: [u8; 6],
    outer_src: [u8; 4],
    outer_dst: [u8; 4],
    quoted_sport: u16,
    quoted_dport: u16,
) -> Vec<u8> {
    let inner_total: u16 = 28; // 20B IPv4 + 8B TCP
    let outer_total: u16 = 20 + 8 + inner_total;
    let mut frame = Vec::with_capacity(14 + outer_total as usize);
    frame.extend_from_slice(&dst_mac);
    frame.extend_from_slice(&src_mac);
    frame.extend_from_slice(&0x0800u16.to_be_bytes());
    // Outer IPv4
    frame.push(0x45);
    frame.push(0x00);
    frame.extend_from_slice(&outer_total.to_be_bytes());
    frame.extend_from_slice(&[0, 0, 0, 0]);
    frame.push(64);
    frame.push(1); // ICMP
    frame.extend_from_slice(&[0, 0]);
    frame.extend_from_slice(&outer_src);
    frame.extend_from_slice(&outer_dst);
    // ICMP Type 3 Code 0 (8 bytes)
    frame.extend_from_slice(&[3, 0, 0, 0, 0, 0, 0, 0]);
    // Inner quoted IPv4 header (20 bytes)
    frame.push(0x45);
    frame.push(0x00);
    frame.extend_from_slice(&inner_total.to_be_bytes());
    frame.extend_from_slice(&[0, 0, 0, 0]);
    frame.push(64);
    frame.push(6); // inner TCP
    frame.extend_from_slice(&[0, 0]);
    frame.extend_from_slice(&outer_dst);
    frame.extend_from_slice(&outer_src);
    // First 8 bytes of inner TCP header
    frame.extend_from_slice(&quoted_sport.to_be_bytes());
    frame.extend_from_slice(&quoted_dport.to_be_bytes());
    frame.extend_from_slice(&[0, 0, 0, 0]);
    frame
}

/// Wraps frames into a classic little-endian microsecond `.pcap` byte buffer.
fn encode_pcap(packets: &[(f64, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&0xa1b2_c3d4u32.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&0i32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&65535u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes()); // LINKTYPE_ETHERNET

    for (ts, data) in packets {
        let sec = ts.trunc() as u32;
        let usec = ((ts.fract()) * 1_000_000.0).round() as u32;
        let len = data.len() as u32;
        out.extend_from_slice(&sec.to_le_bytes());
        out.extend_from_slice(&usec.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(data);
    }
    out
}

/// Wraps frames into a `.pcapng` byte buffer (SHB + IDB + EPBs).
fn encode_pcapng(packets: &[(f64, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    // SHB (28 bytes)
    out.extend_from_slice(&0x0a0d_0d0au32.to_le_bytes());
    out.extend_from_slice(&28u32.to_le_bytes());
    out.extend_from_slice(&0x1a2b_3c4du32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(-1i64).to_le_bytes());
    out.extend_from_slice(&28u32.to_le_bytes());

    // IDB (20 bytes)
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&20u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // LINKTYPE_ETHERNET
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&65535u32.to_le_bytes());
    out.extend_from_slice(&20u32.to_le_bytes());

    // EPBs
    for (ts, data) in packets {
        let padded_len = (data.len() + 3) & !3;
        let block_len = (32 + padded_len) as u32;
        let ts_us = (*ts * 1_000_000.0).round() as u64;
        out.extend_from_slice(&6u32.to_le_bytes());
        out.extend_from_slice(&block_len.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // interface_id = 0
        out.extend_from_slice(&((ts_us >> 32) as u32).to_le_bytes());
        out.extend_from_slice(&(ts_us as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        out.resize(out.len() + (padded_len - data.len()), 0);
        out.extend_from_slice(&block_len.to_le_bytes());
    }
    out
}

#[test]
fn test_afterimage_headers_count_and_format() {
    let ns = NetStat::default();
    assert_eq!(ns.num_features(), 100);
    let headers = ns.get_net_stat_headers();
    assert_eq!(headers.len(), 100);
    assert_eq!(headers[0], "MI_dir_5_weight");
    assert_eq!(headers[15], "HH_5_weight_0");
    assert_eq!(headers[18], "HH_5_radius_0_1");
    assert_eq!(headers[50], "HH_jit_5_weight");
    assert_eq!(headers[65], "HpHp_5_weight_0");
    assert_eq!(headers[99], "HpHp_0.01_pcc_0_1");
}

#[test]
fn test_inc_stat_db_capacity_limit() {
    let mut db = IncStatDB::new(2, None).unwrap();
    assert!(db
        .update_get_1d_stats("hostA", 1.0, 60.0, 1.0, false)
        .is_ok());
    assert!(db
        .update_get_1d_stats("hostB", 1.1, 60.0, 1.0, false)
        .is_ok());
    // Updating an existing stream succeeds
    assert!(db
        .update_get_1d_stats("hostA", 1.2, 80.0, 1.0, false)
        .is_ok());
    // Registering a 3rd distinct stream exceeds limit=2
    assert!(db
        .update_get_1d_stats("hostC", 1.3, 60.0, 1.0, false)
        .is_err());
}

#[test]
fn test_pcap_and_pcapng_protocol_decoding_parity() {
    let mac_a = [0x00, 0x11, 0x22, 0x33, 0x44, 0x55];
    let mac_b = [0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff];
    let ip_a = [192, 168, 1, 10];
    let ip_b = [192, 168, 1, 20];

    let frames = vec![
        (
            1000.0,
            build_ipv4_tcp_frame(mac_a, mac_b, ip_a, ip_b, 51234, 80, 32),
        ),
        (1000.25, build_arp_frame(mac_a, ip_a, ip_b)),
        (
            1000.5,
            build_icmp_unreach_with_inner_tcp(mac_b, mac_a, ip_b, ip_a, 51234, 80),
        ),
    ];

    let pcap_bytes = encode_pcap(&frames);
    let pcapng_bytes = encode_pcapng(&frames);

    let mut src_pcap = PacketSource::from_bytes(&pcap_bytes).unwrap();
    let mut src_pcapng = PacketSource::from_bytes(&pcapng_bytes).unwrap();
    assert_eq!(src_pcap.format(), CaptureFormat::Pcap);
    assert_eq!(src_pcapng.format(), CaptureFormat::PcapNg);

    let mut r1 = PacketRecord::default();
    let mut r2 = PacketRecord::default();

    // Packet 1: TCP
    assert!(src_pcap.next_packet_into(&mut r1).unwrap());
    assert!(src_pcapng.next_packet_into(&mut r2).unwrap());
    assert_eq!(r1.src_ip, "192.168.1.10");
    assert_eq!(r1.dst_ip, "192.168.1.20");
    assert_eq!(r1.src_proto, "51234");
    assert_eq!(r1.dst_proto, "80");
    assert_eq!(r1.src_ip, r2.src_ip);
    assert_eq!(r1.src_proto, r2.src_proto);

    // Packet 2: ARP
    assert!(src_pcap.next_packet_into(&mut r1).unwrap());
    assert!(src_pcapng.next_packet_into(&mut r2).unwrap());
    assert_eq!(r1.src_proto, "arp");
    assert_eq!(r1.src_ip, "192.168.1.10");
    assert_eq!(r1.dst_ip, "192.168.1.20");
    assert_eq!(r2.src_proto, "arp");

    // Packet 3: ICMP Destination Unreachable quoting TCP 51234 -> 80
    assert!(src_pcap.next_packet_into(&mut r1).unwrap());
    assert!(src_pcapng.next_packet_into(&mut r2).unwrap());
    assert_eq!(r1.src_ip, "192.168.1.20");
    assert_eq!(r1.dst_ip, "192.168.1.10");
    assert_eq!(r1.src_proto, "51234");
    assert_eq!(r1.dst_proto, "80");
    assert_eq!(r2.src_proto, "51234");

    assert!(!src_pcap.next_packet_into(&mut r1).unwrap());
    assert!(!src_pcapng.next_packet_into(&mut r2).unwrap());
}

#[test]
fn test_tsv_streaming_feature_extractor() {
    let tsv = "\
frame.time_epoch\tframe.len\teth.src\teth.dst\tip.src\tip.dst\ttcp.srcport\ttcp.dstport\tudp.srcport\tudp.dstport\ticmp.type\ticmp.code\tarp.opcode\tarp.src.hw_mac\tarp.src.proto_ipv4\tarp.dst.hw_mac\tarp.dst.proto_ipv4\tipv6.src\tipv6.dst
1540446382.0\t60\t00:11:22:33:44:55\taa:bb:cc:dd:ee:ff\t10.0.0.1\t10.0.0.2\t12345\t443\t\t\t\t\t\t\t\t\t\t\t
1540446382.1\t74\taa:bb:cc:dd:ee:ff\t00:11:22:33:44:55\t10.0.0.2\t10.0.0.1\t\t\t\t\t8\t0\t\t\t\t\t\t\t
";
    let mut fe = FeatureExtractor::from_reader(tsv.as_bytes(), CaptureFormat::Tsv, None).unwrap();
    let v1 = fe.next_vector().unwrap().unwrap();
    assert_eq!(v1.len(), 100);
    assert!(v1.iter().all(|v| v.is_finite()));
    let v2 = fe.next_vector().unwrap().unwrap();
    assert_eq!(v2.len(), 100);
    assert!(v2.iter().all(|v| v.is_finite()));
    assert!(fe.next_vector().unwrap().is_none());
}

#[test]
fn test_end_to_end_kitsune_detects_traffic_flood_anomaly() {
    let mac_client = [0x00, 0x10, 0x20, 0x30, 0x40, 0x50];
    let mac_server = [0x00, 0xa0, 0xb0, 0xc0, 0xd0, 0xe0];
    let ip_client = [10, 0, 0, 2];
    let ip_server = [10, 0, 0, 1];

    let mut packets = Vec::with_capacity(420);
    let mut t = 1_700_000_000.0;

    // 320 benign periodic packets (10 pkt/s, small 64B payload)
    for i in 0..320 {
        t += 0.1;
        let frame = if i % 2 == 0 {
            build_ipv4_tcp_frame(mac_client, mac_server, ip_client, ip_server, 50000, 443, 24)
        } else {
            build_ipv4_tcp_frame(mac_server, mac_client, ip_server, ip_client, 443, 50000, 40)
        };
        packets.push((t, frame));
    }

    // 60 more benign packets during early execution phase
    for i in 0..60 {
        t += 0.1;
        let frame = if i % 2 == 0 {
            build_ipv4_tcp_frame(mac_client, mac_server, ip_client, ip_server, 50000, 443, 24)
        } else {
            build_ipv4_tcp_frame(mac_server, mac_client, ip_server, ip_client, 443, 50000, 40)
        };
        packets.push((t, frame));
    }

    // 40 sudden high-rate jumbo-packet SYN flood burst packets (10,000 pkt/s, 1400B payload)
    for k in 0..40 {
        t += 0.0001;
        let frame = build_ipv4_tcp_frame(
            mac_client,
            mac_server,
            ip_client,
            ip_server,
            30000 + k as u16,
            8080,
            1400,
        );
        packets.push((t, frame));
    }

    let pcap = encode_pcap(&packets);
    let config = KitsuneConfig {
        max_autoencoder_size: 10,
        fm_grace_period: Some(80),
        ad_grace_period: 220,
        learning_rate: 0.1,
        hidden_ratio: 0.75,
        ..Default::default()
    };

    let mut kitsune = Kitsune::from_bytes(&pcap, config).unwrap();
    let scores = kitsune.process_all().unwrap();
    assert_eq!(scores.len(), 420);
    assert_eq!(kitsune.anom_detector().phase(), KitNetPhase::Executing);

    // Grace period packets [0..=300] must emit 0.0
    assert!(scores[..=300].iter().all(|&s| s == 0.0));

    let benign_exec = &scores[301..380];
    let attack_exec = &scores[385..420];

    let benign_mean = benign_exec.iter().sum::<f64>() / (benign_exec.len() as f64);
    let attack_max = attack_exec.iter().copied().fold(0.0_f64, f64::max);

    assert!(
        benign_mean > 0.0 && benign_mean < 0.5,
        "benign_mean={benign_mean}"
    );
    assert!(
        attack_max > benign_mean * 5.0,
        "expected attack RMSE ({attack_max}) >> benign mean RMSE ({benign_mean})"
    );
}

#[test]
fn test_cor_clust_and_da_standalone() {
    let mut cc = CorClust::new(6);
    for k in 1..=50 {
        let f = k as f64;
        cc.update(&[f, f * 2.0, f * 3.0, -f, -f * 0.5, (k % 5) as f64])
            .unwrap();
    }
    let clusters = cc.cluster(3);
    let mut flat: Vec<usize> = clusters.iter().flatten().copied().collect();
    flat.sort_unstable();
    assert_eq!(flat, vec![0, 1, 2, 3, 4, 5]);
    assert!(clusters.iter().all(|c| !c.is_empty() && c.len() <= 3));

    let mut da = DenoisingAutoencoder::new(AutoencoderParams {
        n_visible: 4,
        grace_period: 10,
        hidden_ratio: Some(0.75),
        lr: 0.1,
        ..Default::default()
    })
    .unwrap();
    assert_eq!(da.n_hidden(), 3);
    for i in 0..20 {
        let r = da.train(&[1.0, 2.0, 3.0, 4.0 + (i as f64) * 0.01]).unwrap();
        assert!(r.is_finite() && r >= 0.0);
    }
    let normal_score = da.execute(&[1.0, 2.0, 3.0, 4.1]).unwrap();
    let anom_score = da.execute(&[100.0, -50.0, 300.0, 999.0]).unwrap();
    assert!(anom_score > normal_score * 10.0);
}

#[test]
fn test_cor_clust_nonzero_constant_features_exact_zero_residual() {
    // Regression test: `N * (1.0 / N) != 1.0` for IEEE-754 floats such as N = 49.
    // Dividing by `N` directly (matching NumPy `c / N`) guarantees zero residuals
    // for non-zero constant features and preserves correlation distance 1.0.
    let mut cc = CorClust::new(4);
    for k in 1..=60 {
        let f = k as f64;
        cc.update(&[1.0, 1.0, f, -f]).unwrap();
    }
    let d = cc.corr_dist();
    // Constant feature 0 vs constant feature 1 must have distance 1.0 (not 0.0)
    assert_eq!(d[1], 1.0);
    assert_eq!(d[4], 1.0);
    // Perfectly correlated/anti-correlated features remain unaffected
    assert!(d[2 * 4 + 3] > 1.99);
}

#[cfg(feature = "serde")]
#[test]
fn test_kitnet_json_roundtrip() {
    let mut kn = KitNET::from_config(kitsune_rs::KitNetConfig {
        max_autoencoder_size: 4,
        fm_grace_period: Some(20),
        ad_grace_period: 40,
        ..kitsune_rs::KitNetConfig::new(8)
    })
    .unwrap();
    for i in 0..70 {
        let v = (i as f64) * 0.1;
        let x = [v, v * 2.0, 1.0, 0.5, v.sin(), v.cos(), 3.0, 4.0];
        let _ = kn.process(&x).unwrap();
    }
    let probe = [1.2, 2.4, 1.0, 0.5, 1.2_f64.sin(), 1.2_f64.cos(), 3.0, 4.0];
    let s1 = kn.score(&probe).unwrap();

    let json = kn.to_json().unwrap();
    let kn2 = KitNET::from_json(&json).unwrap();
    let s2 = kn2.score(&probe).unwrap();
    assert!((s1 - s2).abs() < 1e-15);
}

#[test]
fn test_parameter_and_slice_validation() {
    // Reject non-finite / non-positive hidden_ratio and lr without panicking or OOM
    for bad_hr in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -0.5] {
        assert!(DenoisingAutoencoder::new(AutoencoderParams {
            n_visible: 4,
            hidden_ratio: Some(bad_hr),
            ..Default::default()
        })
        .is_err());
    }
    for bad_lr in [f64::NAN, f64::INFINITY, 0.0, -0.1] {
        assert!(DenoisingAutoencoder::new(AutoencoderParams {
            n_visible: 4,
            n_hidden: 2,
            lr: bad_lr,
            ..Default::default()
        })
        .is_err());
    }

    // Wrong output slice length returns Err instead of panicking
    let mut ns = NetStat::default();
    let mut short_buf = [0.0_f64; 10];
    assert!(ns
        .update_get_stats_into(
            "00:11:22:33:44:55",
            "aa:bb:cc:dd:ee:ff",
            "10.0.0.1",
            "1234",
            "10.0.0.2",
            "80",
            60.0,
            1.0,
            &mut short_buf,
        )
        .is_err());

    let tsv = "\
frame.time_epoch\tframe.len\teth.src\teth.dst\tip.src\tip.dst\ttcp.srcport\ttcp.dstport\tudp.srcport\tudp.dstport\ticmp.type\ticmp.code\tarp.opcode\tarp.src.hw_mac\tarp.src.proto_ipv4\tarp.dst.hw_mac\tarp.dst.proto_ipv4\tipv6.src\tipv6.dst
1540446382.0\t60\t00:11:22:33:44:55\taa:bb:cc:dd:ee:ff\t10.0.0.1\t10.0.0.2\t12345\t443\t\t\t\t\t\t\t\t\t\t\t
";
    let mut fe = FeatureExtractor::from_reader(tsv.as_bytes(), CaptureFormat::Tsv, None).unwrap();
    assert!(fe.next_vector_into(&mut short_buf).is_err());
    assert_eq!(fe.packets_processed(), 0);

    // Reject non-positive / non-finite decay lambdas
    for bad_lam in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(NetStat::new(Some(vec![1.0, bad_lam]), 255, 1000).is_err());
        assert!(IncStatDB::new(100, Some(bad_lam)).is_err());
        let mut db = IncStatDB::default();
        assert!(db
            .update_get_1d_stats("k", 1.0, 10.0, bad_lam, false)
            .is_err());
        assert!(Kitsune::from_bytes(
            tsv.as_bytes(),
            KitsuneConfig {
                lambdas: Some(vec![bad_lam]),
                ..Default::default()
            }
        )
        .is_err());
    }

    // Reject n_features that would overflow n*n correlation matrix
    assert!(kitsune_rs::KitNET::from_config(kitsune_rs::KitNetConfig {
        fm_grace_period: Some(5),
        ad_grace_period: 10,
        ..kitsune_rs::KitNetConfig::new(usize::MAX)
    })
    .is_err());
}

#[test]
fn test_pcapng_idb_tsresol_and_tsoffset_and_close() {
    let frame = build_ipv4_tcp_frame(
        [0x00, 0x11, 0x22, 0x33, 0x44, 0x55],
        [0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff],
        [10, 0, 0, 1],
        [10, 0, 0, 2],
        12345,
        443,
        16,
    );

    let mut out = Vec::new();
    // SHB (28 bytes)
    out.extend_from_slice(&0x0a0d_0d0au32.to_le_bytes());
    out.extend_from_slice(&28u32.to_le_bytes());
    out.extend_from_slice(&0x1a2b_3c4du32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(-1i64).to_le_bytes());
    out.extend_from_slice(&28u32.to_le_bytes());

    // IDB with if_tsresol=9 (10^-9 s, padded to 4B) + if_tsoffset=1_700_000_000s (8B) + endofopt (4B)
    let mut idb_opts = Vec::new();
    // opt 9 (if_tsresol), len 1, value 9 + 3B padding
    idb_opts.extend_from_slice(&9u16.to_le_bytes());
    idb_opts.extend_from_slice(&1u16.to_le_bytes());
    idb_opts.extend_from_slice(&[9u8, 0, 0, 0]);
    // opt 14 (if_tsoffset), len 8, value 1_700_000_000i64
    let ts_offset: i64 = 1_700_000_000;
    idb_opts.extend_from_slice(&14u16.to_le_bytes());
    idb_opts.extend_from_slice(&8u16.to_le_bytes());
    idb_opts.extend_from_slice(&ts_offset.to_le_bytes());
    // opt 0 (endofopt), len 0
    idb_opts.extend_from_slice(&0u16.to_le_bytes());
    idb_opts.extend_from_slice(&0u16.to_le_bytes());

    let idb_len = (20 + idb_opts.len()) as u32;
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&idb_len.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // LINKTYPE_ETHERNET
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&65535u32.to_le_bytes());
    out.extend_from_slice(&idb_opts);
    out.extend_from_slice(&idb_len.to_le_bytes());

    // Two EPBs with relative timestamps 0.5s and 1.25s in nanoseconds
    for rel_ns in [500_000_000u64, 1_250_000_000u64] {
        let padded_len = (frame.len() + 3) & !3;
        let block_len = (32 + padded_len) as u32;
        out.extend_from_slice(&6u32.to_le_bytes());
        out.extend_from_slice(&block_len.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // iface 0
        out.extend_from_slice(&((rel_ns >> 32) as u32).to_le_bytes());
        out.extend_from_slice(&(rel_ns as u32).to_le_bytes());
        out.extend_from_slice(&(frame.len() as u32).to_le_bytes());
        out.extend_from_slice(&(frame.len() as u32).to_le_bytes());
        out.extend_from_slice(&frame);
        out.resize(out.len() + (padded_len - frame.len()), 0);
        out.extend_from_slice(&block_len.to_le_bytes());
    }

    let mut src = PacketSource::from_bytes(&out).unwrap();
    let mut rec = PacketRecord::default();
    assert!(src.next_packet_into(&mut rec).unwrap());
    assert!((rec.timestamp - 1_700_000_000.5).abs() < 1e-6);

    // Closing the source causes subsequent reads to return EOF immediately
    src.close();
    assert!(src.is_closed());
    assert!(!src.next_packet_into(&mut rec).unwrap());

    // Closing Kitsune stops reading while preserving counters and KitNET state
    let mut kitsune = Kitsune::from_bytes(&out, KitsuneConfig::default()).unwrap();
    assert!(kitsune.proc_next_packet().unwrap().is_some());
    assert_eq!(kitsune.packets_processed(), 1);
    kitsune.close();
    assert!(kitsune.proc_next_packet().unwrap().is_none());
    assert_eq!(kitsune.packets_processed(), 1);
    assert_eq!(kitsune.anom_detector().n_trained(), 1);
}

#[cfg(feature = "serde")]
#[test]
fn test_serde_untrained_kitnet_and_netstat_and_validation() {
    // 1. KitNET serialized right after FM (before any AD training, norm_min=+inf / norm_max=-inf)
    let mut kn = KitNET::from_config(kitsune_rs::KitNetConfig {
        max_autoencoder_size: 3,
        fm_grace_period: Some(5),
        ad_grace_period: 10,
        ..kitsune_rs::KitNetConfig::new(6)
    })
    .unwrap();
    for i in 0..6 {
        let f = i as f64;
        kn.process(&[f, f * 2.0, 1.0, 2.0, f + 0.5, 3.0]).unwrap();
    }
    assert_eq!(kn.phase(), KitNetPhase::AnomalyDetectorTraining);
    let json = kn.to_json().unwrap();
    let mut kn_restored = KitNET::from_json(&json).unwrap();

    // Training both copies identically must yield bit-identical scores
    for i in 6..25 {
        let f = i as f64;
        let x = [f, f * 2.0, 1.0, 2.0, f + 0.5, 3.0];
        let s1 = kn.process(&x).unwrap();
        let s2 = kn_restored.process(&x).unwrap();
        assert!((s1 - s2).abs() < 1e-15);
    }

    // 2. KitNET with custom feature_map before any training
    let kn_custom = KitNET::from_config(kitsune_rs::KitNetConfig {
        max_autoencoder_size: 2,
        fm_grace_period: Some(0),
        ad_grace_period: 5,
        feature_map: Some(vec![vec![0, 1], vec![2, 3]]),
        ..kitsune_rs::KitNetConfig::new(4)
    })
    .unwrap();
    let restored_custom = KitNET::from_json(&kn_custom.to_json().unwrap()).unwrap();
    assert_eq!(restored_custom.num_autoencoders(), 2);

    // 3. Corrupted JSON with inconsistent feature_map index is rejected on load
    let bad_json = json.replace("\"n\":6", "\"n\":2");
    assert!(KitNET::from_json(&bad_json).is_err());

    // 4. NetStat / IncStatDB JSON round-trip (cached NaNs skipped cleanly)
    let mut ns = NetStat::default();
    let _ = ns
        .update_get_stats(
            "00:11:22:33:44:55",
            "aa:bb:cc:dd:ee:ff",
            "10.0.0.1",
            "1234",
            "10.0.0.2",
            "80",
            64.0,
            100.0,
        )
        .unwrap();
    let ns_json = serde_json::to_string(&ns).unwrap();
    let mut ns_restored: NetStat = serde_json::from_str(&ns_json).unwrap();
    let v1 = ns
        .update_get_stats(
            "00:11:22:33:44:55",
            "aa:bb:cc:dd:ee:ff",
            "10.0.0.1",
            "1234",
            "10.0.0.2",
            "80",
            128.0,
            100.5,
        )
        .unwrap();
    let v2 = ns_restored
        .update_get_stats(
            "00:11:22:33:44:55",
            "aa:bb:cc:dd:ee:ff",
            "10.0.0.1",
            "1234",
            "10.0.0.2",
            "80",
            128.0,
            100.5,
        )
        .unwrap();
    assert_eq!(v1, v2);
}

#[test]
fn test_afterimage_eviction_and_dos_memory_bound() {
    // 1. Direct clean_old_records reclaims decayed 1D + linked 2D slots
    let mut db = IncStatDB::new(10, None).unwrap();
    db.update_get_1d2d_stats("10.0.0.1", "10.0.0.2", 0.0, 100.0, 1.0)
        .unwrap();
    assert_eq!(db.len(), 2);
    assert_eq!(db.num_covs(), 1);
    // After 20s with lambda=1.0, weight decays by 2^-20 < 1e-5
    let removed = db.clean_old_records(1e-3, 20.0);
    assert_eq!(removed, 2);
    assert_eq!(db.len(), 0);
    assert_eq!(db.num_covs(), 0);

    // 2. Evict-on-full bounds memory under random-IP flood (NDSS'18 Section VI)
    let mut ns = NetStat::new(Some(vec![5.0, 1.0]), 8, 4)
        .unwrap()
        .with_eviction(Some(50), 1e-3, true)
        .unwrap();
    for i in 0..200u32 {
        let src_ip = format!("192.168.{}.{}", (i >> 8) & 0xff, i & 0xff);
        let dst_ip = "10.0.0.1";
        let vec = ns
            .update_get_stats(
                "00:11:22:33:44:55",
                "aa:bb:cc:dd:ee:ff",
                &src_ip,
                "12345",
                dst_ip,
                "80",
                64.0,
                i as f64 * 0.5,
            )
            .unwrap();
        assert_eq!(vec.len(), 40);
        assert!(vec.iter().all(|v| v.is_finite()));
    }
    // Host table and overall entries remain strictly bounded despite 200 distinct source IPs
    assert!(ns.total_entries() <= 160);
}

#[test]
fn test_afterimage_paper_mode() {
    // 1. Parse accepts compat/paper and rejects removed stable/paper115 names
    assert_eq!(
        AfterImageMode::parse("compat").unwrap(),
        AfterImageMode::Compat
    );
    assert_eq!(
        AfterImageMode::parse("paper").unwrap(),
        AfterImageMode::Paper
    );
    assert_eq!(AfterImageMode::Paper.as_str(), "paper");
    assert!(AfterImageMode::parse("stable").is_err());
    assert!(AfterImageMode::parse("paper115").is_err());

    // 2. Paper clamps pcc to [-1, 1] without explosion on constant streams
    let mut ns_const = NetStat::default().with_mode(AfterImageMode::Paper);
    assert_eq!(ns_const.num_features(), 115);
    for i in 0..50 {
        let t = 1000.0 + (i as f64) * 0.037;
        let v = ns_const
            .update_get_stats(
                "00:11:22:33:44:55",
                "aa:bb:cc:dd:ee:ff",
                "10.0.0.1",
                "50000",
                "10.0.0.2",
                "443",
                60.0, // constant packet size -> catastrophic cancellation hazard in naive var
                t,
            )
            .unwrap();
        // Check all pcc columns (last column of every 7-tuple in HH [30..65] and HpHp [80..115])
        for lam_i in 0..5 {
            let hh_pcc = v[30 + lam_i * 7 + 6];
            let hp_pcc = v[80 + lam_i * 7 + 6];
            assert!((-1.0..=1.0).contains(&hh_pcc), "hh_pcc={hh_pcc}");
            assert!((-1.0..=1.0).contains(&hp_pcc), "hp_pcc={hp_pcc}");
        }
    }

    // 3. Paper extracts 115 features (MI + H + HH + HH_jit + HpHp), outputs std (not var),
    //    and zeroes HpHp for non-TCP/UDP packets (ARP / ICMP)
    let mut ns_paper = NetStat::default().with_mode(AfterImageMode::Paper);
    assert_eq!(ns_paper.num_features(), 115);
    let headers = ns_paper.get_net_stat_headers();
    assert_eq!(headers.len(), 115);
    assert_eq!(headers[0], "MI_dir_5_weight");
    assert_eq!(headers[15], "H_5_weight");
    assert_eq!(headers[30], "HH_5_weight_0");
    assert_eq!(headers[65], "HH_jit_5_weight");
    assert_eq!(headers[80], "HpHp_5_weight_0");

    // Non-TCP/UDP (ARP) zeroes all 35 HpHp features [80..115]
    let v_arp = ns_paper
        .update_get_stats(
            "00:11:22:33:44:55",
            "ff:ff:ff:ff:ff:ff",
            "10.0.0.1",
            "arp",
            "10.0.0.2",
            "arp",
            42.0,
            100.0,
        )
        .unwrap();
    assert_eq!(v_arp.len(), 115);
    assert!(v_arp[80..115].iter().all(|&x| x == 0.0));

    // TCP traffic populates HpHp and outputs actual std (~50.0 for sizes 100 and 200)
    let _ = ns_paper
        .update_get_stats(
            "00:11:22:33:44:55",
            "aa:bb:cc:dd:ee:ff",
            "10.0.0.1",
            "12345",
            "10.0.0.2",
            "80",
            100.0,
            100.0,
        )
        .unwrap();
    let v_tcp = ns_paper
        .update_get_stats(
            "00:11:22:33:44:55",
            "aa:bb:cc:dd:ee:ff",
            "10.0.0.1",
            "12345",
            "10.0.0.2",
            "80",
            200.0,
            100.0, // dt=0 -> equal weight 1 each, mean=150, std=50 (var would be 2500)
        )
        .unwrap();
    let h_std = v_tcp[15 + 2]; // H_5_std (after ARP 42 + TCP 100 + TCP 200)
    assert!(h_std < 100.0, "Paper must emit std not var, got {h_std}");
    let hp_std = v_tcp[80 + 2]; // HpHp_5_std of [100, 200] -> 50.0
    assert!(
        (hp_std - 50.0).abs() < 1e-6,
        "expected std=50.0, got {hp_std}"
    );
}

#[test]
fn test_kitnet_threshold_calibration_and_custom_feature_map_grace() {
    // 1. Custom feature_map with fm_grace_period=None defaults fm_grace to 0 (not ad_grace)
    let mut kn_custom = kitsune_rs::KitNET::from_config(kitsune_rs::KitNetConfig {
        max_autoencoder_size: 2,
        fm_grace_period: None,
        ad_grace_period: 10,
        feature_map: Some(vec![vec![0, 1], vec![2, 3]]),
        ..kitsune_rs::KitNetConfig::new(4)
    })
    .unwrap();
    assert_eq!(kn_custom.fm_grace_period(), 0);
    assert_eq!(kn_custom.phase(), KitNetPhase::AnomalyDetectorTraining);
    for i in 0..11 {
        let s = kn_custom
            .process(&[1.0 + (i as f64) * 0.01, 2.0, 3.0, 4.0])
            .unwrap();
        assert_eq!(s, 0.0);
    }
    assert_eq!(kn_custom.phase(), KitNetPhase::Executing);
    assert!(kn_custom.max_train_rmse() > 0.0);
    assert!(kn_custom.threshold_phi(1.5) > kn_custom.max_train_rmse());

    // 2. End-to-end pre-trained model loading skips training and scores from packet 1
    let mac_a = [0x00, 0x10, 0x20, 0x30, 0x40, 0x50];
    let mac_b = [0x00, 0xa0, 0xb0, 0xc0, 0xd0, 0xe0];
    let mut packets = Vec::new();
    let mut t = 1_700_000_000.0;
    for i in 0..80 {
        t += 0.1;
        packets.push((
            t,
            build_ipv4_tcp_frame(
                mac_a,
                mac_b,
                [10, 0, 0, 2],
                [10, 0, 0, 1],
                50000,
                443,
                24 + (i % 4),
            ),
        ));
    }
    let pcap = encode_pcap(&packets);
    let cfg = KitsuneConfig {
        max_autoencoder_size: 10,
        fm_grace_period: Some(15),
        ad_grace_period: 40,
        feature_mode: AfterImageMode::Paper,
        ..Default::default()
    };
    let mut trainer = Kitsune::from_bytes(&pcap, cfg.clone()).unwrap();
    assert_eq!(trainer.num_features(), 115);
    let _ = trainer.process_all().unwrap();
    assert_eq!(trainer.anom_detector().phase(), KitNetPhase::Executing);
    assert!(trainer.anom_detector().max_train_rmse() > 0.0);
    assert!(trainer.anom_detector().threshold_for_alpha(0.001).is_some());

    // Score a new capture from packet 1 using the pre-trained model
    let pretrained = trainer.anom_detector().clone();
    let mut scorer = Kitsune::from_bytes_with_model(&pcap, pretrained, cfg).unwrap();
    let first_score = scorer.proc_next_packet().unwrap().unwrap();
    assert!(
        first_score > 0.0,
        "pre-trained model must score immediately on packet 1"
    );

    // Mismatched feature count (115-feature model on 100-feature Compat extractor) returns Err
    let bad_cfg = KitsuneConfig {
        feature_mode: AfterImageMode::Compat,
        ..Default::default()
    };
    assert!(
        Kitsune::from_bytes_with_model(&pcap, trainer.anom_detector().clone(), bad_cfg).is_err()
    );
}

#[cfg(all(feature = "cli", feature = "serde"))]
#[test]
fn test_cli_stdin_streaming_load_model_and_thresholds() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let mac_a = [0x00, 0x10, 0x20, 0x30, 0x40, 0x50];
    let mac_b = [0x00, 0xa0, 0xb0, 0xc0, 0xd0, 0xe0];
    let mut packets = Vec::new();
    let mut t = 1_700_000_000.0;
    for i in 0..80 {
        t += 0.1;
        packets.push((
            t,
            build_ipv4_tcp_frame(
                mac_a,
                mac_b,
                [10, 0, 0, 2],
                [10, 0, 0, 1],
                50000,
                443,
                24 + (i % 3),
            ),
        ));
    }
    let pcap = encode_pcap(&packets);

    let bin = env!("CARGO_BIN_EXE_kitsune");
    let model_path = std::env::temp_dir().join(format!(
        "kitsune_rs_cli_test_model_{}.json",
        std::process::id()
    ));

    // 1. Pipe raw PCAP into `kitsune run - --mode paper --save-model ...`
    let mut child = Command::new(bin)
        .args([
            "run",
            "-",
            "--mode",
            "paper",
            "--fm-grace",
            "15",
            "--ad-grace",
            "35",
            "--beta",
            "1.0",
            "--alpha",
            "0.05",
            "--cleanup-interval",
            "20",
            "--evict-on-full",
            "--save-model",
            model_path.to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn kitsune binary");
    child.stdin.as_mut().unwrap().write_all(&pcap).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "stdin run failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("format=pcap"), "stderr={stderr}");
    assert!(stderr.contains("mode=paper"), "stderr={stderr}");
    assert!(stderr.contains("phase=feature_mapping"), "stderr={stderr}");
    assert!(stderr.contains("features=115"), "stderr={stderr}");
    assert!(stderr.contains("executed=29"), "stderr={stderr}");
    assert!(model_path.exists());

    // 2. Load the saved model and score all 80 piped packets immediately
    let mut child2 = Command::new(bin)
        .args([
            "run",
            "-",
            "--mode",
            "paper",
            "--load-model",
            model_path.to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn kitsune binary");
    child2.stdin.as_mut().unwrap().write_all(&pcap).unwrap();
    let out2 = child2.wait_with_output().unwrap();
    assert!(
        out2.status.success(),
        "load-model run failed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert!(stderr2.contains("executed=80"), "stderr2={stderr2}");

    // 3. Pipe raw PCAP into `kitsune extract - --mode paper --limit 3`
    let mut child3 = Command::new(bin)
        .args(["extract", "-", "--mode", "paper", "--limit", "3"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn kitsune binary");
    child3.stdin.as_mut().unwrap().write_all(&pcap).unwrap();
    let out3 = child3.wait_with_output().unwrap();
    assert!(out3.status.success());
    let lines: Vec<&str> = std::str::from_utf8(&out3.stdout).unwrap().lines().collect();
    assert_eq!(lines.len(), 4); // 1 header + 3 rows
    assert_eq!(lines[0].split(',').count(), 115);
    assert_eq!(lines[1].split(',').count(), 115);

    let _ = std::fs::remove_file(model_path);
}

#[test]
fn test_decay_underflow_invalidates_cached_stats() {
    // Insert via IncStatDB so cur_mean/cur_var/cur_std get populated
    let mut db = IncStatDB::new(16, None).unwrap();
    let _ = db
        .update_get_1d2d_stats("10.0.0.1", "10.0.0.2", 0.0, 120.0, 5.0)
        .unwrap();
    let _ = db
        .update_get_1d2d_stats("10.0.0.2", "10.0.0.1", 0.1, 240.0, 5.0)
        .unwrap();
    // Populate caches on 10.0.0.2
    let before = db.get_1d_stats("10.0.0.2", 5.0);
    assert!(before[1] > 200.0);

    // After 500s at lambda=5.0, 2^(-2500) underflows to 0.0; updating 10.0.0.1 decays 10.0.0.2 to w=0
    let _ = db
        .update_get_1d2d_stats("10.0.0.1", "10.0.0.2", 500.0, 100.0, 5.0)
        .unwrap();
    let after = db.get_1d_stats("10.0.0.2", 5.0);
    assert_eq!(after[0], 0.0);
    assert_eq!(
        after[1], 0.0,
        "stale cached mean must be cleared when w underflows to 0"
    );
    assert_eq!(
        after[2], 0.0,
        "stale cached var must be cleared when w underflows to 0"
    );
}

#[test]
fn test_paper_channel_limit_and_icmp_quoted_socket_isolation() {
    // 1. Paper scales HH channel table limit to host_limit^2 (not host_limit)
    let mut ns = NetStat::new(Some(vec![1.0]), 16, 4).unwrap();
    assert_eq!(ns.channel_limit(), 16);
    ns.set_mode(AfterImageMode::Paper);
    assert_eq!(ns.channel_limit(), 256);

    // Insert 20 distinct host pairs (40 directed HH entries > host_limit=16, <= 256)
    for i in 0..20u32 {
        let src = format!("10.0.0.{}", (i % 10) + 1);
        let dst = format!("10.0.1.{}", (i / 2) + 1);
        let v = ns
            .update_get_stats(
                "00:11:22:33:44:55",
                "aa:bb:cc:dd:ee:ff",
                &src,
                "12345",
                &dst,
                "80",
                64.0,
                i as f64 * 0.1,
            )
            .unwrap();
        assert_eq!(v.len(), 23);
    }

    // 2. ICMP Destination Unreachable quoting inner TCP must NOT populate HpHp in Paper
    //    (both via raw PCAP and via tshark TSV), while Compat keeps tshark port parity.
    let mac_a = [0x00, 0x11, 0x22, 0x33, 0x44, 0x55];
    let mac_b = [0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff];
    let pcap = encode_pcap(&[(
        1000.0,
        build_icmp_unreach_with_inner_tcp(mac_b, mac_a, [10, 0, 0, 2], [10, 0, 0, 1], 51234, 80),
    )]);
    let mut fe_paper = FeatureExtractor::from_source(
        PacketSource::from_bytes(&pcap).unwrap(),
        None,
        NetStat::default().with_mode(AfterImageMode::Paper),
    );
    let vec_pcap = fe_paper.next_vector().unwrap().unwrap();
    assert!(!fe_paper.last_packet().has_socket);
    assert_eq!(fe_paper.last_packet().src_proto, "51234");
    assert!(
        vec_pcap[80..115].iter().all(|&x| x == 0.0),
        "Paper must zero HpHp on ICMP error packets quoting inner TCP"
    );

    let tsv = "\
frame.time_epoch\tframe.len\teth.src\teth.dst\tip.src\tip.dst\ttcp.srcport\ttcp.dstport\tudp.srcport\tudp.dstport\ticmp.type\ticmp.code\tarp.opcode\tarp.src.hw_mac\tarp.src.proto_ipv4\tarp.dst.hw_mac\tarp.dst.proto_ipv4\tipv6.src\tipv6.dst
1000.0\t70\taa:bb:cc:dd:ee:ff\t00:11:22:33:44:55\t10.0.0.2\t10.0.0.1\t51234\t80\t\t\t3\t0\t\t\t\t\t\t\t
";
    let mut fe_tsv = FeatureExtractor::from_reader_with_net_stat(
        tsv.as_bytes(),
        CaptureFormat::Tsv,
        None,
        NetStat::default().with_mode(AfterImageMode::Paper),
    )
    .unwrap();
    let vec_tsv = fe_tsv.next_vector().unwrap().unwrap();
    assert!(!fe_tsv.last_packet().has_socket);
    assert!(vec_tsv[80..115].iter().all(|&x| x == 0.0));
}

#[test]
fn test_large_table_clock_eviction_bounds_memory_under_flood() {
    // Table size > 256 exercises O(1) bounded clock-sampled eviction
    let mut db = IncStatDB::new(512, Some(1.0)).unwrap();
    db.set_eviction_policy(Some(1e-3), true).unwrap();
    for i in 0..5_000u32 {
        let key = format!("198.51.{}.{}", (i >> 8) & 0xff, i & 0xff);
        db.update_get_1d_stats(&key, i as f64 * 0.0001, 64.0, 1.0, false)
            .unwrap();
        assert!(db.len() <= 512, "table exceeded capacity: {}", db.len());
    }
    assert_eq!(db.len(), 512);
}

#[test]
fn test_kitnet_warmed_phi_calibration_phase_and_contamination_guard() {
    // 1. Warmed-up φ reflects converged benign RMSE rather than untrained step-1 (~0.5)
    let mut kn = kitsune_rs::KitNET::from_config(kitsune_rs::KitNetConfig {
        n_features: 6,
        max_autoencoder_size: 3,
        fm_grace_period: Some(20),
        ad_grace_period: 600,
        cal_grace_period: 50,
        learning_rate: 0.1,
        hidden_ratio: 0.75,
        ..kitsune_rs::KitNetConfig::new(6)
    })
    .unwrap();

    assert_eq!(kn.remaining_grace_packets(), 20 + 600 + 1 + 50);

    // FM + AD training on clean periodic data
    for i in 0..621 {
        let f = (i % 7) as f64 * 0.1;
        let s = kn
            .process(&[1.0 + f, 2.0 + f, 3.0, 4.0, 5.0 - f, 6.0])
            .unwrap();
        assert_eq!(s, 0.0);
    }
    assert_eq!(kn.phase(), KitNetPhase::Calibrating);
    assert_eq!(kn.remaining_grace_packets(), 50);
    // Warmed-up AD φ is much smaller than untrained step-1 (~0.5)
    assert!(
        kn.max_train_rmse() < 0.25,
        "warmed-up phi should be < 0.25, got {}",
        kn.max_train_rmse()
    );

    // Calibration phase scores with frozen weights and calibrates φ & log-normal
    for i in 0..50 {
        let f = (i % 7) as f64 * 0.1;
        let s = kn
            .process(&[1.0 + f, 2.0 + f, 3.0, 4.0, 5.0 - f, 6.0])
            .unwrap();
        assert!(s > 0.0 && s.is_finite());
    }
    assert_eq!(kn.phase(), KitNetPhase::Executing);
    assert_eq!(kn.n_calibrated(), 50);
    assert_eq!(kn.remaining_grace_packets(), 0);
    assert_eq!(kn.log_normal_calibrator().count(), 50);
    assert!(kn.max_train_rmse() > 0.0 && kn.max_train_rmse() < 0.25);

    // 2. Contamination-guarded training (`train_threshold` + `train_guarded`)
    let mut kn_guarded = kitsune_rs::KitNET::from_config(kitsune_rs::KitNetConfig {
        n_features: 4,
        max_autoencoder_size: 4,
        fm_grace_period: Some(0),
        ad_grace_period: 120,
        train_threshold: Some(0.6),
        feature_map: Some(vec![vec![0, 1, 2, 3]]),
        ..kitsune_rs::KitNetConfig::new(4)
    })
    .unwrap();

    for i in 0..121 {
        let x = if (80..90).contains(&i) {
            // Inject massive contaminated spike mid-training
            [10_000.0, -5_000.0, 9_999.0, 8_888.0]
        } else {
            let d = (i % 5) as f64 * 0.01;
            [1.0 + d, 2.0 + d, 3.0 - d, 4.0 + d]
        };
        let _ = kn_guarded.process(&x).unwrap();
    }
    assert_eq!(kn_guarded.phase(), KitNetPhase::Executing);
    assert_eq!(
        kn_guarded.n_skipped_contaminated(),
        10,
        "expected exactly the 10 contaminated spikes (80..90) to be skipped"
    );
    // Because spikes were skipped, benign score remains low and spike scores very high
    let benign_s = kn_guarded.score(&[1.02, 2.02, 2.98, 4.02]).unwrap();
    let spike_s = kn_guarded
        .score(&[10_000.0, -5_000.0, 9_999.0, 8_888.0])
        .unwrap();
    assert!(
        spike_s > benign_s * 10.0,
        "benign={benign_s}, spike={spike_s}"
    );

    // Continual guarded training accepts benign and rejects spike
    let (_sb, trained_benign) = kn_guarded
        .train_guarded(&[1.02, 2.02, 2.98, 4.02], 0.6)
        .unwrap();
    let (_ss, trained_spike) = kn_guarded
        .train_guarded(&[10_000.0, -5_000.0, 9_999.0, 8_888.0], 0.6)
        .unwrap();
    assert!(trained_benign);
    assert!(!trained_spike);
}

#[test]
fn test_max_entries_hard_cap_and_host_limit_eviction_bound() {
    // 1. Hard max_entries cap strictly bounds total_entries() under IP + port flood in Compat and Paper
    for mode in [AfterImageMode::Compat, AfterImageMode::Paper] {
        let mut ns = NetStat::default()
            .with_mode(mode)
            .with_max_entries(200)
            .unwrap()
            .with_eviction(None, 1e-3, true)
            .unwrap();
        assert_eq!(ns.max_entries(), Some(200));

        for i in 0..1_500u32 {
            let src_ip = format!("198.51.{}.{}", (i >> 8) & 0xff, i & 0xff);
            let sport = format!("{}", 20_000 + (i % 40_000));
            let v = ns
                .update_get_stats(
                    "00:11:22:33:44:55",
                    "aa:bb:cc:dd:ee:ff",
                    &src_ip,
                    &sport,
                    "10.0.0.1",
                    "443",
                    64.0,
                    (i as f64) * 0.001,
                )
                .unwrap();
            assert!(v.iter().all(|x| x.is_finite()));
            assert!(
                ns.total_entries() <= 200,
                "mode={mode:?} exceeded hard cap 200 at pkt {i}: {}",
                ns.total_entries()
            );
        }
    }

    // 2. KitsuneConfig with host_limit + evict_on_full (without session_limit or max_entries)
    //    must bound HpHp and HH through the public Kitsune pipeline.
    let mut flood_pkts = Vec::with_capacity(600);
    for i in 0..600u32 {
        let frame = build_ipv4_tcp_frame(
            [0x00, 0x11, 0x22, 0x33, 0x44, 0x55],
            [0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff],
            [10, 99, ((i >> 8) & 0xff) as u8, (i & 0xff) as u8],
            [10, 0, 0, 1],
            (10_000 + i) as u16,
            80,
            24,
        );
        flood_pkts.push(((i as f64) * 0.001, frame));
    }
    let flood_pcap = encode_pcap(&flood_pkts);
    let cfg = KitsuneConfig {
        feature_mode: AfterImageMode::Paper,
        fm_grace_period: Some(50),
        ad_grace_period: 50,
        host_limit: Some(16),
        evict_on_full: true,
        ..Default::default()
    };
    let mut k_flood = Kitsune::from_bytes(&flood_pcap, cfg).unwrap();
    let _ = k_flood.process_all().unwrap();
    // Linear cap: MI(160) + H(16) + HH(64) + HH_jit(64) + HpHp(256) = 560
    assert!(
        k_flood.feature_extractor().net_stat().total_entries() <= 560,
        "host_limit+evict_on_full failed to bound sub-tables: {}",
        k_flood.feature_extractor().net_stat().total_entries()
    );
}

#[test]
fn test_non_finite_input_rejection_and_extend_grace_on_skip() {
    // 1. CorClust rejects NaN / Inf without poisoning its matrix
    let mut cc = CorClust::new(3);
    cc.update(&[1.0, 2.0, 3.0]).unwrap();
    assert!(cc.update(&[1.0, f64::NAN, 3.0]).is_err());
    assert!(cc.update(&[f64::INFINITY, 2.0, 3.0]).is_err());
    assert_eq!(cc.num_samples(), 1);

    // 2. DenoisingAutoencoder rejects NaN / Inf in train, execute, and reconstruct
    let mut da = DenoisingAutoencoder::new(AutoencoderParams {
        n_visible: 3,
        n_hidden: 2,
        grace_period: 1,
        lr: 0.1,
        ..Default::default()
    })
    .unwrap();
    da.train(&[1.0, 2.0, 3.0]).unwrap();
    assert!(da.train(&[1.0, f64::NAN, 3.0]).is_err());
    assert!(da.execute(&[1.0, f64::NEG_INFINITY, 3.0]).is_err());
    assert!(da.reconstruct(&[0.5, f64::NAN, 0.5]).is_err());
    assert_eq!(da.n_trained(), 1);
    assert!(da.execute(&[1.0, 2.0, 3.0]).unwrap().is_finite());

    // 3. KitNET rejects non-finite vectors and supports extend_grace_on_skip
    let mut kn = kitsune_rs::KitNET::from_config(kitsune_rs::KitNetConfig {
        n_features: 4,
        max_autoencoder_size: 4,
        fm_grace_period: Some(0),
        ad_grace_period: 120,
        train_threshold: Some(0.6),
        extend_grace_on_skip: true,
        feature_map: Some(vec![vec![0, 1, 2, 3]]),
        ..kitsune_rs::KitNetConfig::new(4)
    })
    .unwrap();
    assert!(kn.extend_grace_on_skip());
    assert!(kn.process(&[1.0, f64::NAN, 3.0, 4.0]).is_err());

    // Feed 121 packets where 15 are contaminated spikes
    for i in 0..121 {
        let x = if (80..95).contains(&i) {
            [10_000.0, -5_000.0, 9_999.0, 8_888.0]
        } else {
            let d = (i % 5) as f64 * 0.01;
            [1.0 + d, 2.0 + d, 3.0 - d, 4.0 + d]
        };
        assert_eq!(kn.process(&x).unwrap(), 0.0);
    }
    assert_eq!(kn.n_skipped_contaminated(), 15);
    // Because extend_grace_on_skip=true, 15 more clean packets are still needed before Executing
    assert_eq!(kn.phase(), KitNetPhase::AnomalyDetectorTraining);
    assert_eq!(kn.n_effective_ad_trained(), 106);

    for i in 0..15 {
        let d = (i % 5) as f64 * 0.01;
        assert_eq!(
            kn.process(&[1.0 + d, 2.0 + d, 3.0 - d, 4.0 + d]).unwrap(),
            0.0
        );
    }
    assert_eq!(kn.phase(), KitNetPhase::Executing);
    assert_eq!(kn.n_effective_ad_trained(), 121);

    // 4. CLI wires --train-threshold and --extend-grace-on-skip into executed= summary count
    #[cfg(feature = "cli")]
    {
        use kitsune_rs::cli::{run_with_io, CliOutcome};
        use std::io;

        let mut packets = Vec::with_capacity(80);
        for i in 0..80usize {
            packets.push((
                1_700_000_000.0 + (i as f64) * 0.1,
                build_ipv4_tcp_frame(
                    [0x00, 0x10, 0x20, 0x30, 0x40, 0x50],
                    [0x00, 0xa0, 0xb0, 0xc0, 0xd0, 0xe0],
                    [10, 0, 0, 2],
                    [10, 0, 0, 1],
                    50000,
                    443,
                    24 + (i % 5) * 16,
                ),
            ));
        }
        let pcap = encode_pcap(&packets);
        let mut stdin = io::Cursor::new(pcap);
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let mut never_interrupt = || false;
        let outcome = run_with_io(
            [
                "kitsune",
                "run",
                "-",
                "--fm-grace",
                "10",
                "--ad-grace",
                "20",
                "--train-threshold",
                "0.0001",
                "--extend-grace-on-skip",
            ],
            &mut stdin,
            &mut stdout,
            &mut stderr,
            &mut never_interrupt,
        );
        let stderr_str = String::from_utf8_lossy(&stderr);
        assert_eq!(outcome, CliOutcome::Exit(0), "stderr={stderr_str}");
        let executed: usize = stderr_str
            .split("executed=")
            .nth(1)
            .and_then(|s| s.split_whitespace().next())
            .and_then(|s| s.parse().ok())
            .expect("executed= in CLI summary");
        // Without --extend-grace-on-skip, 80 - (10 + 20 + 1) = 49 packets reach execution.
        assert!(
            executed < 49,
            "expected fewer than 49 executed packets under --extend-grace-on-skip, got {executed} ({stderr_str})"
        );
    }
}

#[cfg(feature = "serde")]
#[test]
fn test_warm_restart_kitsune_snapshot_parity() {
    let mac_a = [0x00, 0x10, 0x20, 0x30, 0x40, 0x50];
    let mac_b = [0x00, 0xa0, 0xb0, 0xc0, 0xd0, 0xe0];
    let mut packets = Vec::new();
    let mut t = 1_700_000_000.0;
    for i in 0..90 {
        t += 0.05;
        let frame = if i % 2 == 0 {
            build_ipv4_tcp_frame(
                mac_a,
                mac_b,
                [10, 0, 0, 2],
                [10, 0, 0, 1],
                50000,
                443,
                24 + (i % 5),
            )
        } else {
            build_ipv4_tcp_frame(
                mac_b,
                mac_a,
                [10, 0, 0, 1],
                [10, 0, 0, 2],
                443,
                50000,
                40 + (i % 7),
            )
        };
        packets.push((t, frame));
    }

    let full_pcap = encode_pcap(&packets);
    let tail_pcap = encode_pcap(&packets[65..]);

    let cfg = KitsuneConfig {
        max_autoencoder_size: 10,
        fm_grace_period: Some(15),
        ad_grace_period: 40,
        feature_mode: AfterImageMode::Paper,
        ..Default::default()
    };

    // Uninterrupted run across all 90 packets
    let mut continuous = Kitsune::from_bytes(&full_pcap, cfg.clone()).unwrap();
    let mut cont_scores = Vec::new();
    for _ in 0..65 {
        cont_scores.push(continuous.proc_next_packet().unwrap().unwrap());
    }
    // Take warm-restart snapshot at packet 65
    let snap_json = continuous.snapshot().to_json().unwrap();
    for _ in 65..90 {
        cont_scores.push(continuous.proc_next_packet().unwrap().unwrap());
    }

    // Restore snapshot on the remaining tail PCAP and verify bit-identical scores
    let restored_snap = KitsuneSnapshot::from_json(&snap_json).unwrap();
    let mut resumed = Kitsune::from_bytes_with_snapshot(&tail_pcap, restored_snap, None).unwrap();
    let resumed_scores = resumed.process_all().unwrap();

    assert_eq!(resumed_scores.len(), 25);
    for (i, (&s_cont, &s_res)) in cont_scores[65..]
        .iter()
        .zip(resumed_scores.iter())
        .enumerate()
    {
        assert!(
            (s_cont - s_res).abs() < 1e-12,
            "warm-restart mismatch at tail pkt {i}: continuous={s_cont} vs resumed={s_res}"
        );
    }
}

#[test]
fn test_ipv6_ah_extension_header_and_cli_new_flags() {
    // 1. Ethernet + IPv6 + AH (next header = 51, hdr_ext_len = 4 -> 24B AH) + TCP
    let mut frame = Vec::new();
    frame.extend_from_slice(&[0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff]); // dst MAC
    frame.extend_from_slice(&[0x00, 0x11, 0x22, 0x33, 0x44, 0x55]); // src MAC
    frame.extend_from_slice(&0x86ddu16.to_be_bytes()); // IPv6
                                                       // IPv6 header (40 bytes): version=6, payload_len=24+20=44, next_header=51 (AH), hop=64
    frame.extend_from_slice(&[0x60, 0x00, 0x00, 0x00]);
    frame.extend_from_slice(&44u16.to_be_bytes());
    frame.push(51); // AH
    frame.push(64);
    frame.extend_from_slice(&[0x20, 0x01, 0x0d, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
    frame.extend_from_slice(&[0x20, 0x01, 0x0d, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2]);
    // AH header (24 bytes): next_header=6 (TCP), payload_len=4 ((4+2)*4 = 24 bytes)
    frame.push(6);
    frame.push(4);
    frame.extend_from_slice(&[0u8; 22]);
    // TCP header (20 bytes): sport=44321, dport=8443
    frame.extend_from_slice(&44321u16.to_be_bytes());
    frame.extend_from_slice(&8443u16.to_be_bytes());
    frame.extend_from_slice(&[0u8; 16]);

    let pcap = encode_pcap(&[(1_700_000_000.0, frame)]);
    let mut src = PacketSource::from_bytes(&pcap).unwrap();
    let mut rec = PacketRecord::default();
    assert!(src.next_packet_into(&mut rec).unwrap());
    assert_eq!(rec.src_ip, "2001:db8::1");
    assert_eq!(rec.dst_ip, "2001:db8::2");
    assert_eq!(rec.src_proto, "44321");
    assert_eq!(rec.dst_proto, "8443");
    assert!(rec.has_socket);

    // 2. CLI --seed, --lambdas, --max-entries, --alert-format jsonl, --save-state / --load-state
    #[cfg(all(feature = "cli", feature = "serde"))]
    {
        use std::io::Write;
        use std::process::{Command, Stdio};

        let mac_a = [0x00, 0x10, 0x20, 0x30, 0x40, 0x50];
        let mac_b = [0x00, 0xa0, 0xb0, 0xc0, 0xd0, 0xe0];
        let mut pkts = Vec::new();
        let mut ts = 1_700_000_000.0;
        for i in 0..70 {
            ts += 0.1;
            pkts.push((
                ts,
                build_ipv4_tcp_frame(
                    mac_a,
                    mac_b,
                    [10, 0, 0, 2],
                    [10, 0, 0, 1],
                    50000,
                    443,
                    24 + (i % 3),
                ),
            ));
        }
        let test_pcap = encode_pcap(&pkts);
        let bin = env!("CARGO_BIN_EXE_kitsune");
        let state_path = std::env::temp_dir().join(format!(
            "kitsune_rs_cli_state_test_{}.json",
            std::process::id()
        ));

        let mut child = Command::new(bin)
            .args([
                "run",
                "-",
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
                state_path.to_str().unwrap(),
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn kitsune");
        child.stdin.as_mut().unwrap().write_all(&test_pcap).unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "jsonl/save-state failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("features=69"),
            "3 lambdas * 23 = 69, stderr={stderr}"
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        let first_alert = stdout.lines().next().expect("at least one JSONL alert");
        let parsed: serde_json::Value = serde_json::from_str(first_alert).expect("valid JSONL");
        assert_eq!(parsed["event"], "alert");
        assert_eq!(parsed["src_ip"], "10.0.0.2");
        assert!(state_path.exists());

        // Resume from full warm-restart state snapshot
        let mut child2 = Command::new(bin)
            .args(["run", "-", "--load-state", state_path.to_str().unwrap()])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn kitsune");
        child2
            .stdin
            .as_mut()
            .unwrap()
            .write_all(&test_pcap)
            .unwrap();
        let out2 = child2.wait_with_output().unwrap();
        assert!(
            out2.status.success(),
            "load-state failed: {}",
            String::from_utf8_lossy(&out2.stderr)
        );
        let stderr2 = String::from_utf8_lossy(&out2.stderr);
        assert!(stderr2.contains("features=69"), "stderr2={stderr2}");
        assert!(stderr2.contains("executed=70"), "stderr2={stderr2}");

        let _ = std::fs::remove_file(state_path);
    }
}

#[test]
fn test_edge_cases_small_alpha_limit_shrink_nonfinite_and_corrupted_json() {
    // 1. LogNormalCalibrator::threshold_for_alpha handles ultra-small alpha without NaN
    let cal = LogNormalCalibrator::fit(&[0.01, 0.012, 0.015, 0.011, 0.013, 0.014]);
    for &alpha in &[1e-12, 1e-17, 1e-50, 1e-100] {
        let th = cal.threshold_for_alpha(alpha).unwrap();
        assert!(th.is_finite() && th > 0.0, "alpha={alpha} yielded th={th}");
    }

    // 2. Minimum max_entries = 7 works for 2D channels (HH + HpHp) in both Compat & Paper,
    //    rejects < 7, handles usize::MAX without overflow, and shrinking budget evicts cleanly.
    let mut ns_check = NetStat::default();
    assert!(ns_check.set_max_entries(Some(6)).is_err());
    assert!(ns_check.set_max_entries(Some(usize::MAX)).is_ok());

    for mode in [AfterImageMode::Compat, AfterImageMode::Paper] {
        let mut ns = NetStat::new(Some(vec![1.0]), 16, 4)
            .unwrap()
            .with_mode(mode)
            .with_max_entries(7)
            .unwrap()
            .with_eviction(None, 1e-3, true)
            .unwrap();
        for i in 0..20u32 {
            let src = format!("10.0.0.{}", i + 1);
            let v = ns
                .update_get_stats(
                    "00:11:22:33:44:55",
                    "aa:bb:cc:dd:ee:ff",
                    &src,
                    "12345",
                    "10.0.1.1",
                    "443",
                    64.0,
                    i as f64 * 0.1,
                )
                .unwrap();
            assert!(v.iter().all(|x| x.is_finite()));
            assert!(ns.total_entries() <= 7);
        }
    }

    // Shrinking limit on a populated IncStatDB with evict_on_full evicts down to new limit
    let mut db = IncStatDB::new(50, Some(1.0)).unwrap();
    db.set_eviction_policy(Some(1e-3), true).unwrap();
    for i in 0..40 {
        db.update_get_1d_stats(&format!("h{i}"), i as f64 * 0.01, 64.0, 1.0, false)
            .unwrap();
    }
    assert_eq!(db.len(), 40);
    db.set_limit(10);
    db.update_get_1d_stats("h_new", 1.0, 64.0, 1.0, false)
        .unwrap();
    assert!(db.len() <= 10);

    // 3. Reject non-finite timestamps/values in TsvReader, NetStat, and IncStatDB
    let bad_tsv = "\
frame.time_epoch\tframe.len\teth.src\teth.dst\tip.src\tip.dst\ttcp.srcport\ttcp.dstport\tudp.srcport\tudp.dstport\ticmp.type\ticmp.code\tarp.opcode\tarp.src.hw_mac\tarp.src.proto_ipv4\tarp.dst.hw_mac\tarp.dst.proto_ipv4\tipv6.src\tipv6.dst
NaN\t60\t00:11:22:33:44:55\taa:bb:cc:dd:ee:ff\t10.0.0.1\t10.0.0.2\t12345\t443\t\t\t\t\t\t\t\t\t\t\t
";
    let mut fe =
        FeatureExtractor::from_reader(bad_tsv.as_bytes(), CaptureFormat::Tsv, None).unwrap();
    assert!(fe.next_vector().is_err());

    let mut ns_nf = NetStat::default();
    assert!(ns_nf
        .update_get_stats(
            "00:11:22:33:44:55",
            "aa:bb:cc:dd:ee:ff",
            "10.0.0.1",
            "1234",
            "10.0.0.2",
            "80",
            f64::NAN,
            1.0
        )
        .is_err());
    assert!(db
        .update_get_1d_stats("k", f64::INFINITY, 64.0, 1.0, false)
        .is_err());

    // 4. Corrupted NetStat / KitNET JSON fails validation cleanly without panicking
    #[cfg(feature = "serde")]
    {
        let mut ns_ser = NetStat::new(Some(vec![1.0]), 16, 4).unwrap();
        ns_ser
            .update_get_stats(
                "00:11:22:33:44:55",
                "aa:bb:cc:dd:ee:ff",
                "10.0.0.1",
                "1234",
                "10.0.0.2",
                "80",
                64.0,
                1.0,
            )
            .unwrap();
        let valid_json = ns_ser.to_json().unwrap();
        let ns_json_val: serde_json::Value = serde_json::from_str(&valid_json).unwrap();
        // Derived IncStatDB index/counter fields and NetStat::evict_on_full are omitted from JSON
        assert!(ns_json_val.get("evict_on_full").is_none());
        for derived in [
            "by_key",
            "free_stats",
            "free_covs",
            "total_entries",
            "live_covs",
        ] {
            assert!(ns_json_val["ht_mi"].get(derived).is_none());
        }
        // Backwards compatibility: legacy snapshots with extra derived fields still load cleanly
        let mut legacy_ns = ns_json_val.clone();
        legacy_ns["evict_on_full"] = serde_json::json!(false);
        legacy_ns["ht_mi"]["total_entries"] = serde_json::json!(99);
        legacy_ns["ht_mi"]["by_key"] = serde_json::json!({});
        legacy_ns["ht_mi"]["free_stats"] = serde_json::json!([]);
        let restored_legacy = NetStat::from_json(&legacy_ns.to_string()).unwrap();
        assert_eq!(restored_legacy.total_entries(), ns_ser.total_entries());

        // Duplicate (id, lambda) entries in stats must be rejected during index rebuild
        let mut dup_stat = ns_json_val.clone();
        let first_stat = dup_stat["ht_mi"]["stats"][0].clone();
        dup_stat["ht_mi"]["stats"]
            .as_array_mut()
            .unwrap()
            .push(first_stat);
        assert!(NetStat::from_json(&dup_stat.to_string()).is_err());

        // Non-positive stat lambda must be rejected
        let mut bad_lam = ns_json_val.clone();
        bad_lam["ht_mi"]["stats"][0]["lambda"] = serde_json::json!(0.0);
        assert!(NetStat::from_json(&bad_lam.to_string()).is_err());

        // Corrupted trained KitNET with null norm_min must be rejected
        let mut kn = KitNET::from_config(kitsune_rs::KitNetConfig {
            max_autoencoder_size: 2,
            fm_grace_period: Some(0),
            ad_grace_period: 5,
            feature_map: Some(vec![vec![0, 1], vec![2, 3]]),
            ..kitsune_rs::KitNetConfig::new(4)
        })
        .unwrap();
        for i in 0..6 {
            kn.process(&[i as f64, 1.0, 2.0, 3.0]).unwrap();
        }
        let kn_json = kn.to_json().unwrap();
        let mut val: serde_json::Value = serde_json::from_str(&kn_json).unwrap();
        // Trained KitNET omits dead CorClust matrix and zero-corruption autoencoder RNG state
        assert!(val.get("fm").is_none());
        assert!(val["ensemble_layer"][0].get("rng").is_none());
        val["ensemble_layer"][0]["norm_min"][0] = serde_json::Value::Null;
        assert!(KitNET::from_json(&val.to_string()).is_err());

        // Corrupted CorClust with negative c_rs (or missing fm before feature mapping) must be rejected
        let mut kn_fm = KitNET::from_config(kitsune_rs::KitNetConfig {
            max_autoencoder_size: 2,
            fm_grace_period: Some(5),
            ad_grace_period: 5,
            ..kitsune_rs::KitNetConfig::new(4)
        })
        .unwrap();
        kn_fm.process(&[1.0, 2.0, 3.0, 4.0]).unwrap();
        let kn_fm_json = kn_fm.to_json().unwrap();
        let mut kn_bad_crs: serde_json::Value = serde_json::from_str(&kn_fm_json).unwrap();
        kn_bad_crs["fm"]["c_rs"][0] = serde_json::json!(-1.0);
        assert!(KitNET::from_json(&kn_bad_crs.to_string()).is_err());

        let mut kn_missing_fm: serde_json::Value = serde_json::from_str(&kn_fm_json).unwrap();
        kn_missing_fm.as_object_mut().unwrap().remove("fm");
        assert!(KitNET::from_json(&kn_missing_fm.to_string()).is_err());

        // DenoisingAutoencoder with corruption_level > 0 retains rng across serde roundtrip and rejects missing rng
        let mut da_corrupt = DenoisingAutoencoder::new(AutoencoderParams {
            n_visible: 3,
            n_hidden: 2,
            lr: 0.1,
            corruption_level: 0.2,
            grace_period: 1,
            hidden_ratio: None,
            seed: 42,
        })
        .unwrap();
        da_corrupt.train(&[1.0, 2.0, 3.0]).unwrap();
        let da_json = serde_json::to_string(&da_corrupt).unwrap();
        let mut da_val: serde_json::Value = serde_json::from_str(&da_json).unwrap();
        assert!(da_val.get("rng").is_some());
        let mut da_restored: DenoisingAutoencoder = serde_json::from_str(&da_json).unwrap();
        assert!(
            (da_corrupt.train(&[1.5, 2.5, 3.5]).unwrap()
                - da_restored.train(&[1.5, 2.5, 3.5]).unwrap())
            .abs()
                < 1e-15
        );
        da_val.as_object_mut().unwrap().remove("rng");
        assert!(serde_json::from_str::<DenoisingAutoencoder>(&da_val.to_string()).is_err());

        // Corrupted NetStat: sub-table mode mismatch, asymmetric cov back-ref
        let mut ns_val: serde_json::Value = serde_json::from_str(&valid_json).unwrap();
        ns_val["ht_mi"]["mode"] = serde_json::json!("Paper");
        assert!(NetStat::from_json(&ns_val.to_string()).is_err());

        let mut ns_asym_cov: serde_json::Value = serde_json::from_str(&valid_json).unwrap();
        ns_asym_cov["ht_h"]["stats"][0]["covs"] = serde_json::json!([]);
        assert!(NetStat::from_json(&ns_asym_cov.to_string()).is_err());

        // Direct KitsuneSnapshot serde deserialization rejects feature-count mismatch
        let bad_snap = serde_json::json!({
            "kitnet": serde_json::from_str::<serde_json::Value>(&kn_json).unwrap(),
            "net_stat": serde_json::from_str::<serde_json::Value>(&valid_json).unwrap(),
        });
        assert!(
            serde_json::from_str::<kitsune_rs::KitsuneSnapshot>(&bad_snap.to_string()).is_err()
        );
    }
}

#[test]
fn test_streaming_short_read_auto_detection_and_broken_pipe() {
    use std::io::{self, BufReader, Read};

    struct ChunkedReader<'a> {
        data: &'a [u8],
        pos: usize,
        step: usize,
    }

    impl Read for ChunkedReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if self.pos >= self.data.len() {
                return Ok(0);
            }
            let n = (self.data.len() - self.pos).min(self.step).min(buf.len());
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
    }

    let mac_a = [0x00, 0x10, 0x20, 0x30, 0x40, 0x50];
    let mac_b = [0x00, 0xa0, 0xb0, 0xc0, 0xd0, 0xe0];
    let frame = build_ipv4_tcp_frame(mac_a, mac_b, [10, 0, 0, 2], [10, 0, 0, 1], 50000, 443, 32);

    // 1. 2-byte chunked PCAP stream
    let pcap = encode_pcap(&[(1_700_000_000.5, frame.clone())]);
    let mut src_pcap = PacketSource::from_buf_read(BufReader::new(ChunkedReader {
        data: &pcap,
        pos: 0,
        step: 2,
    }))
    .unwrap();
    assert_eq!(src_pcap.format(), CaptureFormat::Pcap);
    let mut rec = PacketRecord::default();
    assert!(src_pcap.next_packet_into(&mut rec).unwrap());
    assert_eq!(rec.src_ip, "10.0.0.2");
    assert_eq!(rec.dst_proto, "443");
    assert!(!src_pcap.next_packet_into(&mut rec).unwrap());

    // 2. 1-byte chunked PCAPNG stream
    let pcapng = encode_pcapng(&[(1_700_000_000.5, frame)]);
    let mut src_ng = PacketSource::from_buf_read(BufReader::new(ChunkedReader {
        data: &pcapng,
        pos: 0,
        step: 1,
    }))
    .unwrap();
    assert_eq!(src_ng.format(), CaptureFormat::PcapNg);
    assert!(src_ng.next_packet_into(&mut rec).unwrap());
    assert_eq!(rec.src_ip, "10.0.0.2");
    assert!(!src_ng.next_packet_into(&mut rec).unwrap());

    // 3. 2-byte chunked TSV stream (no extension, auto-detected via header prefix)
    let tsv = "\
frame.time_epoch\tframe.len\teth.src\teth.dst\tip.src\tip.dst\ttcp.srcport\ttcp.dstport\tudp.srcport\tudp.dstport\ticmp.type\ticmp.code\tarp.opcode\tarp.src.hw_mac\tarp.src.proto_ipv4\tarp.dst.hw_mac\tarp.dst.proto_ipv4\tipv6.src\tipv6.dst
1700000000.5\t86\t00:10:20:30:40:50\t00:a0:b0:c0:d0:e0\t10.0.0.2\t10.0.0.1\t50000\t443\t\t\t\t\t\t\t\t\t\t\t
";
    let mut src_tsv = PacketSource::from_buf_read(BufReader::new(ChunkedReader {
        data: tsv.as_bytes(),
        pos: 0,
        step: 2,
    }))
    .unwrap();
    assert_eq!(src_tsv.format(), CaptureFormat::Tsv);
    assert!(src_tsv.next_packet_into(&mut rec).unwrap());
    assert_eq!(rec.src_ip, "10.0.0.2");
    assert_eq!(rec.dst_proto, "443");
    assert!(!src_tsv.next_packet_into(&mut rec).unwrap());

    // 4. CLI exits cleanly with code 0 and empty stderr on BrokenPipe
    #[cfg(feature = "cli")]
    {
        use kitsune_rs::cli::{run_with_io, CliOutcome};
        use std::io::Write;

        struct BrokenPipeWriter;
        impl Write for BrokenPipeWriter {
            fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                Err(io::Error::new(io::ErrorKind::BrokenPipe, "broken pipe"))
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let mut stdin = io::Cursor::new(pcap);
        let mut stdout = BrokenPipeWriter;
        let mut stderr = Vec::new();
        let mut never_interrupt = || false;
        let outcome = run_with_io(
            ["kitsune", "extract", "-"],
            &mut stdin,
            &mut stdout,
            &mut stderr,
            &mut never_interrupt,
        );
        assert_eq!(outcome, CliOutcome::Exit(0));
        assert!(
            stderr.is_empty(),
            "expected empty stderr on BrokenPipe, got: {}",
            String::from_utf8_lossy(&stderr)
        );
    }
}

#[test]
fn test_duplicate_lambdas_paper_self_2d_lookup_and_csv_escaping() {
    // 1. Duplicate lambdas are rejected by NetStat::new and JSON deserialization
    assert!(NetStat::new(Some(vec![1.0, 1.0]), 16, 4).is_err());
    assert!(NetStat::new(Some(vec![5.0, 1.0, 0.1, 1.0]), 16, 4).is_err());
    #[cfg(feature = "serde")]
    {
        let ns = NetStat::new(Some(vec![5.0, 1.0]), 16, 4).unwrap();
        let mut val: serde_json::Value = serde_json::from_str(&ns.to_json().unwrap()).unwrap();
        val["lambdas"] = serde_json::json!([1.0, 1.0]);
        assert!(NetStat::from_json(&val.to_string()).is_err());
    }

    // 2. Paper mode get_2d_stats("A", "A") does not alias an ("A", "B") covariance
    let mut db_paper = IncStatDB::new(16, None).unwrap();
    db_paper.set_mode(AfterImageMode::Paper);
    for (i, v) in [10.0, 20.0, 30.0, 40.0].into_iter().enumerate() {
        let t = 1.0 + (i as f64) * 0.1;
        db_paper.update_get_1d2d_stats("A", "B", t, v, 1.0).unwrap();
        db_paper
            .update_get_1d2d_stats("B", "A", t + 0.05, v * 2.0, 1.0)
            .unwrap();
    }
    let ab = db_paper.get_2d_stats("A", "B", 1.0);
    assert!(ab[0].is_finite() && ab[0] > 0.0);
    let aa_missing = db_paper.get_2d_stats("A", "A", 1.0);
    assert!(aa_missing[0].is_nan() && aa_missing[1].is_nan());
    db_paper
        .update_get_1d2d_stats("A", "A", 2.0, 50.0, 1.0)
        .unwrap();
    let aa_present = db_paper.get_2d_stats("A", "A", 1.0);
    assert!(aa_present[0].is_finite() && aa_present[1].is_finite());

    // Compat mode retains AfterImage.py cov_pcc behavior
    let mut db_compat = IncStatDB::new(16, None).unwrap();
    db_compat
        .update_get_1d2d_stats("A", "B", 1.0, 10.0, 1.0)
        .unwrap();
    let compat_aa = db_compat.get_2d_stats("A", "A", 1.0);
    assert!(compat_aa[0].is_finite());

    // 3. CLI --output CSV quotes TSV fields containing commas or quotes (RFC 4180)
    #[cfg(feature = "cli")]
    {
        use kitsune_rs::cli::{run_with_io, CliOutcome};
        use std::io;

        let tsv = "\
frame.time_epoch\tframe.len\teth.src\teth.dst\tip.src\tip.dst\ttcp.srcport\ttcp.dstport\tudp.srcport\tudp.dstport\ticmp.type\ticmp.code\tarp.opcode\tarp.src.hw_mac\tarp.src.proto_ipv4\tarp.dst.hw_mac\tarp.dst.proto_ipv4\tipv6.src\tipv6.dst
1700000000.1\t64\t00:11:22:33:44:55\t66:77:88:99:aa:bb\t10.0.0.1,10.0.0.2\t\"10.0.0.3\"\t50000\t443\t\t\t\t\t\t\t\t\t\t\t
";
        let csv_path = std::env::temp_dir().join(format!(
            "kitsune_rs_csv_escape_test_{}.csv",
            std::process::id()
        ));
        let mut stdin = io::Cursor::new(tsv.as_bytes());
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let mut never_interrupt = || false;
        let outcome = run_with_io(
            [
                "kitsune",
                "run",
                "-",
                "--fm-grace",
                "1",
                "--ad-grace",
                "1",
                "--output",
                csv_path.to_str().unwrap(),
                "--quiet",
            ],
            &mut stdin,
            &mut stdout,
            &mut stderr,
            &mut never_interrupt,
        );
        assert_eq!(outcome, CliOutcome::Exit(0));
        let content = std::fs::read_to_string(&csv_path).unwrap();
        let _ = std::fs::remove_file(&csv_path);
        let row = content.lines().nth(1).expect("CSV data row");
        assert!(
            row.contains(",\"10.0.0.1,10.0.0.2\",50000,\"\"\"10.0.0.3\"\"\",443,"),
            "unexpected CSV row: {row}"
        );
    }
}

#[test]
fn test_kitnet_huge_m_overflow_guards_and_cli_load_state_overrides() {
    // 1. Huge max_autoencoder_size (m) in constructor and JSON does not OOM
    let mut kn_huge_m = kitsune_rs::KitNET::from_config(kitsune_rs::KitNetConfig {
        max_autoencoder_size: usize::MAX,
        fm_grace_period: Some(2),
        ad_grace_period: 4,
        ..kitsune_rs::KitNetConfig::new(4)
    })
    .unwrap();
    for i in 0..8 {
        let s = kn_huge_m
            .process(&[i as f64, (i % 3) as f64, 1.0, 2.0])
            .unwrap();
        assert!(s.is_finite());
    }
    assert_eq!(kn_huge_m.num_autoencoders(), 1);

    #[cfg(feature = "serde")]
    {
        let mut val: serde_json::Value =
            serde_json::from_str(&kn_huge_m.to_json().unwrap()).unwrap();
        val["m"] = serde_json::json!(usize::MAX);
        let restored = KitNET::from_json(&val.to_string()).unwrap();
        assert_eq!(restored.max_autoencoder_size(), usize::MAX);
        assert!(restored.score(&[1.0, 2.0, 1.0, 2.0]).unwrap().is_finite());
    }

    // 2. Autoencoder & KitNET stay finite under extreme constant-feature spikes & wide training range
    let mut kn_ovf = kitsune_rs::KitNET::from_config(kitsune_rs::KitNetConfig {
        max_autoencoder_size: 2,
        fm_grace_period: Some(0),
        ad_grace_period: 5,
        feature_map: Some(vec![vec![0, 1], vec![2, 3]]),
        ..kitsune_rs::KitNetConfig::new(4)
    })
    .unwrap();
    for _ in 0..6 {
        assert_eq!(kn_ovf.process(&[1.0, 0.0, 2.0, 3.0]).unwrap(), 0.0);
    }
    for spike in [
        [1.0, 1e150, 2.0, 3.0],
        [1.0, 1e300, -1e300, 3.0],
        [1e308, -1e308, 1e308, -1e308],
    ] {
        let s = kn_ovf.execute(&spike).unwrap();
        assert!(
            s.is_finite() && s > 0.0,
            "expected finite positive RMSE, got {s}"
        );
    }

    let mut kn_wide = kitsune_rs::KitNET::from_config(kitsune_rs::KitNetConfig {
        max_autoencoder_size: 2,
        fm_grace_period: Some(0),
        ad_grace_period: 4,
        feature_map: Some(vec![vec![0, 1]]),
        ..kitsune_rs::KitNetConfig::new(2)
    })
    .unwrap();
    for x in [
        [-1e308, 0.0],
        [1e308, 1.0],
        [0.0, 0.5],
        [-1e308, 0.25],
        [1e308, 0.75],
    ] {
        assert_eq!(kn_wide.process(&x).unwrap(), 0.0);
    }
    let wide_score = kn_wide.execute(&[0.0, 0.5]).unwrap();
    assert!(
        wide_score.is_finite(),
        "wide training poisoned weights: {wide_score}"
    );

    // 3. CLI --load-state applies runtime anti-DoS overrides and rejects conflicting/invalid flags
    #[cfg(all(feature = "cli", feature = "serde"))]
    {
        use kitsune_rs::cli::{run_with_io, CliOutcome};
        use std::io;

        let mut tsv = String::from(
            "frame.time_epoch\tframe.len\teth.src\teth.dst\tip.src\tip.dst\ttcp.srcport\ttcp.dstport\tudp.srcport\tudp.dstport\ticmp.type\ticmp.code\tarp.opcode\tarp.src.hw_mac\tarp.src.proto_ipv4\tarp.dst.hw_mac\tarp.dst.proto_ipv4\tipv6.src\tipv6.dst\n",
        );
        for i in 0..40u32 {
            tsv.push_str(&format!(
                "{:.3}\t64\t00:11:22:33:44:55\taa:bb:cc:dd:ee:ff\t10.0.0.{}\t10.0.1.1\t{}\t443\t\t\t\t\t\t\t\t\t\t\t\n",
                1_700_000_000.0 + (i as f64) * 0.001,
                i + 1,
                10_000 + i
            ));
        }

        let state_path = std::env::temp_dir().join(format!(
            "kitsune_rs_load_state_overrides_{}.json",
            std::process::id()
        ));
        let state_str = state_path.to_str().unwrap().to_string();

        let run_cli = |args: &[&str]| -> (CliOutcome, String) {
            let mut stdin = io::Cursor::new(tsv.as_bytes());
            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            let mut never_interrupt = || false;
            let outcome = run_with_io(
                args.iter().copied(),
                &mut stdin,
                &mut stdout,
                &mut stderr,
                &mut never_interrupt,
            );
            (outcome, String::from_utf8_lossy(&stderr).into_owned())
        };

        // Save an uncapped paper-mode snapshot with custom lambdas
        let (rc_save, err_save) = run_cli(&[
            "kitsune",
            "run",
            "-",
            "--mode",
            "paper",
            "--lambdas",
            "5,1",
            "--fm-grace",
            "2",
            "--ad-grace",
            "4",
            "--save-state",
            &state_str,
        ]);
        assert_eq!(rc_save, CliOutcome::Exit(0), "save stderr: {err_save}");

        // Reload with --max-entries 20 --evict-on-full: entry count must stay <= 20
        let (rc_cap, err_cap) = run_cli(&[
            "kitsune",
            "run",
            "-",
            "--load-state",
            &state_str,
            "--max-entries",
            "20",
            "--evict-on-full",
            "--cleanup-interval",
            "10",
            "--cutoff-weight",
            "0.01",
        ]);
        assert_eq!(rc_cap, CliOutcome::Exit(0), "cap stderr: {err_cap}");
        let fe_entries: usize = err_cap
            .split("fe_entries=")
            .nth(1)
            .and_then(|s| s.split_whitespace().next())
            .and_then(|s| s.parse().ok())
            .expect("fe_entries in summary");
        assert!(
            fe_entries <= 20,
            "expected --max-entries 20 to bound loaded state, got fe_entries={fe_entries} ({err_cap})"
        );

        // Matching --mode and --lambdas succeed
        let (rc_match, err_match) = run_cli(&[
            "kitsune",
            "run",
            "-",
            "--load-state",
            &state_str,
            "--mode",
            "paper",
            "--lambdas",
            "5,1",
            "--quiet",
        ]);
        assert_eq!(rc_match, CliOutcome::Exit(0), "match stderr: {err_match}");

        // Conflicting --mode, conflicting --lambdas, invalid --max-entries, --cleanup-interval 0,
        // negative --cutoff-weight, and --host-limit must all fail cleanly with exit code 1
        for bad_args in [
            vec![
                "kitsune",
                "run",
                "-",
                "--load-state",
                &state_str,
                "--mode",
                "compat",
            ],
            vec![
                "kitsune",
                "run",
                "-",
                "--load-state",
                &state_str,
                "--lambdas",
                "5,0.1",
            ],
            vec![
                "kitsune",
                "run",
                "-",
                "--load-state",
                &state_str,
                "--max-entries",
                "5",
            ],
            vec![
                "kitsune",
                "run",
                "-",
                "--load-state",
                &state_str,
                "--cleanup-interval",
                "0",
            ],
            vec![
                "kitsune",
                "run",
                "-",
                "--load-state",
                &state_str,
                "--cutoff-weight=-1",
            ],
            vec![
                "kitsune",
                "run",
                "-",
                "--load-state",
                &state_str,
                "--host-limit",
                "32",
            ],
        ] {
            let (rc_bad, err_bad) = run_cli(&bad_args);
            assert_eq!(
                rc_bad,
                CliOutcome::Exit(1),
                "expected exit 1 for {bad_args:?}, got {rc_bad:?} ({err_bad})"
            );
        }

        let _ = std::fs::remove_file(&state_path);
    }
}

#[test]
fn test_paper_cov_cor_clust_overflow_json_and_utf8_bom_tsv() {
    use std::io::{self, BufReader, Read};

    // 1. Both Compat and Paper NetStat stay finite under extreme bidirectional values + decay,
    //    do not poison accumulators with NaN, and roundtrip cleanly through JSON.
    for mode in [AfterImageMode::Compat, AfterImageMode::Paper] {
        let mut ns = NetStat::default().with_mode(mode);
        let seq = [
            ("10.0.0.1", "80", "10.0.0.2", "443", 1e200, 1.0),
            ("10.0.0.2", "443", "10.0.0.1", "80", 1e200, 1.1),
            ("10.0.0.1", "80", "10.0.0.2", "443", 2e200, 1.2),
            ("10.0.0.2", "443", "10.0.0.1", "80", 2e200, 1.3),
            ("10.0.0.1", "80", "10.0.0.2", "443", 100.0, 1000.0),
            ("10.0.0.2", "443", "10.0.0.1", "80", 150.0, 1000.1),
        ];
        for (sip, sp, dip, dp, size, ts) in seq {
            let v = ns
                .update_get_stats(
                    "00:11:22:33:44:55",
                    "aa:bb:cc:dd:ee:ff",
                    sip,
                    sp,
                    dip,
                    dp,
                    size,
                    ts,
                )
                .unwrap();
            assert!(
                v.iter().all(|x| x.is_finite()),
                "mode={mode:?} t={ts} emitted non-finite features"
            );
        }
        #[cfg(feature = "serde")]
        {
            let json = ns.to_json().unwrap();
            let mut restored = NetStat::from_json(&json).unwrap();
            let v = restored
                .update_get_stats(
                    "00:11:22:33:44:55",
                    "aa:bb:cc:dd:ee:ff",
                    "10.0.0.1",
                    "80",
                    "10.0.0.2",
                    "443",
                    200.0,
                    1000.2,
                )
                .unwrap();
            assert!(v.iter().all(|x| x.is_finite()));
        }
    }

    // 2. CorClust stays finite on extreme inputs (corr_dist & cluster) and FM-phase KitNET
    //    roundtrips cleanly through JSON without producing null floats.
    let mut cc = CorClust::new(3);
    cc.update(&[1e200, -1e200, 1.0]).unwrap();
    cc.update(&[-1e200, 1e200, 2.0]).unwrap();
    let d_mat = cc.corr_dist();
    assert!(
        d_mat.iter().all(|x| x.is_finite()),
        "CorClust::corr_dist emitted non-finite values: {d_mat:?}"
    );
    assert_eq!(cc.cluster(2).iter().map(Vec::len).sum::<usize>(), 3);

    #[cfg(feature = "serde")]
    {
        let mut kn_fm = KitNET::from_config(kitsune_rs::KitNetConfig {
            max_autoencoder_size: 2,
            fm_grace_period: Some(4),
            ad_grace_period: 2,
            ..kitsune_rs::KitNetConfig::new(3)
        })
        .unwrap();
        kn_fm.process(&[1e200, -1e200, 1.0]).unwrap();
        kn_fm.process(&[-1e200, 1e200, 2.0]).unwrap();
        let json = kn_fm.to_json().unwrap();
        let mut restored = KitNET::from_json(&json).unwrap();
        assert_eq!(restored.process(&[0.5, 1.0, 1.5]).unwrap(), 0.0);
    }

    // 3. UTF-8 BOM-prefixed TSV (both headered stream auto-detection and headerless explicit TSV)
    struct TwoByteReader<'a> {
        data: &'a [u8],
        pos: usize,
    }
    impl Read for TwoByteReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if self.pos >= self.data.len() {
                return Ok(0);
            }
            let n = (self.data.len() - self.pos).min(2).min(buf.len());
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
    }

    let bom_tsv = "\u{feff}frame.time_epoch\tframe.len\teth.src\teth.dst\tip.src\tip.dst\ttcp.srcport\ttcp.dstport\tudp.srcport\tudp.dstport\ticmp.type\ticmp.code\tarp.opcode\tarp.src.hw_mac\tarp.src.proto_ipv4\tarp.dst.hw_mac\tarp.dst.proto_ipv4\tipv6.src\tipv6.dst\n\
1700000000.5\t86\t00:10:20:30:40:50\t00:a0:b0:c0:d0:e0\t10.0.0.2\t10.0.0.1\t50000\t443\t\t\t\t\t\t\t\t\t\t\t\n";
    let mut src_bom = PacketSource::from_buf_read(BufReader::new(TwoByteReader {
        data: bom_tsv.as_bytes(),
        pos: 0,
    }))
    .unwrap();
    assert_eq!(src_bom.format(), CaptureFormat::Tsv);
    let mut rec = PacketRecord::default();
    assert!(src_bom.next_packet_into(&mut rec).unwrap());
    assert_eq!(rec.src_ip, "10.0.0.2");
    assert_eq!(rec.dst_proto, "443");
    assert!(!src_bom.next_packet_into(&mut rec).unwrap());

    let bom_no_header = "\u{feff}1700000001.5\t64\t00:10:20:30:40:50\t00:a0:b0:c0:d0:e0\t10.0.0.9\t10.0.0.8\t1234\t80\t\t\t\t\t\t\t\t\t\t\t\n";
    let mut src_nh = PacketSource::with_format(
        io::Cursor::new(bom_no_header.as_bytes()),
        CaptureFormat::Tsv,
    )
    .unwrap();
    assert!(src_nh.next_packet_into(&mut rec).unwrap());
    assert_eq!(rec.src_ip, "10.0.0.9");
    assert_eq!(rec.dst_proto, "80");

    // 4. Kitsune::set_eviction and FeatureExtractor::set_eviction update live eviction policy
    let mut kitsune = Kitsune::from_bytes(
        bom_tsv.as_bytes(),
        KitsuneConfig {
            fm_grace_period: Some(1),
            ad_grace_period: 1,
            max_entries: Some(20),
            ..Default::default()
        },
    )
    .unwrap();
    kitsune.set_eviction(Some(10), 1e-3, true).unwrap();
    assert!(kitsune.set_eviction(Some(0), 1e-3, true).is_err());
    assert!(kitsune.proc_next_packet().unwrap().is_some());
}

#[test]
fn kitnet_hyperparameter_getters() {
    let default_kn = kitsune_rs::KitNET::from_config(kitsune_rs::KitNetConfig::new(4)).unwrap();
    assert_eq!(default_kn.learning_rate(), 0.1);
    assert_eq!(default_kn.hidden_ratio(), 0.75);

    let custom_kn = kitsune_rs::KitNET::from_config(kitsune_rs::KitNetConfig {
        learning_rate: 0.05,
        hidden_ratio: 0.5,
        feature_map: Some(vec![vec![0, 1], vec![2, 3]]),
        ..kitsune_rs::KitNetConfig::new(4)
    })
    .unwrap();
    assert_eq!(custom_kn.learning_rate(), 0.05);
    assert_eq!(custom_kn.hidden_ratio(), 0.5);

    #[cfg(feature = "serde")]
    {
        let restored = kitsune_rs::KitNET::from_json(&custom_kn.to_json().unwrap()).unwrap();
        assert_eq!(restored.learning_rate(), 0.05);
        assert_eq!(restored.hidden_ratio(), 0.5);
    }
}

#[test]
fn test_pcapng_decimal_tsresol_bit_exact_tsv_parity() {
    let mac_a = [0x00, 0x11, 0x22, 0x33, 0x44, 0x55];
    let mac_b = [0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff];
    let ip_a = [192, 168, 1, 10];
    let ip_b = [192, 168, 1, 20];
    let frame = build_ipv4_tcp_frame(mac_a, mac_b, ip_a, ip_b, 51234, 80, 32);

    let build_pcapng = |ts_resol: Option<u8>, ts_offset: Option<i64>, raw_timestamps: &[u64]| {
        let mut out = Vec::new();
        // SHB (28 bytes)
        out.extend_from_slice(&0x0a0d_0d0au32.to_le_bytes());
        out.extend_from_slice(&28u32.to_le_bytes());
        out.extend_from_slice(&0x1a2b_3c4du32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(-1i64).to_le_bytes());
        out.extend_from_slice(&28u32.to_le_bytes());

        // IDB with optional if_tsresol (9) and if_tsoffset (14)
        let mut idb_opts = Vec::new();
        if let Some(v) = ts_resol {
            idb_opts.extend_from_slice(&9u16.to_le_bytes());
            idb_opts.extend_from_slice(&1u16.to_le_bytes());
            idb_opts.extend_from_slice(&[v, 0, 0, 0]);
        }
        if let Some(off) = ts_offset {
            idb_opts.extend_from_slice(&14u16.to_le_bytes());
            idb_opts.extend_from_slice(&8u16.to_le_bytes());
            idb_opts.extend_from_slice(&off.to_le_bytes());
        }
        if !idb_opts.is_empty() {
            idb_opts.extend_from_slice(&0u16.to_le_bytes());
            idb_opts.extend_from_slice(&0u16.to_le_bytes());
        }
        let idb_len = (20 + idb_opts.len()) as u32;
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&idb_len.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&65535u32.to_le_bytes());
        out.extend_from_slice(&idb_opts);
        out.extend_from_slice(&idb_len.to_le_bytes());

        let padded_len = (frame.len() + 3) & !3;
        let block_len = (32 + padded_len) as u32;
        for &ts_raw in raw_timestamps {
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&block_len.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&((ts_raw >> 32) as u32).to_le_bytes());
            out.extend_from_slice(&(ts_raw as u32).to_le_bytes());
            out.extend_from_slice(&(frame.len() as u32).to_le_bytes());
            out.extend_from_slice(&(frame.len() as u32).to_le_bytes());
            out.extend_from_slice(&frame);
            out.resize(out.len() + (padded_len - frame.len()), 0);
            out.extend_from_slice(&block_len.to_le_bytes());
        }
        out
    };

    let build_tsv = |timestamps: &[&str]| {
        let mut tsv = String::from(
            "frame.time_epoch\tframe.len\teth.src\teth.dst\tip.src\tip.dst\ttcp.srcport\ttcp.dstport\tudp.srcport\tudp.dstport\ticmp.type\ticmp.code\tarp.opcode\tarp.src.hw_mac\tarp.src.proto_ipv4\tarp.dst.hw_mac\tarp.dst.proto_ipv4\tipv6.src\tipv6.dst\n",
        );
        for ts in timestamps {
            tsv.push_str(&format!(
                "{ts}\t{}\t00:11:22:33:44:55\taa:bb:cc:dd:ee:ff\t192.168.1.10\t192.168.1.20\t51234\t80\t\t\t\t\t\t\t\t\t\t\t\n",
                frame.len()
            ));
        }
        tsv
    };

    // Case 1: default microsecond (if_tsresol omitted = 10^-6) with timestamps known to
    // drift by 1 ULP under naive `(ts_raw as f64) * 1e-6`
    let us_raw = [
        1_540_446_382_000_003_u64,
        1_540_446_382_000_004,
        1_540_446_382_000_008,
        1_540_446_382_123_456,
        1_540_446_382_999_999,
    ];
    let us_tsv_ts = [
        "1540446382.000003000",
        "1540446382.000004000",
        "1540446382.000008000",
        "1540446382.123456000",
        "1540446382.999999000",
    ];
    let pcapng_us = build_pcapng(None, None, &us_raw);
    let tsv_us = build_tsv(&us_tsv_ts);

    // Case 2: nanosecond (if_tsresol = 9) where raw 64-bit ticks (~1.7e18) exceed 2^53
    let ns_raw = [
        1_700_000_000_026_855_092_u64,
        1_700_000_000_295_310_485,
        1_700_000_001_678_644_718,
    ];
    let ns_tsv_ts = [
        "1700000000.026855092",
        "1700000000.295310485",
        "1700000001.678644718",
    ];
    let pcapng_ns = build_pcapng(Some(9), None, &ns_raw);
    let tsv_ns = build_tsv(&ns_tsv_ts);

    // Case 3: nanosecond with if_tsoffset = 1_700_000_000
    let ns_off_raw = [26_855_092_u64, 295_310_485, 1_678_644_718];
    let pcapng_ns_off = build_pcapng(Some(9), Some(1_700_000_000), &ns_off_raw);

    for (label, pcapng_bytes, tsv_str) in [
        ("us_default", &pcapng_us, &tsv_us),
        ("ns_absolute", &pcapng_ns, &tsv_ns),
        ("ns_with_offset", &pcapng_ns_off, &tsv_ns),
    ] {
        // 1. Packet-level timestamp bit-exact equality
        let mut src_ng = PacketSource::from_bytes(pcapng_bytes).unwrap();
        let mut src_tsv = PacketSource::from_bytes(tsv_str.as_bytes()).unwrap();
        let mut r_ng = PacketRecord::default();
        let mut r_tsv = PacketRecord::default();
        let mut idx = 0usize;
        while src_ng.next_packet_into(&mut r_ng).unwrap() {
            assert!(src_tsv.next_packet_into(&mut r_tsv).unwrap());
            assert_eq!(
                r_ng.timestamp.to_bits(),
                r_tsv.timestamp.to_bits(),
                "{label} pkt #{idx}: pcapng={} ({:#x}) != tsv={} ({:#x})",
                r_ng.timestamp,
                r_ng.timestamp.to_bits(),
                r_tsv.timestamp,
                r_tsv.timestamp.to_bits(),
            );
            idx += 1;
        }
        assert!(!src_tsv.next_packet_into(&mut r_tsv).unwrap());

        // 2. End-to-end FeatureExtractor bit-exact feature parity
        let mut fe_ng =
            FeatureExtractor::from_reader(pcapng_bytes.as_slice(), CaptureFormat::PcapNg, None)
                .unwrap();
        let mut fe_tsv =
            FeatureExtractor::from_reader(tsv_str.as_bytes(), CaptureFormat::Tsv, None).unwrap();
        while let Some(v_ng) = fe_ng.next_vector().unwrap() {
            let v_tsv = fe_tsv.next_vector().unwrap().unwrap();
            assert_eq!(v_ng.len(), v_tsv.len());
            for (j, (&a, &b)) in v_ng.iter().zip(v_tsv.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{label} feature[{j}] mismatch: pcapng={a} != tsv={b}"
                );
            }
        }
        assert!(fe_tsv.next_vector().unwrap().is_none());
    }
}

#[test]
fn test_pcap_timestamp_bit_exact_tsv_and_pcapng_parity() {
    let mac_a = [0x00, 0x11, 0x22, 0x33, 0x44, 0x55];
    let mac_b = [0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff];
    let ip_a = [192, 168, 1, 10];
    let ip_b = [192, 168, 1, 20];
    let frame = build_ipv4_tcp_frame(mac_a, mac_b, ip_a, ip_b, 51234, 80, 32);

    let build_pcap = |is_le: bool, is_ns: bool, timestamps: &[(u32, u32)]| {
        let mut out = Vec::new();
        let write_u16 = |buf: &mut Vec<u8>, v: u16| {
            if is_le {
                buf.extend_from_slice(&v.to_le_bytes());
            } else {
                buf.extend_from_slice(&v.to_be_bytes());
            }
        };
        let write_u32 = |buf: &mut Vec<u8>, v: u32| {
            if is_le {
                buf.extend_from_slice(&v.to_le_bytes());
            } else {
                buf.extend_from_slice(&v.to_be_bytes());
            }
        };

        let magic = if is_ns {
            0xa1b2_3c4du32
        } else {
            0xa1b2_c3d4u32
        };
        write_u32(&mut out, magic);
        write_u16(&mut out, 2);
        write_u16(&mut out, 4);
        write_u32(&mut out, 0);
        write_u32(&mut out, 0);
        write_u32(&mut out, 65535);
        write_u32(&mut out, 1); // LINKTYPE_ETHERNET

        let len = frame.len() as u32;
        for &(sec, sub) in timestamps {
            write_u32(&mut out, sec);
            write_u32(&mut out, sub);
            write_u32(&mut out, len);
            write_u32(&mut out, len);
            out.extend_from_slice(&frame);
        }
        out
    };

    let build_pcapng = |ts_resol: Option<u8>, raw_timestamps: &[u64]| {
        let mut out = Vec::new();
        // SHB (28 bytes)
        out.extend_from_slice(&0x0a0d_0d0au32.to_le_bytes());
        out.extend_from_slice(&28u32.to_le_bytes());
        out.extend_from_slice(&0x1a2b_3c4du32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(-1i64).to_le_bytes());
        out.extend_from_slice(&28u32.to_le_bytes());

        // IDB with optional if_tsresol (9)
        let mut idb_opts = Vec::new();
        if let Some(v) = ts_resol {
            idb_opts.extend_from_slice(&9u16.to_le_bytes());
            idb_opts.extend_from_slice(&1u16.to_le_bytes());
            idb_opts.extend_from_slice(&[v, 0, 0, 0]);
            idb_opts.extend_from_slice(&0u16.to_le_bytes());
            idb_opts.extend_from_slice(&0u16.to_le_bytes());
        }
        let idb_len = (20 + idb_opts.len()) as u32;
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&idb_len.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&65535u32.to_le_bytes());
        out.extend_from_slice(&idb_opts);
        out.extend_from_slice(&idb_len.to_le_bytes());

        let padded_len = (frame.len() + 3) & !3;
        let block_len = (32 + padded_len) as u32;
        for &ts_raw in raw_timestamps {
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&block_len.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&((ts_raw >> 32) as u32).to_le_bytes());
            out.extend_from_slice(&(ts_raw as u32).to_le_bytes());
            out.extend_from_slice(&(frame.len() as u32).to_le_bytes());
            out.extend_from_slice(&(frame.len() as u32).to_le_bytes());
            out.extend_from_slice(&frame);
            out.resize(out.len() + (padded_len - frame.len()), 0);
            out.extend_from_slice(&block_len.to_le_bytes());
        }
        out
    };

    let build_tsv = |timestamps: &[&str]| {
        let mut tsv = String::from(
            "frame.time_epoch\tframe.len\teth.src\teth.dst\tip.src\tip.dst\ttcp.srcport\ttcp.dstport\tudp.srcport\tudp.dstport\ticmp.type\ticmp.code\tarp.opcode\tarp.src.hw_mac\tarp.src.proto_ipv4\tarp.dst.hw_mac\tarp.dst.proto_ipv4\tipv6.src\tipv6.dst\n",
        );
        for ts in timestamps {
            tsv.push_str(&format!(
                "{ts}\t{}\t00:11:22:33:44:55\taa:bb:cc:dd:ee:ff\t192.168.1.10\t192.168.1.20\t51234\t80\t\t\t\t\t\t\t\t\t\t\t\n",
                frame.len()
            ));
        }
        tsv
    };

    // Case 1: microsecond PCAP (LE & BE) with timestamps known to drift by 1 ULP under naive
    // `ts_sec + ts_sub * 1e-6`
    let us_pairs = [
        (1_540_446_382_u32, 3_u32),
        (1_540_446_382, 4),
        (1_540_446_382, 8),
        (1_540_446_382, 123_456),
        (1_540_446_382, 999_999),
    ];
    let us_raw: Vec<u64> = us_pairs
        .iter()
        .map(|&(s, u)| u64::from(s) * 1_000_000 + u64::from(u))
        .collect();
    let us_tsv_ts = [
        "1540446382.000003000",
        "1540446382.000004000",
        "1540446382.000008000",
        "1540446382.123456000",
        "1540446382.999999000",
    ];
    let pcap_us_le = build_pcap(true, false, &us_pairs);
    let pcap_us_be = build_pcap(false, false, &us_pairs);
    let pcapng_us = build_pcapng(None, &us_raw);
    let tsv_us = build_tsv(&us_tsv_ts);

    // Case 2: nanosecond PCAP (LE & BE) with timestamps known to drift under naive
    // `ts_sec + ts_sub * 1e-9`
    let ns_pairs = [
        (1_700_000_000_u32, 26_855_092_u32),
        (1_700_000_000, 295_310_485),
        (1_700_000_001, 678_644_718),
    ];
    let ns_raw: Vec<u64> = ns_pairs
        .iter()
        .map(|&(s, n)| u64::from(s) * 1_000_000_000 + u64::from(n))
        .collect();
    let ns_tsv_ts = [
        "1700000000.026855092",
        "1700000000.295310485",
        "1700000001.678644718",
    ];
    let pcap_ns_le = build_pcap(true, true, &ns_pairs);
    let pcap_ns_be = build_pcap(false, true, &ns_pairs);
    let pcapng_ns = build_pcapng(Some(9), &ns_raw);
    let tsv_ns = build_tsv(&ns_tsv_ts);

    for (label, pcap_bytes, pcapng_bytes, tsv_str) in [
        ("us_le", &pcap_us_le, &pcapng_us, &tsv_us),
        ("us_be", &pcap_us_be, &pcapng_us, &tsv_us),
        ("ns_le", &pcap_ns_le, &pcapng_ns, &tsv_ns),
        ("ns_be", &pcap_ns_be, &pcapng_ns, &tsv_ns),
    ] {
        // 1. Packet-level timestamp bit-exact equality across PCAP, PCAPNG, and TSV
        let mut src_pcap = PacketSource::from_bytes(pcap_bytes).unwrap();
        let mut src_ng = PacketSource::from_bytes(pcapng_bytes).unwrap();
        let mut src_tsv = PacketSource::from_bytes(tsv_str.as_bytes()).unwrap();
        assert_eq!(src_pcap.format(), CaptureFormat::Pcap);
        let mut r_pcap = PacketRecord::default();
        let mut r_ng = PacketRecord::default();
        let mut r_tsv = PacketRecord::default();
        let mut idx = 0usize;
        while src_pcap.next_packet_into(&mut r_pcap).unwrap() {
            assert!(src_ng.next_packet_into(&mut r_ng).unwrap());
            assert!(src_tsv.next_packet_into(&mut r_tsv).unwrap());
            assert_eq!(
                r_pcap.timestamp.to_bits(),
                r_tsv.timestamp.to_bits(),
                "{label} pkt #{idx}: pcap={} ({:#x}) != tsv={} ({:#x})",
                r_pcap.timestamp,
                r_pcap.timestamp.to_bits(),
                r_tsv.timestamp,
                r_tsv.timestamp.to_bits(),
            );
            assert_eq!(
                r_pcap.timestamp.to_bits(),
                r_ng.timestamp.to_bits(),
                "{label} pkt #{idx}: pcap={} ({:#x}) != pcapng={} ({:#x})",
                r_pcap.timestamp,
                r_pcap.timestamp.to_bits(),
                r_ng.timestamp,
                r_ng.timestamp.to_bits(),
            );
            idx += 1;
        }
        assert!(!src_ng.next_packet_into(&mut r_ng).unwrap());
        assert!(!src_tsv.next_packet_into(&mut r_tsv).unwrap());

        // 2. End-to-end FeatureExtractor bit-exact feature parity across PCAP, PCAPNG, and TSV
        let mut fe_pcap =
            FeatureExtractor::from_reader(pcap_bytes.as_slice(), CaptureFormat::Pcap, None)
                .unwrap();
        let mut fe_ng =
            FeatureExtractor::from_reader(pcapng_bytes.as_slice(), CaptureFormat::PcapNg, None)
                .unwrap();
        let mut fe_tsv =
            FeatureExtractor::from_reader(tsv_str.as_bytes(), CaptureFormat::Tsv, None).unwrap();
        while let Some(v_pcap) = fe_pcap.next_vector().unwrap() {
            let v_ng = fe_ng.next_vector().unwrap().unwrap();
            let v_tsv = fe_tsv.next_vector().unwrap().unwrap();
            assert_eq!(v_pcap.len(), v_tsv.len());
            assert_eq!(v_pcap.len(), v_ng.len());
            for (j, ((&a, &b), &c)) in v_pcap.iter().zip(v_tsv.iter()).zip(v_ng.iter()).enumerate()
            {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{label} feature[{j}] mismatch: pcap={a} != tsv={b}"
                );
                assert_eq!(
                    a.to_bits(),
                    c.to_bits(),
                    "{label} feature[{j}] mismatch: pcap={a} != pcapng={c}"
                );
            }
        }
        assert!(fe_ng.next_vector().unwrap().is_none());
        assert!(fe_tsv.next_vector().unwrap().is_none());
    }
}
