//! Zero-dependency micro & end-to-end throughput benchmarks for `kitsune-rs`.
//!
//! Run with:
//! ```bash
//! cargo bench
//! ```

use kitsune_rs::{AfterImageMode, KitNET, KitNetConfig, Kitsune, KitsuneConfig, NetStat};
use std::hint::black_box;
use std::time::Instant;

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
    frame.extend_from_slice(&dst_mac);
    frame.extend_from_slice(&src_mac);
    frame.extend_from_slice(&0x0800u16.to_be_bytes());
    frame.push(0x45);
    frame.push(0x00);
    frame.extend_from_slice(&total_ip_len.to_be_bytes());
    frame.extend_from_slice(&[0x00, 0x01, 0x00, 0x00]);
    frame.push(64);
    frame.push(6);
    frame.extend_from_slice(&[0x00, 0x00]);
    frame.extend_from_slice(&src_ip);
    frame.extend_from_slice(&dst_ip);
    frame.extend_from_slice(&sport.to_be_bytes());
    frame.extend_from_slice(&dport.to_be_bytes());
    frame.extend_from_slice(&[0u8; 16]);
    frame.resize(14 + total_ip_len as usize, 0x55);
    frame
}

fn encode_pcap(packets: &[(f64, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&0xa1b2_c3d4u32.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&0i32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&65535u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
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

fn report(name: &str, count: usize, elapsed_s: f64) {
    let rate = (count as f64) / elapsed_s.max(1e-9);
    let ns_per_op = (elapsed_s * 1e9) / (count as f64);
    println!("{name:<38} | {count:>8} ops | {elapsed_s:>7.4}s | {rate:>11.0} ops/s | {ns_per_op:>7.1} ns/op");
}

fn main() {
    println!("=== kitsune-rs Benchmark Suite ===");
    println!(
        "{:<38} | {:>12} | {:>8} | {:>17} | {:>13}",
        "Benchmark", "Count", "Elapsed", "Throughput", "Latency"
    );
    println!("{}", "-".repeat(98));

    // 1. AfterImage NetStat hot-path (warm multi-flow traffic)
    for (label, mode) in [
        ("AfterImage NetStat (compat, 100d)", AfterImageMode::Compat),
        (
            "AfterImage NetStat (stable, 100d)",
            AfterImageMode::CompatStable,
        ),
        (
            "AfterImage NetStat (paper115, 115d)",
            AfterImageMode::Paper115,
        ),
    ] {
        let mut ns = NetStat::default().with_mode(mode);
        let mut out = vec![0.0; ns.num_features()];
        let n_pkts = 100_000usize;
        let start = Instant::now();
        for i in 0..n_pkts {
            let flow = i & 7;
            let t = 1_700_000_000.0 + (i as f64) * 0.001;
            let size = 60.0 + ((i % 15) as f64) * 64.0;
            let (sip, dip, sp, dp) = if i & 1 == 0 {
                ("192.168.1.10", "192.168.1.20", "50000", "443")
            } else {
                ("192.168.1.20", "192.168.1.10", "443", "50000")
            };
            let smac = if flow < 4 {
                "00:11:22:33:44:55"
            } else {
                "00:11:22:33:44:66"
            };
            ns.update_get_stats_into(
                Some(0),
                smac,
                "aa:bb:cc:dd:ee:ff",
                sip,
                sp,
                dip,
                dp,
                size,
                t,
                &mut out,
            )
            .unwrap();
            black_box(out[0]);
        }
        report(label, n_pkts, start.elapsed().as_secs_f64());
    }

    // 2. KitNET train & execute (n=115, m=10)
    let n_feat = 115usize;
    let mut kn = KitNET::from_config(KitNetConfig {
        n_features: n_feat,
        max_autoencoder_size: 10,
        fm_grace_period: Some(500),
        ad_grace_period: 50_000,
        ..KitNetConfig::new(n_feat)
    })
    .unwrap();
    let sample_a: Vec<f64> = (0..n_feat)
        .map(|i| ((i % 11) as f64) * 0.17 + 1.0)
        .collect();
    let sample_b: Vec<f64> = (0..n_feat).map(|i| ((i % 7) as f64) * 0.23 + 0.5).collect();
    for i in 0..501 {
        kn.train(if i & 1 == 0 { &sample_a } else { &sample_b })
            .unwrap();
    }
    let train_ops = 50_000usize;
    let t_train = Instant::now();
    for i in 0..train_ops {
        let s = kn
            .train(if i & 1 == 0 { &sample_a } else { &sample_b })
            .unwrap();
        black_box(s);
    }
    report(
        "KitNET AD train (n=115, m=10)",
        train_ops,
        t_train.elapsed().as_secs_f64(),
    );

    let exec_ops = 100_000usize;
    let t_exec = Instant::now();
    for i in 0..exec_ops {
        let s = kn
            .score(if i & 1 == 0 { &sample_a } else { &sample_b })
            .unwrap();
        black_box(s);
    }
    report(
        "KitNET execute/score (n=115, m=10)",
        exec_ops,
        t_exec.elapsed().as_secs_f64(),
    );

    // 3. End-to-end Kitsune PCAP pipeline
    let n_e2e = 40_000usize;
    let mut packets = Vec::with_capacity(n_e2e);
    let mut t = 1_700_000_000.0;
    for i in 0..n_e2e {
        t += 0.002;
        let frame = if i & 1 == 0 {
            build_ipv4_tcp_frame(
                [0x00, 0x10, 0x20, 0x30, 0x40, 0x50],
                [0x00, 0xa0, 0xb0, 0xc0, 0xd0, 0xe0],
                [10, 0, 0, (i % 16) as u8 + 1],
                [10, 0, 1, 1],
                50000 + (i % 8) as u16,
                443,
                64 + (i % 128),
            )
        } else {
            build_ipv4_tcp_frame(
                [0x00, 0xa0, 0xb0, 0xc0, 0xd0, 0xe0],
                [0x00, 0x10, 0x20, 0x30, 0x40, 0x50],
                [10, 0, 1, 1],
                [10, 0, 0, (i % 16) as u8 + 1],
                443,
                50000 + (i % 8) as u16,
                128 + (i % 256),
            )
        };
        packets.push((t, frame));
    }
    let pcap = encode_pcap(&packets);

    for (label, mode) in [
        ("End-to-End Kitsune PCAP (compat)", AfterImageMode::Compat),
        (
            "End-to-End Kitsune PCAP (paper115)",
            AfterImageMode::Paper115,
        ),
    ] {
        let cfg = KitsuneConfig {
            max_autoencoder_size: 10,
            fm_grace_period: Some(2_000),
            ad_grace_period: 8_000,
            feature_mode: mode,
            ..Default::default()
        };
        let t0 = Instant::now();
        let mut kitsune = Kitsune::from_bytes(&pcap, cfg).unwrap();
        let scores = kitsune.process_all().unwrap();
        black_box(scores.last());
        report(label, scores.len(), t0.elapsed().as_secs_f64());
    }
}
