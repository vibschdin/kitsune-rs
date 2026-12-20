//! Minimal example running end-to-end `kitsune-rs` anomaly detection on a capture file.
//!
//! ```bash
//! cargo run --release --example detect_pcap -- mirai.pcap [limit]
//! ```

use kitsune_rs::{Kitsune, KitsuneConfig};
use std::env;
use std::time::Instant;

fn main() -> kitsune_rs::Result<()> {
    let path = env::args().nth(1).unwrap_or_else(|| {
        eprintln!(
            "Usage: cargo run --release --example detect_pcap -- <path.pcap|pcapng|tsv> [limit]"
        );
        std::process::exit(1);
    });
    let limit = env::args().nth(2).and_then(|s| s.parse::<usize>().ok());

    let config = KitsuneConfig {
        limit,
        max_autoencoder_size: 10,
        fm_grace_period: Some(5_000),
        ad_grace_period: 50_000,
        learning_rate: 0.1,
        hidden_ratio: 0.75,
        ..Default::default()
    };

    let start = Instant::now();
    let mut kitsune = Kitsune::from_path(&path, config)?;
    let scores = kitsune.process_all()?;
    let elapsed = start.elapsed().as_secs_f64();

    let exec_scores = if scores.len() > 55_001 {
        &scores[55_001..]
    } else {
        &[][..]
    };
    let max_rmse = exec_scores.iter().copied().fold(0.0_f64, f64::max);

    println!(
        "Processed {} packets in {:.3}s ({:.0} pkt/s) | autoencoders={} | max_rmse={:.6}",
        scores.len(),
        elapsed,
        (scores.len() as f64) / elapsed.max(1e-9),
        kitsune.anom_detector().num_autoencoders(),
        max_rmse
    );
    Ok(())
}
