//! # `kitsune-rs`
//!
//! A high-performance, pure-Rust implementation of **Kitsune**: an online, unsupervised
//! Network Intrusion Detection System (NIDS) based on an ensemble of autoencoders, from:
//!
//! > Yisroel Mirsky, Tomer Doitshman, Yuval Elovici, and Asaf Shabtai,
//! > *"Kitsune: An Ensemble of Autoencoders for Online Network Intrusion Detection"*,
//! > Network and Distributed System Security Symposium (NDSS), 2018.
//! > ([DOI](https://doi.org/10.14722/ndss.2018.23204) · [arXiv:1802.09089](https://arxiv.org/abs/1802.09089))
//!
//! ## Architecture
//!
//! 1. **Packet Parser ([`parser`])**: Pure-Rust, zero-C-dependency streaming decoders for
//!    `.pcap`, `.pcapng`, and Wireshark `.tsv` files (Ethernet, VLAN, Linux SLL v1/v2,
//!    Raw IP, Loopback, IPv4/IPv6, TCP/UDP/ARP/ICMP including embedded ICMP error headers).
//! 2. **AfterImage ([`after_image`])**: Damped incremental stream statistics engine
//!    ([`IncStatDB`] and [`NetStat`]) extracting `20 * L` ([`AfterImageMode::Compat`],
//!    `100` for the default 5 decay windows) or `23 * L` ([`AfterImageMode::Paper`],
//!    `115` for the default 5 decay windows) temporal/spatial channel features per packet
//!    (`O(1)` per active channel in [`AfterImageMode::Paper`]).
//! 3. **KitNET ([`kitnet`])**: Online incremental correlation feature clustering ([`CorClust`])
//!    paired with a two-layer ensemble of tied-weight denoising autoencoders
//!    ([`DenoisingAutoencoder`]) emitting Root Mean Squared Error (RMSE) anomaly scores,
//!    plus adaptive thresholding (`φ · β` and [`LogNormalCalibrator`]).
//!
//! ## Cargo Feature Flags
//!
//! - `cli` *(default)*: Builds the `kitsune` command-line binary (enables `clap`).
//! - `serde` *(default)*: Enables JSON serialization/deserialization for [`KitNET`],
//!   [`NetStat`], and warm-restart `KitsuneSnapshot` state.
//! - `python`: Enables PyO3 + `rust-numpy` bindings (`kitsune_rs`).
//! - `extension-module`: Links Python bindings as a standalone extension module (`maturin`).
//! - `abi3`: Targets the CPython 3.11+ stable ABI (`abi3-py311`).
//!
//! ## Quick Start
//!
//! ```no_run
//! use kitsune_rs::{Kitsune, KitsuneConfig};
//!
//! fn main() -> kitsune_rs::Result<()> {
//!     let config = KitsuneConfig {
//!         max_autoencoder_size: 10,
//!         fm_grace_period: Some(5_000),
//!         ad_grace_period: 50_000,
//!         ..Default::default()
//!     };
//!
//!     let mut kitsune = Kitsune::from_path("capture.pcap", config)?;
//!     while let Some(rmse) = kitsune.proc_next_packet()? {
//!         if rmse > 0.5 {
//!             println!("Packet #{}: RMSE={rmse:.6}", kitsune.packets_processed());
//!         }
//!     }
//!     Ok(())
//! }
//! ```

#![cfg_attr(not(feature = "python"), forbid(unsafe_code))]
#![warn(missing_docs)]

pub mod after_image;
#[doc(hidden)]
#[cfg(feature = "cli")]
pub mod cli;
pub mod error;
pub mod kitnet;
pub mod parser;
pub(crate) mod rng;

#[cfg(feature = "python")]
mod python;

pub use after_image::{AfterImageMode, IncStatDB, NetStat, DEFAULT_LAMBDAS};
pub use error::{KitsuneError, Result};
pub use kitnet::{
    AutoencoderParams, CorClust, DenoisingAutoencoder, KitNET, KitNetConfig, KitNetPhase,
    LogNormalCalibrator,
};
pub use parser::{
    CaptureFormat, FeatureExtractor, PacketRecord, PacketSource, PcapNgReader, PcapReader,
    TsvReader,
};

use std::fs::File;
use std::io::{BufRead, BufReader, Cursor, Read};
use std::path::Path;

/// Configuration for the end-to-end [`Kitsune`] packet anomaly detection pipeline.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct KitsuneConfig {
    /// Optional maximum number of packets to process (`None` = process until EOF).
    pub limit: Option<usize>,
    /// Maximum number of visible inputs for any member autoencoder in the ensemble layer (`m`, default: `10`).
    pub max_autoencoder_size: usize,
    /// Number of instances used to learn the feature mapping (`None` = equal to `ad_grace_period`).
    pub fm_grace_period: Option<usize>,
    /// Number of instances used to train the anomaly detector ensemble (default: `10_000`).
    pub ad_grace_period: usize,
    /// Optional post-training frozen-weight benign calibration window (default: `0`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub cal_grace_period: usize,
    /// Optional contamination-guard RMSE cutoff during AD training (NDSS'18 Section VI, default: `None`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub train_threshold: Option<f64>,
    /// When `true`, contaminated packets skipped by `train_threshold` do not consume `ad_grace_period` (default: `false`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub extend_grace_on_skip: bool,
    /// Stochastic gradient descent learning rate (default: `0.1`).
    pub learning_rate: f64,
    /// Ratio of hidden to visible neurons (typically in `(0.0, 1.0]`, default: `0.75`).
    pub hidden_ratio: f64,
    /// Optional pre-computed feature mapping (`None` = learned online via `CorClust`).
    pub feature_map: Option<Vec<Vec<usize>>>,
    /// Optional custom AfterImage decay factors (`None` = `[5.0, 3.0, 1.0, 0.1, 0.01]`).
    pub lambdas: Option<Vec<f64>>,
    /// AfterImage feature extraction & numerical mode (default: [`AfterImageMode::Compat`]).
    #[cfg_attr(feature = "serde", serde(default))]
    pub feature_mode: AfterImageMode,
    /// Optional hard global entry cap across all AfterImage sub-tables (anti-DoS, NDSS'18 Section VI).
    ///
    /// When set, overrides `host_limit`/`host_simplex_limit` polynomial formulas so
    /// `NetStat::total_entries()` is strictly bounded `<= max_entries` even under IP/port floods.
    #[cfg_attr(feature = "serde", serde(default))]
    pub max_entries: Option<usize>,
    /// Optional AfterImage host table capacity (`None` = effectively unbounded for `Kitsune-py` parity).
    #[cfg_attr(feature = "serde", serde(default))]
    pub host_limit: Option<usize>,
    /// Optional AfterImage host-simplex limit (`None` = bounded automatically when `host_limit` is set, otherwise unbounded).
    #[cfg_attr(feature = "serde", serde(default))]
    pub host_simplex_limit: Option<usize>,
    /// Optional periodic decayed-record cleanup interval in packets (`None` = disabled).
    #[cfg_attr(feature = "serde", serde(default))]
    pub cleanup_interval: Option<usize>,
    /// Decayed weight threshold below which records are reclaimed during cleanup (default: `1e-3`).
    #[cfg_attr(feature = "serde", serde(default = "default_config_cutoff_weight"))]
    pub cutoff_weight: f64,
    /// When `true`, evict expired / lowest-weight records instead of returning an error when full.
    #[cfg_attr(feature = "serde", serde(default))]
    pub evict_on_full: bool,
    /// PRNG seed for deterministic weight initialization (default: `1234`).
    pub seed: u32,
}

#[cfg(feature = "serde")]
#[inline]
fn default_config_cutoff_weight() -> f64 {
    1e-3
}

impl Default for KitsuneConfig {
    fn default() -> Self {
        Self {
            limit: None,
            max_autoencoder_size: 10,
            fm_grace_period: None,
            ad_grace_period: 10_000,
            cal_grace_period: 0,
            train_threshold: None,
            extend_grace_on_skip: false,
            learning_rate: 0.1,
            hidden_ratio: 0.75,
            feature_map: None,
            lambdas: None,
            feature_mode: AfterImageMode::Compat,
            max_entries: None,
            host_limit: None,
            host_simplex_limit: None,
            cleanup_interval: None,
            cutoff_weight: 1e-3,
            evict_on_full: false,
            seed: 1234,
        }
    }
}

impl KitsuneConfig {
    /// Constructs a configured [`NetStat`] instance matching this `KitsuneConfig`.
    pub(crate) fn build_net_stat(&self) -> Result<NetStat> {
        if !self.cutoff_weight.is_finite() || self.cutoff_weight < 0.0 {
            return Err(KitsuneError::InvalidParameter(format!(
                "cutoff_weight must be finite and non-negative, got {}",
                self.cutoff_weight
            )));
        }
        let default_max = usize::MAX / 2;
        let host_limit = self.host_limit.unwrap_or(default_max);
        let host_simplex_limit = match (self.host_simplex_limit, self.host_limit) {
            (Some(s), _) => s,
            (None, Some(_)) => 1_000,
            (None, None) => default_max,
        };
        let mut nstat = NetStat::new(self.lambdas.clone(), host_limit, host_simplex_limit)?;
        nstat.set_mode(self.feature_mode);

        if let Some(budget) = self.max_entries {
            nstat.set_max_entries(Some(budget))?;
        } else if let Some(h) = self.host_limit {
            if self.evict_on_full && self.host_simplex_limit.is_none() {
                // Prevent O(H^2) / O(S*H^2) memory blow-up when a user sets `--host-limit H --evict-on-full`
                let h_sq = h.saturating_mul(h);
                let mi_cap = h.saturating_mul(10).max(1);
                let jit_cap = h.saturating_mul(4).min(h_sq).max(1);
                let hh_cap = match self.feature_mode {
                    AfterImageMode::Paper => jit_cap.max(2),
                    AfterImageMode::Compat => h.max(2),
                };
                let hp_cap = h.saturating_mul(16).max(2);
                nstat.set_table_limits(mi_cap, h.max(1), hh_cap, jit_cap, hp_cap);
            }
        }

        if self.cleanup_interval.is_some() || self.evict_on_full {
            nstat.set_eviction(
                self.cleanup_interval,
                self.cutoff_weight,
                self.evict_on_full,
            )?;
        }
        Ok(nstat)
    }
}

/// Complete warm-restart snapshot combining a trained [`KitNET`] detector and its live
/// AfterImage [`NetStat`] channel statistics (`serde` feature).
///
/// Restoring a `KitsuneSnapshot` avoids cold-start false positives when resuming detection
/// across gateway restarts or split capture streams.
#[cfg(feature = "serde")]
#[derive(Debug, Clone, serde::Serialize)]
pub struct KitsuneSnapshot {
    /// Trained (or partially trained) `KitNET` anomaly detector state.
    pub kitnet: KitNET,
    /// Live AfterImage `NetStat` damped incremental stream statistics.
    pub net_stat: NetStat,
}

#[cfg(feature = "serde")]
impl KitsuneSnapshot {
    /// Serializes the combined `KitNET` + `NetStat` state to a JSON string.
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }

    /// Deserializes and validates a `KitsuneSnapshot` from JSON.
    pub fn from_json(json: &str) -> Result<Self> {
        Ok(serde_json::from_str(json)?)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for KitsuneSnapshot {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        struct RawKitsuneSnapshot {
            kitnet: KitNET,
            net_stat: NetStat,
        }
        let raw = RawKitsuneSnapshot::deserialize(deserializer)?;
        if raw.kitnet.num_features() != raw.net_stat.num_features() {
            return Err(serde::de::Error::custom(format!(
                "Snapshot mismatch: KitNET expects {} features, but NetStat produces {}",
                raw.kitnet.num_features(),
                raw.net_stat.num_features()
            )));
        }
        Ok(Self {
            kitnet: raw.kitnet,
            net_stat: raw.net_stat,
        })
    }
}

/// End-to-end online network intrusion detection pipeline (`Kitsune` in `Kitsune.py`).
///
/// Streams packets from a `.pcap`, `.pcapng`, or `.tsv` source through [`FeatureExtractor`]
/// (AfterImage) and feeds the resulting feature vectors directly into [`KitNET`] with
/// zero per-packet heap allocations on existing streams.
pub struct Kitsune<R: BufRead = BufReader<File>> {
    fe: FeatureExtractor<R>,
    anom_detector: KitNET,
    feature_buf: Vec<f64>,
}

impl Kitsune<BufReader<File>> {
    /// Opens a `.pcap`, `.pcapng`, or `.tsv` file and initializes Kitsune with [`KitsuneConfig`].
    pub fn from_path<P: AsRef<Path>>(path: P, config: KitsuneConfig) -> Result<Self> {
        let nstat = config.build_net_stat()?;
        let fe = FeatureExtractor::open_with_net_stat(path, config.limit, nstat)?;
        Self::from_feature_extractor(fe, config)
    }

    /// Opens a `.pcap`, `.pcapng`, or `.tsv` file using a pre-trained [`KitNET`] model
    /// (for direct inference / scoring without retraining).
    pub fn from_path_with_model<P: AsRef<Path>>(
        path: P,
        model: KitNET,
        config: KitsuneConfig,
    ) -> Result<Self> {
        let nstat = config.build_net_stat()?;
        let fe = FeatureExtractor::open_with_net_stat(path, config.limit, nstat)?;
        Self::from_feature_extractor_with_model(fe, model)
    }

    /// Opens a `.pcap`, `.pcapng`, or `.tsv` file using a warm-restart [`KitsuneSnapshot`]
    /// (restoring both [`KitNET`] and [`NetStat`] channel statistics).
    #[cfg(feature = "serde")]
    pub fn from_path_with_snapshot<P: AsRef<Path>>(
        path: P,
        snapshot: KitsuneSnapshot,
        limit: Option<usize>,
    ) -> Result<Self> {
        let fe = FeatureExtractor::open_with_net_stat(path, limit, snapshot.net_stat)?;
        Self::from_feature_extractor_with_model(fe, snapshot.kitnet)
    }

    /// Convenience constructor matching `Kitsune.py`'s positional signature.
    pub fn new<P: AsRef<Path>>(
        path: P,
        limit: Option<usize>,
        max_autoencoder_size: usize,
        fm_grace_period: Option<usize>,
        ad_grace_period: usize,
        learning_rate: f64,
        hidden_ratio: f64,
    ) -> Result<Self> {
        Self::from_path(
            path,
            KitsuneConfig {
                limit,
                max_autoencoder_size,
                fm_grace_period,
                ad_grace_period,
                learning_rate,
                hidden_ratio,
                ..Default::default()
            },
        )
    }
}

impl<'a> Kitsune<Cursor<&'a [u8]>> {
    /// Creates an in-memory `Kitsune` pipeline over a byte slice (`.pcap`, `.pcapng`, or `.tsv`).
    pub fn from_bytes(bytes: &'a [u8], config: KitsuneConfig) -> Result<Self> {
        let nstat = config.build_net_stat()?;
        let source = PacketSource::from_bytes(bytes)?;
        let fe = FeatureExtractor::from_source(source, config.limit, nstat);
        Self::from_feature_extractor(fe, config)
    }

    /// Creates an in-memory `Kitsune` pipeline over a byte slice using a pre-trained [`KitNET`] model.
    pub fn from_bytes_with_model(
        bytes: &'a [u8],
        model: KitNET,
        config: KitsuneConfig,
    ) -> Result<Self> {
        let nstat = config.build_net_stat()?;
        let source = PacketSource::from_bytes(bytes)?;
        let fe = FeatureExtractor::from_source(source, config.limit, nstat);
        Self::from_feature_extractor_with_model(fe, model)
    }

    /// Creates an in-memory `Kitsune` pipeline over a byte slice using a warm-restart [`KitsuneSnapshot`].
    #[cfg(feature = "serde")]
    pub fn from_bytes_with_snapshot(
        bytes: &'a [u8],
        snapshot: KitsuneSnapshot,
        limit: Option<usize>,
    ) -> Result<Self> {
        let source = PacketSource::from_bytes(bytes)?;
        let fe = FeatureExtractor::from_source(source, limit, snapshot.net_stat);
        Self::from_feature_extractor_with_model(fe, snapshot.kitnet)
    }
}

impl<R: Read> Kitsune<BufReader<R>> {
    /// Creates a streaming `Kitsune` pipeline over any [`Read`] stream and [`CaptureFormat`].
    pub fn from_reader(reader: R, format: CaptureFormat, config: KitsuneConfig) -> Result<Self> {
        let nstat = config.build_net_stat()?;
        let fe = FeatureExtractor::from_reader_with_net_stat(reader, format, config.limit, nstat)?;
        Self::from_feature_extractor(fe, config)
    }

    /// Creates a streaming `Kitsune` pipeline over any [`Read`] stream, auto-detecting capture format.
    pub fn from_reader_auto(reader: R, config: KitsuneConfig) -> Result<Self> {
        let nstat = config.build_net_stat()?;
        let fe = FeatureExtractor::from_reader_auto(reader, config.limit, nstat)?;
        Self::from_feature_extractor(fe, config)
    }

    /// Creates a streaming `Kitsune` pipeline over any [`Read`] stream and [`CaptureFormat`]
    /// using a pre-trained [`KitNET`] model.
    pub fn from_reader_with_model(
        reader: R,
        format: CaptureFormat,
        model: KitNET,
        config: KitsuneConfig,
    ) -> Result<Self> {
        let nstat = config.build_net_stat()?;
        let fe = FeatureExtractor::from_reader_with_net_stat(reader, format, config.limit, nstat)?;
        Self::from_feature_extractor_with_model(fe, model)
    }

    /// Creates a streaming `Kitsune` pipeline over any [`Read`] stream (auto-detecting format)
    /// using a pre-trained [`KitNET`] model.
    pub fn from_reader_auto_with_model(
        reader: R,
        model: KitNET,
        config: KitsuneConfig,
    ) -> Result<Self> {
        let nstat = config.build_net_stat()?;
        let fe = FeatureExtractor::from_reader_auto(reader, config.limit, nstat)?;
        Self::from_feature_extractor_with_model(fe, model)
    }

    /// Creates a streaming `Kitsune` pipeline over any [`Read`] stream and [`CaptureFormat`]
    /// using a warm-restart [`KitsuneSnapshot`].
    #[cfg(feature = "serde")]
    pub fn from_reader_with_snapshot(
        reader: R,
        format: CaptureFormat,
        snapshot: KitsuneSnapshot,
        limit: Option<usize>,
    ) -> Result<Self> {
        let fe =
            FeatureExtractor::from_reader_with_net_stat(reader, format, limit, snapshot.net_stat)?;
        Self::from_feature_extractor_with_model(fe, snapshot.kitnet)
    }

    /// Creates a streaming `Kitsune` pipeline over any [`Read`] stream (auto-detecting format)
    /// using a warm-restart [`KitsuneSnapshot`].
    #[cfg(feature = "serde")]
    pub fn from_reader_auto_with_snapshot(
        reader: R,
        snapshot: KitsuneSnapshot,
        limit: Option<usize>,
    ) -> Result<Self> {
        let fe = FeatureExtractor::from_reader_auto(reader, limit, snapshot.net_stat)?;
        Self::from_feature_extractor_with_model(fe, snapshot.kitnet)
    }
}

impl<R: BufRead> Kitsune<R> {
    /// Combines an existing [`FeatureExtractor`] with a newly configured [`KitNET`].
    pub fn from_feature_extractor(fe: FeatureExtractor<R>, config: KitsuneConfig) -> Result<Self> {
        let n_features = fe.num_features();
        let anom_detector = KitNET::from_config(KitNetConfig {
            n_features,
            max_autoencoder_size: config.max_autoencoder_size,
            fm_grace_period: config.fm_grace_period,
            ad_grace_period: config.ad_grace_period,
            cal_grace_period: config.cal_grace_period,
            train_threshold: config.train_threshold,
            extend_grace_on_skip: config.extend_grace_on_skip,
            learning_rate: config.learning_rate,
            hidden_ratio: config.hidden_ratio,
            feature_map: config.feature_map,
            seed: config.seed,
        })?;
        Ok(Self {
            fe,
            anom_detector,
            feature_buf: vec![0.0; n_features],
        })
    }

    /// Combines an existing [`FeatureExtractor`] with a pre-trained [`KitNET`] model.
    pub fn from_feature_extractor_with_model(
        fe: FeatureExtractor<R>,
        model: KitNET,
    ) -> Result<Self> {
        let n_features = fe.num_features();
        if model.num_features() != n_features {
            return Err(KitsuneError::InvalidParameter(format!(
                "Loaded KitNET model expects {} features, but FeatureExtractor produces {n_features} (check --mode / lambdas)",
                model.num_features()
            )));
        }
        Ok(Self {
            fe,
            anom_detector: model,
            feature_buf: vec![0.0; n_features],
        })
    }

    /// Processes the next packet in the stream.
    ///
    /// Returns:
    /// - `Ok(Some(0.0))` during the FM and AD training grace periods,
    /// - `Ok(Some(rmse))` during optional post-training calibration (`cal_grace_period`)
    ///   and the online execution phase,
    /// - `Ok(None)` when EOF or `limit` is reached.
    #[inline]
    pub fn proc_next_packet(&mut self) -> Result<Option<f64>> {
        if !self.fe.next_vector_into(&mut self.feature_buf)? {
            return Ok(None);
        }
        let rmse = self.anom_detector.process(&self.feature_buf)?;
        Ok(Some(rmse))
    }

    /// Processes the next packet and returns its 1-based packet index, RMSE anomaly score,
    /// and borrowed [`PacketRecord`] metadata.
    #[inline]
    pub fn proc_next_packet_with_meta(&mut self) -> Result<Option<(usize, f64, &PacketRecord)>> {
        if !self.fe.next_vector_into(&mut self.feature_buf)? {
            return Ok(None);
        }
        let rmse = self.anom_detector.process(&self.feature_buf)?;
        let idx = self.fe.packets_processed();
        Ok(Some((idx, rmse, self.fe.last_packet())))
    }

    /// Processes all remaining packets in the capture stream and returns their RMSE scores.
    pub fn process_all(&mut self) -> Result<Vec<f64>> {
        let mut scores = Vec::new();
        while let Some(rmse) = self.proc_next_packet()? {
            scores.push(rmse);
        }
        Ok(scores)
    }

    /// Number of packets processed so far.
    #[inline]
    pub fn packets_processed(&self) -> usize {
        self.fe.packets_processed()
    }

    /// Dimensionality of the AfterImage feature vector (`100` in `Compat`,
    /// `115` in `Paper` for the default 5 decay windows).
    #[inline]
    pub fn num_features(&self) -> usize {
        self.fe.num_features()
    }

    /// Immutable reference to the underlying [`FeatureExtractor`].
    #[inline]
    pub fn feature_extractor(&self) -> &FeatureExtractor<R> {
        &self.fe
    }

    /// Immutable reference to the underlying [`KitNET`] anomaly detector.
    #[inline]
    pub fn anom_detector(&self) -> &KitNET {
        &self.anom_detector
    }

    /// Incorporates an additional benign RMSE sample into the live [`KitNET`] log-normal calibrator.
    #[inline]
    pub fn calibrate_benign(&mut self, rmse: f64) {
        self.anom_detector.log_normal_calibrator_mut().update(rmse);
    }

    /// Sets or clears a hard global entry cap (`>= 7`) across all underlying AfterImage tables.
    #[inline]
    pub fn set_max_entries(&mut self, max_entries: Option<usize>) -> Result<()> {
        self.fe.set_max_entries(max_entries)
    }

    /// Decays all tracked AfterImage stream tables to `cur_time` and removes records with
    /// `weight <= cutoff_weight`. Returns the total number of 1D entries evicted.
    #[inline]
    pub fn clean_old_records(&mut self, cutoff_weight: f64, cur_time: f64) -> usize {
        self.fe.clean_old_records(cutoff_weight, cur_time)
    }

    /// Closes the underlying packet source, immediately releasing any OS file handles.
    ///
    /// The trained [`KitNET`] model and packet counters remain intact for inspection or serialization.
    #[inline]
    pub fn close(&mut self) {
        self.fe.close();
    }

    /// Creates a complete warm-restart [`KitsuneSnapshot`] containing both the [`KitNET`] model
    /// and live AfterImage [`NetStat`] statistics (`serde` feature).
    #[cfg(feature = "serde")]
    pub fn snapshot(&self) -> KitsuneSnapshot {
        KitsuneSnapshot {
            kitnet: self.anom_detector.clone(),
            net_stat: self.fe.net_stat().clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_net_stat_bounds_tables_under_host_limit_eviction() {
        let cfg = KitsuneConfig {
            feature_mode: AfterImageMode::Paper,
            host_limit: Some(16),
            evict_on_full: true,
            ..Default::default()
        };
        let mut ns = cfg.build_net_stat().unwrap();
        for i in 0..600u32 {
            let src_ip = format!("10.99.{}.{}", (i >> 8) & 0xff, i & 0xff);
            let sport = format!("{}", 10_000 + i);
            let _ = ns
                .update_get_stats(
                    Some(0),
                    "00:11:22:33:44:55",
                    "aa:bb:cc:dd:ee:ff",
                    &src_ip,
                    &sport,
                    "10.0.0.1",
                    "80",
                    64.0,
                    (i as f64) * 0.001,
                )
                .unwrap();
        }
        // Linear cap: MI(160) + H(16) + HH(64) + HH_jit(64) + HpHp(256) = 560
        assert!(
            ns.total_entries() <= 560,
            "host_limit+evict_on_full left tables unbounded: {}",
            ns.total_entries()
        );
    }
}
