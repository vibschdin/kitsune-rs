//! **KitNET** online unsupervised anomaly detector based on an ensemble of autoencoders.
//!
//! Reference: Yisroel Mirsky, Tomer Doitshman, Yuval Elovici, and Asaf Shabtai,
//! *"Kitsune: An Ensemble of Autoencoders for Online Network Intrusion Detection"*, NDSS 2018.

pub mod cor_clust;
pub mod da;
pub mod threshold;

pub use cor_clust::CorClust;
pub use da::{AutoencoderParams, DenoisingAutoencoder};
pub use threshold::LogNormalCalibrator;

use crate::error::{KitsuneError, Result};

/// Operational phase of a [`KitNET`] detector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum KitNetPhase {
    /// Learning pairwise feature correlations to partition features into sub-instances.
    FeatureMapping,
    /// Training the ensemble and output voting autoencoders on normal traffic.
    AnomalyDetectorTraining,
    /// Scoring benign post-training traffic with frozen weights to calibrate `φ` and log-normal thresholds.
    Calibrating,
    /// Executing online anomaly scoring and returning packet RMSE values.
    Executing,
}

impl KitNetPhase {
    /// Canonical lowercase name of this lifecycle phase
    /// (`"feature_mapping"`, `"ad_training"`, `"calibrating"`, or `"executing"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FeatureMapping => "feature_mapping",
            Self::AnomalyDetectorTraining => "ad_training",
            Self::Calibrating => "calibrating",
            Self::Executing => "executing",
        }
    }
}

/// Builder / configuration parameters for [`KitNET`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct KitNetConfig {
    /// Number of input features `n`.
    pub n_features: usize,
    /// Maximum number of visible neurons `m` in any ensemble-layer autoencoder (default: `10`).
    pub max_autoencoder_size: usize,
    /// Number of instances used to learn the feature mapping.
    ///
    /// When `None`, defaults to `ad_grace_period` if `feature_map` is `None`,
    /// or `0` if a pre-defined `feature_map` is supplied.
    pub fm_grace_period: Option<usize>,
    /// Number of instances used to train the autoencoder ensemble (default: `10_000`).
    pub ad_grace_period: usize,
    /// Optional post-training benign calibration window with frozen weights (default: `0`).
    ///
    /// When `> 0`, `KitNET` enters [`KitNetPhase::Calibrating`] after AD training and calibrates
    /// `max_train_rmse` (`φ`) and `LogNormalCalibrator` purely on unseen frozen-weight benign scores.
    #[cfg_attr(feature = "serde", serde(default))]
    pub cal_grace_period: usize,
    /// Optional contamination-guard RMSE cutoff during AD training (NDSS'18 Section VI, default: `None`).
    ///
    /// After a short bootstrap period, training instances whose pre-update score meets or exceeds
    /// this threshold are skipped so anomalous bursts cannot poison weights or min-max normalizers.
    #[cfg_attr(feature = "serde", serde(default))]
    pub train_threshold: Option<f64>,
    /// When `true` (and `train_threshold` is `Some`), skipped contaminated packets do **not**
    /// consume `ad_grace_period`, ensuring `ad_grace_period` clean benign updates are completed
    /// even if attacks occur during training (default: `false`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub extend_grace_on_skip: bool,
    /// SGD learning rate for all autoencoders (default: `0.1`).
    pub learning_rate: f64,
    /// Hidden-to-visible neuron ratio (typically in `(0.0, 1.0]`, default: `0.75`).
    pub hidden_ratio: f64,
    /// Optional pre-defined feature map (skips the feature-mapping phase when supplied).
    pub feature_map: Option<Vec<Vec<usize>>>,
    /// PRNG seed for deterministic weight initialization (default: `1234`).
    pub seed: u32,
}

impl KitNetConfig {
    /// Creates a `KitNetConfig` for `n_features` with standard Kitsune defaults.
    pub fn new(n_features: usize) -> Self {
        Self {
            n_features,
            max_autoencoder_size: 10,
            fm_grace_period: None,
            ad_grace_period: 10_000,
            cal_grace_period: 0,
            train_threshold: None,
            extend_grace_on_skip: false,
            learning_rate: 0.1,
            hidden_ratio: 0.75,
            feature_map: None,
            seed: 1234,
        }
    }
}

/// Online unsupervised autoencoder-ensemble anomaly detector (`KitNET` in `KitNET/KitNET.py`).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct KitNET {
    n: usize,
    m: usize,
    fm_grace_period: usize,
    ad_grace_period: usize,
    cal_grace_period: usize,
    train_threshold: Option<f64>,
    extend_grace_on_skip: bool,
    lr: f64,
    hr: f64,
    seed: u32,
    n_trained: usize,
    n_calibrated: usize,
    n_skipped_contaminated: usize,
    n_executed: usize,
    feature_map: Option<Vec<Vec<usize>>>,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    fm: Option<CorClust>,
    ensemble_layer: Vec<DenoisingAutoencoder>,
    output_layer: Option<DenoisingAutoencoder>,
    max_train_rmse: f64,
    log_normal: LogNormalCalibrator,
    #[cfg_attr(feature = "serde", serde(skip))]
    scratch_sub: Vec<f64>,
    #[cfg_attr(feature = "serde", serde(skip))]
    scratch_l1: Vec<f64>,
}

impl KitNET {
    /// Creates a new `KitNET` instance with explicit parameters (mirrors `KitNET.__init__`).
    pub fn new(
        n_features: usize,
        max_autoencoder_size: usize,
        fm_grace_period: Option<usize>,
        ad_grace_period: usize,
        learning_rate: f64,
        hidden_ratio: f64,
        feature_map: Option<Vec<Vec<usize>>>,
    ) -> Result<Self> {
        Self::from_config(KitNetConfig {
            n_features,
            max_autoencoder_size,
            fm_grace_period,
            ad_grace_period,
            cal_grace_period: 0,
            train_threshold: None,
            extend_grace_on_skip: false,
            learning_rate,
            hidden_ratio,
            feature_map,
            seed: 1234,
        })
    }

    /// Constructs a `KitNET` detector from a [`KitNetConfig`].
    pub fn from_config(cfg: KitNetConfig) -> Result<Self> {
        if cfg.n_features == 0 {
            return Err(KitsuneError::InvalidParameter(
                "n_features must be greater than 0".into(),
            ));
        }
        if cfg.n_features.checked_mul(cfg.n_features).is_none() {
            return Err(KitsuneError::InvalidParameter(
                "n_features overflows correlation matrix dimensions".into(),
            ));
        }
        if cfg.learning_rate <= 0.0 || !cfg.learning_rate.is_finite() {
            return Err(KitsuneError::InvalidParameter(
                "learning_rate must be a positive finite number".into(),
            ));
        }
        if cfg.hidden_ratio <= 0.0 || !cfg.hidden_ratio.is_finite() {
            return Err(KitsuneError::InvalidParameter(
                "hidden_ratio must be a positive finite number".into(),
            ));
        }
        if let Some(th) = cfg.train_threshold {
            if th <= 0.0 || !th.is_finite() {
                return Err(KitsuneError::InvalidParameter(
                    "train_threshold must be a positive finite number".into(),
                ));
            }
        }

        let m = if cfg.max_autoencoder_size == 0 {
            1
        } else {
            cfg.max_autoencoder_size
        };
        let fm_grace = match cfg.fm_grace_period {
            Some(v) => v,
            None if cfg.feature_map.is_some() => 0,
            None => cfg.ad_grace_period,
        };

        if let Some(ref fmap) = cfg.feature_map {
            Self::validate_feature_map(fmap, cfg.n_features)?;
        }

        let fm = cfg
            .feature_map
            .is_none()
            .then(|| CorClust::new(cfg.n_features));

        let mut detector = Self {
            n: cfg.n_features,
            m,
            fm_grace_period: fm_grace,
            ad_grace_period: cfg.ad_grace_period,
            cal_grace_period: cfg.cal_grace_period,
            train_threshold: cfg.train_threshold,
            extend_grace_on_skip: cfg.extend_grace_on_skip,
            lr: cfg.learning_rate,
            hr: cfg.hidden_ratio,
            seed: cfg.seed,
            n_trained: 0,
            n_calibrated: 0,
            n_skipped_contaminated: 0,
            n_executed: 0,
            feature_map: cfg.feature_map,
            fm,
            ensemble_layer: Vec::new(),
            output_layer: None,
            max_train_rmse: 0.0,
            log_normal: LogNormalCalibrator::new(),
            scratch_sub: Vec::with_capacity(m),
            scratch_l1: Vec::new(),
        };

        if detector.feature_map.is_some() {
            detector.create_ad()?;
        }

        Ok(detector)
    }

    fn validate_feature_map(fmap: &[Vec<usize>], n_features: usize) -> Result<()> {
        if fmap.is_empty() {
            return Err(KitsuneError::InvalidParameter(
                "feature_map must contain at least one cluster".into(),
            ));
        }
        for (ci, cluster) in fmap.iter().enumerate() {
            if cluster.is_empty() {
                return Err(KitsuneError::InvalidParameter(format!(
                    "feature_map cluster {ci} cannot be empty"
                )));
            }
            for &idx in cluster {
                if idx >= n_features {
                    return Err(KitsuneError::InvalidParameter(format!(
                        "feature_map index {idx} out of bounds for n_features={n_features}"
                    )));
                }
            }
        }
        Ok(())
    }

    fn create_ad(&mut self) -> Result<()> {
        let fmap = self
            .feature_map
            .as_ref()
            .ok_or(KitsuneError::ModelNotReady)?;

        self.ensemble_layer.clear();
        self.ensemble_layer.reserve(fmap.len());
        for cluster in fmap {
            let params = AutoencoderParams {
                n_visible: cluster.len(),
                n_hidden: 0,
                lr: self.lr,
                corruption_level: 0.0,
                grace_period: 0,
                hidden_ratio: Some(self.hr),
                seed: self.seed,
            };
            self.ensemble_layer.push(DenoisingAutoencoder::new(params)?);
        }

        let out_params = AutoencoderParams {
            n_visible: fmap.len(),
            n_hidden: 0,
            lr: self.lr,
            corruption_level: 0.0,
            grace_period: 0,
            hidden_ratio: Some(self.hr),
            seed: self.seed,
        };
        self.output_layer = Some(DenoisingAutoencoder::new(out_params)?);
        self.scratch_l1.resize(fmap.len(), 0.0);
        Ok(())
    }

    /// Expected input feature dimensionality `n`.
    #[inline]
    pub fn num_features(&self) -> usize {
        self.n
    }

    /// Maximum ensemble autoencoder input size `m`.
    #[inline]
    pub fn max_autoencoder_size(&self) -> usize {
        self.m
    }

    /// Configured Feature-Mapping grace period.
    #[inline]
    pub fn fm_grace_period(&self) -> usize {
        self.fm_grace_period
    }

    /// Configured Anomaly-Detector training grace period.
    #[inline]
    pub fn ad_grace_period(&self) -> usize {
        self.ad_grace_period
    }

    /// Configured post-training frozen-weight calibration window (`0` = disabled).
    #[inline]
    pub fn cal_grace_period(&self) -> usize {
        self.cal_grace_period
    }

    /// Optional contamination-guard RMSE cutoff used during AD training.
    #[inline]
    pub fn train_threshold(&self) -> Option<f64> {
        self.train_threshold
    }

    /// Whether skipped contaminated packets extend the AD grace period instead of consuming it.
    #[inline]
    pub fn extend_grace_on_skip(&self) -> bool {
        self.extend_grace_on_skip
    }

    /// Number of accepted (non-skipped) AD training updates completed by the output autoencoder.
    #[inline]
    pub fn n_effective_ad_trained(&self) -> usize {
        self.output_layer.as_ref().map_or(0, |a| a.n_trained())
    }

    /// Number of instances trained so far.
    #[inline]
    pub fn n_trained(&self) -> usize {
        self.n_trained
    }

    /// Number of post-training frozen-weight calibration instances processed so far.
    #[inline]
    pub fn n_calibrated(&self) -> usize {
        self.n_calibrated
    }

    /// Number of AD training instances skipped by `train_threshold` contamination filtering.
    #[inline]
    pub fn n_skipped_contaminated(&self) -> usize {
        self.n_skipped_contaminated
    }

    /// Number of instances executed in scoring mode so far.
    #[inline]
    pub fn n_executed(&self) -> usize {
        self.n_executed
    }

    /// Exact number of `process()` calls remaining before entering [`KitNetPhase::Executing`].
    #[inline]
    pub fn remaining_grace_packets(&self) -> usize {
        let total_train = self
            .fm_grace_period
            .saturating_add(self.ad_grace_period)
            .saturating_add(1);
        let rem_train = total_train.saturating_sub(self.n_trained);
        let rem_cal = self.cal_grace_period.saturating_sub(self.n_calibrated);
        rem_train.saturating_add(rem_cal)
    }

    /// Number of member autoencoders in the ensemble layer (`0` until feature mapping finishes).
    #[inline]
    pub fn num_autoencoders(&self) -> usize {
        self.ensemble_layer.len()
    }

    /// Learned or user-provided feature mapping from ensemble autoencoder index to feature indices.
    #[inline]
    pub fn feature_map(&self) -> Option<&[Vec<usize>]> {
        self.feature_map.as_deref()
    }

    /// Largest output-layer RMSE (`φ` in NDSS'18 Section IV-A) observed during the converged
    /// second half of AD training, or during frozen-weight calibration when `cal_grace_period > 0`.
    #[inline]
    pub fn max_train_rmse(&self) -> f64 {
        self.max_train_rmse
    }

    /// Paper anomaly cutoff threshold `φ · β` (Section III-E / IV-A), where `beta > 0.0` (typically `>= 1.0`) is sensitivity.
    #[inline]
    pub fn threshold_phi(&self, beta: f64) -> f64 {
        self.max_train_rmse * beta
    }

    /// Returns `true` when `rmse >= φ · β` (and a positive training/calibration RMSE `φ` was observed).
    #[inline]
    pub fn is_anomaly_phi(&self, rmse: f64, beta: f64) -> bool {
        self.max_train_rmse > 0.0 && rmse >= self.max_train_rmse * beta
    }

    /// Immutable reference to the online [`LogNormalCalibrator`] fitted on converged AD training
    /// RMSEs (or frozen-weight benign calibration RMSEs when `cal_grace_period > 0`).
    #[inline]
    pub fn log_normal_calibrator(&self) -> &LogNormalCalibrator {
        &self.log_normal
    }

    /// Mutable reference to the [`LogNormalCalibrator`] (e.g., to incorporate additional benign execution samples).
    #[inline]
    pub fn log_normal_calibrator_mut(&mut self) -> &mut LogNormalCalibrator {
        &mut self.log_normal
    }

    /// Upper-tail log-normal anomaly p-value `P(S >= rmse)` in `[0.0, 1.0]` (Section IV-D-4).
    #[inline]
    pub fn anomaly_p_value(&self, rmse: f64) -> Option<f64> {
        self.log_normal.p_value(rmse)
    }

    /// Log survival probability `ln(P(S >= rmse))` matching `example.py`'s `norm.logsf`.
    #[inline]
    pub fn anomaly_log_prob(&self, rmse: f64) -> Option<f64> {
        self.log_normal.log_prob(rmse)
    }

    /// RMSE anomaly threshold corresponding to false-alarm significance level `alpha` (`0 < alpha < 1`).
    #[inline]
    pub fn threshold_for_alpha(&self, alpha: f64) -> Option<f64> {
        self.log_normal.threshold_for_alpha(alpha)
    }

    /// Current lifecycle phase of this `KitNET` instance.
    #[inline]
    pub fn phase(&self) -> KitNetPhase {
        let total_grace = self.fm_grace_period.saturating_add(self.ad_grace_period);
        if self.n_trained <= self.fm_grace_period && self.feature_map.is_none() {
            KitNetPhase::FeatureMapping
        } else if self.n_trained <= total_grace {
            KitNetPhase::AnomalyDetectorTraining
        } else if self.n_calibrated < self.cal_grace_period {
            KitNetPhase::Calibrating
        } else {
            KitNetPhase::Executing
        }
    }

    /// Processes one feature vector `x`:
    /// - Trains during FM + AD grace periods (returning `0.0`),
    /// - Evaluates with frozen weights and calibrates `φ` + log-normal during `cal_grace_period`
    ///   (returning the benign calibration RMSE),
    /// - Executes online anomaly scoring afterwards (returning the packet's RMSE anomaly score).
    #[inline]
    pub fn process(&mut self, x: &[f64]) -> Result<f64> {
        if self.n_trained <= self.fm_grace_period.saturating_add(self.ad_grace_period) {
            self.train(x)?;
            Ok(0.0)
        } else if self.n_calibrated < self.cal_grace_period {
            let score = self.score(x)?;
            if self.n_calibrated == 0 {
                // Switch from training-phase warmup estimates to pure frozen-weight benign calibration
                self.max_train_rmse = 0.0;
                self.log_normal = LogNormalCalibrator::new();
            }
            if score.is_finite() {
                if score > self.max_train_rmse {
                    self.max_train_rmse = score;
                }
                self.log_normal.update(score);
            }
            self.n_calibrated += 1;
            Ok(score)
        } else {
            self.execute(x)
        }
    }

    /// Contamination-guarded online learning step (NDSS'18 Section VI):
    /// first scores `x` with frozen weights; only updates autoencoder weights if `score < max_rmse`.
    ///
    /// Returns `(pre_update_score, did_train)`. Useful for continual adaptation during execution
    /// without letting anomalous bursts poison the model.
    pub fn train_guarded(&mut self, x: &[f64], max_rmse: f64) -> Result<(f64, bool)> {
        if !max_rmse.is_finite() || max_rmse <= 0.0 {
            return Err(KitsuneError::InvalidParameter(
                "max_rmse must be a positive finite number".into(),
            ));
        }
        let s = self.score(x)?;
        if s >= max_rmse || !s.is_finite() {
            self.n_skipped_contaminated += 1;
            return Ok((s, false));
        }
        let _ = self.train_ad_step(x)?;
        self.n_trained += 1;
        Ok((s, true))
    }

    fn train_ad_step(&mut self, x: &[f64]) -> Result<f64> {
        let fmap = self
            .feature_map
            .as_ref()
            .ok_or(KitsuneError::ModelNotReady)?;
        let n_ae = self.ensemble_layer.len();
        if self.scratch_l1.len() != n_ae {
            self.scratch_l1.resize(n_ae, 0.0);
        }
        for (a, cluster) in fmap.iter().enumerate() {
            self.scratch_sub.clear();
            for &idx in cluster {
                self.scratch_sub.push(x[idx]);
            }
            self.scratch_l1[a] = self.ensemble_layer[a].train(&self.scratch_sub)?;
        }
        let out_ae = self
            .output_layer
            .as_mut()
            .ok_or(KitsuneError::ModelNotReady)?;
        let out_rmse = out_ae.train(&self.scratch_l1)?;
        if out_rmse.is_finite() {
            // Warm up φ and log-normal on the converged second half of AD training so early
            // untrained random-weight steps (~0.5 RMSE) do not inflate φ above stealthy attacks.
            let ad_step = out_ae.n_trained();
            let warmup = if self.ad_grace_period >= 4 {
                self.ad_grace_period / 2
            } else {
                0
            };
            if ad_step > warmup {
                if out_rmse > self.max_train_rmse {
                    self.max_train_rmse = out_rmse;
                }
                self.log_normal.update(out_rmse);
            }
        }
        Ok(out_rmse)
    }

    /// Forces a training step on `x` (updating either `CorClust` or the autoencoder weights).
    ///
    /// Returns `0.0` while in feature-mapping mode, or the output autoencoder's training RMSE
    /// while training the anomaly detector (or the pre-update score if skipped by `train_threshold`).
    pub fn train(&mut self, x: &[f64]) -> Result<f64> {
        if x.len() != self.n {
            return Err(KitsuneError::InvalidParameter(format!(
                "KitNET expected feature vector of length {}, got {}",
                self.n,
                x.len()
            )));
        }
        if let Some((idx, &bad)) = x.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(KitsuneError::InvalidParameter(format!(
                "KitNET train input contains non-finite value {bad} at index {idx}"
            )));
        }

        let rmse = if self.n_trained <= self.fm_grace_period && self.feature_map.is_none() {
            let fm = self.fm.as_mut().ok_or(KitsuneError::ModelNotReady)?;
            fm.update(x)?;
            if self.n_trained == self.fm_grace_period {
                let fmap = fm.cluster(self.m);
                self.feature_map = Some(fmap);
                self.fm = None;
                self.create_ad()?;
            }
            0.0
        } else {
            if let Some(guard) = self.train_threshold {
                let out_trained = self.output_layer.as_ref().map_or(0, |a| a.n_trained());
                let bootstrap = (self.ad_grace_period / 4).clamp(1, 500);
                if out_trained >= bootstrap {
                    let pre_score = self.score(x)?;
                    if pre_score >= guard || !pre_score.is_finite() {
                        self.n_skipped_contaminated += 1;
                        if !self.extend_grace_on_skip {
                            self.n_trained += 1;
                        }
                        return Ok(pre_score);
                    }
                }
            }
            self.train_ad_step(x)?
        };

        self.n_trained += 1;
        Ok(rmse)
    }

    /// Forces anomaly-score execution on `x` (increments `n_executed` and returns RMSE).
    pub fn execute(&mut self, x: &[f64]) -> Result<f64> {
        let score = self.score(x)?;
        self.n_executed += 1;
        Ok(score)
    }

    /// Evaluates the anomaly score (RMSE) of `x` **immutably** (`&self`), suitable for concurrent
    /// multi-threaded inference once training is complete.
    pub fn score(&self, x: &[f64]) -> Result<f64> {
        if x.len() != self.n {
            return Err(KitsuneError::InvalidParameter(format!(
                "KitNET expected feature vector of length {}, got {}",
                self.n,
                x.len()
            )));
        }
        if let Some((idx, &bad)) = x.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(KitsuneError::InvalidParameter(format!(
                "KitNET execute input contains non-finite value {bad} at index {idx}"
            )));
        }
        let fmap = self
            .feature_map
            .as_ref()
            .ok_or(KitsuneError::ModelNotReady)?;
        let out_ae = self
            .output_layer
            .as_ref()
            .ok_or(KitsuneError::ModelNotReady)?;

        const L1_STACK: usize = 64;
        const SUB_STACK: usize = 64;

        if fmap.len() <= L1_STACK {
            let mut s_l1 = [0.0_f64; L1_STACK];
            for (a, cluster) in fmap.iter().enumerate() {
                if cluster.len() <= SUB_STACK {
                    let mut xi = [0.0_f64; SUB_STACK];
                    for (k, &idx) in cluster.iter().enumerate() {
                        xi[k] = x[idx];
                    }
                    s_l1[a] = self.ensemble_layer[a].execute(&xi[..cluster.len()])?;
                } else {
                    let xi: Vec<f64> = cluster.iter().map(|&idx| x[idx]).collect();
                    s_l1[a] = self.ensemble_layer[a].execute(&xi)?;
                }
            }
            out_ae.execute(&s_l1[..fmap.len()])
        } else {
            let mut s_l1 = Vec::with_capacity(fmap.len());
            let mut xi = Vec::new();
            for (a, cluster) in fmap.iter().enumerate() {
                xi.clear();
                xi.extend(cluster.iter().map(|&idx| x[idx]));
                s_l1.push(self.ensemble_layer[a].execute(&xi)?);
            }
            out_ae.execute(&s_l1)
        }
    }

    /// Serializes this `KitNET` model state to a JSON string (`serde` feature).
    #[cfg(feature = "serde")]
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }

    /// Deserializes a `KitNET` model state from a JSON string (`serde` feature)
    /// and validates internal dimension invariants.
    #[cfg(feature = "serde")]
    pub fn from_json(json: &str) -> Result<Self> {
        Ok(serde_json::from_str(json)?)
    }

    #[cfg(feature = "serde")]
    pub(crate) fn validate(&self) -> Result<()> {
        if self.n == 0 || self.m == 0 {
            return Err(KitsuneError::InvalidParameter(
                "KitNET deserialized dimensions must be positive".into(),
            ));
        }
        if self.lr <= 0.0 || !self.lr.is_finite() {
            return Err(KitsuneError::InvalidParameter(
                "KitNET deserialized learning_rate must be positive and finite".into(),
            ));
        }
        if self.hr <= 0.0 || !self.hr.is_finite() {
            return Err(KitsuneError::InvalidParameter(
                "KitNET deserialized hidden_ratio must be positive and finite".into(),
            ));
        }
        if let Some(th) = self.train_threshold {
            if th <= 0.0 || !th.is_finite() {
                return Err(KitsuneError::InvalidParameter(
                    "KitNET deserialized train_threshold must be positive and finite".into(),
                ));
            }
        }
        if !self.max_train_rmse.is_finite() || self.max_train_rmse < 0.0 {
            return Err(KitsuneError::InvalidParameter(
                "KitNET deserialized max_train_rmse must be non-negative and finite".into(),
            ));
        }
        self.log_normal.validate()?;
        if let Some(ref fm) = self.fm {
            if fm.num_features() != self.n {
                return Err(KitsuneError::InvalidParameter(
                    "KitNET deserialized CorClust dimensionality does not match n_features".into(),
                ));
            }
            fm.validate()?;
        }

        match self.feature_map.as_ref() {
            Some(fmap) => {
                Self::validate_feature_map(fmap, self.n)?;
                if self.ensemble_layer.len() != fmap.len() {
                    return Err(KitsuneError::InvalidParameter(
                        "KitNET deserialized ensemble_layer length does not match feature_map"
                            .into(),
                    ));
                }
                for (i, (ae, cluster)) in self.ensemble_layer.iter().zip(fmap.iter()).enumerate() {
                    ae.validate()?;
                    if ae.n_visible() != cluster.len() {
                        return Err(KitsuneError::InvalidParameter(format!(
                            "KitNET deserialized ensemble autoencoder {i} n_visible={} does not match cluster size {}",
                            ae.n_visible(),
                            cluster.len()
                        )));
                    }
                }
                let out_ae = self.output_layer.as_ref().ok_or_else(|| {
                    KitsuneError::InvalidParameter(
                        "KitNET deserialized state with feature_map is missing output_layer".into(),
                    )
                })?;
                out_ae.validate()?;
                if out_ae.n_visible() != fmap.len() {
                    return Err(KitsuneError::InvalidParameter(format!(
                        "KitNET deserialized output_layer n_visible={} does not match ensemble size {}",
                        out_ae.n_visible(),
                        fmap.len()
                    )));
                }
            }
            None => {
                if self.fm.is_none() {
                    return Err(KitsuneError::InvalidParameter(
                        "KitNET deserialized state without a feature_map is missing CorClust"
                            .into(),
                    ));
                }
                if !self.ensemble_layer.is_empty() || self.output_layer.is_some() {
                    return Err(KitsuneError::InvalidParameter(
                        "KitNET deserialized state has autoencoders without a feature_map".into(),
                    ));
                }
                if self.n_trained > self.fm_grace_period {
                    return Err(KitsuneError::InvalidParameter(
                        "KitNET deserialized state exceeded fm_grace_period without a feature_map"
                            .into(),
                    ));
                }
            }
        }
        Ok(())
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for KitNET {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        struct RawKitNET {
            n: usize,
            m: usize,
            fm_grace_period: usize,
            ad_grace_period: usize,
            #[serde(default)]
            cal_grace_period: usize,
            #[serde(default)]
            train_threshold: Option<f64>,
            #[serde(default)]
            extend_grace_on_skip: bool,
            lr: f64,
            hr: f64,
            seed: u32,
            n_trained: usize,
            #[serde(default)]
            n_calibrated: usize,
            #[serde(default)]
            n_skipped_contaminated: usize,
            n_executed: usize,
            feature_map: Option<Vec<Vec<usize>>>,
            #[serde(default)]
            fm: Option<CorClust>,
            ensemble_layer: Vec<DenoisingAutoencoder>,
            output_layer: Option<DenoisingAutoencoder>,
            #[serde(default)]
            max_train_rmse: f64,
            #[serde(default)]
            log_normal: LogNormalCalibrator,
        }
        let raw = RawKitNET::deserialize(deserializer)?;
        let mut detector = Self {
            n: raw.n,
            m: raw.m,
            fm_grace_period: raw.fm_grace_period,
            ad_grace_period: raw.ad_grace_period,
            cal_grace_period: raw.cal_grace_period,
            train_threshold: raw.train_threshold,
            extend_grace_on_skip: raw.extend_grace_on_skip,
            lr: raw.lr,
            hr: raw.hr,
            seed: raw.seed,
            n_trained: raw.n_trained,
            n_calibrated: raw.n_calibrated,
            n_skipped_contaminated: raw.n_skipped_contaminated,
            n_executed: raw.n_executed,
            feature_map: raw.feature_map,
            fm: raw.fm,
            ensemble_layer: raw.ensemble_layer,
            output_layer: raw.output_layer,
            max_train_rmse: raw.max_train_rmse,
            log_normal: raw.log_normal,
            scratch_sub: Vec::with_capacity(raw.m),
            scratch_l1: Vec::new(),
        };
        detector.validate().map_err(serde::de::Error::custom)?;
        if detector.feature_map.is_some() {
            detector.fm = None;
        }
        Ok(detector)
    }
}
