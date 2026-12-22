//! **AfterImage** damped incremental stream statistics engine.
//!
//! Tracks 1D stream statistics (weight, mean, variance/std) and 2D cross-stream
//! statistics (radius, magnitude, approximated covariance, Pearson correlation
//! coefficient) in `O(1)` time and bounded memory per active channel using
//! exponential time decay `2^(-λ Δt)`.

pub mod net_stat;

pub use net_stat::{NetStat, DEFAULT_LAMBDAS};

use crate::error::{KitsuneError, Result};
use rustc_hash::FxHashMap;

/// Operating mode for AfterImage damped incremental statistics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AfterImageMode {
    /// Exact 1:1 compatibility with `ymirsky/Kitsune-py` (`20 * L` features — `100`
    /// for the default 5 λ windows — variance in 1D, legacy `w3` covariance and
    /// double-update semantics).
    #[default]
    Compat,
    /// Strict NDSS'18 paper formulation (`23 * L` features — `115` for the default
    /// 5 λ windows — across 5 channel groups: `MI`, `H`, `HH`, `HH_jit`, `HpHp`),
    /// outputting standard deviation `σ`, paper covariance `SR_ij / (w_i + w_j)`
    /// updated once per packet, zeroed `HpHp` on non-TCP/UDP traffic, and
    /// numerically stable clamped `pcc`.
    Paper,
}

impl AfterImageMode {
    /// Canonical lowercase name of this mode (`"compat"` or `"paper"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compat => "compat",
            Self::Paper => "paper",
        }
    }

    /// Number of features extracted per decay window λ (`20` in `Compat`, `23` in `Paper`).
    #[inline]
    pub const fn features_per_lambda(self) -> usize {
        match self {
            Self::Compat => 20,
            Self::Paper => 23,
        }
    }

    /// Parses a mode string (`"compat"` or `"paper"`).
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "compat" | "legacy" | "kitsune-py" => Ok(Self::Compat),
            "paper" | "strict" => Ok(Self::Paper),
            _ => Err(KitsuneError::InvalidParameter(format!(
                "Invalid AfterImage mode '{s}' (expected 'compat' or 'paper')"
            ))),
        }
    }
}

/// Format a decay factor λ cleanly (e.g., `5.0` -> `"5"`, `0.1` -> `"0.1"`).
#[inline]
pub(crate) fn format_lambda(lambda: f64) -> String {
    format!("{lambda}")
}

#[cfg(feature = "serde")]
#[inline]
fn default_nan() -> f64 {
    f64::NAN
}

/// Damped incremental 1D stream statistics tracker (`incStat` in `AfterImage.py`).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct IncStat {
    /// Stream identifier.
    pub(crate) id: Box<str>,
    /// Damped linear sum (CF₁).
    pub(crate) cf1: f64,
    /// Damped sum of squares (CF₂).
    pub(crate) cf2: f64,
    /// Damped weight (`w`). Initialized to `1e-20` to avoid zero-division on creation.
    pub(crate) w: f64,
    /// If `true`, values inserted are replaced by inter-arrival time differences (jitter).
    pub(crate) is_type_diff: bool,
    /// Exponential decay rate λ.
    pub(crate) lambda: f64,
    /// Timestamp of the most recent observation or decay update.
    pub(crate) last_timestamp: f64,
    #[cfg_attr(feature = "serde", serde(skip, default = "default_nan"))]
    cur_mean: f64,
    #[cfg_attr(feature = "serde", serde(skip, default = "default_nan"))]
    cur_var: f64,
    #[cfg_attr(feature = "serde", serde(skip, default = "default_nan"))]
    cur_std: f64,
    /// Arena indices into `IncStatDB::covs` referencing covariance trackers linked to this stream.
    pub(crate) covs: Vec<usize>,
}

impl IncStat {
    /// Creates a new damped incremental statistics tracker.
    #[inline]
    pub(crate) fn new(lambda: f64, id: &str, init_time: f64, is_type_diff: bool) -> Self {
        Self {
            id: id.into(),
            cf1: 0.0,
            cf2: 0.0,
            w: 1e-20,
            is_type_diff,
            lambda,
            last_timestamp: init_time,
            cur_mean: f64::NAN,
            cur_var: f64::NAN,
            cur_std: f64::NAN,
            covs: Vec::new(),
        }
    }

    /// Applies exponential decay `2^(-λ (t - t_last))` when `timestamp > last_timestamp`.
    #[inline]
    pub fn process_decay(&mut self, timestamp: f64) -> f64 {
        let time_diff = timestamp - self.last_timestamp;
        if time_diff > 0.0 {
            let factor = 2.0_f64.powf(-self.lambda * time_diff);
            self.cf1 *= factor;
            self.cf2 *= factor;
            self.w *= factor;
            self.last_timestamp = timestamp;
            if self.w == 0.0
                || !self.w.is_normal()
                || (self.cf1 != 0.0 && !self.cf1.is_normal())
                || (self.cf2 != 0.0 && !self.cf2.is_normal())
            {
                self.cur_mean = f64::NAN;
                self.cur_var = f64::NAN;
                self.cur_std = f64::NAN;
            }
            factor
        } else {
            1.0
        }
    }

    /// Updates internal accumulators (`CF1`, `CF2`, `w`) with a single observation `(v, t)`
    /// and returns the effective value `v_eff` used (for `is_type_diff`, this is the inter-arrival time).
    #[inline]
    pub(crate) fn insert_local(&mut self, mut v: f64, t: f64) -> f64 {
        if self.is_type_diff {
            let dif = t - self.last_timestamp;
            v = if dif > 0.0 { dif } else { 0.0 };
        }
        self.process_decay(t);

        self.cf1 += v;
        self.cf2 += v * v;
        self.w += 1.0;
        self.cur_mean = f64::NAN;
        self.cur_var = f64::NAN;
        self.cur_std = f64::NAN;
        v
    }

    /// Current damped mean `μ = CF1 / w` (lazily cached).
    #[inline]
    pub fn mean(&mut self) -> f64 {
        if self.cur_mean.is_nan() {
            self.cur_mean = if self.w == 0.0 {
                0.0
            } else {
                self.cf1 / self.w
            };
        }
        self.cur_mean
    }

    /// Current damped variance `|CF2 / w - μ²|` (lazily cached).
    #[inline]
    pub fn var(&mut self) -> f64 {
        if self.cur_var.is_nan() {
            let m = self.mean();
            let raw = if self.w == 0.0 {
                0.0
            } else {
                self.cf2 / self.w
            };
            self.cur_var = (raw - m * m).abs();
        }
        self.cur_var
    }

    /// Current damped standard deviation `sqrt(var)` (lazily cached).
    #[inline]
    pub fn std(&mut self) -> f64 {
        if self.cur_std.is_nan() {
            self.cur_std = self.var().sqrt();
        }
        self.cur_std
    }

    /// Current damped variance `|CF2 / w - μ²|` with floating-point cancellation guard.
    ///
    /// Zeroes tiny negative/positive cancellation noise when all observations are constant
    /// (preventing spurious non-zero standard deviations that explode `pcc`).
    #[inline]
    pub fn var_stable(&mut self) -> f64 {
        let m = self.mean();
        let raw = if self.w == 0.0 {
            0.0
        } else {
            self.cf2 / self.w
        };
        let diff = raw - m * m;
        let scale = raw.abs() + m * m;
        if diff <= 1e-12 * scale {
            0.0
        } else {
            diff
        }
    }

    /// Computes and caches 1D summary `[weight, mean, variance]`, matching `AfterImage.py`'s `allstats_1D()`.
    #[inline]
    pub fn allstats_1d(&mut self) -> [f64; 3] {
        self.cur_mean = if self.w == 0.0 {
            0.0
        } else {
            self.cf1 / self.w
        };
        let raw = if self.w == 0.0 {
            0.0
        } else {
            self.cf2 / self.w
        };
        self.cur_var = (raw - self.cur_mean * self.cur_mean).abs();
        [self.w, self.cur_mean, self.cur_var]
    }

    /// Computes 1D summary `[weight, mean, std]` (actual standard deviation `σ`, Paper Table I).
    #[inline]
    pub fn allstats_1d_std(&mut self) -> [f64; 3] {
        let m = self.mean();
        let v = self.var_stable();
        self.cur_var = v;
        let s = v.sqrt();
        self.cur_std = s;
        [self.w, m, s]
    }
}

/// Damped incremental 2D covariance tracker between two streams (`incStat_cov` in `AfterImage.py`).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct IncStatCov {
    /// Arena indices `[idx0, idx1]` into `IncStatDB::stats`.
    pub(crate) stats: [usize; 2],
    /// Most recent mean-centered residuals `[r0, r1]`.
    pub(crate) last_res: [f64; 2],
    /// Damped sum of residual products (CF₃).
    pub(crate) cf3: f64,
    /// Damped weight (`w3`).
    pub(crate) w3: f64,
    /// Timestamp of most recent CF₃ update/decay.
    pub(crate) last_timestamp_cf3: f64,
}

impl IncStatCov {
    #[inline]
    pub(crate) fn new(s0: usize, s1: usize, init_time: f64) -> Self {
        Self {
            stats: [s0, s1],
            last_res: [0.0, 0.0],
            cf3: 0.0,
            w3: 1e-20,
            last_timestamp_cf3: init_time,
        }
    }

    #[inline]
    pub(crate) fn process_decay(&mut self, t: f64, micro_inc_indx: usize, lambda: f64) -> f64 {
        let time_diff = t - self.last_timestamp_cf3;
        if time_diff > 0.0 {
            let factor = 2.0_f64.powf(-lambda * time_diff);
            self.cf3 *= factor;
            self.w3 *= factor;
            self.last_timestamp_cf3 = t;
            self.last_res[micro_inc_indx] *= factor;
            factor
        } else {
            1.0
        }
    }

    #[inline]
    pub(crate) fn process_decay_paper(
        &mut self,
        t: f64,
        micro_inc_indx: usize,
        lambda: f64,
    ) -> f64 {
        let time_diff = t - self.last_timestamp_cf3;
        if time_diff > 0.0 {
            let factor = 2.0_f64.powf(-lambda * time_diff);
            self.cf3 *= factor;
            self.w3 *= factor;
            self.last_timestamp_cf3 = t;
            // Decay the *other* stream's stored residual that will be multiplied next
            self.last_res[1 - micro_inc_indx] *= factor;
            factor
        } else {
            1.0
        }
    }

    /// Approximated damped covariance `CF3 / w3`.
    #[inline]
    pub fn cov(&self) -> f64 {
        if self.w3 == 0.0 {
            0.0
        } else {
            self.cf3 / self.w3
        }
    }
}

const INLINE_LAMBDAS: usize = 5;

/// Inline per-key map from `lambda.to_bits()` to arena index in `IncStatDB::stats`.
///
/// Stores up to 5 decay windows (the standard Kitsune configuration) inline without
/// extra heap allocations, eliminating 5× repeated string hashing per packet.
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct LambdaSlots {
    inline: [(u64, usize); INLINE_LAMBDAS],
    inline_len: u8,
    #[cfg_attr(feature = "serde", serde(default))]
    extra: Vec<(u64, usize)>,
}

impl LambdaSlots {
    #[inline]
    fn get(&self, bits: u64) -> Option<usize> {
        let len = self.inline_len as usize;
        for &(b, idx) in &self.inline[..len] {
            if b == bits {
                return Some(idx);
            }
        }
        for &(b, idx) in &self.extra {
            if b == bits {
                return Some(idx);
            }
        }
        None
    }

    #[inline]
    fn insert(&mut self, bits: u64, idx: usize) {
        let len = self.inline_len as usize;
        for slot in &mut self.inline[..len] {
            if slot.0 == bits {
                slot.1 = idx;
                return;
            }
        }
        if len < INLINE_LAMBDAS {
            self.inline[len] = (bits, idx);
            self.inline_len = (len + 1) as u8;
            return;
        }
        for slot in &mut self.extra {
            if slot.0 == bits {
                slot.1 = idx;
                return;
            }
        }
        self.extra.push((bits, idx));
    }

    #[inline]
    fn remove(&mut self, bits: u64) -> bool {
        let len = self.inline_len as usize;
        for i in 0..len {
            if self.inline[i].0 == bits {
                if let Some(moved) = self.extra.pop() {
                    self.inline[i] = moved;
                } else {
                    self.inline[i] = self.inline[len - 1];
                    self.inline_len = (len - 1) as u8;
                }
                return true;
            }
        }
        if let Some(pos) = self.extra.iter().position(|&(b, _)| b == bits) {
            self.extra.swap_remove(pos);
            return true;
        }
        false
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.inline_len == 0 && self.extra.is_empty()
    }

    /// Fast-path lookup of all `lambda_bits` into `out`. Returns `true` iff every λ is present.
    #[inline]
    fn get_all(&self, lambda_bits: &[u64], out: &mut [usize]) -> bool {
        let n = lambda_bits.len();
        let len = self.inline_len as usize;
        if len == n && self.extra.is_empty() {
            let mut exact = true;
            for i in 0..n {
                if self.inline[i].0 == lambda_bits[i] {
                    out[i] = self.inline[i].1;
                } else {
                    exact = false;
                    break;
                }
            }
            if exact {
                return true;
            }
        }
        for (i, &bits) in lambda_bits.iter().enumerate() {
            match self.get(bits) {
                Some(idx) => out[i] = idx,
                None => return false,
            }
        }
        true
    }
}

/// Arena-backed database of damped incremental 1D & 2D stream trackers (`incStatDB` in `AfterImage.py`).
///
/// Keyed internally by stream `ID` to inline per-λ slot groups so hot-path multi-λ packet updates
/// perform **a single hash lookup per channel** and **zero heap allocations** on existing streams.
/// Supports slot reuse via free-lists and decayed-record eviction (`clean_old_records`).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct IncStatDB {
    limit: usize,
    default_lambda: Option<f64>,
    #[cfg_attr(feature = "serde", serde(default))]
    mode: AfterImageMode,
    #[cfg_attr(feature = "serde", serde(default))]
    cutoff_weight: Option<f64>,
    #[cfg_attr(feature = "serde", serde(default))]
    evict_on_full: bool,
    total_entries: usize,
    #[cfg_attr(feature = "serde", serde(default))]
    live_covs: usize,
    by_key: FxHashMap<Box<str>, LambdaSlots>,
    stats: Vec<Option<IncStat>>,
    #[cfg_attr(feature = "serde", serde(default))]
    free_stats: Vec<usize>,
    covs: Vec<Option<IncStatCov>>,
    #[cfg_attr(feature = "serde", serde(default))]
    free_covs: Vec<usize>,
    #[cfg_attr(feature = "serde", serde(skip))]
    cov_map: FxHashMap<(usize, usize), usize>,
    #[cfg_attr(feature = "serde", serde(skip))]
    cov_map_hydrated: bool,
    #[cfg_attr(feature = "serde", serde(skip))]
    evict_cursor: usize,
}

impl Default for IncStatDB {
    fn default() -> Self {
        Self::new_unchecked(usize::MAX, None)
    }
}

impl IncStatDB {
    /// Creates a new `IncStatDB` with a maximum stream entry `limit` and optional `default_lambda`,
    /// validating that `default_lambda` (when `Some`) is finite and strictly positive.
    pub fn new(limit: usize, default_lambda: Option<f64>) -> Result<Self> {
        if let Some(lam) = default_lambda {
            if !lam.is_finite() || lam <= 0.0 {
                return Err(KitsuneError::InvalidParameter(format!(
                    "AfterImage decay factor lambda must be a positive finite number, got {lam}"
                )));
            }
        }
        Ok(Self::new_unchecked(limit, default_lambda))
    }

    pub(crate) fn new_unchecked(limit: usize, default_lambda: Option<f64>) -> Self {
        Self {
            limit,
            default_lambda,
            mode: AfterImageMode::Compat,
            cutoff_weight: None,
            evict_on_full: false,
            total_entries: 0,
            live_covs: 0,
            by_key: FxHashMap::default(),
            stats: Vec::new(),
            free_stats: Vec::new(),
            covs: Vec::new(),
            free_covs: Vec::new(),
            cov_map: FxHashMap::default(),
            cov_map_hydrated: true,
            evict_cursor: 0,
        }
    }

    /// Returns the active [`AfterImageMode`].
    #[inline]
    pub fn mode(&self) -> AfterImageMode {
        self.mode
    }

    /// Sets the [`AfterImageMode`] (`Compat` or `Paper`).
    #[inline]
    pub fn set_mode(&mut self, mode: AfterImageMode) {
        self.mode = mode;
    }

    /// Builder-style helper to set [`AfterImageMode`].
    #[inline]
    pub fn with_mode(mut self, mode: AfterImageMode) -> Self {
        self.mode = mode;
        self
    }

    /// Configures automatic eviction when the table reaches `limit`:
    /// - `cutoff_weight`: if `Some(w)`, decays and removes expired entries (`weight <= w`) on full.
    /// - `evict_on_full`: if `true` and still at `limit` after cleanup, evicts the lowest-weight entry.
    pub fn set_eviction_policy(
        &mut self,
        cutoff_weight: Option<f64>,
        evict_on_full: bool,
    ) -> Result<()> {
        if let Some(cw) = cutoff_weight {
            if !cw.is_finite() || cw < 0.0 {
                return Err(KitsuneError::InvalidParameter(format!(
                    "AfterImage cutoff_weight must be finite and non-negative, got {cw}"
                )));
            }
        }
        self.cutoff_weight = cutoff_weight;
        self.evict_on_full = evict_on_full;
        Ok(())
    }

    /// Configured maximum number of 1D stream entries.
    #[inline]
    pub fn limit(&self) -> usize {
        self.limit
    }

    /// Updates the maximum number of 1D stream entries permitted in this table.
    #[inline]
    pub fn set_limit(&mut self, limit: usize) {
        self.limit = limit;
    }

    /// Total number of live 1D `(ID, lambda)` entries currently tracked.
    #[inline]
    pub fn len(&self) -> usize {
        self.total_entries
    }

    /// Returns `true` if no streams are currently registered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.total_entries == 0
    }

    /// Total number of live 2D covariance links currently tracked.
    #[inline]
    pub fn num_covs(&self) -> usize {
        self.live_covs
    }

    #[inline]
    fn resolve_lambda(&self, lambda: f64) -> f64 {
        self.default_lambda.unwrap_or(lambda)
    }

    #[inline]
    fn lookup_index(&self, id: &str, lambda: f64) -> Option<usize> {
        let bits = lambda.to_bits();
        self.by_key.get(id).and_then(|slots| slots.get(bits))
    }

    #[inline]
    fn stat(&self, idx: usize) -> &IncStat {
        self.stats[idx].as_ref().expect("live IncStat slot")
    }

    #[inline]
    fn stat_mut(&mut self, idx: usize) -> &mut IncStat {
        self.stats[idx].as_mut().expect("live IncStat slot")
    }

    #[inline]
    fn cov(&self, idx: usize) -> &IncStatCov {
        self.covs[idx].as_ref().expect("live IncStatCov slot")
    }

    #[inline]
    fn cov_mut(&mut self, idx: usize) -> &mut IncStatCov {
        self.covs[idx].as_mut().expect("live IncStatCov slot")
    }

    fn alloc_stat(&mut self, stat: IncStat) -> usize {
        if let Some(idx) = self.free_stats.pop() {
            self.stats[idx] = Some(stat);
            idx
        } else {
            let idx = self.stats.len();
            self.stats.push(Some(stat));
            idx
        }
    }

    fn alloc_cov(&mut self, cov: IncStatCov) -> usize {
        self.live_covs += 1;
        if let Some(idx) = self.free_covs.pop() {
            self.covs[idx] = Some(cov);
            idx
        } else {
            let idx = self.covs.len();
            self.covs.push(Some(cov));
            idx
        }
    }

    fn remove_stat_at(&mut self, idx: usize) {
        let Some(stat) = self.stats[idx].take() else {
            return;
        };
        let bits = stat.lambda.to_bits();
        let remove_key = if let Some(slots) = self.by_key.get_mut(&stat.id) {
            slots.remove(bits);
            slots.is_empty()
        } else {
            false
        };
        if remove_key {
            self.by_key.remove(&stat.id);
        }
        self.total_entries = self.total_entries.saturating_sub(1);
        self.free_stats.push(idx);

        for cov_idx in stat.covs {
            if let Some(cov) = self.covs[cov_idx].take() {
                let [a, b] = cov.stats;
                if a != b {
                    let key = if a < b { (a, b) } else { (b, a) };
                    self.cov_map.remove(&key);
                    let other = if a == idx { b } else { a };
                    if let Some(other_stat) = self.stats[other].as_mut() {
                        other_stat.covs.retain(|&c| c != cov_idx);
                    }
                }
                self.live_covs = self.live_covs.saturating_sub(1);
                self.free_covs.push(cov_idx);
            }
        }
    }

    /// Decays all tracked streams to `cur_time` and deletes any 1D entries whose
    /// decayed weight satisfies `w <= cutoff_weight` (along with their linked 2D covariances).
    ///
    /// Returns the number of 1D entries removed (reclaiming their arena slots for reuse).
    pub fn clean_old_records(&mut self, cutoff_weight: f64, cur_time: f64) -> usize {
        if !cutoff_weight.is_finite() || !cur_time.is_finite() {
            return 0;
        }
        self.clean_old_records_except(cutoff_weight, cur_time, None)
    }

    fn clean_old_records_except(
        &mut self,
        cutoff_weight: f64,
        cur_time: f64,
        protected: Option<usize>,
    ) -> usize {
        if self.total_entries == 0 {
            return 0;
        }
        let mut to_remove = Vec::new();
        for (idx, slot) in self.stats.iter_mut().enumerate() {
            if Some(idx) == protected {
                continue;
            }
            if let Some(stat) = slot.as_mut() {
                stat.process_decay(cur_time);
                if stat.w <= cutoff_weight {
                    to_remove.push(idx);
                }
            }
        }
        let removed = to_remove.len();
        for idx in to_remove {
            self.remove_stat_at(idx);
        }
        removed
    }

    /// Single-pass exact sweep for small tables (`stats.len() <= 256`):
    /// decays all entries, removes any with `w <= cutoff_weight`, and optionally
    /// evicts the lowest-weight live entry if still at/above `limit`.
    fn ensure_capacity_exact(&mut self, cur_time: f64, protected: Option<usize>) {
        let mut to_remove = Vec::new();
        let mut best_idx = None;
        let mut best_w = f64::INFINITY;
        let cutoff = self.cutoff_weight;

        for (idx, slot) in self.stats.iter_mut().enumerate() {
            if Some(idx) == protected {
                continue;
            }
            if let Some(stat) = slot.as_mut() {
                stat.process_decay(cur_time);
                if cutoff.is_some_and(|cw| stat.w <= cw) {
                    to_remove.push(idx);
                } else if self.evict_on_full && (stat.w < best_w || best_idx.is_none()) {
                    best_w = stat.w;
                    best_idx = Some(idx);
                }
            }
        }

        for idx in to_remove {
            self.remove_stat_at(idx);
        }

        if self.total_entries >= self.limit && self.evict_on_full && self.limit > 0 {
            if let Some(idx) = best_idx {
                self.remove_stat_at(idx);
            }
        }
    }

    /// Bounded O(1) clock-sampled eviction for large tables (`stats.len() > 256`) under flood:
    /// inspects up to `SAMPLE_LIVE` live slots starting from `evict_cursor`, removes any
    /// expired entries encountered, and if still full evicts the lowest-weight sampled slot.
    fn evict_clock_sampled(&mut self, cur_time: f64, protected: Option<usize>) {
        const SAMPLE_LIVE: usize = 64;
        let len = self.stats.len();
        if len == 0 {
            return;
        }
        let max_probes = (SAMPLE_LIVE * 4).min(len);
        let cutoff = self.cutoff_weight;
        let mut to_remove = Vec::new();
        let mut best_idx = None;
        let mut best_w = f64::INFINITY;
        let mut live_seen = 0usize;
        let mut cursor = self.evict_cursor % len;

        for _ in 0..max_probes {
            let idx = cursor;
            cursor += 1;
            if cursor == len {
                cursor = 0;
            }
            if Some(idx) == protected {
                continue;
            }
            if let Some(stat) = self.stats[idx].as_mut() {
                live_seen += 1;
                stat.process_decay(cur_time);
                if cutoff.is_some_and(|cw| stat.w <= cw) {
                    to_remove.push(idx);
                } else if stat.w < best_w || best_idx.is_none() {
                    best_w = stat.w;
                    best_idx = Some(idx);
                }
                if live_seen >= SAMPLE_LIVE {
                    break;
                }
            }
        }
        self.evict_cursor = cursor;

        for idx in to_remove {
            self.remove_stat_at(idx);
        }

        if self.total_entries >= self.limit && self.evict_on_full && self.limit > 0 {
            if let Some(idx) = best_idx {
                self.remove_stat_at(idx);
            } else {
                // Sparse arena fallback when the sampled window hit only empty/protected slots
                for (idx, slot) in self.stats.iter_mut().enumerate() {
                    if Some(idx) == protected {
                        continue;
                    }
                    if slot.is_some() {
                        self.remove_stat_at(idx);
                        break;
                    }
                }
            }
        }
    }

    fn ensure_capacity(
        &mut self,
        id: &str,
        lambda: f64,
        cur_time: f64,
        protected: Option<usize>,
    ) -> Result<()> {
        if self.total_entries < self.limit {
            return Ok(());
        }
        if self.limit > 0 {
            loop {
                let before = self.total_entries;
                if self.stats.len() <= 256 {
                    self.ensure_capacity_exact(cur_time, protected);
                } else if self.evict_on_full {
                    // O(1) bounded clock-sampled cleanup + eviction prevents CPU-DoS under IP floods
                    self.evict_clock_sampled(cur_time, protected);
                } else if let Some(cw) = self.cutoff_weight {
                    self.clean_old_records_except(cw, cur_time, protected);
                }
                if self.total_entries < self.limit {
                    return Ok(());
                }
                if !self.evict_on_full || self.total_entries >= before {
                    break;
                }
            }
        }
        Err(KitsuneError::CapacityExceeded {
            key: format!("{id}_{}", format_lambda(lambda)),
            limit: self.limit,
        })
    }

    /// Registers a stream `(id, lambda)` if missing and returns its arena index.
    #[inline]
    pub(crate) fn register(
        &mut self,
        id: &str,
        lambda: f64,
        init_time: f64,
        is_type_diff: bool,
    ) -> Result<usize> {
        self.register_with_protected(id, lambda, init_time, is_type_diff, None)
    }

    fn register_with_protected(
        &mut self,
        id: &str,
        lambda: f64,
        init_time: f64,
        is_type_diff: bool,
        protected: Option<usize>,
    ) -> Result<usize> {
        if !init_time.is_finite() {
            return Err(KitsuneError::InvalidParameter(format!(
                "AfterImage timestamp must be finite, got {init_time}"
            )));
        }
        let lambda = self.resolve_lambda(lambda);
        if !lambda.is_finite() || lambda <= 0.0 {
            return Err(KitsuneError::InvalidParameter(format!(
                "AfterImage decay factor lambda must be a positive finite number, got {lambda}"
            )));
        }
        let bits = lambda.to_bits();

        if let Some(slots) = self.by_key.get(id) {
            if let Some(idx) = slots.get(bits) {
                return Ok(idx);
            }
        }
        self.ensure_capacity(id, lambda, init_time, protected)?;
        let idx = self.alloc_stat(IncStat::new(lambda, id, init_time, is_type_diff));
        if let Some(slots) = self.by_key.get_mut(id) {
            slots.insert(bits, idx);
        } else {
            let mut slots = LambdaSlots::default();
            slots.insert(bits, idx);
            self.by_key.insert(id.into(), slots);
        }
        self.total_entries += 1;
        Ok(idx)
    }

    #[inline]
    fn ensure_cov_map_hydrated(&mut self) {
        if !self.cov_map_hydrated {
            self.cov_map.clear();
            for (ci, slot) in self.covs.iter().enumerate() {
                if let Some(c) = slot {
                    let [a, b] = c.stats;
                    if a != b {
                        let key = if a < b { (a, b) } else { (b, a) };
                        self.cov_map.entry(key).or_insert(ci);
                    }
                }
            }
            self.cov_map_hydrated = true;
        }
    }

    #[cfg(feature = "serde")]
    pub(crate) fn validate(&self) -> Result<()> {
        if let Some(lam) = self.default_lambda {
            if !lam.is_finite() || lam <= 0.0 {
                return Err(KitsuneError::InvalidParameter(format!(
                    "IncStatDB deserialized default_lambda must be positive and finite, got {lam}"
                )));
            }
        }
        if let Some(cw) = self.cutoff_weight {
            if !cw.is_finite() || cw < 0.0 {
                return Err(KitsuneError::InvalidParameter(format!(
                    "IncStatDB deserialized cutoff_weight must be finite and non-negative, got {cw}"
                )));
            }
        }

        let live_stats_count = self.stats.iter().filter(|s| s.is_some()).count();
        if live_stats_count != self.total_entries {
            return Err(KitsuneError::InvalidParameter(format!(
                "IncStatDB deserialized total_entries={} does not match live stats count {live_stats_count}",
                self.total_entries
            )));
        }
        let live_covs_count = self.covs.iter().filter(|c| c.is_some()).count();
        if live_covs_count != self.live_covs {
            return Err(KitsuneError::InvalidParameter(format!(
                "IncStatDB deserialized live_covs={} does not match live covs count {live_covs_count}",
                self.live_covs
            )));
        }

        let mut seen_free_stats = vec![false; self.stats.len()];
        for &idx in &self.free_stats {
            if idx >= self.stats.len() || self.stats[idx].is_some() || seen_free_stats[idx] {
                return Err(KitsuneError::InvalidParameter(format!(
                    "IncStatDB deserialized free_stats contains invalid, live, or duplicate index {idx}"
                )));
            }
            seen_free_stats[idx] = true;
        }
        let mut seen_free_covs = vec![false; self.covs.len()];
        for &idx in &self.free_covs {
            if idx >= self.covs.len() || self.covs[idx].is_some() || seen_free_covs[idx] {
                return Err(KitsuneError::InvalidParameter(format!(
                    "IncStatDB deserialized free_covs contains invalid, live, or duplicate index {idx}"
                )));
            }
            seen_free_covs[idx] = true;
        }

        let mut indexed_stats = 0usize;
        let mut seen_indexed = vec![false; self.stats.len()];
        for (key, slots) in &self.by_key {
            let inline_len = slots.inline_len as usize;
            if inline_len > INLINE_LAMBDAS {
                return Err(KitsuneError::InvalidParameter(format!(
                    "IncStatDB deserialized inline_len={inline_len} exceeds capacity {INLINE_LAMBDAS}"
                )));
            }
            for &(bits, idx) in slots.inline[..inline_len].iter().chain(slots.extra.iter()) {
                let Some(Some(stat)) = self.stats.get(idx) else {
                    return Err(KitsuneError::InvalidParameter(format!(
                        "IncStatDB deserialized by_key['{key}'] points to missing stat slot {idx}"
                    )));
                };
                if seen_indexed[idx] {
                    return Err(KitsuneError::InvalidParameter(format!(
                        "IncStatDB deserialized by_key contains duplicate reference to stat slot {idx}"
                    )));
                }
                if stat.lambda.to_bits() != bits || stat.id.as_ref() != key.as_ref() {
                    return Err(KitsuneError::InvalidParameter(format!(
                        "IncStatDB deserialized by_key['{key}'] metadata mismatch at slot {idx}"
                    )));
                }
                seen_indexed[idx] = true;
                indexed_stats += 1;
            }
        }
        if indexed_stats != self.total_entries {
            return Err(KitsuneError::InvalidParameter(format!(
                "IncStatDB deserialized by_key entry count {indexed_stats} does not match total_entries={}",
                self.total_entries
            )));
        }

        for (idx, slot) in self.stats.iter().enumerate() {
            if let Some(stat) = slot {
                if !stat.lambda.is_finite() || stat.lambda <= 0.0 {
                    return Err(KitsuneError::InvalidParameter(format!(
                        "IncStatDB deserialized stat[{idx}] has invalid lambda {}",
                        stat.lambda
                    )));
                }
                if !stat.w.is_finite() || stat.w < 0.0 {
                    return Err(KitsuneError::InvalidParameter(format!(
                        "IncStatDB deserialized stat[{idx}] has invalid weight {}",
                        stat.w
                    )));
                }
                for &cov_idx in &stat.covs {
                    let Some(Some(cov)) = self.covs.get(cov_idx) else {
                        return Err(KitsuneError::InvalidParameter(format!(
                            "IncStatDB deserialized stat[{idx}] references missing cov slot {cov_idx}"
                        )));
                    };
                    if cov.stats[0] != idx && cov.stats[1] != idx {
                        return Err(KitsuneError::InvalidParameter(format!(
                            "IncStatDB deserialized stat[{idx}] references unrelated cov slot {cov_idx}"
                        )));
                    }
                }
            }
        }

        for (ci, slot) in self.covs.iter().enumerate() {
            if let Some(cov) = slot {
                if !cov.w3.is_finite() || cov.w3 < 0.0 {
                    return Err(KitsuneError::InvalidParameter(format!(
                        "IncStatDB deserialized cov[{ci}] has invalid weight {}",
                        cov.w3
                    )));
                }
                for &s_idx in &cov.stats {
                    let Some(Some(stat)) = self.stats.get(s_idx) else {
                        return Err(KitsuneError::InvalidParameter(format!(
                            "IncStatDB deserialized cov[{ci}] references missing stat slot {s_idx}"
                        )));
                    };
                    if !stat.covs.contains(&ci) {
                        return Err(KitsuneError::InvalidParameter(format!(
                            "IncStatDB deserialized cov[{ci}] is not back-referenced by stat[{s_idx}]"
                        )));
                    }
                }
            }
        }

        Ok(())
    }

    #[inline]
    fn get_or_create_cov_for_indices(&mut self, idx1: usize, idx2: usize, init_time: f64) -> usize {
        if idx1 != idx2 {
            // Fast path: single-partner streams (100% of Paper directed channels) skip cov_map lookup
            if let Some(&first_cov) = self.stat(idx1).covs.first() {
                let p = self.cov(first_cov).stats;
                if (p[0] == idx1 && p[1] == idx2) || (p[0] == idx2 && p[1] == idx1) {
                    return first_cov;
                }
            }
            self.ensure_cov_map_hydrated();
            let key = if idx1 < idx2 {
                (idx1, idx2)
            } else {
                (idx2, idx1)
            };
            if let Some(&cov_idx) = self.cov_map.get(&key) {
                return cov_idx;
            }
            let cov_idx = self.alloc_cov(IncStatCov::new(idx1, idx2, init_time));
            self.stat_mut(idx1).covs.push(cov_idx);
            self.stat_mut(idx2).covs.push(cov_idx);
            self.cov_map.insert(key, cov_idx);
            return cov_idx;
        }

        if self.mode == AfterImageMode::Paper {
            if let Some(&cov_idx) = self
                .stat(idx1)
                .covs
                .iter()
                .find(|&&c| self.cov(c).stats == [idx1, idx1])
            {
                return cov_idx;
            }
            let cov_idx = self.alloc_cov(IncStatCov::new(idx1, idx2, init_time));
            self.stat_mut(idx1).covs.push(cov_idx);
            return cov_idx;
        }

        if let Some(&cov_idx) = self.stat(idx1).covs.first() {
            return cov_idx;
        }

        let cov_idx = self.alloc_cov(IncStatCov::new(idx1, idx2, init_time));
        self.stat_mut(idx1).covs.push(cov_idx);
        self.stat_mut(idx2).covs.push(cov_idx);
        cov_idx
    }

    /// Registers 2D covariance tracking between `id1` and `id2` under `lambda` and returns the cov arena index.
    #[inline]
    pub(crate) fn register_cov(
        &mut self,
        id1: &str,
        id2: &str,
        lambda: f64,
        init_time: f64,
        is_type_diff: bool,
    ) -> Result<usize> {
        let lambda = self.resolve_lambda(lambda);
        let idx1 = self.register_with_protected(id1, lambda, init_time, is_type_diff, None)?;
        let idx2 =
            self.register_with_protected(id2, lambda, init_time, is_type_diff, Some(idx1))?;
        Ok(self.get_or_create_cov_for_indices(idx1, idx2, init_time))
    }

    #[inline]
    fn update_cov_by_index(&mut self, cov_idx: usize, src_stat_idx: usize, v: f64, t: f64) {
        let pair = self.cov(cov_idx).stats;
        let inc = if pair[0] == src_stat_idx {
            0
        } else if pair[1] == src_stat_idx {
            1
        } else {
            return;
        };
        let other_idx = pair[1 - inc];

        // Decay other stream
        self.stat_mut(other_idx).process_decay(t);

        // Decay residuals
        let lambda = self.stat(src_stat_idx).lambda;
        if self.mode == AfterImageMode::Paper {
            self.cov_mut(cov_idx).process_decay_paper(t, inc, lambda);
        } else {
            self.cov_mut(cov_idx).process_decay(t, inc, lambda);
        }

        // Compute and update residual product
        let mean = self.stat_mut(src_stat_idx).mean();
        let res = v - mean;
        let resid = res * self.cov(cov_idx).last_res[1 - inc];
        let cov = self.cov_mut(cov_idx);
        cov.cf3 += resid;
        cov.w3 += 1.0;
        cov.last_res[inc] = res;
    }

    #[inline]
    pub(crate) fn update_indexed(
        &mut self,
        id: &str,
        t: f64,
        v: f64,
        lambda: f64,
        is_type_diff: bool,
    ) -> Result<usize> {
        if !t.is_finite() || !v.is_finite() {
            return Err(KitsuneError::InvalidParameter(format!(
                "AfterImage observation must be finite, got t={t}, v={v}"
            )));
        }
        let idx = self.register(id, lambda, t, is_type_diff)?;
        let v_eff = self.stat_mut(idx).insert_local(v, t);
        let n_covs = self.stat(idx).covs.len();
        for i in 0..n_covs {
            let cov_idx = self.stat(idx).covs[i];
            self.update_cov_by_index(cov_idx, idx, v_eff, t);
        }
        Ok(idx)
    }

    /// Updates (or registers) stream `id` with observation `(t, v)`.
    #[inline]
    pub fn update(
        &mut self,
        id: &str,
        t: f64,
        v: f64,
        lambda: f64,
        is_type_diff: bool,
    ) -> Result<()> {
        self.update_indexed(id, t, v, lambda, is_type_diff)?;
        Ok(())
    }

    #[inline]
    fn cov_stats1(&mut self, cov_idx: usize) -> [f64; 2] {
        let pair = self.cov(cov_idx).stats;
        match self.mode {
            AfterImageMode::Compat => {
                let cov_val = self.cov(cov_idx).cov();
                let s0_std = self.stat_mut(pair[0]).std();
                let s1_std = self.stat_mut(pair[1]).std();
                let ss = s0_std * s1_std;
                let pcc = if ss != 0.0 { cov_val / ss } else { 0.0 };
                [cov_val, pcc]
            }
            AfterImageMode::Paper => {
                // Paper Table I: Cov = SR_ij / (w_i + w_j)
                let w_sum = self.stat(pair[0]).w + self.stat(pair[1]).w;
                let cf3 = self.cov(cov_idx).cf3;
                let cov_val = if w_sum > 0.0 { cf3 / w_sum } else { 0.0 };
                let s0_std = self.stat_mut(pair[0]).var_stable().sqrt();
                let s1_std = self.stat_mut(pair[1]).var_stable().sqrt();
                let ss = s0_std * s1_std;
                let pcc = if ss > 1e-15 {
                    (cov_val / ss).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                [cov_val, pcc]
            }
        }
    }

    #[inline]
    fn cov_stats2(&mut self, cov_idx: usize) -> [f64; 4] {
        let pair = self.cov(cov_idx).stats;
        // Radius: sqrt(var0^2 + var1^2) (Paper Table I & AfterImage.py line 89-92)
        let (v0, v1) = if self.mode == AfterImageMode::Compat {
            (self.stat_mut(pair[0]).var(), self.stat_mut(pair[1]).var())
        } else {
            (
                self.stat_mut(pair[0]).var_stable(),
                self.stat_mut(pair[1]).var_stable(),
            )
        };
        let radius = (v0 * v0 + v1 * v1).sqrt();

        // Magnitude: sqrt(mean0^2 + mean1^2)
        let m0 = self.stat_mut(pair[0]).mean();
        let m1 = self.stat_mut(pair[1]).mean();
        let magnitude = (m0 * m0 + m1 * m1).sqrt();

        let [cov_val, pcc] = self.cov_stats1(cov_idx);
        [radius, magnitude, cov_val, pcc]
    }

    #[inline]
    fn pull_1d_stats(&mut self, idx: usize) -> [f64; 3] {
        match self.mode {
            AfterImageMode::Compat => self.stat_mut(idx).allstats_1d(),
            AfterImageMode::Paper => self.stat_mut(idx).allstats_1d_std(),
        }
    }

    /// Updates stream `id` with `(t, v)` and returns `[weight, mean, var_or_std]`.
    #[inline]
    pub fn update_get_1d_stats(
        &mut self,
        id: &str,
        t: f64,
        v: f64,
        lambda: f64,
        is_type_diff: bool,
    ) -> Result<[f64; 3]> {
        let idx = self.update_indexed(id, t, v, lambda, is_type_diff)?;
        Ok(self.pull_1d_stats(idx))
    }

    /// Updates correlative stats between `id1` and `id2` with `(t1, v1)` and returns `[cov, pcc]`.
    #[inline]
    pub fn update_get_2d_stats_level1(
        &mut self,
        id1: &str,
        id2: &str,
        t1: f64,
        v1: f64,
        lambda: f64,
    ) -> Result<[f64; 2]> {
        if !t1.is_finite() || !v1.is_finite() {
            return Err(KitsuneError::InvalidParameter(format!(
                "AfterImage 2D observation must be finite, got t={t1}, v={v1}"
            )));
        }
        let cov_idx = self.register_cov(id1, id2, lambda, t1, false)?;
        let idx1 = self
            .lookup_index(id1, self.resolve_lambda(lambda))
            .expect("registered stream must exist");
        self.update_cov_by_index(cov_idx, idx1, v1, t1);
        Ok(self.cov_stats1(cov_idx))
    }

    /// Updates correlative stats between `id1` and `id2` with `(t1, v1)` and returns `[radius, magnitude, cov, pcc]`.
    #[inline]
    pub fn update_get_2d_stats_level2(
        &mut self,
        id1: &str,
        id2: &str,
        t1: f64,
        v1: f64,
        lambda: f64,
    ) -> Result<[f64; 4]> {
        if !t1.is_finite() || !v1.is_finite() {
            return Err(KitsuneError::InvalidParameter(format!(
                "AfterImage 2D observation must be finite, got t={t1}, v={v1}"
            )));
        }
        let cov_idx = self.register_cov(id1, id2, lambda, t1, false)?;
        let idx1 = self
            .lookup_index(id1, self.resolve_lambda(lambda))
            .expect("registered stream must exist");
        self.update_cov_by_index(cov_idx, idx1, v1, t1);
        Ok(self.cov_stats2(cov_idx))
    }

    /// Updates 1D and 2D stats for `(id1, id2)` with `(t1, v1)` and returns
    /// `[weight, mean, var_or_std, radius, magnitude, cov, pcc]`.
    #[inline]
    pub fn update_get_1d2d_stats(
        &mut self,
        id1: &str,
        id2: &str,
        t1: f64,
        v1: f64,
        lambda: f64,
    ) -> Result<[f64; 7]> {
        if !t1.is_finite() || !v1.is_finite() {
            return Err(KitsuneError::InvalidParameter(format!(
                "AfterImage 1D2D observation must be finite, got t={t1}, v={v1}"
            )));
        }
        let lam = self.resolve_lambda(lambda);
        if self.mode == AfterImageMode::Paper {
            // Single clean update without Kitsune-py's double update_cov quirk
            let idx1 = self.register_with_protected(id1, lam, t1, false, None)?;
            let idx2 = self.register_with_protected(id2, lam, t1, false, Some(idx1))?;
            let cov_idx = self.get_or_create_cov_for_indices(idx1, idx2, t1);
            let v_eff = self.stat_mut(idx1).insert_local(v1, t1);
            self.update_cov_by_index(cov_idx, idx1, v_eff, t1);
            let s1 = self.stat_mut(idx1).allstats_1d_std();
            let s2 = self.cov_stats2(cov_idx);
            return Ok([s1[0], s1[1], s1[2], s2[0], s2[1], s2[2], s2[3]]);
        }
        let s1 = self.update_get_1d_stats(id1, t1, v1, lam, false)?;
        let s2 = self.update_get_2d_stats_level2(id1, id2, t1, v1, lam)?;
        Ok([s1[0], s1[1], s1[2], s2[0], s2[1], s2[2], s2[3]])
    }

    /// Updates 1D stats for `id` across all `lambdas` in a **single hash lookup** on warm keys,
    /// writing `3 * lambdas.len()` values into `out`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update_get_1d_stats_multi(
        &mut self,
        id: &str,
        t: f64,
        v: f64,
        lambdas: &[f64],
        lambda_bits: &[u64],
        is_type_diff: bool,
        out: &mut [f64],
    ) -> Result<()> {
        let n = lambdas.len();
        if self.default_lambda.is_none() && n <= INLINE_LAMBDAS {
            let mut idxs = [0usize; INLINE_LAMBDAS];
            let all_hit = self
                .by_key
                .get(id)
                .is_some_and(|slots| slots.get_all(lambda_bits, &mut idxs[..n]));
            if all_hit {
                for (i, &idx) in idxs[..n].iter().enumerate() {
                    let v_eff = self.stat_mut(idx).insert_local(v, t);
                    let n_covs = self.stat(idx).covs.len();
                    for c in 0..n_covs {
                        let cov_idx = self.stat(idx).covs[c];
                        self.update_cov_by_index(cov_idx, idx, v_eff, t);
                    }
                    let s = self.pull_1d_stats(idx);
                    let base = i * 3;
                    out[base..base + 3].copy_from_slice(&s);
                }
                return Ok(());
            }
        }

        for (i, &lam) in lambdas.iter().enumerate() {
            let s = self.update_get_1d_stats(id, t, v, lam, is_type_diff)?;
            let base = i * 3;
            out[base..base + 3].copy_from_slice(&s);
        }
        Ok(())
    }

    /// Updates 1D+2D stats for `(id1, id2)` across all `lambdas` using at most **two hash lookups**
    /// on warm channels (vs. 15–20 lookups in per-λ mode), writing `7 * lambdas.len()` values into `out`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update_get_1d2d_stats_multi(
        &mut self,
        id1: &str,
        id2: &str,
        t: f64,
        v: f64,
        lambdas: &[f64],
        lambda_bits: &[u64],
        out: &mut [f64],
    ) -> Result<()> {
        let n = lambdas.len();
        if self.default_lambda.is_none() && n <= INLINE_LAMBDAS {
            let mut idxs1 = [0usize; INLINE_LAMBDAS];
            let mut idxs2 = [0usize; INLINE_LAMBDAS];
            let hit1 = self
                .by_key
                .get(id1)
                .is_some_and(|slots| slots.get_all(lambda_bits, &mut idxs1[..n]));
            let hit2 = if hit1 {
                if id1 == id2 {
                    idxs2[..n].copy_from_slice(&idxs1[..n]);
                    true
                } else {
                    self.by_key
                        .get(id2)
                        .is_some_and(|slots| slots.get_all(lambda_bits, &mut idxs2[..n]))
                }
            } else {
                false
            };

            if hit1 && hit2 {
                if self.mode == AfterImageMode::Paper {
                    for i in 0..n {
                        let idx1 = idxs1[i];
                        let idx2 = idxs2[i];
                        let cov_idx = self.get_or_create_cov_for_indices(idx1, idx2, t);
                        let v_eff = self.stat_mut(idx1).insert_local(v, t);
                        self.update_cov_by_index(cov_idx, idx1, v_eff, t);
                        let s1 = self.stat_mut(idx1).allstats_1d_std();
                        let s2 = self.cov_stats2(cov_idx);
                        let base = i * 7;
                        out[base..base + 3].copy_from_slice(&s1);
                        out[base + 3..base + 7].copy_from_slice(&s2);
                    }
                } else {
                    // Exact Compat semantics (1D update incl. existing covs, then 2D update)
                    for i in 0..n {
                        let idx1 = idxs1[i];
                        let idx2 = idxs2[i];
                        let v_eff = self.stat_mut(idx1).insert_local(v, t);
                        let n_covs = self.stat(idx1).covs.len();
                        for c in 0..n_covs {
                            let cov_idx = self.stat(idx1).covs[c];
                            self.update_cov_by_index(cov_idx, idx1, v_eff, t);
                        }
                        let s1 = self.pull_1d_stats(idx1);
                        let cov_idx = self.get_or_create_cov_for_indices(idx1, idx2, t);
                        self.update_cov_by_index(cov_idx, idx1, v, t);
                        let s2 = self.cov_stats2(cov_idx);
                        let base = i * 7;
                        out[base..base + 3].copy_from_slice(&s1);
                        out[base + 3..base + 7].copy_from_slice(&s2);
                    }
                }
                return Ok(());
            }
        }

        for (i, &lam) in lambdas.iter().enumerate() {
            let s = self.update_get_1d2d_stats(id1, id2, t, v, lam)?;
            let base = i * 7;
            out[base..base + 7].copy_from_slice(&s);
        }
        Ok(())
    }

    /// Pulls current `[weight, mean, var_or_std]` for `id` without inserting a new observation.
    pub fn get_1d_stats(&mut self, id: &str, lambda: f64) -> [f64; 3] {
        let lambda = self.resolve_lambda(lambda);
        match self.lookup_index(id, lambda) {
            Some(idx) => self.pull_1d_stats(idx),
            None => [f64::NAN; 3],
        }
    }

    /// Pulls current `[cov, pcc]` between `id1` and `id2` without inserting a new observation.
    pub fn get_2d_stats(&mut self, id1: &str, id2: &str, lambda: f64) -> [f64; 2] {
        let lambda = self.resolve_lambda(lambda);
        let (Some(idx1), Some(idx2)) = (
            self.lookup_index(id1, lambda),
            self.lookup_index(id2, lambda),
        ) else {
            return [f64::NAN; 2];
        };
        let found = self
            .stat(idx1)
            .covs
            .iter()
            .copied()
            .find(|&c| self.cov(c).stats[0] == idx2 || self.cov(c).stats[1] == idx2);
        match found {
            Some(cov_idx) => self.cov_stats1(cov_idx),
            None => [f64::NAN; 2],
        }
    }

    /// Generates 1D feature header names matching `AfterImage.py::getHeaders_1D`.
    pub fn get_headers_1d(&self, lambda: f64, has_id: bool) -> [String; 3] {
        let lam = format_lambda(self.resolve_lambda(lambda));
        let suffix = if has_id { "_0" } else { "" };
        [
            format!("{lam}_weight{suffix}"),
            format!("{lam}_mean{suffix}"),
            format!("{lam}_std{suffix}"),
        ]
    }

    /// Generates 1D+2D feature header names (`ver = 2`) matching `AfterImage.py::getHeaders_1D2D`.
    pub fn get_headers_1d2d(&self, lambda: f64) -> [String; 7] {
        let lam = format_lambda(self.resolve_lambda(lambda));
        let [h0, h1, h2] = self.get_headers_1d(lambda, true);
        [
            h0,
            h1,
            h2,
            format!("{lam}_radius_0_1"),
            format!("{lam}_magnitude_0_1"),
            format!("{lam}_covariance_0_1"),
            format!("{lam}_pcc_0_1"),
        ]
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for IncStatDB {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        struct RawIncStatDB {
            limit: usize,
            default_lambda: Option<f64>,
            #[serde(default)]
            mode: AfterImageMode,
            #[serde(default)]
            cutoff_weight: Option<f64>,
            #[serde(default)]
            evict_on_full: bool,
            total_entries: usize,
            #[serde(default)]
            live_covs: usize,
            by_key: FxHashMap<Box<str>, LambdaSlots>,
            stats: Vec<Option<IncStat>>,
            #[serde(default)]
            free_stats: Vec<usize>,
            covs: Vec<Option<IncStatCov>>,
            #[serde(default)]
            free_covs: Vec<usize>,
        }
        let raw = RawIncStatDB::deserialize(deserializer)?;
        let db = Self {
            limit: raw.limit,
            default_lambda: raw.default_lambda,
            mode: raw.mode,
            cutoff_weight: raw.cutoff_weight,
            evict_on_full: raw.evict_on_full,
            total_entries: raw.total_entries,
            live_covs: raw.live_covs,
            by_key: raw.by_key,
            stats: raw.stats,
            free_stats: raw.free_stats,
            covs: raw.covs,
            free_covs: raw.free_covs,
            cov_map: FxHashMap::default(),
            cov_map_hydrated: false,
            evict_cursor: 0,
        };
        db.validate().map_err(serde::de::Error::custom)?;
        Ok(db)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_incstat_decay_underflow_invalidates_cached_stats() {
        let mut stat = IncStat::new(5.0, "hostA", 0.0, false);
        stat.cf1 = 100.0;
        stat.cf2 = 10_000.0;
        stat.w = 1.0;
        assert_eq!(stat.mean(), 100.0);
        stat.process_decay(500.0);
        assert_eq!(stat.w, 0.0);
        assert_eq!(stat.mean(), 0.0);
        assert_eq!(stat.var(), 0.0);
        assert_eq!(stat.std(), 0.0);
    }
}
