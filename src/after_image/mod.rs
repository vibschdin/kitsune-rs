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

#[cfg(feature = "serde")]
#[inline]
fn default_nan() -> f64 {
    f64::NAN
}

/// Damped incremental 1D stream statistics tracker (`incStat` in `AfterImage.py`).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct IncStat {
    /// Stream identifier.
    id: Box<str>,
    /// Damped linear sum (CF₁).
    cf1: f64,
    /// Damped sum of squares (CF₂).
    cf2: f64,
    /// Damped weight (`w`). Initialized to `1e-20` to avoid zero-division on creation.
    w: f64,
    /// If `true`, values inserted are replaced by inter-arrival time differences (jitter).
    is_type_diff: bool,
    /// Exponential decay rate λ.
    lambda: f64,
    /// Timestamp of the most recent observation or decay update.
    last_timestamp: f64,
    #[cfg_attr(feature = "serde", serde(skip, default = "default_nan"))]
    cur_mean: f64,
    #[cfg_attr(feature = "serde", serde(skip, default = "default_nan"))]
    cur_var: f64,
    /// Arena indices into `IncStatDB::covs` referencing covariance trackers linked to this stream.
    covs: Vec<usize>,
}

impl IncStat {
    /// Creates a new damped incremental statistics tracker.
    #[inline]
    fn new(lambda: f64, id: &str, init_time: f64, is_type_diff: bool) -> Self {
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
            covs: Vec::new(),
        }
    }

    /// Applies exponential decay `2^(-λ (t - t_last))` when `timestamp > last_timestamp`.
    #[inline]
    fn process_decay(&mut self, timestamp: f64) {
        let time_diff = timestamp - self.last_timestamp;
        if time_diff > 0.0 {
            let factor = 2.0_f64.powf(-self.lambda * time_diff);
            if factor == 0.0 {
                self.cf1 = 0.0;
                self.cf2 = 0.0;
                self.w = 0.0;
                self.last_timestamp = timestamp;
                self.cur_mean = f64::NAN;
                self.cur_var = f64::NAN;
                return;
            }
            self.cf1 *= factor;
            self.cf2 *= factor;
            self.w *= factor;
            self.last_timestamp = timestamp;
            if !self.w.is_normal()
                || (self.cf1 != 0.0 && !self.cf1.is_normal())
                || (self.cf2 != 0.0 && !self.cf2.is_normal())
            {
                self.cur_mean = f64::NAN;
                self.cur_var = f64::NAN;
            }
        }
    }

    /// Updates internal accumulators (`CF1`, `CF2`, `w`) with a single observation `(v, t)`
    /// and returns the effective value `v_eff` used (for `is_type_diff`, this is the inter-arrival time).
    #[inline]
    fn insert_local(&mut self, mut v: f64, t: f64) -> f64 {
        if self.is_type_diff {
            let dif = t - self.last_timestamp;
            v = if dif > 0.0 { dif } else { 0.0 };
        }
        self.process_decay(t);

        self.cf1 = (self.cf1 + v).clamp(-f64::MAX, f64::MAX);
        self.cf2 = (self.cf2 + v * v).min(f64::MAX);
        self.w += 1.0;
        self.cur_mean = f64::NAN;
        self.cur_var = f64::NAN;
        v
    }

    /// Current damped mean `μ = CF1 / w` (lazily cached).
    #[inline]
    fn mean(&mut self) -> f64 {
        if self.cur_mean.is_nan() {
            self.cur_mean = if self.w == 0.0 {
                0.0
            } else {
                let m = self.cf1 / self.w;
                if m.is_finite() {
                    m
                } else {
                    0.0
                }
            };
        }
        self.cur_mean
    }

    /// Current damped variance `|CF2 / w - μ²|` (lazily cached).
    #[inline]
    fn var(&mut self) -> f64 {
        if self.cur_var.is_nan() {
            let m = self.mean();
            let raw = if self.w == 0.0 {
                0.0
            } else {
                self.cf2 / self.w
            };
            let diff = raw - m * m;
            self.cur_var = if diff.is_finite() { diff.abs() } else { 0.0 };
        }
        self.cur_var
    }

    /// Current damped variance `CF2 / w - μ²` with floating-point cancellation guard.
    ///
    /// Zeroes tiny negative/positive cancellation noise when all observations are constant
    /// (preventing spurious non-zero standard deviations that explode `pcc`).
    #[inline]
    fn var_stable(&mut self) -> f64 {
        let m = self.mean();
        let raw = if self.w == 0.0 {
            0.0
        } else {
            self.cf2 / self.w
        };
        let diff = raw - m * m;
        let scale = raw.abs() + m * m;
        if !diff.is_finite() || diff <= 1e-12 * scale {
            0.0
        } else {
            diff
        }
    }

    /// Computes and caches 1D summary `[weight, mean, variance]`, matching `AfterImage.py`'s `allstats_1D()`.
    #[inline]
    fn allstats_1d(&mut self) -> [f64; 3] {
        let m = self.mean();
        let v = self.var();
        [self.w, m, v]
    }

    /// Computes 1D summary `[weight, mean, std]` (actual standard deviation `σ`, Paper Table I).
    #[inline]
    fn allstats_1d_std(&mut self) -> [f64; 3] {
        let m = self.mean();
        let s = self.var_stable().sqrt();
        [self.w, m, s]
    }
}

/// Damped incremental 2D covariance tracker between two streams (`incStat_cov` in `AfterImage.py`).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct IncStatCov {
    /// Arena indices `[idx0, idx1]` into `IncStatDB::stats`.
    stats: [usize; 2],
    /// Most recent mean-centered residuals `[r0, r1]`.
    last_res: [f64; 2],
    /// Damped sum of residual products (CF₃).
    cf3: f64,
    /// Damped weight (`w3`).
    w3: f64,
    /// Timestamp of most recent CF₃ update/decay.
    last_timestamp_cf3: f64,
}

impl IncStatCov {
    #[inline]
    fn new(s0: usize, s1: usize, init_time: f64) -> Self {
        Self {
            stats: [s0, s1],
            last_res: [0.0, 0.0],
            cf3: 0.0,
            w3: 1e-20,
            last_timestamp_cf3: init_time,
        }
    }

    #[inline]
    fn process_decay(&mut self, t: f64, res_idx: usize, lambda: f64) {
        let time_diff = t - self.last_timestamp_cf3;
        if time_diff > 0.0 {
            let factor = 2.0_f64.powf(-lambda * time_diff);
            if factor == 0.0 {
                self.cf3 = 0.0;
                self.w3 = 0.0;
                self.last_res[res_idx] = 0.0;
            } else {
                self.cf3 *= factor;
                self.w3 *= factor;
                self.last_res[res_idx] *= factor;
            }
            self.last_timestamp_cf3 = t;
        }
    }

    /// Approximated damped covariance `CF3 / w3`.
    #[inline]
    fn cov(&self) -> f64 {
        if self.w3 == 0.0 {
            0.0
        } else {
            let c = self.cf3 / self.w3;
            if c.is_finite() {
                c
            } else {
                0.0
            }
        }
    }
}

const INLINE_LAMBDAS: usize = 5;

/// Inline per-key map from `lambda.to_bits()` to arena index in `IncStatDB::stats`.
///
/// Stores up to 5 decay windows (the standard Kitsune configuration) inline without
/// extra heap allocations, eliminating 5× repeated string hashing per packet.
#[derive(Debug, Clone, Default)]
struct LambdaSlots {
    inline: [(u64, usize); INLINE_LAMBDAS],
    inline_len: u8,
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
    mode: AfterImageMode,
    cutoff_weight: Option<f64>,
    evict_on_full: bool,
    #[cfg_attr(feature = "serde", serde(skip))]
    total_entries: usize,
    #[cfg_attr(feature = "serde", serde(skip))]
    live_covs: usize,
    #[cfg_attr(feature = "serde", serde(skip))]
    by_key: FxHashMap<Box<str>, LambdaSlots>,
    stats: Vec<Option<IncStat>>,
    #[cfg_attr(feature = "serde", serde(skip))]
    free_stats: Vec<usize>,
    covs: Vec<Option<IncStatCov>>,
    #[cfg_attr(feature = "serde", serde(skip))]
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

    fn new_unchecked(limit: usize, default_lambda: Option<f64>) -> Self {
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

    /// Configures automatic eviction when the table reaches `limit`:
    /// - `cutoff_weight`: if `Some(w)`, decays and removes expired entries (`weight <= w`) on full.
    /// - `evict_on_full`: if `true` and still at `limit` after cleanup, evicts the lowest-weight
    ///   entry (exact sweep on small tables `<= 256` slots; `O(1)` clock-sampled on larger tables).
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

    /// Returns `true` if automatic lowest-weight eviction on capacity full is enabled.
    #[cfg(all(any(feature = "cli", feature = "python"), feature = "serde"))]
    #[inline]
    pub(crate) fn evict_on_full(&self) -> bool {
        self.evict_on_full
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
    fn resolve_valid_lambda(&self, lambda: f64) -> Result<f64> {
        let lam = self.resolve_lambda(lambda);
        if !lam.is_finite() || lam <= 0.0 {
            return Err(KitsuneError::InvalidParameter(format!(
                "AfterImage decay factor lambda must be a positive finite number, got {lam}"
            )));
        }
        Ok(lam)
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
    /// evicts the lowest-weight live entry if still above `target_max`.
    fn ensure_capacity_exact(
        &mut self,
        cur_time: f64,
        protected: Option<usize>,
        target_max: usize,
    ) {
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

        if self.total_entries > target_max {
            if let Some(idx) = best_idx {
                self.remove_stat_at(idx);
            }
        }
    }

    /// Bounded O(1) clock-sampled eviction for large tables (`stats.len() > 256`) under flood:
    /// inspects up to `SAMPLE_LIVE` live slots starting from `evict_cursor`, removes any
    /// expired entries encountered, and if still above `target_max` evicts the lowest-weight sampled slot.
    fn evict_clock_sampled(&mut self, cur_time: f64, protected: Option<usize>, target_max: usize) {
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

        if self.total_entries > target_max {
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

    /// If `evict_on_full` is enabled and `total_entries > limit` (e.g., after shrinking
    /// capacity or applying `--max-entries` to a restored snapshot), evicts expired /
    /// lowest-weight entries until `total_entries <= limit`.
    pub(crate) fn enforce_limit_if_evicting(&mut self) {
        if !self.evict_on_full || self.total_entries <= self.limit {
            return;
        }
        let max_ts = self
            .stats
            .iter()
            .flatten()
            .map(|s| s.last_timestamp)
            .fold(f64::NEG_INFINITY, f64::max);
        if !max_ts.is_finite() {
            return;
        }
        while self.total_entries > self.limit {
            let before = self.total_entries;
            if self.stats.len() <= 256 {
                self.ensure_capacity_exact(max_ts, None, self.limit);
            } else {
                self.evict_clock_sampled(max_ts, None, self.limit);
            }
            if self.total_entries >= before {
                break;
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
        if self.limit > 0 && (self.evict_on_full || self.cutoff_weight.is_some()) {
            let target_max = self.limit - 1;
            loop {
                let before = self.total_entries;
                if self.stats.len() <= 256 {
                    self.ensure_capacity_exact(cur_time, protected, target_max);
                } else if self.evict_on_full {
                    // O(1) bounded clock-sampled cleanup + eviction prevents CPU-DoS under IP floods
                    self.evict_clock_sampled(cur_time, protected, target_max);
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
            key: format!("{id}_{lambda}"),
            limit: self.limit,
        })
    }

    fn register_with_protected(
        &mut self,
        id: &str,
        lambda: f64,
        init_time: f64,
        is_type_diff: bool,
        protected: Option<usize>,
    ) -> Result<usize> {
        debug_assert!(init_time.is_finite());
        debug_assert!(lambda.is_finite() && lambda > 0.0);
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
    fn validate(&self) -> Result<()> {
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
                if !stat.cf1.is_finite()
                    || !stat.cf2.is_finite()
                    || !stat.last_timestamp.is_finite()
                {
                    return Err(KitsuneError::InvalidParameter(format!(
                        "IncStatDB deserialized stat[{idx}] has non-finite accumulator or timestamp"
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
                if !cov.cf3.is_finite()
                    || !cov.last_res[0].is_finite()
                    || !cov.last_res[1].is_finite()
                    || !cov.last_timestamp_cf3.is_finite()
                {
                    return Err(KitsuneError::InvalidParameter(format!(
                        "IncStatDB deserialized cov[{ci}] has non-finite covariance state"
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

        // Decay residuals (Paper decays the other stream's stored residual; Compat matches AfterImage.py)
        let lambda = self.stat(src_stat_idx).lambda;
        let res_idx = if self.mode == AfterImageMode::Paper {
            1 - inc
        } else {
            inc
        };
        self.cov_mut(cov_idx).process_decay(t, res_idx, lambda);

        // Compute and update residual product
        let mean = self.stat_mut(src_stat_idx).mean();
        let res = (v - mean).clamp(-f64::MAX, f64::MAX);
        let resid = res * self.cov(cov_idx).last_res[1 - inc];
        let cov = self.cov_mut(cov_idx);
        cov.cf3 = (cov.cf3 + resid).clamp(-f64::MAX, f64::MAX);
        cov.w3 += 1.0;
        cov.last_res[inc] = res;
    }

    #[inline]
    fn insert_and_update_covs(&mut self, idx: usize, v: f64, t: f64) {
        let v_eff = self.stat_mut(idx).insert_local(v, t);
        let n_covs = self.stat(idx).covs.len();
        for i in 0..n_covs {
            let cov_idx = self.stat(idx).covs[i];
            self.update_cov_by_index(cov_idx, idx, v_eff, t);
        }
    }

    #[inline]
    fn pair_vars(&mut self, pair: [usize; 2]) -> (f64, f64) {
        match self.mode {
            AfterImageMode::Compat => (self.stat_mut(pair[0]).var(), self.stat_mut(pair[1]).var()),
            AfterImageMode::Paper => (
                self.stat_mut(pair[0]).var_stable(),
                self.stat_mut(pair[1]).var_stable(),
            ),
        }
    }

    #[inline]
    fn cov_stats1_from_vars(&self, cov_idx: usize, v0: f64, v1: f64) -> [f64; 2] {
        let s0_std = v0.sqrt();
        let s1_std = v1.sqrt();
        let ss = s0_std * s1_std;
        match self.mode {
            AfterImageMode::Compat => {
                let cov_val = self.cov(cov_idx).cov();
                let pcc = if ss != 0.0 {
                    let raw = cov_val / ss;
                    if raw.is_finite() {
                        raw
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                [cov_val, pcc]
            }
            AfterImageMode::Paper => {
                if ss > 1e-15 {
                    // Paper Table I: Cov = SR_ij / (w_i + w_j)
                    let pair = self.cov(cov_idx).stats;
                    let w_sum = self.stat(pair[0]).w + self.stat(pair[1]).w;
                    let cf3 = self.cov(cov_idx).cf3;
                    let cov_val = if w_sum > 0.0 {
                        let c = cf3 / w_sum;
                        if c.is_finite() {
                            c
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    };
                    let raw = cov_val / ss;
                    let pcc = if raw.is_nan() {
                        0.0
                    } else {
                        raw.clamp(-1.0, 1.0)
                    };
                    [cov_val, pcc]
                } else {
                    [0.0, 0.0]
                }
            }
        }
    }

    #[inline]
    fn cov_stats1(&mut self, cov_idx: usize) -> [f64; 2] {
        let pair = self.cov(cov_idx).stats;
        let (v0, v1) = self.pair_vars(pair);
        self.cov_stats1_from_vars(cov_idx, v0, v1)
    }

    #[inline]
    fn cov_stats2(&mut self, cov_idx: usize) -> [f64; 4] {
        let pair = self.cov(cov_idx).stats;
        // Radius: sqrt(var0^2 + var1^2) (Paper Table I & AfterImage.py line 89-92)
        let (v0, v1) = self.pair_vars(pair);
        let raw_rad = (v0 * v0 + v1 * v1).sqrt();
        let radius = if raw_rad.is_finite() {
            raw_rad
        } else {
            v0.hypot(v1)
        };

        // Magnitude: sqrt(mean0^2 + mean1^2)
        let m0 = self.stat_mut(pair[0]).mean();
        let m1 = self.stat_mut(pair[1]).mean();
        let raw_mag = (m0 * m0 + m1 * m1).sqrt();
        let magnitude = if raw_mag.is_finite() {
            raw_mag
        } else {
            m0.hypot(m1)
        };

        let [cov_val, pcc] = self.cov_stats1_from_vars(cov_idx, v0, v1);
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
        if !t.is_finite() || !v.is_finite() {
            return Err(KitsuneError::InvalidParameter(format!(
                "AfterImage observation must be finite, got t={t}, v={v}"
            )));
        }
        let lam = self.resolve_valid_lambda(lambda)?;
        let idx = self.register_with_protected(id, lam, t, is_type_diff, None)?;
        self.insert_and_update_covs(idx, v, t);
        Ok(self.pull_1d_stats(idx))
    }

    #[inline]
    fn update_get_1d2d_by_indices(&mut self, idx1: usize, idx2: usize, t: f64, v: f64) -> [f64; 7] {
        let (s1, cov_idx) = if self.mode == AfterImageMode::Paper {
            // Single clean update without Kitsune-py's double update_cov quirk
            let cov_idx = self.get_or_create_cov_for_indices(idx1, idx2, t);
            let v_eff = self.stat_mut(idx1).insert_local(v, t);
            self.update_cov_by_index(cov_idx, idx1, v_eff, t);
            (self.stat_mut(idx1).allstats_1d_std(), cov_idx)
        } else {
            // Exact Compat semantics (1D update incl. existing covs, then 2D update)
            self.insert_and_update_covs(idx1, v, t);
            let s1 = self.stat_mut(idx1).allstats_1d();
            let cov_idx = self.get_or_create_cov_for_indices(idx1, idx2, t);
            self.update_cov_by_index(cov_idx, idx1, v, t);
            (s1, cov_idx)
        };
        let s2 = self.cov_stats2(cov_idx);
        [s1[0], s1[1], s1[2], s2[0], s2[1], s2[2], s2[3]]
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
        let lam = self.resolve_valid_lambda(lambda)?;
        let idx1 = self.register_with_protected(id1, lam, t1, false, None)?;
        let idx2 = self.register_with_protected(id2, lam, t1, false, Some(idx1))?;
        Ok(self.update_get_1d2d_by_indices(idx1, idx2, t1, v1))
    }

    /// Updates 1D stats for `id` across all `lambdas` in a **single hash lookup** on warm keys,
    /// writing `3 * lambdas.len()` values into `out`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn update_get_1d_stats_multi(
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
                    self.insert_and_update_covs(idx, v, t);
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
    fn update_get_1d2d_stats_multi(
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
                for i in 0..n {
                    let s = self.update_get_1d2d_by_indices(idxs1[i], idxs2[i], t, v);
                    let base = i * 7;
                    out[base..base + 7].copy_from_slice(&s);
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

    /// Pulls current `[weight, mean, var_or_std]` for `id` without inserting a new observation,
    /// or `[f64::NAN; 3]` if the stream is not currently tracked.
    pub fn get_1d_stats(&mut self, id: &str, lambda: f64) -> [f64; 3] {
        let lambda = self.resolve_lambda(lambda);
        match self.lookup_index(id, lambda) {
            Some(idx) => self.pull_1d_stats(idx),
            None => [f64::NAN; 3],
        }
    }

    /// Pulls current `[cov, pcc]` between `id1` and `id2` without inserting a new observation,
    /// or `[f64::NAN; 2]` if either stream or their covariance link is not currently tracked.
    pub fn get_2d_stats(&mut self, id1: &str, id2: &str, lambda: f64) -> [f64; 2] {
        let lambda = self.resolve_lambda(lambda);
        let (Some(idx1), Some(idx2)) = (
            self.lookup_index(id1, lambda),
            self.lookup_index(id2, lambda),
        ) else {
            return [f64::NAN; 2];
        };
        let found = self.stat(idx1).covs.iter().copied().find(|&c| {
            let pair = self.cov(c).stats;
            if self.mode == AfterImageMode::Paper && idx1 == idx2 {
                pair == [idx1, idx1]
            } else {
                pair[0] == idx2 || pair[1] == idx2
            }
        });
        match found {
            Some(cov_idx) => self.cov_stats1(cov_idx),
            None => [f64::NAN; 2],
        }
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
            stats: Vec<Option<IncStat>>,
            covs: Vec<Option<IncStatCov>>,
        }
        let raw = RawIncStatDB::deserialize(deserializer)?;
        let mut by_key: FxHashMap<Box<str>, LambdaSlots> = FxHashMap::default();
        let mut free_stats = Vec::new();
        let mut total_entries = 0usize;
        for (idx, slot) in raw.stats.iter().enumerate() {
            if let Some(stat) = slot {
                let bits = stat.lambda.to_bits();
                let slots = by_key.entry(stat.id.clone()).or_default();
                if slots.get(bits).is_some() {
                    return Err(serde::de::Error::custom(format!(
                        "IncStatDB deserialized duplicate entry for key '{}' and lambda {}",
                        stat.id, stat.lambda
                    )));
                }
                slots.insert(bits, idx);
                total_entries += 1;
            } else {
                free_stats.push(idx);
            }
        }
        let mut free_covs = Vec::new();
        let mut live_covs = 0usize;
        for (ci, slot) in raw.covs.iter().enumerate() {
            if slot.is_some() {
                live_covs += 1;
            } else {
                free_covs.push(ci);
            }
        }
        let db = Self {
            limit: raw.limit,
            default_lambda: raw.default_lambda,
            mode: raw.mode,
            cutoff_weight: raw.cutoff_weight,
            evict_on_full: raw.evict_on_full,
            total_entries,
            live_covs,
            by_key,
            stats: raw.stats,
            free_stats,
            covs: raw.covs,
            free_covs,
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
    fn compat_cov_and_pcc_guard_against_non_finite_overflow() {
        let mut db = IncStatDB::new(16, None).unwrap();
        let idx0 = db
            .register_with_protected("a", 1.0, 0.0, false, None)
            .unwrap();
        let idx1 = db
            .register_with_protected("b", 1.0, 0.0, false, Some(idx0))
            .unwrap();
        let cov_idx = db.get_or_create_cov_for_indices(idx0, idx1, 0.0);
        db.cov_mut(cov_idx).cf3 = 1e100;
        db.cov_mut(cov_idx).w3 = 1.0;

        // Degenerate subnormal variance where cov / (std0 * std1) overflows f64 -> guarded to 0.0
        let [cov_val, pcc] = db.cov_stats1_from_vars(cov_idx, 1e-250, 1e-250);
        assert!(cov_val.is_finite());
        assert_eq!(pcc, 0.0);

        // Overflowing cov = cf3 / w3 -> guarded to 0.0
        db.cov_mut(cov_idx).cf3 = f64::MAX;
        db.cov_mut(cov_idx).w3 = 1e-10;
        assert_eq!(db.cov(cov_idx).cov(), 0.0);
    }

    #[test]
    fn paper_mode_zeroes_cov_and_pcc_when_ss_at_or_below_threshold() {
        let mut db = IncStatDB::new(16, None).unwrap();
        db.set_mode(AfterImageMode::Paper);
        let idx0 = db
            .register_with_protected("a", 1.0, 0.0, false, None)
            .unwrap();
        let idx1 = db
            .register_with_protected("b", 1.0, 0.0, false, Some(idx0))
            .unwrap();
        let cov_idx = db.get_or_create_cov_for_indices(idx0, idx1, 0.0);
        db.stat_mut(idx0).w = 2.0;
        db.stat_mut(idx1).w = 2.0;
        db.cov_mut(cov_idx).cf3 = 2.0;

        // Zero variance on either side -> both cov_val and pcc are 0.0
        assert_eq!(db.cov_stats1_from_vars(cov_idx, 0.0, 100.0), [0.0, 0.0]);
        assert_eq!(db.cov_stats1_from_vars(cov_idx, 100.0, 0.0), [0.0, 0.0]);

        // Near-zero std product (ss <= 1e-15) -> both cov_val and pcc are 0.0
        assert_eq!(db.cov_stats1_from_vars(cov_idx, 1e-20, 1e-20), [0.0, 0.0]);
        assert_eq!(db.cov_stats1_from_vars(cov_idx, 1e-15, 1e-15), [0.0, 0.0]);

        // Above threshold -> retains Paper cov = cf3 / (w0 + w1) and clamped pcc
        let [cov_val, pcc] = db.cov_stats1_from_vars(cov_idx, 1.0, 1.0);
        assert_eq!(cov_val, 0.5);
        assert_eq!(pcc, 0.5);

        // End-to-end constant streams in Paper mode emit [0.0, 0.0] despite initial w=1e-20 noise
        let mut const_db = IncStatDB::new(16, None).unwrap();
        const_db.set_mode(AfterImageMode::Paper);
        for i in 0..10 {
            let t = i as f64 * 0.1;
            let s_ab = const_db
                .update_get_1d2d_stats("a", "b", t, 60.0, 1.0)
                .unwrap();
            let s_ba = const_db
                .update_get_1d2d_stats("b", "a", t + 0.05, 60.0, 1.0)
                .unwrap();
            assert_eq!([s_ab[5], s_ab[6]], [0.0, 0.0]);
            assert_eq!([s_ba[5], s_ba[6]], [0.0, 0.0]);
        }
        assert_eq!(const_db.get_2d_stats("a", "b", 1.0), [0.0, 0.0]);

        // Compat mode keeps legacy cov = cf3 / w3 when ss == 0.0 for Kitsune-py parity
        db.set_mode(AfterImageMode::Compat);
        db.cov_mut(cov_idx).w3 = 4.0;
        let [compat_cov, compat_pcc] = db.cov_stats1_from_vars(cov_idx, 0.0, 100.0);
        assert_eq!(compat_cov, 0.5);
        assert_eq!(compat_pcc, 0.0);
    }
}
