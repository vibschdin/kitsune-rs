//! Network channel statistics manager ([`NetStat`]) for AfterImage feature extraction.

use crate::after_image::{AfterImageMode, IncStatDB};
use crate::error::{KitsuneError, Result};

/// Default AfterImage temporal decay factors (`[5.0, 3.0, 1.0, 0.1, 0.01]`),
/// capturing traffic behavior across time windows from ~100ms to ~1 minute.
pub const DEFAULT_LAMBDAS: [f64; 5] = [5.0, 3.0, 1.0, 0.1, 0.01];

/// Network channel statistics manager (`netStat` in `netStat.py`).
///
/// Tracks damped incremental statistics across `lambdas.len()` time windows:
/// - In [`AfterImageMode::Compat`] (**100 features** for 5 λ):
///   1. **MI (`3 * L`)**: Source MAC-IP relationship bandwidth (`srcMAC + srcIP`)
///   2. **HH (`7 * L`)**: Host-to-Host 1D + 2D bandwidth & correlation (`srcIP` <-> `dstIP`)
///   3. **HH_jit (`3 * L`)**: Host-to-Host inter-packet arrival jitter (`srcIP + dstIP`)
///   4. **HpHp (`7 * L`)**: Socket-to-Socket (or MAC-to-MAC for ARP) 1D + 2D traffic
/// - In [`AfterImageMode::Paper`] (**115 features** for 5 λ, matching NDSS'18 Table II):
///   1. **MI (`3 * L`)**: Source MAC-IP 1D `[weight, mean, std]`
///   2. **H (`3 * L`)**: Source IP 1D `[weight, mean, std]`
///   3. **HH (`7 * L`)**: Directional Host-to-Host 1D + 2D (`srcIP->dstIP` <-> `dstIP->srcIP`)
///   4. **HH_jit (`3 * L`)**: Host-to-Host jitter 1D `[weight, mean, std]`
///   5. **HpHp (`7 * L`)**: Directional TCP/UDP socket 1D + 2D (zeroed on non-TCP/UDP traffic)
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct NetStat {
    lambdas: Vec<f64>,
    #[cfg_attr(feature = "serde", serde(skip))]
    lambda_bits: Vec<u64>,
    #[cfg_attr(feature = "serde", serde(default))]
    mode: AfterImageMode,
    host_limit: usize,
    session_limit: usize,
    mac_host_limit: usize,
    #[cfg_attr(feature = "serde", serde(default))]
    max_entries: Option<usize>,
    #[cfg_attr(feature = "serde", serde(default))]
    cleanup_interval: Option<usize>,
    #[cfg_attr(feature = "serde", serde(default = "default_cutoff_weight"))]
    cutoff_weight: f64,
    #[cfg_attr(feature = "serde", serde(default))]
    evict_on_full: bool,
    #[cfg_attr(feature = "serde", serde(default))]
    packets_seen: usize,
    ht_jit: IncStatDB,
    ht_mi: IncStatDB,
    #[cfg_attr(feature = "serde", serde(default))]
    ht_src: IncStatDB,
    ht_h: IncStatDB,
    ht_hp: IncStatDB,
    #[cfg_attr(feature = "serde", serde(skip))]
    key_buf1: String,
    #[cfg_attr(feature = "serde", serde(skip))]
    key_buf2: String,
}

#[cfg(feature = "serde")]
#[inline]
fn default_cutoff_weight() -> f64 {
    1e-3
}

impl Default for NetStat {
    fn default() -> Self {
        // Matches FeatureExtractor.py defaults (maxHost = 100_000_000_000, maxSess = 100_000_000_000)
        Self::with_feature_extractor_defaults()
    }
}

impl NetStat {
    /// Creates a `NetStat` instance with custom `lambdas`, `host_limit`, and `host_simplex_limit`,
    /// validating that every custom decay factor λ is finite and strictly positive.
    ///
    /// Uses saturating arithmetic on limits so large limits (such as `100_000_000_000` in
    /// `FeatureExtractor.py`) never overflow `usize`.
    pub fn new(
        lambdas: Option<Vec<f64>>,
        host_limit: usize,
        host_simplex_limit: usize,
    ) -> Result<Self> {
        if let Some(ref v) = lambdas {
            for &lam in v {
                if !lam.is_finite() || lam <= 0.0 {
                    return Err(KitsuneError::InvalidParameter(format!(
                        "AfterImage decay factor lambda must be a positive finite number, got {lam}"
                    )));
                }
            }
        }
        Ok(Self::new_unchecked(lambdas, host_limit, host_simplex_limit))
    }

    fn new_unchecked(
        lambdas: Option<Vec<f64>>,
        host_limit: usize,
        host_simplex_limit: usize,
    ) -> Self {
        let lambdas = match lambdas {
            Some(v) if !v.is_empty() => v,
            _ => DEFAULT_LAMBDAS.to_vec(),
        };
        let lambda_bits = lambdas.iter().map(|l| l.to_bits()).collect();
        let jit_limit = host_limit.saturating_mul(host_limit);
        let session_limit = host_simplex_limit
            .saturating_mul(host_limit)
            .saturating_mul(host_limit);
        let mac_host_limit = host_limit.saturating_mul(10);

        Self {
            lambdas,
            lambda_bits,
            mode: AfterImageMode::Compat,
            host_limit,
            session_limit,
            mac_host_limit,
            max_entries: None,
            cleanup_interval: None,
            cutoff_weight: 1e-3,
            evict_on_full: false,
            packets_seen: 0,
            ht_jit: IncStatDB::new_unchecked(jit_limit, None),
            ht_mi: IncStatDB::new_unchecked(mac_host_limit, None),
            ht_src: IncStatDB::new_unchecked(host_limit, None),
            ht_h: IncStatDB::new_unchecked(host_limit, None),
            ht_hp: IncStatDB::new_unchecked(session_limit, None),
            key_buf1: String::with_capacity(96),
            key_buf2: String::with_capacity(96),
        }
    }

    /// Creates a `NetStat` configured identically to `FeatureExtractor.py`.
    pub fn with_feature_extractor_defaults() -> Self {
        let max_limit = usize::MAX / 2;
        Self::new_unchecked(None, max_limit, max_limit)
    }

    /// Returns the active [`AfterImageMode`].
    #[inline]
    pub fn mode(&self) -> AfterImageMode {
        self.mode
    }

    /// Sets the [`AfterImageMode`] across all underlying [`IncStatDB`] hash tables.
    ///
    /// In [`AfterImageMode::Paper`], `HH` tracks directed host pairs (`srcIP->dstIP`)
    /// rather than per-host streams, so its capacity scales to `host_limit * host_limit`
    /// (matching `HH_jit`), unless a hard global [`max_entries`](Self::set_max_entries)
    /// budget is active.
    pub fn set_mode(&mut self, mode: AfterImageMode) {
        self.mode = mode;
        if let Some(budget) = self.max_entries {
            self.apply_max_entries(budget);
        } else {
            let hh_limit = match mode {
                AfterImageMode::Paper => self.host_limit.saturating_mul(self.host_limit),
                AfterImageMode::Compat => self.host_limit,
            };
            self.ht_h.set_limit(hh_limit);
        }
        self.ht_jit.set_mode(mode);
        self.ht_mi.set_mode(mode);
        self.ht_src.set_mode(mode);
        self.ht_h.set_mode(mode);
        self.ht_hp.set_mode(mode);
    }

    /// Builder-style helper to select [`AfterImageMode`].
    pub fn with_mode(mut self, mode: AfterImageMode) -> Self {
        self.set_mode(mode);
        self
    }

    /// Directly configures per-table capacity limits for `MI`, `H` (src), `HH`, `HH_jit`, and `HpHp`.
    ///
    /// Unlike `host_limit` (which squares for `HH_jit`/`HH` and multiplies by `host_simplex_limit`
    /// for `HpHp`), this sets exact upper bounds on each underlying [`IncStatDB`].
    pub(crate) fn set_table_limits(
        &mut self,
        mi_limit: usize,
        src_limit: usize,
        hh_limit: usize,
        jit_limit: usize,
        hp_limit: usize,
    ) {
        self.max_entries = None;
        self.host_limit = src_limit;
        self.mac_host_limit = mi_limit;
        self.session_limit = hp_limit;
        self.ht_mi.set_limit(mi_limit);
        self.ht_src.set_limit(src_limit);
        self.ht_h.set_limit(hh_limit);
        self.ht_jit.set_limit(jit_limit);
        self.ht_hp.set_limit(hp_limit);
    }

    /// Sets a strict global entry budget across all AfterImage sub-tables (NDSS'18 Section VI).
    ///
    /// When `Some(budget)` is configured (must be `>= 7`, reserving at least 1 slot per 1D table
    /// and 2 slots per 2D covariance table `HH`/`HpHp`), capacity is partitioned across the
    /// active sub-tables so that [`total_entries`](Self::total_entries) is guaranteed never to
    /// exceed `budget` even under random-IP / random-port flood attacks.
    /// Passing `None` restores the `host_limit` / `host_simplex_limit`-derived limits.
    pub fn set_max_entries(&mut self, max_entries: Option<usize>) -> Result<()> {
        if let Some(budget) = max_entries {
            if budget < 7 {
                return Err(KitsuneError::InvalidParameter(format!(
                    "max_entries must be at least 7 (1 per 1D table, 2 per 2D table), got {budget}"
                )));
            }
            self.max_entries = Some(budget);
            self.apply_max_entries(budget);
        } else {
            self.max_entries = None;
            let jit_limit = self.host_limit.saturating_mul(self.host_limit);
            let hh_limit = match self.mode {
                AfterImageMode::Paper => jit_limit,
                AfterImageMode::Compat => self.host_limit,
            };
            self.ht_mi.set_limit(self.mac_host_limit);
            self.ht_src.set_limit(self.host_limit);
            self.ht_h.set_limit(hh_limit);
            self.ht_jit.set_limit(jit_limit);
            self.ht_hp.set_limit(self.session_limit);
        }
        Ok(())
    }

    /// Builder-style helper for [`set_max_entries`](Self::set_max_entries).
    pub fn with_max_entries(mut self, max_entries: usize) -> Result<Self> {
        self.set_max_entries(Some(max_entries))?;
        Ok(self)
    }

    /// Configured global entry cap across all sub-tables, if any.
    #[inline]
    pub fn max_entries(&self) -> Option<usize> {
        self.max_entries
    }

    fn apply_max_entries(&mut self, budget: usize) {
        let pct = |p: u128| ((budget as u128 * p) / 100) as usize;
        match self.mode {
            AfterImageMode::Paper => {
                // 5 active tables: MI (15%), H (10%), HH (25%), HH_jit (15%), HpHp (35%)
                // 2D covariance tables (HH, HpHp) require at least 2 slots each.
                let mins = [1usize, 1, 2, 1, 2];
                let mut caps = [
                    pct(15).max(mins[0]),
                    pct(10).max(mins[1]),
                    pct(25).max(mins[2]),
                    pct(15).max(mins[3]),
                    0usize,
                ];
                let used: usize = caps[..4].iter().sum();
                if used + mins[4] <= budget {
                    caps[4] = budget - used;
                } else {
                    caps[4] = mins[4];
                    let mut excess = used + mins[4] - budget;
                    for i in 0..4 {
                        if excess == 0 {
                            break;
                        }
                        let take = (caps[i] - mins[i]).min(excess);
                        caps[i] -= take;
                        excess -= take;
                    }
                }
                self.ht_mi.set_limit(caps[0]);
                self.ht_src.set_limit(caps[1]);
                self.ht_h.set_limit(caps[2]);
                self.ht_jit.set_limit(caps[3]);
                self.ht_hp.set_limit(caps[4]);
            }
            AfterImageMode::Compat => {
                // 4 active tables: MI (15%), HH (25%), HH_jit (20%), HpHp (40%); H unused
                // 2D covariance tables (HH, HpHp) require at least 2 slots each.
                let mins = [1usize, 2, 1, 2];
                let mut caps = [
                    pct(15).max(mins[0]),
                    pct(25).max(mins[1]),
                    pct(20).max(mins[2]),
                    0usize,
                ];
                let used: usize = caps[..3].iter().sum();
                if used + mins[3] <= budget {
                    caps[3] = budget - used;
                } else {
                    caps[3] = mins[3];
                    let mut excess = used + mins[3] - budget;
                    for i in 0..3 {
                        if excess == 0 {
                            break;
                        }
                        let take = (caps[i] - mins[i]).min(excess);
                        caps[i] -= take;
                        excess -= take;
                    }
                }
                self.ht_mi.set_limit(caps[0]);
                self.ht_src.set_limit(0);
                self.ht_h.set_limit(caps[1]);
                self.ht_jit.set_limit(caps[2]);
                self.ht_hp.set_limit(caps[3]);
            }
        }
    }

    /// Configures periodic decayed-record cleanup and on-full eviction across all tables
    /// (NDSS'18 Section VI DoS-mitigation).
    ///
    /// - `cleanup_interval`: if `Some(n)` (`n > 0`), runs [`clean_old_records`](Self::clean_old_records)
    ///   every `n` packets.
    /// - `cutoff_weight`: records whose decayed weight falls to `<= cutoff_weight` are deleted.
    /// - `evict_on_full`: when `true`, hitting a table's capacity limit triggers cleanup and
    ///   (if still full) evicts the lowest-weight entry instead of returning [`KitsuneError::CapacityExceeded`].
    pub fn set_eviction(
        &mut self,
        cleanup_interval: Option<usize>,
        cutoff_weight: f64,
        evict_on_full: bool,
    ) -> Result<()> {
        if let Some(0) = cleanup_interval {
            return Err(KitsuneError::InvalidParameter(
                "cleanup_interval must be greater than 0 when specified".into(),
            ));
        }
        if !cutoff_weight.is_finite() || cutoff_weight < 0.0 {
            return Err(KitsuneError::InvalidParameter(format!(
                "cutoff_weight must be finite and non-negative, got {cutoff_weight}"
            )));
        }
        self.cleanup_interval = cleanup_interval;
        self.cutoff_weight = cutoff_weight;
        self.evict_on_full = evict_on_full;

        let cw = if evict_on_full || cleanup_interval.is_some() {
            Some(cutoff_weight)
        } else {
            None
        };
        self.ht_jit.set_eviction_policy(cw, evict_on_full)?;
        self.ht_mi.set_eviction_policy(cw, evict_on_full)?;
        self.ht_src.set_eviction_policy(cw, evict_on_full)?;
        self.ht_h.set_eviction_policy(cw, evict_on_full)?;
        self.ht_hp.set_eviction_policy(cw, evict_on_full)?;
        Ok(())
    }

    /// Builder-style helper for [`set_eviction`](Self::set_eviction).
    pub fn with_eviction(
        mut self,
        cleanup_interval: Option<usize>,
        cutoff_weight: f64,
        evict_on_full: bool,
    ) -> Result<Self> {
        self.set_eviction(cleanup_interval, cutoff_weight, evict_on_full)?;
        Ok(self)
    }

    /// Decays all tracked channel tables to `cur_time` and removes records with `w <= cutoff_weight`.
    /// Returns the total number of 1D entries evicted across all tables.
    pub fn clean_old_records(&mut self, cutoff_weight: f64, cur_time: f64) -> usize {
        self.ht_mi.clean_old_records(cutoff_weight, cur_time)
            + self.ht_src.clean_old_records(cutoff_weight, cur_time)
            + self.ht_h.clean_old_records(cutoff_weight, cur_time)
            + self.ht_jit.clean_old_records(cutoff_weight, cur_time)
            + self.ht_hp.clean_old_records(cutoff_weight, cur_time)
    }

    /// Total number of live 1D channel entries across all internal AfterImage hash tables.
    #[inline]
    pub fn total_entries(&self) -> usize {
        self.ht_mi.len()
            + self.ht_src.len()
            + self.ht_h.len()
            + self.ht_jit.len()
            + self.ht_hp.len()
    }

    /// Decay factors (λ values) tracked by this instance.
    #[inline]
    pub fn lambdas(&self) -> &[f64] {
        &self.lambdas
    }

    /// Number of features extracted per packet (`100` in `Compat`, `115` in `Paper` for 5 λ).
    #[inline]
    pub fn num_features(&self) -> usize {
        self.mode.features_per_lambda() * self.lambdas.len()
    }

    /// Configured host table capacity.
    #[inline]
    pub fn host_limit(&self) -> usize {
        self.host_limit
    }

    /// Active capacity of the Host-to-Host (`HH`) table (`host_limit` in `Compat`,
    /// `host_limit.saturating_mul(host_limit)` in `Paper`, or the configured budget when
    /// `max_entries` is active).
    #[inline]
    pub fn channel_limit(&self) -> usize {
        self.ht_h.limit()
    }

    /// Configured session table capacity.
    #[inline]
    pub fn session_limit(&self) -> usize {
        self.session_limit
    }

    /// Configured MAC-IP table capacity.
    #[inline]
    pub fn mac_host_limit(&self) -> usize {
        self.mac_host_limit
    }

    /// Updates channel statistics from a decoded [`PacketRecord`](crate::parser::PacketRecord)
    /// and writes the resulting feature vector directly into `out`.
    ///
    /// Preserves exact outer-protocol TCP/UDP socket classification (`rec.has_socket`) so
    /// ICMP error messages quoting inner TCP/UDP headers do not pollute `HpHp` in [`AfterImageMode::Paper`].
    pub fn update_get_stats_record_into(
        &mut self,
        rec: &crate::parser::PacketRecord,
        out: &mut [f64],
    ) -> Result<()> {
        self.update_get_stats_inner(
            rec.ip_type,
            &rec.src_mac,
            &rec.dst_mac,
            &rec.src_ip,
            &rec.src_proto,
            &rec.dst_ip,
            &rec.dst_proto,
            rec.frame_len as f64,
            rec.timestamp,
            Some(rec.has_socket),
            out,
        )
    }

    /// Updates channel statistics for a single packet and writes the resulting feature vector
    /// directly into `out` (`out.len()` must equal `self.num_features()`).
    ///
    /// Performs **zero heap allocations** on existing streams.
    #[allow(clippy::too_many_arguments)]
    pub fn update_get_stats_into(
        &mut self,
        ip_type: Option<u8>,
        src_mac: &str,
        dst_mac: &str,
        src_ip: &str,
        src_protocol: &str,
        dst_ip: &str,
        dst_protocol: &str,
        datagram_size: f64,
        timestamp: f64,
        out: &mut [f64],
    ) -> Result<()> {
        self.update_get_stats_inner(
            ip_type,
            src_mac,
            dst_mac,
            src_ip,
            src_protocol,
            dst_ip,
            dst_protocol,
            datagram_size,
            timestamp,
            None,
            out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn update_get_stats_inner(
        &mut self,
        _ip_type: Option<u8>,
        src_mac: &str,
        dst_mac: &str,
        src_ip: &str,
        src_protocol: &str,
        dst_ip: &str,
        dst_protocol: &str,
        datagram_size: f64,
        timestamp: f64,
        explicit_has_socket: Option<bool>,
        out: &mut [f64],
    ) -> Result<()> {
        let l_len = self.lambdas.len();
        if self.lambda_bits.len() != l_len {
            self.lambda_bits = self.lambdas.iter().map(|l| l.to_bits()).collect();
        }
        let expected = self.num_features();
        if out.len() != expected {
            return Err(KitsuneError::InvalidParameter(format!(
                "NetStat expected output slice of length {expected}, got {}",
                out.len()
            )));
        }
        if !datagram_size.is_finite() || !timestamp.is_finite() {
            return Err(KitsuneError::InvalidParameter(format!(
                "NetStat datagram_size and timestamp must be finite, got size={datagram_size}, ts={timestamp}"
            )));
        }

        self.packets_seen += 1;
        if let Some(interval) = self.cleanup_interval {
            if self.packets_seen % interval == 0 {
                let cw = self.cutoff_weight;
                self.clean_old_records(cw, timestamp);
            }
        }

        if self.mode == AfterImageMode::Paper {
            let has_socket = explicit_has_socket.unwrap_or_else(|| {
                !src_protocol.is_empty()
                    && !dst_protocol.is_empty()
                    && src_protocol != "arp"
                    && src_protocol != "icmp"
            });
            return self.update_get_stats_paper(
                src_mac,
                src_ip,
                src_protocol,
                dst_ip,
                dst_protocol,
                datagram_size,
                timestamp,
                has_socket,
                out,
            );
        }

        let mi_offset = 0;
        let hh_offset = 3 * l_len;
        let jit_offset = 10 * l_len;
        let hphp_offset = 13 * l_len;

        // 1. MAC.IP: srcMAC + srcIP (3 * L) — single hash lookup across all λ
        self.key_buf1.clear();
        self.key_buf1.push_str(src_mac);
        self.key_buf1.push_str(src_ip);
        self.ht_mi.update_get_1d_stats_multi(
            &self.key_buf1,
            timestamp,
            datagram_size,
            &self.lambdas,
            &self.lambda_bits,
            false,
            &mut out[mi_offset..mi_offset + 3 * l_len],
        )?;

        // 2. Host-Host BW: srcIP <-> dstIP (7 * L)
        self.ht_h.update_get_1d2d_stats_multi(
            src_ip,
            dst_ip,
            timestamp,
            datagram_size,
            &self.lambdas,
            &self.lambda_bits,
            &mut out[hh_offset..hh_offset + 7 * l_len],
        )?;

        // 3. Host-Host Jitter: srcIP + dstIP (3 * L, isTypeDiff = true)
        self.key_buf1.clear();
        self.key_buf1.push_str(src_ip);
        self.key_buf1.push_str(dst_ip);
        self.ht_jit.update_get_1d_stats_multi(
            &self.key_buf1,
            timestamp,
            0.0,
            &self.lambdas,
            &self.lambda_bits,
            true,
            &mut out[jit_offset..jit_offset + 3 * l_len],
        )?;

        // 4. HostPort-HostPort BW (or MAC-MAC for ARP): (7 * L)
        if src_protocol == "arp" {
            self.ht_hp.update_get_1d2d_stats_multi(
                src_mac,
                dst_mac,
                timestamp,
                datagram_size,
                &self.lambdas,
                &self.lambda_bits,
                &mut out[hphp_offset..hphp_offset + 7 * l_len],
            )?;
        } else {
            self.key_buf1.clear();
            self.key_buf1.push_str(src_ip);
            self.key_buf1.push_str(src_protocol);

            self.key_buf2.clear();
            self.key_buf2.push_str(dst_ip);
            self.key_buf2.push_str(dst_protocol);

            self.ht_hp.update_get_1d2d_stats_multi(
                &self.key_buf1,
                &self.key_buf2,
                timestamp,
                datagram_size,
                &self.lambdas,
                &self.lambda_bits,
                &mut out[hphp_offset..hphp_offset + 7 * l_len],
            )?;
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn update_get_stats_paper(
        &mut self,
        src_mac: &str,
        src_ip: &str,
        src_protocol: &str,
        dst_ip: &str,
        dst_protocol: &str,
        datagram_size: f64,
        timestamp: f64,
        has_socket: bool,
        out: &mut [f64],
    ) -> Result<()> {
        let l_len = self.lambdas.len();
        let mi_offset = 0;
        let h_offset = 3 * l_len;
        let hh_offset = 6 * l_len;
        let jit_offset = 13 * l_len;
        let hphp_offset = 16 * l_len;

        // 1. MI: SrcMAC-IP (3 * L)
        self.key_buf1.clear();
        self.key_buf1.push_str(src_mac);
        self.key_buf1.push_str(src_ip);
        self.ht_mi.update_get_1d_stats_multi(
            &self.key_buf1,
            timestamp,
            datagram_size,
            &self.lambdas,
            &self.lambda_bits,
            false,
            &mut out[mi_offset..mi_offset + 3 * l_len],
        )?;

        // 2. H: SrcIP outbound (3 * L, Paper Table II)
        self.ht_src.update_get_1d_stats_multi(
            src_ip,
            timestamp,
            datagram_size,
            &self.lambdas,
            &self.lambda_bits,
            false,
            &mut out[h_offset..h_offset + 3 * l_len],
        )?;

        // 3. HH: Directional Channel srcIP->dstIP <-> dstIP->srcIP (7 * L)
        self.key_buf1.clear();
        self.key_buf1.push_str(src_ip);
        self.key_buf1.push_str("->");
        self.key_buf1.push_str(dst_ip);

        self.key_buf2.clear();
        self.key_buf2.push_str(dst_ip);
        self.key_buf2.push_str("->");
        self.key_buf2.push_str(src_ip);

        self.ht_h.update_get_1d2d_stats_multi(
            &self.key_buf1,
            &self.key_buf2,
            timestamp,
            datagram_size,
            &self.lambdas,
            &self.lambda_bits,
            &mut out[hh_offset..hh_offset + 7 * l_len],
        )?;

        // 4. HH_jit: Channel Jitter srcIP->dstIP (3 * L)
        self.ht_jit.update_get_1d_stats_multi(
            &self.key_buf1,
            timestamp,
            0.0,
            &self.lambdas,
            &self.lambda_bits,
            true,
            &mut out[jit_offset..jit_offset + 3 * l_len],
        )?;

        // 5. HpHp: TCP/UDP Socket (7 * L); zeroed on non-TCP/UDP traffic per Paper Section IV-B-2
        if has_socket {
            self.key_buf1.clear();
            self.key_buf1.push_str(src_ip);
            self.key_buf1.push(':');
            self.key_buf1.push_str(src_protocol);
            self.key_buf1.push_str("->");
            self.key_buf1.push_str(dst_ip);
            self.key_buf1.push(':');
            self.key_buf1.push_str(dst_protocol);

            self.key_buf2.clear();
            self.key_buf2.push_str(dst_ip);
            self.key_buf2.push(':');
            self.key_buf2.push_str(dst_protocol);
            self.key_buf2.push_str("->");
            self.key_buf2.push_str(src_ip);
            self.key_buf2.push(':');
            self.key_buf2.push_str(src_protocol);

            self.ht_hp.update_get_1d2d_stats_multi(
                &self.key_buf1,
                &self.key_buf2,
                timestamp,
                datagram_size,
                &self.lambdas,
                &self.lambda_bits,
                &mut out[hphp_offset..hphp_offset + 7 * l_len],
            )?;
        } else {
            out[hphp_offset..hphp_offset + 7 * l_len].fill(0.0);
        }

        Ok(())
    }

    /// Updates channel statistics for a single packet and returns a newly allocated feature vector.
    #[allow(clippy::too_many_arguments)]
    pub fn update_get_stats(
        &mut self,
        ip_type: Option<u8>,
        src_mac: &str,
        dst_mac: &str,
        src_ip: &str,
        src_protocol: &str,
        dst_ip: &str,
        dst_protocol: &str,
        datagram_size: f64,
        timestamp: f64,
    ) -> Result<Vec<f64>> {
        let mut out = vec![0.0; self.num_features()];
        self.update_get_stats_into(
            ip_type,
            src_mac,
            dst_mac,
            src_ip,
            src_protocol,
            dst_ip,
            dst_protocol,
            datagram_size,
            timestamp,
            &mut out,
        )?;
        Ok(out)
    }

    /// Returns the ordered list of feature names (`100` in `Compat`, `115` in `Paper` for 5 λ).
    pub fn get_net_stat_headers(&self) -> Vec<String> {
        let l_len = self.lambdas.len();
        let include_h = self.mode == AfterImageMode::Paper;
        let mut mi_headers = Vec::with_capacity(3 * l_len);
        let mut h_headers = Vec::with_capacity(if include_h { 3 * l_len } else { 0 });
        let mut hh_headers = Vec::with_capacity(7 * l_len);
        let mut hh_jit_headers = Vec::with_capacity(3 * l_len);
        let mut hphp_headers = Vec::with_capacity(7 * l_len);

        for &lam in &self.lambdas {
            for h in self.ht_mi.get_headers_1d(lam, false) {
                mi_headers.push(format!("MI_dir_{h}"));
            }
            if include_h {
                for h in self.ht_src.get_headers_1d(lam, false) {
                    h_headers.push(format!("H_{h}"));
                }
            }
            for h in self.ht_h.get_headers_1d2d(lam) {
                hh_headers.push(format!("HH_{h}"));
            }
            for h in self.ht_jit.get_headers_1d(lam, false) {
                hh_jit_headers.push(format!("HH_jit_{h}"));
            }
            for h in self.ht_hp.get_headers_1d2d(lam) {
                hphp_headers.push(format!("HpHp_{h}"));
            }
        }

        let mut all = Vec::with_capacity(self.num_features());
        all.extend(mi_headers);
        all.extend(h_headers);
        all.extend(hh_headers);
        all.extend(hh_jit_headers);
        all.extend(hphp_headers);
        all
    }

    /// Serializes this `NetStat` stream-statistics state to JSON (`serde` feature).
    #[cfg(feature = "serde")]
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }

    /// Deserializes a `NetStat` stream-statistics state from JSON (`serde` feature)
    /// and validates its decay factors and eviction settings.
    #[cfg(feature = "serde")]
    pub fn from_json(json: &str) -> Result<Self> {
        Ok(serde_json::from_str(json)?)
    }

    #[cfg(feature = "serde")]
    pub(crate) fn hydrate_caches(&mut self) {
        self.lambda_bits = self.lambdas.iter().map(|l| l.to_bits()).collect();
    }

    #[cfg(feature = "serde")]
    pub(crate) fn validate(&self) -> Result<()> {
        if self.lambdas.is_empty() {
            return Err(KitsuneError::InvalidParameter(
                "NetStat deserialized lambdas cannot be empty".into(),
            ));
        }
        for &lam in &self.lambdas {
            if !lam.is_finite() || lam <= 0.0 {
                return Err(KitsuneError::InvalidParameter(format!(
                    "NetStat deserialized lambda must be positive and finite, got {lam}"
                )));
            }
        }
        if !self.cutoff_weight.is_finite() || self.cutoff_weight < 0.0 {
            return Err(KitsuneError::InvalidParameter(format!(
                "NetStat deserialized cutoff_weight must be finite and non-negative, got {}",
                self.cutoff_weight
            )));
        }
        if let Some(0) = self.cleanup_interval {
            return Err(KitsuneError::InvalidParameter(
                "NetStat deserialized cleanup_interval must be > 0".into(),
            ));
        }
        if let Some(m) = self.max_entries {
            if m < 7 {
                return Err(KitsuneError::InvalidParameter(format!(
                    "NetStat deserialized max_entries must be >= 7, got {m}"
                )));
            }
        }
        for (name, db) in [
            ("ht_mi", &self.ht_mi),
            ("ht_src", &self.ht_src),
            ("ht_h", &self.ht_h),
            ("ht_jit", &self.ht_jit),
            ("ht_hp", &self.ht_hp),
        ] {
            if db.mode() != self.mode {
                return Err(KitsuneError::InvalidParameter(format!(
                    "NetStat deserialized {name} mode ({}) does not match NetStat mode ({})",
                    db.mode().as_str(),
                    self.mode.as_str()
                )));
            }
            db.validate()?;
        }
        Ok(())
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for NetStat {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        struct RawNetStat {
            lambdas: Vec<f64>,
            #[serde(default)]
            mode: AfterImageMode,
            host_limit: usize,
            session_limit: usize,
            mac_host_limit: usize,
            #[serde(default)]
            max_entries: Option<usize>,
            #[serde(default)]
            cleanup_interval: Option<usize>,
            #[serde(default = "default_cutoff_weight")]
            cutoff_weight: f64,
            #[serde(default)]
            evict_on_full: bool,
            #[serde(default)]
            packets_seen: usize,
            ht_jit: IncStatDB,
            ht_mi: IncStatDB,
            #[serde(default)]
            ht_src: IncStatDB,
            ht_h: IncStatDB,
            ht_hp: IncStatDB,
        }
        let raw = RawNetStat::deserialize(deserializer)?;
        let mut ns = Self {
            lambdas: raw.lambdas,
            lambda_bits: Vec::new(),
            mode: raw.mode,
            host_limit: raw.host_limit,
            session_limit: raw.session_limit,
            mac_host_limit: raw.mac_host_limit,
            max_entries: raw.max_entries,
            cleanup_interval: raw.cleanup_interval,
            cutoff_weight: raw.cutoff_weight,
            evict_on_full: raw.evict_on_full,
            packets_seen: raw.packets_seen,
            ht_jit: raw.ht_jit,
            ht_mi: raw.ht_mi,
            ht_src: raw.ht_src,
            ht_h: raw.ht_h,
            ht_hp: raw.ht_hp,
            key_buf1: String::with_capacity(96),
            key_buf2: String::with_capacity(96),
        };
        ns.validate().map_err(serde::de::Error::custom)?;
        ns.hydrate_caches();
        Ok(ns)
    }
}
