//! Online anomaly threshold calibration for KitNET (NDSS'18 Section IV-D-4).
//!
//! Provides a pure-Rust, dependency-free [`LogNormalCalibrator`] that fits
//! positive RMSE anomaly scores to a log-normal distribution in `O(1)` memory
//! using Welford's online algorithm, and computes exact survival probabilities
//! (`p-value`, `log_sf`) and quantile cutoffs (`threshold_for_alpha`).

use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// Online log-normal distribution fitter for Kitsune RMSE anomaly scores.
///
/// Mirrors the probabilistic scoring strategy described in Section IV-D-4 of the
/// NDSS'18 Kitsune paper and `example.py`: positive benign RMSE values `s` are
/// transformed via `ln(s)`, summarized incrementally with Welford's algorithm,
/// and used to score unseen packets by their upper-tail survival probability
/// `P(S >= s) = 1 - Φ((ln(s) - μ) / σ)`.
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct LogNormalCalibrator {
    count: usize,
    mean: f64,
    m2: f64,
}

impl LogNormalCalibrator {
    /// Creates an empty calibrator.
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
        }
    }

    /// Fits a calibrator on a slice of benign RMSE scores (ignoring non-positive / non-finite values).
    pub fn fit(scores: &[f64]) -> Self {
        let mut cal = Self::new();
        for &s in scores {
            cal.update(s);
        }
        cal
    }

    /// Incorporates a single benign RMSE score `s` (ignores `s <= 0.0` or non-finite values).
    #[inline]
    pub fn update(&mut self, rmse: f64) {
        if !rmse.is_finite() || rmse <= 0.0 {
            return;
        }
        let lx = rmse.ln();
        self.count += 1;
        let delta = lx - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = lx - self.mean;
        self.m2 += delta * delta2;
    }

    /// Number of valid positive RMSE samples ingested.
    #[inline]
    pub fn count(&self) -> usize {
        self.count
    }

    /// Estimated mean `μ` of `ln(RMSE)`, or `None` if no positive samples were seen.
    #[inline]
    pub fn mean(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.mean)
        }
    }

    /// Estimated population standard deviation `σ` of `ln(RMSE)` (matching `numpy.std`),
    /// or `None` if fewer than 2 samples were seen.
    #[inline]
    pub fn std(&self) -> Option<f64> {
        if self.count < 2 {
            None
        } else {
            Some((self.m2 / (self.count as f64)).max(0.0).sqrt())
        }
    }

    /// Log survival probability `ln(P(S >= rmse))` (`scipy.stats.norm.logsf(ln(rmse), μ, σ)`).
    ///
    /// Smaller (more negative) values indicate stronger anomalies.
    /// Returns `None` if the calibrator has fewer than 2 samples or zero variance.
    pub fn log_prob(&self, rmse: f64) -> Option<f64> {
        if !rmse.is_finite() {
            return None;
        }
        let mu = self.mean()?;
        let sigma = self.std()?;
        if sigma <= 0.0 {
            return None;
        }
        if rmse <= 0.0 {
            return Some(0.0);
        }
        let z = (rmse.ln() - mu) / sigma;
        Some(norm_log_sf(z))
    }

    /// Upper-tail anomaly p-value `P(S >= rmse)` in `[0.0, 1.0]`.
    ///
    /// A packet is anomalous at significance level `α` (e.g. `0.001`) when `p_value <= α`.
    pub fn p_value(&self, rmse: f64) -> Option<f64> {
        self.log_prob(rmse).map(f64::exp)
    }

    /// Computes the RMSE cutoff threshold `φ` corresponding to false-alarm significance level `alpha`
    /// (`0.0 < alpha < 1.0`), such that `P(S >= φ) = alpha`.
    pub fn threshold_for_alpha(&self, alpha: f64) -> Option<f64> {
        if !alpha.is_finite() || !(0.0..1.0).contains(&alpha) || alpha == 0.0 {
            return None;
        }
        let mu = self.mean()?;
        let sigma = self.std()?;
        if sigma <= 0.0 {
            return None;
        }
        // Use symmetry Φ⁻¹(1 - α) = -Φ⁻¹(α) to preserve full 53-bit precision
        // and avoid NaN when α < f64::EPSILON / 2 (where 1.0 - α rounds to 1.0).
        let z = -norm_ppf(alpha);
        let threshold = (mu + sigma * z).exp();
        if threshold.is_finite() {
            Some(threshold)
        } else {
            None
        }
    }

    #[cfg(feature = "serde")]
    pub(crate) fn validate(&self) -> crate::error::Result<()> {
        if !self.mean.is_finite() || !self.m2.is_finite() || self.m2 < 0.0 {
            return Err(crate::error::KitsuneError::InvalidParameter(format!(
                "LogNormalCalibrator deserialized state has invalid moments (mean={}, m2={})",
                self.mean, self.m2
            )));
        }
        Ok(())
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for LogNormalCalibrator {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        struct RawLogNormalCalibrator {
            count: usize,
            mean: f64,
            m2: f64,
        }
        let raw = RawLogNormalCalibrator::deserialize(deserializer)?;
        let cal = Self {
            count: raw.count,
            mean: raw.mean,
            m2: raw.m2,
        };
        cal.validate().map_err(serde::de::Error::custom)?;
        Ok(cal)
    }
}

/// Complementary error function `erfc(x)` accurate to `< 1.5e-15` across all `f64`
/// (Cody's rational Chebyshev approximation, ACM TOMS Algorithm 715).
#[inline]
fn erfc_approx(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    erfc_cody(x)
}

#[allow(clippy::excessive_precision)]
fn erfc_cody(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 0.46875 {
        // erfc(x) = 1 - erf(x)
        const A: [f64; 5] = [
            3.16112374387056560e00,
            1.13864154151050156e02,
            3.77485237685302021e02,
            3.20937758913846947e03,
            1.85777706184603153e-1,
        ];
        const B: [f64; 4] = [
            2.36012909523441209e01,
            2.44024637934444173e02,
            1.28261652607737228e03,
            2.84423683343917062e03,
        ];
        let ysq = ax * ax;
        let xnum = (((A[4] * ysq + A[0]) * ysq + A[1]) * ysq + A[2]) * ysq + A[3];
        let xden = (((ysq + B[0]) * ysq + B[1]) * ysq + B[2]) * ysq + B[3];
        let erf_val = x * xnum / xden;
        1.0 - erf_val
    } else if ax <= 4.0 {
        const C: [f64; 9] = [
            5.64188496988670089e-1,
            8.88314979438837594e00,
            6.61191906371416295e01,
            2.98635138197400131e02,
            8.81952221241769090e02,
            1.71204761263407058e03,
            2.05107837782607147e03,
            1.23033935479799725e03,
            2.15311535474403846e-8,
        ];
        const D: [f64; 8] = [
            1.57449261107098347e01,
            1.17693950891312499e02,
            5.37181101862009858e02,
            1.62138957456669019e03,
            3.29079923573345963e03,
            4.36261909014324716e03,
            3.43936767414372164e03,
            1.23033935480374942e03,
        ];
        let mut xnum = C[8] * ax;
        let mut xden = ax;
        for i in 0..7 {
            xnum = (xnum + C[i]) * ax;
            xden = (xden + D[i]) * ax;
        }
        let mut res = (xnum + C[7]) / (xden + D[7]);
        let ysq = (ax * 16.0).trunc() / 16.0;
        let del = (ax - ysq) * (ax + ysq);
        res *= (-ysq * ysq).exp() * (-del).exp();
        if x < 0.0 {
            2.0 - res
        } else {
            res
        }
    } else if ax < 26.543 {
        const P: [f64; 6] = [
            3.05326634961232344e-1,
            3.60344899949804439e-1,
            1.25781726111229246e-1,
            1.60837851487422766e-2,
            6.58749161529837803e-4,
            1.63153871373020978e-2,
        ];
        const Q: [f64; 5] = [
            2.56852019228982242e00,
            1.87295284992346047e00,
            5.27905102951428412e-1,
            6.05183413124413191e-2,
            2.33520497626869185e-3,
        ];
        let ysq = 1.0 / (ax * ax);
        let mut xnum = P[5] * ysq;
        let mut xden = ysq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * ysq;
            xden = (xden + Q[i]) * ysq;
        }
        let mut res = ysq * (xnum + P[4]) / (xden + Q[4]);
        res = (1.0 / PI.sqrt() - res) / ax;
        let ysq_t = (ax * 16.0).trunc() / 16.0;
        let del = (ax - ysq_t) * (ax + ysq_t);
        res *= (-ysq_t * ysq_t).exp() * (-del).exp();
        if x < 0.0 {
            2.0 - res
        } else {
            res
        }
    } else if x < 0.0 {
        2.0
    } else {
        0.0
    }
}

/// Log survival function `ln(1 - Φ(z))` of the standard normal distribution without underflow
/// for arbitrarily large positive `z`.
pub(crate) fn norm_log_sf(z: f64) -> f64 {
    if z <= 8.0 {
        let sf = 0.5 * erfc_approx(z * FRAC_1_SQRT_2);
        sf.clamp(f64::MIN_POSITIVE, 1.0).ln()
    } else {
        // Asymptotic expansion: 1 - Φ(z) ~ φ(z)/z * (1 - 1/z^2 + 3/z^4 - 15/z^6 + 105/z^8)
        let inv_z2 = 1.0 / (z * z);
        let series = 1.0 - inv_z2 * (1.0 - inv_z2 * (3.0 - inv_z2 * (15.0 - 105.0 * inv_z2)));
        -0.5 * z * z - 0.5 * (2.0 * PI).ln() - z.ln() + series.max(1e-12).ln()
    }
}

/// Inverse standard normal CDF `Φ⁻¹(p)` for `p ∈ (0, 1)` (Peter Acklam's rational approximation,
/// relative error `< 1.15e-9` across the entire domain).
#[allow(clippy::excessive_precision)]
pub(crate) fn norm_ppf(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_sf_and_ppf_accuracy() {
        // Known standard normal survival probabilities
        assert!((norm_log_sf(0.0).exp() - 0.5).abs() < 1e-14);
        assert!((norm_log_sf(1.959_963_984_540_054).exp() - 0.025).abs() < 1e-12);
        assert!((norm_log_sf(3.090_232_306_167_813).exp() - 0.001).abs() < 1e-12);
        // Deep tail does not underflow to -inf (exact norm.logsf(20.0) ≈ -203.9171554)
        let deep = norm_log_sf(20.0);
        assert!(
            deep.is_finite() && (deep - (-203.917_155_4)).abs() < 1e-5,
            "deep={deep}"
        );

        // Inverse CDF roundtrip
        for &alpha in &[0.5, 0.05, 0.01, 0.001, 1e-6] {
            let z = norm_ppf(1.0 - alpha);
            let p_back = norm_log_sf(z).exp();
            assert!(
                (p_back - alpha).abs() / alpha < 1e-6,
                "alpha={alpha}, z={z}, p_back={p_back}"
            );
        }
    }

    #[test]
    fn log_normal_calibrator_roundtrip() {
        let samples = [0.01, 0.012, 0.015, 0.011, 0.013, 0.014, 0.009, 0.016];
        let cal = LogNormalCalibrator::fit(&samples);
        assert_eq!(cal.count(), samples.len());
        let th = cal.threshold_for_alpha(0.001).unwrap();
        let p = cal.p_value(th).unwrap();
        assert!((p - 0.001).abs() < 1e-6);
        assert!(cal.p_value(1.0).unwrap() < 1e-6);
        assert!(cal.p_value(0.012).unwrap() > 0.1);
    }
}
