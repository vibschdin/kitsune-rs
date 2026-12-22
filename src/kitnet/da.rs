//! Online tied-weight 3-layer [`DenoisingAutoencoder`] and [`AutoencoderParams`] for KitNET.

use crate::error::{KitsuneError, Result};
use crate::rng::Mt19937;

const NORM_EPS: f64 = 1e-16;
const STACK_CAP: usize = 64;

#[inline]
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Hyperparameters for a [`DenoisingAutoencoder`] (`dA_params` in `KitNET/dA.py`).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AutoencoderParams {
    /// Number of visible (input/output) units.
    pub n_visible: usize,
    /// Number of hidden units (overridden when `hidden_ratio` is `Some`).
    pub n_hidden: usize,
    /// Stochastic gradient descent learning rate.
    pub lr: f64,
    /// Input dropout corruption probability in `[0.0, 1.0)`.
    pub corruption_level: f64,
    /// Number of training instances before `execute()` emits non-zero RMSE scores.
    pub grace_period: usize,
    /// Optional compression ratio `ceil(n_visible * hidden_ratio)` used to compute `n_hidden`.
    pub hidden_ratio: Option<f64>,
    /// PRNG seed for weight initialization (defaults to `1234`, matching `KitNET/dA.py`).
    pub seed: u32,
}

impl Default for AutoencoderParams {
    fn default() -> Self {
        Self {
            n_visible: 5,
            n_hidden: 3,
            lr: 0.001,
            corruption_level: 0.0,
            grace_period: 10_000,
            hidden_ratio: None,
            seed: 1234,
        }
    }
}

/// Online 3-layer tied-weight Denoising Autoencoder (`dA` in `KitNET/dA.py`).
///
/// Performs incremental `[0, 1]` min-max feature normalization and single-instance
/// SGD updates with sigmoid activations and tied weights (`W' = Wᵀ`).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct DenoisingAutoencoder {
    params: AutoencoderParams,
    n_visible: usize,
    n_hidden: usize,
    #[cfg_attr(feature = "serde", serde(with = "norm_max_serde"))]
    norm_max: Vec<f64>,
    #[cfg_attr(feature = "serde", serde(with = "norm_min_serde"))]
    norm_min: Vec<f64>,
    n_trained: usize,
    rng: Mt19937,
    /// Flattened row-major `(n_visible, n_hidden)` weight matrix `W`.
    w: Vec<f64>,
    hbias: Vec<f64>,
    vbias: Vec<f64>,
    #[cfg_attr(feature = "serde", serde(skip))]
    buf_x: Vec<f64>,
    #[cfg_attr(feature = "serde", serde(skip))]
    buf_tilde: Vec<f64>,
    #[cfg_attr(feature = "serde", serde(skip))]
    buf_y: Vec<f64>,
    #[cfg_attr(feature = "serde", serde(skip))]
    buf_lh2: Vec<f64>,
    #[cfg_attr(feature = "serde", serde(skip))]
    buf_lh1: Vec<f64>,
}

#[cfg(feature = "serde")]
mod norm_max_serde {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S>(vals: &[f64], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let encoded: Vec<Option<f64>> = vals
            .iter()
            .map(|&v| if v.is_finite() { Some(v) } else { None })
            .collect();
        encoded.serialize(serializer)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Vec<f64>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let decoded = Vec::<Option<f64>>::deserialize(deserializer)?;
        Ok(decoded
            .into_iter()
            .map(|v| v.unwrap_or(f64::NEG_INFINITY))
            .collect())
    }
}

#[cfg(feature = "serde")]
mod norm_min_serde {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S>(vals: &[f64], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let encoded: Vec<Option<f64>> = vals
            .iter()
            .map(|&v| if v.is_finite() { Some(v) } else { None })
            .collect();
        encoded.serialize(serializer)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Vec<f64>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let decoded = Vec::<Option<f64>>::deserialize(deserializer)?;
        Ok(decoded
            .into_iter()
            .map(|v| v.unwrap_or(f64::INFINITY))
            .collect())
    }
}

impl DenoisingAutoencoder {
    /// Constructs a new `DenoisingAutoencoder` from `params`.
    pub fn new(mut params: AutoencoderParams) -> Result<Self> {
        if params.n_visible == 0 {
            return Err(KitsuneError::InvalidParameter(
                "n_visible must be at least 1".into(),
            ));
        }
        if params.lr <= 0.0 || !params.lr.is_finite() {
            return Err(KitsuneError::InvalidParameter(
                "lr must be a positive finite number".into(),
            ));
        }
        if !(0.0..1.0).contains(&params.corruption_level) {
            return Err(KitsuneError::InvalidParameter(
                "corruption_level must be in [0.0, 1.0)".into(),
            ));
        }
        if let Some(hr) = params.hidden_ratio {
            if hr <= 0.0 || !hr.is_finite() {
                return Err(KitsuneError::InvalidParameter(
                    "hidden_ratio must be a positive finite number".into(),
                ));
            }
            let raw_hidden = ((params.n_visible as f64) * hr).ceil();
            if !raw_hidden.is_finite() || raw_hidden > (usize::MAX as f64) {
                return Err(KitsuneError::InvalidParameter(
                    "hidden_ratio produces an out-of-range hidden layer size".into(),
                ));
            }
            params.n_hidden = raw_hidden.max(1.0) as usize;
        } else if params.n_hidden == 0 {
            return Err(KitsuneError::InvalidParameter(
                "n_hidden must be at least 1".into(),
            ));
        }

        let n_vis = params.n_visible;
        let n_hid = params.n_hidden;
        let weight_count = n_vis.checked_mul(n_hid).ok_or_else(|| {
            KitsuneError::InvalidParameter("autoencoder weight matrix dimensions overflow".into())
        })?;
        let mut rng = Mt19937::new(params.seed);
        let a = 1.0 / (n_vis as f64);
        let mut w = Vec::with_capacity(weight_count);
        for _ in 0..weight_count {
            w.push(rng.uniform(-a, a));
        }

        Ok(Self {
            params,
            n_visible: n_vis,
            n_hidden: n_hid,
            norm_max: vec![f64::NEG_INFINITY; n_vis],
            norm_min: vec![f64::INFINITY; n_vis],
            n_trained: 0,
            rng,
            w,
            hbias: vec![0.0; n_hid],
            vbias: vec![0.0; n_vis],
            buf_x: vec![0.0; n_vis],
            buf_tilde: vec![0.0; n_vis],
            buf_y: vec![0.0; n_hid],
            buf_lh2: vec![0.0; n_vis],
            buf_lh1: vec![0.0; n_hid],
        })
    }

    /// Number of visible neurons.
    #[inline]
    pub fn n_visible(&self) -> usize {
        self.n_visible
    }

    /// Number of hidden neurons.
    #[inline]
    pub fn n_hidden(&self) -> usize {
        self.n_hidden
    }

    /// Number of training instances processed so far.
    #[inline]
    pub fn n_trained(&self) -> usize {
        self.n_trained
    }

    /// Returns `true` if `n_trained < grace_period`.
    #[inline]
    pub fn in_grace(&self) -> bool {
        self.n_trained < self.params.grace_period
    }

    /// Flattened `(n_visible, n_hidden)` weight matrix.
    #[inline]
    pub fn weights(&self) -> &[f64] {
        &self.w
    }

    #[cfg(feature = "serde")]
    pub(crate) fn validate(&self) -> Result<()> {
        if self.n_visible == 0 || self.n_hidden == 0 {
            return Err(KitsuneError::InvalidParameter(
                "DenoisingAutoencoder dimensions must be positive".into(),
            ));
        }
        if self.params.n_visible != self.n_visible || self.params.n_hidden != self.n_hidden {
            return Err(KitsuneError::InvalidParameter(
                "DenoisingAutoencoder params do not match layer dimensions".into(),
            ));
        }
        if self.params.lr <= 0.0 || !self.params.lr.is_finite() {
            return Err(KitsuneError::InvalidParameter(
                "DenoisingAutoencoder learning rate must be positive and finite".into(),
            ));
        }
        if !(0.0..1.0).contains(&self.params.corruption_level) {
            return Err(KitsuneError::InvalidParameter(
                "DenoisingAutoencoder corruption_level must be in [0.0, 1.0)".into(),
            ));
        }
        let expected_w = self.n_visible.checked_mul(self.n_hidden).ok_or_else(|| {
            KitsuneError::InvalidParameter("DenoisingAutoencoder weight dimensions overflow".into())
        })?;
        if self.w.len() != expected_w
            || self.hbias.len() != self.n_hidden
            || self.vbias.len() != self.n_visible
            || self.norm_max.len() != self.n_visible
            || self.norm_min.len() != self.n_visible
        {
            return Err(KitsuneError::InvalidParameter(
                "DenoisingAutoencoder deserialized state has inconsistent buffer dimensions".into(),
            ));
        }
        if self.n_trained > 0 {
            for i in 0..self.n_visible {
                if !self.norm_min[i].is_finite()
                    || !self.norm_max[i].is_finite()
                    || self.norm_min[i] > self.norm_max[i]
                {
                    return Err(KitsuneError::InvalidParameter(format!(
                        "DenoisingAutoencoder deserialized trained state has invalid norm bounds at index {i}"
                    )));
                }
            }
        }
        Ok(())
    }

    fn ensure_scratch(&mut self) {
        if self.buf_x.len() != self.n_visible {
            self.buf_x.resize(self.n_visible, 0.0);
            self.buf_tilde.resize(self.n_visible, 0.0);
            self.buf_lh2.resize(self.n_visible, 0.0);
        }
        if self.buf_y.len() != self.n_hidden {
            self.buf_y.resize(self.n_hidden, 0.0);
            self.buf_lh1.resize(self.n_hidden, 0.0);
        }
    }

    /// Performs a single online SGD training step on `x` and returns the training RMSE.
    pub fn train(&mut self, x: &[f64]) -> Result<f64> {
        if x.len() != self.n_visible {
            return Err(KitsuneError::InvalidParameter(format!(
                "Autoencoder expected input of length {}, got {}",
                self.n_visible,
                x.len()
            )));
        }
        if let Some((idx, &bad)) = x.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(KitsuneError::InvalidParameter(format!(
                "Autoencoder train input contains non-finite value {bad} at index {idx}"
            )));
        }
        self.ensure_scratch();
        self.n_trained += 1;

        let n_vis = self.n_visible;
        let n_hid = self.n_hidden;

        // 1. Update running min/max and 0-1 normalize
        let corrupt = self.params.corruption_level;
        for i in 0..n_vis {
            let xi = x[i];
            if xi > self.norm_max[i] {
                self.norm_max[i] = xi;
            }
            if xi < self.norm_min[i] {
                self.norm_min[i] = xi;
            }
            let xn = (xi - self.norm_min[i]) / (self.norm_max[i] - self.norm_min[i] + NORM_EPS);
            self.buf_x[i] = xn;
            if corrupt > 0.0 {
                self.buf_tilde[i] = self.rng.bernoulli(1.0 - corrupt) * xn;
            } else {
                self.buf_tilde[i] = xn;
            }
        }

        // 2. Encode: y = sigmoid(tilde_x * W + hbias)
        self.buf_y.copy_from_slice(&self.hbias);
        for i in 0..n_vis {
            let tx = self.buf_tilde[i];
            let w_row = &self.w[i * n_hid..(i + 1) * n_hid];
            for j in 0..n_hid {
                self.buf_y[j] += tx * w_row[j];
            }
        }
        for yj in &mut self.buf_y {
            *yj = sigmoid(*yj);
        }

        // 3. Decode: z = sigmoid(y * W^T + vbias), and L_h2 = x_norm - z
        let mut sq_err_sum = 0.0;
        for i in 0..n_vis {
            let w_row = &self.w[i * n_hid..(i + 1) * n_hid];
            let mut dot = self.vbias[i];
            for j in 0..n_hid {
                dot += self.buf_y[j] * w_row[j];
            }
            let zi = sigmoid(dot);
            let err = self.buf_x[i] - zi;
            self.buf_lh2[i] = err;
            sq_err_sum += err * err;
        }

        // 4. Backprop hidden error: L_h1 = (L_h2 * W) * y * (1 - y)
        self.buf_lh1.fill(0.0);
        for i in 0..n_vis {
            let err = self.buf_lh2[i];
            let w_row = &self.w[i * n_hid..(i + 1) * n_hid];
            for j in 0..n_hid {
                self.buf_lh1[j] += err * w_row[j];
            }
        }
        for j in 0..n_hid {
            let yj = self.buf_y[j];
            self.buf_lh1[j] *= yj * (1.0 - yj);
        }

        // 5. Parameter update: W += lr * (outer(tilde_x, L_h1) + outer(L_h2, y))
        let lr = self.params.lr;
        for i in 0..n_vis {
            let tx = self.buf_tilde[i];
            let lh2 = self.buf_lh2[i];
            let w_row = &mut self.w[i * n_hid..(i + 1) * n_hid];
            for j in 0..n_hid {
                let lw = tx * self.buf_lh1[j] + lh2 * self.buf_y[j];
                w_row[j] += lr * lw;
            }
            self.vbias[i] += lr * lh2;
        }
        for j in 0..n_hid {
            self.hbias[j] += lr * self.buf_lh1[j];
        }

        Ok((sq_err_sum / (n_vis as f64)).sqrt())
    }

    /// Reconstructs an already `[0, 1]`-normalized input vector `x_norm`.
    pub fn reconstruct(&self, x_norm: &[f64]) -> Result<Vec<f64>> {
        if x_norm.len() != self.n_visible {
            return Err(KitsuneError::InvalidParameter(format!(
                "Autoencoder expected input of length {}, got {}",
                self.n_visible,
                x_norm.len()
            )));
        }
        if let Some((idx, &bad)) = x_norm.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(KitsuneError::InvalidParameter(format!(
                "Autoencoder reconstruct input contains non-finite value {bad} at index {idx}"
            )));
        }
        let n_vis = self.n_visible;
        let n_hid = self.n_hidden;

        let mut y = self.hbias.clone();
        for (i, &xi) in x_norm.iter().enumerate() {
            let w_row = &self.w[i * n_hid..(i + 1) * n_hid];
            for j in 0..n_hid {
                y[j] += xi * w_row[j];
            }
        }
        for yj in &mut y {
            *yj = sigmoid(*yj);
        }

        let mut z = Vec::with_capacity(n_vis);
        for i in 0..n_vis {
            let w_row = &self.w[i * n_hid..(i + 1) * n_hid];
            let mut dot = self.vbias[i];
            for j in 0..n_hid {
                dot += y[j] * w_row[j];
            }
            z.push(sigmoid(dot));
        }
        Ok(z)
    }

    /// Computes the reconstruction RMSE score of `x` without updating weights.
    ///
    /// Thread-safe (`&self`) and zero-allocation for typical autoencoder sizes (`≤ 64` units).
    pub fn execute(&self, x: &[f64]) -> Result<f64> {
        if x.len() != self.n_visible {
            return Err(KitsuneError::InvalidParameter(format!(
                "Autoencoder expected input of length {}, got {}",
                self.n_visible,
                x.len()
            )));
        }
        if let Some((idx, &bad)) = x.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(KitsuneError::InvalidParameter(format!(
                "Autoencoder execute input contains non-finite value {bad} at index {idx}"
            )));
        }
        if self.n_trained < self.params.grace_period {
            return Ok(0.0);
        }
        if self.n_trained == 0 {
            return Ok(0.0);
        }

        let n_vis = self.n_visible;
        let n_hid = self.n_hidden;

        if n_vis <= STACK_CAP && n_hid <= STACK_CAP {
            let mut x_norm = [0.0_f64; STACK_CAP];
            let mut y = [0.0_f64; STACK_CAP];
            y[..n_hid].copy_from_slice(&self.hbias);

            for i in 0..n_vis {
                let xn =
                    (x[i] - self.norm_min[i]) / (self.norm_max[i] - self.norm_min[i] + NORM_EPS);
                x_norm[i] = xn;
                let w_row = &self.w[i * n_hid..(i + 1) * n_hid];
                for j in 0..n_hid {
                    y[j] += xn * w_row[j];
                }
            }
            for yj in &mut y[..n_hid] {
                *yj = sigmoid(*yj);
            }

            let mut sq_err_sum = 0.0;
            for i in 0..n_vis {
                let w_row = &self.w[i * n_hid..(i + 1) * n_hid];
                let mut dot = self.vbias[i];
                for j in 0..n_hid {
                    dot += y[j] * w_row[j];
                }
                let zi = sigmoid(dot);
                let err = x_norm[i] - zi;
                sq_err_sum += err * err;
            }
            Ok((sq_err_sum / (n_vis as f64)).sqrt())
        } else {
            let mut x_norm = Vec::with_capacity(n_vis);
            let mut y = self.hbias.clone();
            for (i, &xi) in x.iter().enumerate() {
                let xn = (xi - self.norm_min[i]) / (self.norm_max[i] - self.norm_min[i] + NORM_EPS);
                x_norm.push(xn);
                let w_row = &self.w[i * n_hid..(i + 1) * n_hid];
                for j in 0..n_hid {
                    y[j] += xn * w_row[j];
                }
            }
            for yj in &mut y {
                *yj = sigmoid(*yj);
            }
            let mut sq_err_sum = 0.0;
            for (i, &xn) in x_norm.iter().enumerate() {
                let w_row = &self.w[i * n_hid..(i + 1) * n_hid];
                let mut dot = self.vbias[i];
                for j in 0..n_hid {
                    dot += y[j] * w_row[j];
                }
                let zi = sigmoid(dot);
                let err = xn - zi;
                sq_err_sum += err * err;
            }
            Ok((sq_err_sum / (n_vis as f64)).sqrt())
        }
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for DenoisingAutoencoder {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        struct RawDenoisingAutoencoder {
            params: AutoencoderParams,
            n_visible: usize,
            n_hidden: usize,
            #[serde(with = "norm_max_serde")]
            norm_max: Vec<f64>,
            #[serde(with = "norm_min_serde")]
            norm_min: Vec<f64>,
            n_trained: usize,
            rng: Mt19937,
            w: Vec<f64>,
            hbias: Vec<f64>,
            vbias: Vec<f64>,
        }
        let raw = RawDenoisingAutoencoder::deserialize(deserializer)?;
        let da = Self {
            params: raw.params,
            n_visible: raw.n_visible,
            n_hidden: raw.n_hidden,
            norm_max: raw.norm_max,
            norm_min: raw.norm_min,
            n_trained: raw.n_trained,
            rng: raw.rng,
            w: raw.w,
            hbias: raw.hbias,
            vbias: raw.vbias,
            buf_x: Vec::new(),
            buf_tilde: Vec::new(),
            buf_y: Vec::new(),
            buf_lh2: Vec::new(),
            buf_lh1: Vec::new(),
        };
        da.validate().map_err(serde::de::Error::custom)?;
        Ok(da)
    }
}
