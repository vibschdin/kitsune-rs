//! PyO3 Python extension module (`kitsune_rs._kitsune_rs`) exposing `kitsune-rs`
//! classes and GIL-free batch processing APIs to Python.

use crate::after_image::{AfterImageMode, IncStatDB, NetStat};
use crate::error::{KitsuneError, Result};
use crate::kitnet::{
    AutoencoderParams, CorClust, DenoisingAutoencoder, KitNET, KitNetConfig, LogNormalCalibrator,
};
use crate::parser::{
    open_path_or_stream, CaptureFormat, FeatureExtractor, PacketSource, PathOrStream,
};
#[cfg(feature = "serde")]
use crate::KitsuneSnapshot;
use crate::{Kitsune, KitsuneConfig};

use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyIOError, PyLookupError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::io::{self, BufReader};
#[cfg(feature = "cli")]
use std::io::{Read, Write};
use std::path::Path;

type PyPacketReader = BufReader<PathOrStream<io::Stdin>>;

fn open_packet_source(path: &Path, format: Option<&str>) -> Result<PacketSource<PyPacketReader>> {
    let parsed_format = format.map(CaptureFormat::parse).transpose()?;
    open_path_or_stream(path, parsed_format, io::stdin)
}

fn open_feature_extractor(
    file_path: &Path,
    format: Option<&str>,
    config: &KitsuneConfig,
) -> PyResult<FeatureExtractor<PyPacketReader>> {
    let nstat = config.build_net_stat().map_err(to_py_err)?;
    let source = open_packet_source(file_path, format).map_err(to_py_err)?;
    Ok(FeatureExtractor::from_source(source, config.limit, nstat))
}

fn to_py_err(err: KitsuneError) -> PyErr {
    match err {
        KitsuneError::Io(e) => PyIOError::new_err(e.to_string()),
        KitsuneError::InvalidParameter(msg) => PyValueError::new_err(msg),
        KitsuneError::CapacityExceeded { .. } => PyLookupError::new_err(err.to_string()),
        KitsuneError::ModelNotReady => PyRuntimeError::new_err(err.to_string()),
        KitsuneError::Parse(msg) => PyValueError::new_err(msg),
        #[cfg(feature = "serde")]
        KitsuneError::Serde(e) => PyValueError::new_err(e.to_string()),
    }
}

#[cfg(feature = "serde")]
fn read_text_file(path: &Path) -> PyResult<String> {
    std::fs::read_to_string(path).map_err(|e| PyIOError::new_err(e.to_string()))
}

#[cfg(feature = "serde")]
fn write_text_file(path: &Path, content: &str) -> PyResult<()> {
    std::fs::write(path, content).map_err(|e| PyIOError::new_err(e.to_string()))
}

const BATCH_SIGNAL_STRIDE: usize = 256;

enum BatchError {
    Kitsune(KitsuneError),
    Py(PyErr),
}

impl BatchError {
    fn into_py_err(self) -> PyErr {
        match self {
            Self::Kitsune(err) => to_py_err(err),
            Self::Py(err) => err,
        }
    }
}

#[inline]
fn check_batch_signals(iter: usize) -> std::result::Result<(), BatchError> {
    if iter > 0 && (iter & (BATCH_SIGNAL_STRIDE - 1)) == 0 {
        Python::attach(|py| py.check_signals()).map_err(BatchError::Py)?;
    }
    Ok(())
}

fn parse_limit(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<usize>> {
    let Some(any) = obj else {
        return Ok(None);
    };
    if any.is_none() {
        return Ok(None);
    }
    if any.is_instance_of::<pyo3::types::PyBool>() {
        return Err(PyValueError::new_err(
            "limit must be a non-negative integer, float('inf'), or None",
        ));
    }
    if let Ok(i) = any.extract::<i128>() {
        if i < 0 {
            return Err(PyValueError::new_err(
                "limit must be a non-negative integer, float('inf'), or None",
            ));
        }
        return Ok(usize::try_from(i).ok());
    }
    if let Ok(f) = any.extract::<f64>() {
        if f.is_infinite() && f.is_sign_positive() {
            return Ok(None);
        }
        if !f.is_finite() || f < 0.0 || f.fract() != 0.0 {
            return Err(PyValueError::new_err(
                "limit must be a non-negative integer, float('inf'), or None",
            ));
        }
        if f >= (usize::MAX as f64) {
            return Ok(None);
        }
        return Ok(Some(f as usize));
    }
    Err(PyValueError::new_err(
        "limit must be a non-negative integer, float('inf'), or None",
    ))
}

fn parse_lambdas(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<f64>>> {
    let Some(any) = obj else {
        return Ok(None);
    };
    if any.is_none() {
        return Ok(None);
    }
    if let Ok(f) = any.extract::<f64>() {
        if f.is_nan() {
            return Ok(None);
        }
        return Ok(Some(vec![f]));
    }
    let vec: Vec<f64> = any.extract()?;
    if vec.is_empty() {
        Ok(None)
    } else {
        Ok(Some(vec))
    }
}

fn with_f64_slice_py<T>(
    obj: &Bound<'_, PyAny>,
    f: impl FnOnce(&[f64]) -> PyResult<T>,
) -> PyResult<T> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        if let Ok(slice) = arr.as_slice() {
            return f(slice);
        }
        let owned: Vec<f64> = arr.as_array().iter().copied().collect();
        return f(&owned);
    }
    let owned: Vec<f64> = obj.extract()?;
    f(&owned)
}

fn with_f64_slice<T>(obj: &Bound<'_, PyAny>, f: impl FnOnce(&[f64]) -> Result<T>) -> PyResult<T> {
    with_f64_slice_py(obj, |slice| f(slice).map_err(to_py_err))
}

fn run_kitnet_batch_vec<'py, F>(
    py: Python<'py>,
    detector: &mut KitNET,
    x_batch: PyReadonlyArray2<'py, f64>,
    mut step: F,
) -> PyResult<Vec<f64>>
where
    F: FnMut(&mut KitNET, &[f64]) -> Result<f64> + Send,
{
    let shape = x_batch.shape();
    let (rows, cols) = (shape[0], shape[1]);
    if cols != detector.num_features() {
        return Err(PyValueError::new_err(format!(
            "Expected 2D array with {} columns, got {}",
            detector.num_features(),
            cols
        )));
    }

    let view = x_batch.as_array();
    let owned;
    let flat = match view.as_slice() {
        Some(slice) => slice,
        None => {
            owned = view.iter().copied().collect::<Vec<f64>>();
            owned.as_slice()
        }
    };
    py.detach(|| {
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            check_batch_signals(r)?;
            out.push(step(detector, &flat[r * cols..(r + 1) * cols]).map_err(BatchError::Kitsune)?);
        }
        Ok::<Vec<f64>, BatchError>(out)
    })
    .map_err(BatchError::into_py_err)
}

/// Online 3-layer tied-weight Denoising Autoencoder (`dA`).
#[pyclass(name = "DenoisingAutoencoder", module = "kitsune_rs", subclass)]
#[derive(Clone)]
struct PyDenoisingAutoencoder {
    inner: DenoisingAutoencoder,
}

#[pymethods]
impl PyDenoisingAutoencoder {
    #[new]
    #[pyo3(signature = (
        n_visible = None,
        n_hidden = 3,
        lr = 0.001,
        corruption_level = 0.0,
        grace_period = 10_000,
        hidden_ratio = None,
        seed = 1234
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        n_visible: Option<&Bound<'_, PyAny>>,
        n_hidden: usize,
        lr: f64,
        corruption_level: f64,
        grace_period: usize,
        hidden_ratio: Option<f64>,
        seed: u32,
    ) -> PyResult<Self> {
        let params = match n_visible {
            None => AutoencoderParams {
                n_visible: 5,
                n_hidden,
                lr,
                corruption_level,
                grace_period,
                hidden_ratio,
                seed,
            },
            Some(obj) if obj.hasattr("n_visible")? && obj.hasattr("lr")? => {
                let nv: usize = obj.getattr("n_visible")?.extract()?;
                let nh: usize = obj.getattr("n_hidden")?.extract()?;
                let p_lr: f64 = obj.getattr("lr")?.extract()?;
                let p_corrupt: f64 = obj.getattr("corruption_level")?.extract()?;
                let p_grace: usize = if obj.hasattr("grace_period")? {
                    obj.getattr("grace_period")?.extract()?
                } else {
                    obj.getattr("gracePeriod")?.extract()?
                };
                let p_hr: Option<f64> = if obj.hasattr("hidden_ratio")? {
                    obj.getattr("hidden_ratio")?.extract()?
                } else if obj.hasattr("hiddenRatio")? {
                    obj.getattr("hiddenRatio")?.extract()?
                } else {
                    None
                };
                let p_seed: u32 = if obj.hasattr("seed")? {
                    obj.getattr("seed")?.extract()?
                } else {
                    seed
                };
                AutoencoderParams {
                    n_visible: nv,
                    n_hidden: nh,
                    lr: p_lr,
                    corruption_level: p_corrupt,
                    grace_period: p_grace,
                    hidden_ratio: p_hr,
                    seed: p_seed,
                }
            }
            Some(obj) => AutoencoderParams {
                n_visible: obj.extract::<usize>()?,
                n_hidden,
                lr,
                corruption_level,
                grace_period,
                hidden_ratio,
                seed,
            },
        };
        let inner = DenoisingAutoencoder::new(params).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn n_visible(&self) -> usize {
        self.inner.n_visible()
    }

    #[getter]
    fn n_hidden(&self) -> usize {
        self.inner.n_hidden()
    }

    #[getter]
    fn n_trained(&self) -> usize {
        self.inner.n_trained()
    }

    /// Legacy `KitNET-py` alias for `n_trained`.
    #[getter]
    fn n(&self) -> usize {
        self.inner.n_trained()
    }

    /// Returns `True` while `n_trained < grace_period`.
    fn in_grace(&self) -> bool {
        self.inner.in_grace()
    }

    /// Legacy `KitNET-py` alias for `in_grace()`.
    #[pyo3(name = "inGrace")]
    fn in_grace_compat(&self) -> bool {
        self.inner.in_grace()
    }

    /// Performs a single online SGD training step on `x` and returns the training RMSE.
    fn train(&mut self, x: &Bound<'_, PyAny>) -> PyResult<f64> {
        with_f64_slice(x, |s| self.inner.train(s))
    }

    /// Computes the reconstruction RMSE score of `x` without updating weights.
    fn execute(&self, x: &Bound<'_, PyAny>) -> PyResult<f64> {
        with_f64_slice(x, |s| self.inner.execute(s))
    }

    /// Reconstructs an already `[0, 1]`-normalized input vector `x`.
    fn reconstruct<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let vec = with_f64_slice(x, |s| self.inner.reconstruct(s))?;
        Ok(PyArray1::from_vec(py, vec))
    }
}

/// Incremental correlative dimension clustering (`corClust`).
#[pyclass(name = "CorClust", module = "kitsune_rs", subclass)]
#[derive(Clone)]
struct PyCorClust {
    inner: CorClust,
}

#[pymethods]
impl PyCorClust {
    #[new]
    fn new(n: usize) -> PyResult<Self> {
        if n.checked_mul(n).is_none() {
            return Err(PyValueError::new_err(
                "CorClust feature count overflows matrix dimensions",
            ));
        }
        Ok(Self {
            inner: CorClust::new(n),
        })
    }

    #[getter]
    fn n(&self) -> usize {
        self.inner.num_features()
    }

    #[getter]
    fn num_samples(&self) -> usize {
        self.inner.num_samples()
    }

    /// Legacy `KitNET-py` alias for `num_samples`.
    #[getter]
    #[pyo3(name = "N")]
    fn num_samples_compat(&self) -> usize {
        self.inner.num_samples()
    }

    /// Incrementally updates running sums and covariance accumulators with feature vector `x`.
    fn update(&mut self, x: &Bound<'_, PyAny>) -> PyResult<()> {
        with_f64_slice(x, |s| self.inner.update(s))
    }

    /// Returns the `n x n` pairwise correlation distance matrix as a 2D NumPy array.
    fn corr_dist<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let n = self.inner.num_features();
        let flat = self.inner.corr_dist();
        let arr1 = PyArray1::from_vec(py, flat);
        arr1.reshape([n, n])
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    /// Legacy `KitNET-py` alias for `corr_dist()`.
    #[pyo3(name = "corrDist")]
    fn corr_dist_compat<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.corr_dist(py)
    }

    /// Partitions features into clusters each containing at most `max_clust` feature indices.
    fn cluster(&self, max_clust: usize) -> Vec<Vec<usize>> {
        self.inner.cluster(max_clust)
    }
}

/// Online log-normal distribution calibrator for RMSE anomaly scores (NDSS'18 Section IV-D-4).
#[pyclass(name = "LogNormalCalibrator", module = "kitsune_rs", subclass)]
#[derive(Clone)]
struct PyLogNormalCalibrator {
    inner: LogNormalCalibrator,
}

#[pymethods]
impl PyLogNormalCalibrator {
    #[new]
    fn new() -> Self {
        Self {
            inner: LogNormalCalibrator::new(),
        }
    }

    /// Fits a calibrator on a 1D array or sequence of positive benign RMSE scores.
    #[staticmethod]
    fn fit(scores: &Bound<'_, PyAny>) -> PyResult<Self> {
        let cal = with_f64_slice(scores, |s| Ok(LogNormalCalibrator::fit(s)))?;
        Ok(Self { inner: cal })
    }

    /// Incorporates a single benign RMSE sample into the online log-normal estimate.
    fn update(&mut self, rmse: f64) {
        self.inner.update(rmse);
    }

    #[getter]
    fn count(&self) -> usize {
        self.inner.count()
    }

    #[getter]
    fn mean(&self) -> Option<f64> {
        self.inner.mean()
    }

    #[getter]
    fn std(&self) -> Option<f64> {
        self.inner.std()
    }

    /// Returns the log survival probability `ln(P(S >= rmse))`, or `None` if uncalibrated.
    fn log_prob(&self, rmse: f64) -> Option<f64> {
        self.inner.log_prob(rmse)
    }

    /// Returns the upper-tail anomaly p-value `P(S >= rmse)`, or `None` if uncalibrated.
    fn p_value(&self, rmse: f64) -> Option<f64> {
        self.inner.p_value(rmse)
    }

    /// Returns the RMSE anomaly threshold for false-alarm significance level `alpha` in `(0, 1)`.
    fn threshold_for_alpha(&self, alpha: f64) -> Option<f64> {
        self.inner.threshold_for_alpha(alpha)
    }
}

enum PyKitNetInner {
    Owned(Box<KitNET>),
    Attached(Py<PyKitsune>),
    Detached,
}

/// Online unsupervised autoencoder-ensemble anomaly detector (`KitNET`).
#[pyclass(name = "KitNET", module = "kitsune_rs", subclass)]
struct PyKitNET {
    inner: PyKitNetInner,
}

impl PyKitNET {
    fn owned(inner: KitNET) -> Self {
        Self {
            inner: PyKitNetInner::Owned(Box::new(inner)),
        }
    }

    fn with_kitnet<T>(&self, py: Python<'_>, f: impl FnOnce(&KitNET) -> T) -> PyResult<T> {
        match &self.inner {
            PyKitNetInner::Owned(kn) => Ok(f(kn)),
            PyKitNetInner::Attached(parent) => {
                let guard = parent.try_borrow(py)?;
                Ok(f(guard.inner.anom_detector()))
            }
            PyKitNetInner::Detached => {
                Err(PyRuntimeError::new_err("KitNET view has been detached"))
            }
        }
    }

    fn with_kitnet_mut<T>(
        &mut self,
        py: Python<'_>,
        f: impl FnOnce(&mut KitNET) -> T,
    ) -> PyResult<T> {
        match &mut self.inner {
            PyKitNetInner::Owned(kn) => Ok(f(kn)),
            PyKitNetInner::Attached(parent) => {
                let mut guard = parent.try_borrow_mut(py)?;
                Ok(f(guard.inner.anom_detector_mut()))
            }
            PyKitNetInner::Detached => {
                Err(PyRuntimeError::new_err("KitNET view has been detached"))
            }
        }
    }
}

#[pymethods]
impl PyKitNET {
    #[new]
    #[pyo3(signature = (
        n,
        max_autoencoder_size = 10,
        FM_grace_period = None,
        AD_grace_period = 10_000,
        learning_rate = 0.1,
        hidden_ratio = 0.75,
        feature_map = None,
        *,
        fm_grace_period = None,
        ad_grace_period = None,
        cal_grace_period = 0,
        train_threshold = None,
        extend_grace_on_skip = false,
        seed = 1234
    ))]
    #[allow(clippy::too_many_arguments, non_snake_case)]
    fn new(
        n: usize,
        max_autoencoder_size: usize,
        FM_grace_period: Option<usize>,
        AD_grace_period: usize,
        learning_rate: f64,
        hidden_ratio: f64,
        feature_map: Option<Vec<Vec<usize>>>,
        fm_grace_period: Option<usize>,
        ad_grace_period: Option<usize>,
        cal_grace_period: usize,
        train_threshold: Option<f64>,
        extend_grace_on_skip: bool,
        seed: u32,
    ) -> PyResult<Self> {
        let resolved_fm = fm_grace_period.or(FM_grace_period);
        let resolved_ad = ad_grace_period.unwrap_or(AD_grace_period);
        let inner = KitNET::from_config(KitNetConfig {
            n_features: n,
            max_autoencoder_size,
            fm_grace_period: resolved_fm,
            ad_grace_period: resolved_ad,
            cal_grace_period,
            train_threshold,
            extend_grace_on_skip,
            learning_rate,
            hidden_ratio,
            feature_map,
            seed,
        })
        .map_err(to_py_err)?;
        Ok(Self::owned(inner))
    }

    #[getter]
    fn n(&self, py: Python<'_>) -> PyResult<usize> {
        self.with_kitnet(py, KitNET::num_features)
    }

    #[getter]
    fn m(&self, py: Python<'_>) -> PyResult<usize> {
        self.with_kitnet(py, KitNET::max_autoencoder_size)
    }

    #[getter]
    fn fm_grace_period(&self, py: Python<'_>) -> PyResult<usize> {
        self.with_kitnet(py, KitNET::fm_grace_period)
    }

    #[getter]
    #[pyo3(name = "FM_grace_period")]
    fn fm_grace_period_compat(&self, py: Python<'_>) -> PyResult<usize> {
        self.with_kitnet(py, KitNET::fm_grace_period)
    }

    #[getter]
    fn ad_grace_period(&self, py: Python<'_>) -> PyResult<usize> {
        self.with_kitnet(py, KitNET::ad_grace_period)
    }

    #[getter]
    #[pyo3(name = "AD_grace_period")]
    fn ad_grace_period_compat(&self, py: Python<'_>) -> PyResult<usize> {
        self.with_kitnet(py, KitNET::ad_grace_period)
    }

    #[getter]
    fn learning_rate(&self, py: Python<'_>) -> PyResult<f64> {
        self.with_kitnet(py, KitNET::learning_rate)
    }

    /// Legacy `KitNET-py` alias for `learning_rate`.
    #[getter]
    fn lr(&self, py: Python<'_>) -> PyResult<f64> {
        self.with_kitnet(py, KitNET::learning_rate)
    }

    #[getter]
    fn hidden_ratio(&self, py: Python<'_>) -> PyResult<f64> {
        self.with_kitnet(py, KitNET::hidden_ratio)
    }

    /// Legacy `KitNET-py` alias for `hidden_ratio`.
    #[getter]
    fn hr(&self, py: Python<'_>) -> PyResult<f64> {
        self.with_kitnet(py, KitNET::hidden_ratio)
    }

    #[getter]
    fn cal_grace_period(&self, py: Python<'_>) -> PyResult<usize> {
        self.with_kitnet(py, KitNET::cal_grace_period)
    }

    #[getter]
    fn train_threshold(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        self.with_kitnet(py, KitNET::train_threshold)
    }

    #[getter]
    fn extend_grace_on_skip(&self, py: Python<'_>) -> PyResult<bool> {
        self.with_kitnet(py, KitNET::extend_grace_on_skip)
    }

    #[getter]
    fn n_effective_ad_trained(&self, py: Python<'_>) -> PyResult<usize> {
        self.with_kitnet(py, KitNET::n_effective_ad_trained)
    }

    #[getter]
    fn n_trained(&self, py: Python<'_>) -> PyResult<usize> {
        self.with_kitnet(py, KitNET::n_trained)
    }

    #[getter]
    fn n_calibrated(&self, py: Python<'_>) -> PyResult<usize> {
        self.with_kitnet(py, KitNET::n_calibrated)
    }

    #[getter]
    fn n_skipped_contaminated(&self, py: Python<'_>) -> PyResult<usize> {
        self.with_kitnet(py, KitNET::n_skipped_contaminated)
    }

    #[getter]
    fn remaining_grace_packets(&self, py: Python<'_>) -> PyResult<usize> {
        self.with_kitnet(py, KitNET::remaining_grace_packets)
    }

    #[getter]
    fn n_executed(&self, py: Python<'_>) -> PyResult<usize> {
        self.with_kitnet(py, KitNET::n_executed)
    }

    #[getter]
    fn num_autoencoders(&self, py: Python<'_>) -> PyResult<usize> {
        self.with_kitnet(py, KitNET::num_autoencoders)
    }

    #[getter]
    fn v(&self, py: Python<'_>) -> PyResult<Option<Vec<Vec<usize>>>> {
        self.with_kitnet(py, |kn| kn.feature_map().map(|s| s.to_vec()))
    }

    #[getter]
    fn feature_map(&self, py: Python<'_>) -> PyResult<Option<Vec<Vec<usize>>>> {
        self.v(py)
    }

    #[getter]
    fn phase(&self, py: Python<'_>) -> PyResult<&'static str> {
        self.with_kitnet(py, |kn| kn.phase().as_str())
    }

    #[getter]
    fn max_train_rmse(&self, py: Python<'_>) -> PyResult<f64> {
        self.with_kitnet(py, KitNET::max_train_rmse)
    }

    #[getter]
    fn log_normal_mean(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        self.with_kitnet(py, |kn| kn.log_normal_calibrator().mean())
    }

    #[getter]
    fn log_normal_std(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        self.with_kitnet(py, |kn| kn.log_normal_calibrator().std())
    }

    /// Returns the paper anomaly cutoff threshold `phi * beta`.
    #[pyo3(signature = (beta = 1.0))]
    fn threshold_phi(&self, py: Python<'_>, beta: f64) -> PyResult<f64> {
        self.with_kitnet(py, |kn| kn.threshold_phi(beta))
    }

    /// Returns `True` when `rmse >= phi * beta` and a positive training/calibration `phi` was observed.
    #[pyo3(signature = (rmse, beta = 1.0))]
    fn is_anomaly_phi(&self, py: Python<'_>, rmse: f64, beta: f64) -> PyResult<bool> {
        self.with_kitnet(py, |kn| kn.is_anomaly_phi(rmse, beta))
    }

    /// Returns the upper-tail log-normal anomaly p-value `P(S >= rmse)`, or `None` if uncalibrated.
    fn anomaly_p_value(&self, py: Python<'_>, rmse: f64) -> PyResult<Option<f64>> {
        self.with_kitnet(py, |kn| kn.anomaly_p_value(rmse))
    }

    /// Returns the log survival probability `ln(P(S >= rmse))`, or `None` if uncalibrated.
    fn anomaly_log_prob(&self, py: Python<'_>, rmse: f64) -> PyResult<Option<f64>> {
        self.with_kitnet(py, |kn| kn.anomaly_log_prob(rmse))
    }

    /// Returns the RMSE cutoff corresponding to false-alarm significance level `alpha` in `(0, 1)`.
    fn threshold_for_alpha(&self, py: Python<'_>, alpha: f64) -> PyResult<Option<f64>> {
        self.with_kitnet(py, |kn| kn.threshold_for_alpha(alpha))
    }

    /// Incorporates an additional benign RMSE sample into the log-normal calibrator.
    fn calibrate_benign(&mut self, py: Python<'_>, rmse: f64) -> PyResult<()> {
        self.with_kitnet_mut(py, |kn| kn.log_normal_calibrator_mut().update(rmse))
    }

    /// Processes a single 1D feature vector `x` (trains during grace periods, scores afterwards).
    fn process(&mut self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<f64> {
        with_f64_slice_py(x, |s| {
            self.with_kitnet_mut(py, |kn| kn.process(s))?
                .map_err(to_py_err)
        })
    }

    /// Forces a single training step on `x`.
    fn train(&mut self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<f64> {
        with_f64_slice_py(x, |s| {
            self.with_kitnet_mut(py, |kn| kn.train(s))?
                .map_err(to_py_err)
        })
    }

    /// Contamination-guarded training step: returns `(score, did_train)`.
    fn train_guarded(
        &mut self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        max_rmse: f64,
    ) -> PyResult<(f64, bool)> {
        with_f64_slice_py(x, |s| {
            self.with_kitnet_mut(py, |kn| kn.train_guarded(s, max_rmse))?
                .map_err(to_py_err)
        })
    }

    /// Forces anomaly-score execution on `x` (increments `n_executed`).
    fn execute(&mut self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<f64> {
        with_f64_slice_py(x, |s| {
            self.with_kitnet_mut(py, |kn| kn.execute(s))?
                .map_err(to_py_err)
        })
    }

    /// Evaluates the anomaly score (RMSE) of `x` immutably without mutating counters.
    fn score(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<f64> {
        with_f64_slice_py(x, |s| {
            self.with_kitnet(py, |kn| kn.score(s))?.map_err(to_py_err)
        })
    }

    /// Processes a 2D `(N, n_features)` NumPy `float64` matrix in Rust with GIL detached.
    fn process_batch<'py>(
        &mut self,
        py: Python<'py>,
        x_batch: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let scores = self.with_kitnet_mut(py, |detector| {
            run_kitnet_batch_vec(py, detector, x_batch, KitNET::process)
        })??;
        Ok(PyArray1::from_vec(py, scores))
    }

    /// Executes anomaly scoring on a 2D `(N, n_features)` NumPy `float64` matrix with GIL detached.
    fn execute_batch<'py>(
        &mut self,
        py: Python<'py>,
        x_batch: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let scores = self.with_kitnet_mut(py, |detector| {
            run_kitnet_batch_vec(py, detector, x_batch, KitNET::execute)
        })??;
        Ok(PyArray1::from_vec(py, scores))
    }

    /// Serializes the `KitNET` state to a JSON string.
    #[cfg(feature = "serde")]
    fn to_json(&self, py: Python<'_>) -> PyResult<String> {
        self.with_kitnet(py, KitNET::to_json)?.map_err(to_py_err)
    }

    /// Restores a `KitNET` detector from a JSON string.
    #[cfg(feature = "serde")]
    #[staticmethod]
    fn from_json(json: &str) -> PyResult<Self> {
        let inner = KitNET::from_json(json).map_err(to_py_err)?;
        Ok(Self::owned(inner))
    }

    /// Saves the `KitNET` state to a JSON file on disk.
    #[cfg(feature = "serde")]
    fn save(&self, py: Python<'_>, path: std::path::PathBuf) -> PyResult<()> {
        let json = self.to_json(py)?;
        write_text_file(&path, &json)
    }

    /// Loads a `KitNET` detector from a JSON file on disk.
    #[cfg(feature = "serde")]
    #[staticmethod]
    fn load(path: std::path::PathBuf) -> PyResult<Self> {
        let json = read_text_file(&path)?;
        Self::from_json(&json)
    }

    fn __traverse__(
        &self,
        visit: pyo3::PyVisit<'_>,
    ) -> std::result::Result<(), pyo3::PyTraverseError> {
        if let PyKitNetInner::Attached(parent) = &self.inner {
            visit.call(parent)?;
        }
        Ok(())
    }

    fn __clear__(&mut self) {
        if matches!(self.inner, PyKitNetInner::Attached(_)) {
            self.inner = PyKitNetInner::Detached;
        }
    }
}

/// Damped incremental stream statistics database (`incStatDB`).
#[pyclass(name = "IncStatDB", module = "kitsune_rs", subclass)]
#[derive(Clone)]
struct PyIncStatDB {
    inner: IncStatDB,
}

#[pymethods]
impl PyIncStatDB {
    #[new]
    #[pyo3(signature = (
        limit = None,
        default_lambda = None,
        *,
        mode = "compat",
        cutoff_weight = None,
        evict_on_full = false
    ))]
    fn new(
        limit: Option<&Bound<'_, PyAny>>,
        default_lambda: Option<f64>,
        mode: &str,
        cutoff_weight: Option<f64>,
        evict_on_full: bool,
    ) -> PyResult<Self> {
        let lim = parse_limit(limit)?.unwrap_or(usize::MAX);
        let lam = default_lambda.filter(|v| !v.is_nan());
        let parsed_mode = AfterImageMode::parse(mode).map_err(to_py_err)?;
        let mut inner = IncStatDB::new(lim, lam).map_err(to_py_err)?;
        inner.set_mode(parsed_mode);
        if cutoff_weight.is_some() || evict_on_full {
            inner
                .set_eviction_policy(cutoff_weight, evict_on_full)
                .map_err(to_py_err)?;
        }
        Ok(Self { inner })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    #[getter]
    fn mode(&self) -> &'static str {
        self.inner.mode().as_str()
    }

    #[getter]
    fn num_covs(&self) -> usize {
        self.inner.num_covs()
    }

    /// Decays all tracked streams to `cur_time` and removes records with `weight <= cutoff_weight`.
    fn clean_old_records(&mut self, cutoff_weight: f64, cur_time: f64) -> usize {
        self.inner.clean_old_records(cutoff_weight, cur_time)
    }

    /// Legacy `AfterImage.py` alias for `clean_old_records()`.
    #[pyo3(name = "cleanOutOldRecords")]
    fn clean_old_records_compat(&mut self, cutoff_weight: f64, cur_time: f64) -> usize {
        self.inner.clean_old_records(cutoff_weight, cur_time)
    }

    /// Updates stream `id` with `(t, v)` and returns `[weight, mean, var_or_std]`.
    #[pyo3(signature = (id, t, v, lambda_val = 1.0, is_type_diff = false))]
    fn update_get_1d_stats(
        &mut self,
        id: &str,
        t: f64,
        v: f64,
        lambda_val: f64,
        is_type_diff: bool,
    ) -> PyResult<[f64; 3]> {
        self.inner
            .update_get_1d_stats(id, t, v, lambda_val, is_type_diff)
            .map_err(to_py_err)
    }

    /// Legacy `AfterImage.py` alias for `update_get_1d_stats()`.
    #[allow(non_snake_case)]
    #[pyo3(name = "update_get_1D_Stats", signature = (ID, t, v, Lambda = 1.0, isTypeDiff = false))]
    fn update_get_1d_stats_compat(
        &mut self,
        ID: &str,
        t: f64,
        v: f64,
        Lambda: f64,
        isTypeDiff: bool,
    ) -> PyResult<[f64; 3]> {
        self.inner
            .update_get_1d_stats(ID, t, v, Lambda, isTypeDiff)
            .map_err(to_py_err)
    }

    /// Updates 1D + 2D stats for `(id1, id2)` and returns `[weight, mean, var_or_std, radius, magnitude, cov, pcc]`.
    #[pyo3(signature = (id1, id2, t1, v1, lambda_val = 1.0))]
    fn update_get_1d2d_stats(
        &mut self,
        id1: &str,
        id2: &str,
        t1: f64,
        v1: f64,
        lambda_val: f64,
    ) -> PyResult<[f64; 7]> {
        self.inner
            .update_get_1d2d_stats(id1, id2, t1, v1, lambda_val)
            .map_err(to_py_err)
    }

    /// Legacy `AfterImage.py` alias for `update_get_1d2d_stats()`.
    #[allow(non_snake_case)]
    #[pyo3(name = "update_get_1D2D_Stats", signature = (ID1, ID2, t1, v1, Lambda = 1.0))]
    fn update_get_1d2d_stats_compat(
        &mut self,
        ID1: &str,
        ID2: &str,
        t1: f64,
        v1: f64,
        Lambda: f64,
    ) -> PyResult<[f64; 7]> {
        self.inner
            .update_get_1d2d_stats(ID1, ID2, t1, v1, Lambda)
            .map_err(to_py_err)
    }

    /// Pulls current `[weight, mean, var_or_std]` for `id` without inserting a new observation
    /// (or `[nan, nan, nan]` if untracked).
    #[pyo3(signature = (id, lambda_val = 1.0))]
    fn get_1d_stats(&mut self, id: &str, lambda_val: f64) -> [f64; 3] {
        self.inner.get_1d_stats(id, lambda_val)
    }

    /// Legacy `AfterImage.py` alias for `get_1d_stats()`.
    #[allow(non_snake_case)]
    #[pyo3(name = "get_1D_Stats", signature = (ID, Lambda = 1.0))]
    fn get_1d_stats_compat(&mut self, ID: &str, Lambda: f64) -> [f64; 3] {
        self.inner.get_1d_stats(ID, Lambda)
    }

    /// Pulls current `[cov, pcc]` between `id1` and `id2` without inserting a new observation
    /// (or `[nan, nan]` if untracked).
    #[pyo3(signature = (id1, id2, lambda_val = 1.0))]
    fn get_2d_stats(&mut self, id1: &str, id2: &str, lambda_val: f64) -> [f64; 2] {
        self.inner.get_2d_stats(id1, id2, lambda_val)
    }

    /// Legacy `AfterImage.py` alias for `get_2d_stats()`.
    #[allow(non_snake_case)]
    #[pyo3(name = "get_2D_Stats", signature = (ID1, ID2, Lambda = 1.0))]
    fn get_2d_stats_compat(&mut self, ID1: &str, ID2: &str, Lambda: f64) -> [f64; 2] {
        self.inner.get_2d_stats(ID1, ID2, Lambda)
    }
}

enum PyNetStatInner {
    Owned(Box<NetStat>),
    AttachedFe(Py<PyFeatureExtractor>),
    AttachedKitsune(Py<PyKitsune>),
    Detached,
}

/// Network channel damped incremental statistics engine (`netStat`).
#[pyclass(name = "NetStat", module = "kitsune_rs", subclass)]
struct PyNetStat {
    inner: PyNetStatInner,
}

impl PyNetStat {
    fn owned(inner: NetStat) -> Self {
        Self {
            inner: PyNetStatInner::Owned(Box::new(inner)),
        }
    }

    fn with_net_stat<T>(&self, py: Python<'_>, f: impl FnOnce(&NetStat) -> T) -> PyResult<T> {
        match &self.inner {
            PyNetStatInner::Owned(ns) => Ok(f(ns)),
            PyNetStatInner::AttachedFe(fe) => {
                let guard = fe.try_borrow(py)?;
                guard.with_fe(py, |fe| f(fe.net_stat()))
            }
            PyNetStatInner::AttachedKitsune(parent) => {
                let guard = parent.try_borrow(py)?;
                Ok(f(guard.inner.feature_extractor().net_stat()))
            }
            PyNetStatInner::Detached => {
                Err(PyRuntimeError::new_err("NetStat view has been detached"))
            }
        }
    }

    fn with_net_stat_mut<T>(
        &mut self,
        py: Python<'_>,
        f: impl FnOnce(&mut NetStat) -> T,
    ) -> PyResult<T> {
        match &mut self.inner {
            PyNetStatInner::Owned(ns) => Ok(f(ns)),
            PyNetStatInner::AttachedFe(fe) => {
                let mut guard = fe.try_borrow_mut(py)?;
                guard.with_fe_mut(py, |fe| f(fe.net_stat_mut()))
            }
            PyNetStatInner::AttachedKitsune(parent) => {
                let mut guard = parent.try_borrow_mut(py)?;
                Ok(f(guard.inner.feature_extractor_mut().net_stat_mut()))
            }
            PyNetStatInner::Detached => {
                Err(PyRuntimeError::new_err("NetStat view has been detached"))
            }
        }
    }
}

#[pymethods]
impl PyNetStat {
    #[new]
    #[pyo3(signature = (
        lambdas = None,
        host_limit = None,
        host_simplex_limit = None,
        *,
        Lambdas = None,
        HostLimit = None,
        HostSimplexLimit = None,
        mode = "compat",
        max_entries = None,
        cleanup_interval = None,
        cutoff_weight = 1e-3,
        evict_on_full = false
    ))]
    #[allow(clippy::too_many_arguments, non_snake_case)]
    fn new(
        lambdas: Option<&Bound<'_, PyAny>>,
        host_limit: Option<usize>,
        host_simplex_limit: Option<usize>,
        Lambdas: Option<&Bound<'_, PyAny>>,
        HostLimit: Option<usize>,
        HostSimplexLimit: Option<usize>,
        mode: &str,
        max_entries: Option<usize>,
        cleanup_interval: Option<usize>,
        cutoff_weight: f64,
        evict_on_full: bool,
    ) -> PyResult<Self> {
        let lam = parse_lambdas(lambdas.or(Lambdas))?;
        let parsed_mode = AfterImageMode::parse(mode).map_err(to_py_err)?;
        let resolved_host_limit = host_limit.or(HostLimit).unwrap_or(255);
        let resolved_simplex_limit = host_simplex_limit.or(HostSimplexLimit);
        let cfg = KitsuneConfig {
            lambdas: lam,
            feature_mode: parsed_mode,
            max_entries,
            host_limit: Some(resolved_host_limit),
            host_simplex_limit: resolved_simplex_limit,
            cleanup_interval,
            cutoff_weight,
            evict_on_full,
            ..Default::default()
        };
        let inner = cfg.build_net_stat().map_err(to_py_err)?;
        Ok(Self::owned(inner))
    }

    #[getter]
    fn num_features(&self, py: Python<'_>) -> PyResult<usize> {
        self.with_net_stat(py, NetStat::num_features)
    }

    /// Returns a copy of the configured AfterImage decay factors (λ values).
    #[getter]
    fn lambdas(&self, py: Python<'_>) -> PyResult<Vec<f64>> {
        self.with_net_stat(py, |ns| ns.lambdas().to_vec())
    }

    /// Legacy `Kitsune-py` alias for `lambdas` (returns a copy of the decay factors).
    #[getter]
    #[pyo3(name = "Lambdas")]
    fn lambdas_compat(&self, py: Python<'_>) -> PyResult<Vec<f64>> {
        self.with_net_stat(py, |ns| ns.lambdas().to_vec())
    }

    #[getter]
    fn mode(&self, py: Python<'_>) -> PyResult<&'static str> {
        self.with_net_stat(py, |ns| ns.mode().as_str())
    }

    #[getter]
    fn total_entries(&self, py: Python<'_>) -> PyResult<usize> {
        self.with_net_stat(py, NetStat::total_entries)
    }

    #[getter]
    fn channel_limit(&self, py: Python<'_>) -> PyResult<usize> {
        self.with_net_stat(py, NetStat::channel_limit)
    }

    #[getter]
    fn max_entries(&self, py: Python<'_>) -> PyResult<Option<usize>> {
        self.with_net_stat(py, NetStat::max_entries)
    }

    /// Sets or clears a hard global entry budget (`>= 7`) partitioned across all sub-tables.
    fn set_max_entries(&mut self, py: Python<'_>, max_entries: Option<usize>) -> PyResult<()> {
        self.with_net_stat_mut(py, |ns| ns.set_max_entries(max_entries))?
            .map_err(to_py_err)
    }

    /// Configures periodic decayed-record cleanup and on-full eviction across all sub-tables.
    #[pyo3(signature = (cleanup_interval = None, cutoff_weight = 1e-3, evict_on_full = false))]
    fn set_eviction(
        &mut self,
        py: Python<'_>,
        cleanup_interval: Option<usize>,
        cutoff_weight: f64,
        evict_on_full: bool,
    ) -> PyResult<()> {
        self.with_net_stat_mut(py, |ns| {
            ns.set_eviction(cleanup_interval, cutoff_weight, evict_on_full)
        })?
        .map_err(to_py_err)
    }

    /// Decays all tables to `cur_time` and removes entries with `weight <= cutoff_weight`.
    fn clean_old_records(
        &mut self,
        py: Python<'_>,
        cutoff_weight: f64,
        cur_time: f64,
    ) -> PyResult<usize> {
        self.with_net_stat_mut(py, |ns| ns.clean_old_records(cutoff_weight, cur_time))
    }

    /// Serializes this `NetStat` state to a JSON string.
    #[cfg(feature = "serde")]
    fn to_json(&self, py: Python<'_>) -> PyResult<String> {
        self.with_net_stat(py, NetStat::to_json)?.map_err(to_py_err)
    }

    /// Restores a `NetStat` instance from a JSON string.
    #[cfg(feature = "serde")]
    #[staticmethod]
    fn from_json(json: &str) -> PyResult<Self> {
        let inner = NetStat::from_json(json).map_err(to_py_err)?;
        Ok(Self::owned(inner))
    }

    /// Saves this `NetStat` state to a JSON file on disk.
    #[cfg(feature = "serde")]
    fn save(&self, py: Python<'_>, path: std::path::PathBuf) -> PyResult<()> {
        let json = self.to_json(py)?;
        write_text_file(&path, &json)
    }

    /// Loads a `NetStat` instance from a JSON file on disk.
    #[cfg(feature = "serde")]
    #[staticmethod]
    fn load(path: std::path::PathBuf) -> PyResult<Self> {
        let json = read_text_file(&path)?;
        Self::from_json(&json)
    }

    /// Updates channel statistics for a single packet and returns its 1D NumPy feature vector.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (ip_type, src_mac, dst_mac, src_ip, src_protocol, dst_ip, dst_protocol, datagram_size, timestamp))]
    fn update_get_stats<'py>(
        &mut self,
        py: Python<'py>,
        ip_type: Option<&Bound<'py, PyAny>>,
        src_mac: &str,
        dst_mac: &str,
        src_ip: &str,
        src_protocol: &str,
        dst_ip: &str,
        dst_protocol: &str,
        datagram_size: f64,
        timestamp: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let _ = ip_type;
        let vec = self
            .with_net_stat_mut(py, |ns| {
                ns.update_get_stats(
                    src_mac,
                    dst_mac,
                    src_ip,
                    src_protocol,
                    dst_ip,
                    dst_protocol,
                    datagram_size,
                    timestamp,
                )
            })?
            .map_err(to_py_err)?;
        Ok(PyArray1::from_vec(py, vec))
    }

    /// Legacy `Kitsune-py` alias for `update_get_stats()`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(name = "updateGetStats", signature = (ip_type, src_mac, dst_mac, src_ip, src_protocol, dst_ip, dst_protocol, datagram_size, timestamp))]
    fn update_get_stats_compat<'py>(
        &mut self,
        py: Python<'py>,
        ip_type: Option<&Bound<'py, PyAny>>,
        src_mac: &str,
        dst_mac: &str,
        src_ip: &str,
        src_protocol: &str,
        dst_ip: &str,
        dst_protocol: &str,
        datagram_size: f64,
        timestamp: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        self.update_get_stats(
            py,
            ip_type,
            src_mac,
            dst_mac,
            src_ip,
            src_protocol,
            dst_ip,
            dst_protocol,
            datagram_size,
            timestamp,
        )
    }

    /// Returns the ordered list of AfterImage feature column names.
    fn get_net_stat_headers(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        self.with_net_stat(py, NetStat::get_net_stat_headers)
    }

    /// Legacy `Kitsune-py` alias for `get_net_stat_headers()`.
    #[pyo3(name = "getNetStatHeaders")]
    fn get_net_stat_headers_compat(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        self.with_net_stat(py, NetStat::get_net_stat_headers)
    }

    fn __traverse__(
        &self,
        visit: pyo3::PyVisit<'_>,
    ) -> std::result::Result<(), pyo3::PyTraverseError> {
        match &self.inner {
            PyNetStatInner::AttachedFe(fe) => visit.call(fe)?,
            PyNetStatInner::AttachedKitsune(parent) => visit.call(parent)?,
            PyNetStatInner::Owned(_) | PyNetStatInner::Detached => {}
        }
        Ok(())
    }

    fn __clear__(&mut self) {
        if matches!(
            self.inner,
            PyNetStatInner::AttachedFe(_) | PyNetStatInner::AttachedKitsune(_)
        ) {
            self.inner = PyNetStatInner::Detached;
        }
    }
}

enum PyFeatureExtractorInner {
    Owned(Box<FeatureExtractor<PyPacketReader>>),
    Attached(Py<PyKitsune>),
    Detached,
}

/// Streaming packet feature extractor (`FE` in `FeatureExtractor.py`).
#[pyclass(name = "FeatureExtractor", module = "kitsune_rs", subclass)]
struct PyFeatureExtractor {
    inner: PyFeatureExtractorInner,
}

impl PyFeatureExtractor {
    fn with_fe<T>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&FeatureExtractor<PyPacketReader>) -> T,
    ) -> PyResult<T> {
        match &self.inner {
            PyFeatureExtractorInner::Owned(fe) => Ok(f(fe)),
            PyFeatureExtractorInner::Attached(parent) => {
                let guard = parent.try_borrow(py)?;
                Ok(f(guard.inner.feature_extractor()))
            }
            PyFeatureExtractorInner::Detached => Err(PyRuntimeError::new_err(
                "FeatureExtractor view has been detached",
            )),
        }
    }

    fn with_fe_mut<T>(
        &mut self,
        py: Python<'_>,
        f: impl FnOnce(&mut FeatureExtractor<PyPacketReader>) -> T,
    ) -> PyResult<T> {
        match &mut self.inner {
            PyFeatureExtractorInner::Owned(fe) => Ok(f(fe)),
            PyFeatureExtractorInner::Attached(parent) => {
                let mut guard = parent.try_borrow_mut(py)?;
                Ok(f(guard.inner.feature_extractor_mut()))
            }
            PyFeatureExtractorInner::Detached => Err(PyRuntimeError::new_err(
                "FeatureExtractor view has been detached",
            )),
        }
    }
}

#[pymethods]
impl PyFeatureExtractor {
    #[new]
    #[pyo3(signature = (
        file_path,
        limit = None,
        lambdas = None,
        *,
        mode = "compat",
        format = None,
        max_entries = None,
        host_limit = None,
        host_simplex_limit = None,
        cleanup_interval = None,
        cutoff_weight = 1e-3,
        evict_on_full = false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        file_path: std::path::PathBuf,
        limit: Option<&Bound<'_, PyAny>>,
        lambdas: Option<&Bound<'_, PyAny>>,
        mode: &str,
        format: Option<&str>,
        max_entries: Option<usize>,
        host_limit: Option<usize>,
        host_simplex_limit: Option<usize>,
        cleanup_interval: Option<usize>,
        cutoff_weight: f64,
        evict_on_full: bool,
    ) -> PyResult<Self> {
        let cfg = KitsuneConfig {
            limit: parse_limit(limit)?,
            lambdas: parse_lambdas(lambdas)?,
            feature_mode: AfterImageMode::parse(mode).map_err(to_py_err)?,
            max_entries,
            host_limit,
            host_simplex_limit,
            cleanup_interval,
            cutoff_weight,
            evict_on_full,
            ..Default::default()
        };
        let inner = open_feature_extractor(&file_path, format, &cfg)?;
        Ok(Self {
            inner: PyFeatureExtractorInner::Owned(Box::new(inner)),
        })
    }

    #[getter]
    fn mode(&self, py: Python<'_>) -> PyResult<&'static str> {
        self.with_fe(py, |fe| fe.net_stat().mode().as_str())
    }

    #[getter]
    fn total_entries(&self, py: Python<'_>) -> PyResult<usize> {
        self.with_fe(py, |fe| fe.net_stat().total_entries())
    }

    #[getter]
    fn max_entries(&self, py: Python<'_>) -> PyResult<Option<usize>> {
        self.with_fe(py, |fe| fe.net_stat().max_entries())
    }

    /// Sets or clears a hard global entry cap (`>= 7`) across all underlying AfterImage tables.
    fn set_max_entries(&mut self, py: Python<'_>, max_entries: Option<usize>) -> PyResult<()> {
        self.with_fe_mut(py, |fe| fe.set_max_entries(max_entries))?
            .map_err(to_py_err)
    }

    /// Configures periodic decayed-record cleanup and on-full eviction across all underlying
    /// AfterImage tables.
    #[pyo3(signature = (cleanup_interval = None, cutoff_weight = 1e-3, evict_on_full = false))]
    fn set_eviction(
        &mut self,
        py: Python<'_>,
        cleanup_interval: Option<usize>,
        cutoff_weight: f64,
        evict_on_full: bool,
    ) -> PyResult<()> {
        self.with_fe_mut(py, |fe| {
            fe.set_eviction(cleanup_interval, cutoff_weight, evict_on_full)
        })?
        .map_err(to_py_err)
    }

    /// Decays all tracked AfterImage stream tables to `cur_time` and removes records with
    /// `weight <= cutoff_weight`. Returns the total number of 1D entries evicted.
    fn clean_old_records(
        &mut self,
        py: Python<'_>,
        cutoff_weight: f64,
        cur_time: f64,
    ) -> PyResult<usize> {
        self.with_fe_mut(py, |fe| fe.clean_old_records(cutoff_weight, cur_time))
    }

    /// Returns the number of features produced per packet (`20 * L` in `compat`, `23 * L` in
    /// `paper`; `100` / `115` for the default 5 λ windows).
    fn get_num_features(&self, py: Python<'_>) -> PyResult<usize> {
        self.with_fe(py, FeatureExtractor::num_features)
    }

    /// Returns the ordered list of AfterImage feature column names.
    fn get_headers(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        self.with_fe(py, FeatureExtractor::feature_headers)
    }

    #[getter]
    fn format(&self, py: Python<'_>) -> PyResult<&'static str> {
        self.with_fe(py, |fe| fe.format().as_str())
    }

    #[getter]
    fn packets_processed(&self, py: Python<'_>) -> PyResult<usize> {
        self.with_fe(py, FeatureExtractor::packets_processed)
    }

    /// Legacy `FeatureExtractor.py` alias for `packets_processed`.
    #[getter]
    #[pyo3(name = "curPacketIndx")]
    fn packets_processed_compat(&self, py: Python<'_>) -> PyResult<usize> {
        self.with_fe(py, FeatureExtractor::packets_processed)
    }

    /// Returns a cloned snapshot of the underlying AfterImage `NetStat` engine.
    ///
    /// Mutations to the returned object do not affect this live `FeatureExtractor`.
    fn clone_net_stat(&self, py: Python<'_>) -> PyResult<PyNetStat> {
        self.with_fe(py, |fe| PyNetStat::owned(fe.net_stat().clone()))
    }

    /// Legacy `FeatureExtractor.py` alias returning a live `NetStat` view attached to this extractor.
    ///
    /// Reads and mutates the same underlying `NetStat` engine as this `FeatureExtractor`
    /// (and its parent `Kitsune` pipeline when accessed via `Kitsune.FE`).
    #[getter]
    fn nstat(slf: Bound<'_, Self>) -> PyResult<PyNetStat> {
        let py = slf.py();
        let attached_kitsune = {
            let guard = slf.try_borrow()?;
            match &guard.inner {
                PyFeatureExtractorInner::Owned(_) => None,
                PyFeatureExtractorInner::Attached(parent) => Some(parent.clone_ref(py)),
                PyFeatureExtractorInner::Detached => {
                    return Err(PyRuntimeError::new_err(
                        "FeatureExtractor view has been detached",
                    ));
                }
            }
        };
        let inner = match attached_kitsune {
            Some(parent) => PyNetStatInner::AttachedKitsune(parent),
            None => PyNetStatInner::AttachedFe(slf.unbind()),
        };
        Ok(PyNetStat { inner })
    }

    /// Returns the next packet's feature vector (`100`-dim in `compat`, `115`-dim in
    /// `paper` for default lambdas) as a 1D NumPy array, or an empty 1D NumPy array at EOF.
    fn get_next_vector<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let next = self
            .with_fe_mut(py, FeatureExtractor::next_vector)?
            .map_err(to_py_err)?;
        match next {
            Some(vec) => Ok(PyArray1::from_vec(py, vec)),
            None => Ok(PyArray1::from_vec(py, Vec::new())),
        }
    }

    /// Extracts all remaining packets in Rust (releasing the GIL) and returns a 2D `(M, F)` NumPy array.
    fn extract_all<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (rows, n_feat, flat) = self.with_fe_mut(py, |fe| {
            let n_feat = fe.num_features();
            let (rows, flat) = py
                .detach(|| {
                    let mut flat = Vec::new();
                    let mut row_buf = vec![0.0; n_feat];
                    let mut count = 0usize;
                    while fe
                        .next_vector_into(&mut row_buf)
                        .map_err(BatchError::Kitsune)?
                    {
                        flat.extend_from_slice(&row_buf);
                        count += 1;
                        check_batch_signals(count)?;
                    }
                    Ok::<(usize, Vec<f64>), BatchError>((count, flat))
                })
                .map_err(BatchError::into_py_err)?;
            Ok::<(usize, usize, Vec<f64>), PyErr>((rows, n_feat, flat))
        })??;

        let arr1 = PyArray1::from_vec(py, flat);
        arr1.reshape([rows, n_feat])
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    /// Closes the underlying capture file handle immediately.
    fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        self.with_fe_mut(py, FeatureExtractor::close)
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    #[pyo3(signature = (_exc_type = None, _exc = None, _tb = None))]
    fn __exit__(
        &mut self,
        py: Python<'_>,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc: Option<&Bound<'_, PyAny>>,
        _tb: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        self.close(py)
    }

    fn __traverse__(
        &self,
        visit: pyo3::PyVisit<'_>,
    ) -> std::result::Result<(), pyo3::PyTraverseError> {
        if let PyFeatureExtractorInner::Attached(parent) = &self.inner {
            visit.call(parent)?;
        }
        Ok(())
    }

    fn __clear__(&mut self) {
        if matches!(self.inner, PyFeatureExtractorInner::Attached(_)) {
            self.inner = PyFeatureExtractorInner::Detached;
        }
    }
}

/// End-to-end online network intrusion detection pipeline (`Kitsune`).
#[pyclass(name = "Kitsune", module = "kitsune_rs", subclass)]
struct PyKitsune {
    inner: Kitsune<PyPacketReader>,
}

#[pymethods]
impl PyKitsune {
    #[new]
    #[pyo3(signature = (
        file_path,
        limit = None,
        max_autoencoder_size = 10,
        FM_grace_period = None,
        AD_grace_period = 10_000,
        learning_rate = 0.1,
        hidden_ratio = 0.75,
        *,
        fm_grace_period = None,
        ad_grace_period = None,
        cal_grace_period = 0,
        train_threshold = None,
        extend_grace_on_skip = false,
        feature_map = None,
        lambdas = None,
        seed = 1234,
        mode = "compat",
        format = None,
        model = None,
        max_entries = None,
        host_limit = None,
        host_simplex_limit = None,
        cleanup_interval = None,
        cutoff_weight = 1e-3,
        evict_on_full = false
    ))]
    #[allow(clippy::too_many_arguments, non_snake_case)]
    fn new(
        py: Python<'_>,
        file_path: std::path::PathBuf,
        limit: Option<&Bound<'_, PyAny>>,
        max_autoencoder_size: usize,
        FM_grace_period: Option<usize>,
        AD_grace_period: usize,
        learning_rate: f64,
        hidden_ratio: f64,
        fm_grace_period: Option<usize>,
        ad_grace_period: Option<usize>,
        cal_grace_period: usize,
        train_threshold: Option<f64>,
        extend_grace_on_skip: bool,
        feature_map: Option<Vec<Vec<usize>>>,
        lambdas: Option<&Bound<'_, PyAny>>,
        seed: u32,
        mode: &str,
        format: Option<&str>,
        model: Option<&PyKitNET>,
        max_entries: Option<usize>,
        host_limit: Option<usize>,
        host_simplex_limit: Option<usize>,
        cleanup_interval: Option<usize>,
        cutoff_weight: f64,
        evict_on_full: bool,
    ) -> PyResult<Self> {
        let config = KitsuneConfig {
            limit: parse_limit(limit)?,
            max_autoencoder_size,
            fm_grace_period: fm_grace_period.or(FM_grace_period),
            ad_grace_period: ad_grace_period.unwrap_or(AD_grace_period),
            cal_grace_period,
            train_threshold,
            extend_grace_on_skip,
            learning_rate,
            hidden_ratio,
            feature_map,
            lambdas: parse_lambdas(lambdas)?,
            feature_mode: AfterImageMode::parse(mode).map_err(to_py_err)?,
            max_entries,
            host_limit,
            host_simplex_limit,
            cleanup_interval,
            cutoff_weight,
            evict_on_full,
            seed,
        };
        let fe = open_feature_extractor(&file_path, format, &config)?;
        let inner = match model {
            Some(pretrained) => {
                let cloned = pretrained.with_kitnet(py, Clone::clone)?;
                Kitsune::from_feature_extractor_with_model(fe, cloned).map_err(to_py_err)?
            }
            None => Kitsune::from_feature_extractor(fe, config).map_err(to_py_err)?,
        };
        Ok(Self { inner })
    }

    /// Opens a packet source using a warm-restart JSON snapshot string (`KitNET` + `NetStat`).
    #[cfg(feature = "serde")]
    #[staticmethod]
    #[pyo3(signature = (
        file_path,
        state_json,
        *,
        limit = None,
        format = None,
        max_entries = None,
        cleanup_interval = None,
        cutoff_weight = None,
        evict_on_full = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn from_state_json(
        file_path: std::path::PathBuf,
        state_json: &str,
        limit: Option<&Bound<'_, PyAny>>,
        format: Option<&str>,
        max_entries: Option<usize>,
        cleanup_interval: Option<usize>,
        cutoff_weight: Option<f64>,
        evict_on_full: Option<bool>,
    ) -> PyResult<Self> {
        let lim = parse_limit(limit)?;
        let mut snap = KitsuneSnapshot::from_json(state_json).map_err(to_py_err)?;
        if let Some(budget) = max_entries {
            snap.net_stat
                .set_max_entries(Some(budget))
                .map_err(to_py_err)?;
        }
        if cleanup_interval.is_some() || cutoff_weight.is_some() || evict_on_full.is_some() {
            let eff_cleanup = cleanup_interval.or_else(|| snap.net_stat.cleanup_interval());
            let eff_cutoff = cutoff_weight.unwrap_or_else(|| snap.net_stat.cutoff_weight());
            let eff_evict = evict_on_full.unwrap_or_else(|| snap.net_stat.evict_on_full());
            snap.net_stat
                .set_eviction(eff_cleanup, eff_cutoff, eff_evict)
                .map_err(to_py_err)?;
        }
        let source = open_packet_source(&file_path, format).map_err(to_py_err)?;
        let fe = FeatureExtractor::from_source(source, lim, snap.net_stat);
        let inner =
            Kitsune::from_feature_extractor_with_model(fe, snap.kitnet).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    /// Opens a packet source using a warm-restart state snapshot file (`KitNET` + `NetStat`).
    #[cfg(feature = "serde")]
    #[staticmethod]
    #[pyo3(signature = (
        file_path,
        state_path,
        *,
        limit = None,
        format = None,
        max_entries = None,
        cleanup_interval = None,
        cutoff_weight = None,
        evict_on_full = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn from_state(
        file_path: std::path::PathBuf,
        state_path: std::path::PathBuf,
        limit: Option<&Bound<'_, PyAny>>,
        format: Option<&str>,
        max_entries: Option<usize>,
        cleanup_interval: Option<usize>,
        cutoff_weight: Option<f64>,
        evict_on_full: Option<bool>,
    ) -> PyResult<Self> {
        let json = read_text_file(&state_path)?;
        Self::from_state_json(
            file_path,
            &json,
            limit,
            format,
            max_entries,
            cleanup_interval,
            cutoff_weight,
            evict_on_full,
        )
    }

    /// Closes the underlying capture file handle immediately while keeping the trained model accessible.
    fn close(&mut self) {
        self.inner.close();
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    #[pyo3(signature = (_exc_type = None, _exc = None, _tb = None))]
    fn __exit__(
        &mut self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc: Option<&Bound<'_, PyAny>>,
        _tb: Option<&Bound<'_, PyAny>>,
    ) {
        self.inner.close();
    }

    /// Processes the next packet and returns its RMSE score, or `-1.0` at EOF
    /// (drop-in compatible with `Kitsune-py`).
    fn proc_next_packet(&mut self) -> PyResult<f64> {
        match self.inner.proc_next_packet().map_err(to_py_err)? {
            Some(rmse) => Ok(rmse),
            None => Ok(-1.0),
        }
    }

    /// Processes the next packet and returns its RMSE score, or `None` at EOF.
    fn next_packet(&mut self) -> PyResult<Option<f64>> {
        self.inner.proc_next_packet().map_err(to_py_err)
    }

    /// Processes the next packet and returns `(packet_index, rmse, timestamp, frame_len, src_ip, src_proto, dst_ip, dst_proto)`,
    /// or `None` at EOF.
    #[allow(clippy::type_complexity)]
    fn proc_next_packet_with_meta(
        &mut self,
    ) -> PyResult<Option<(usize, f64, f64, u32, String, String, String, String)>> {
        match self.inner.proc_next_packet_with_meta().map_err(to_py_err)? {
            Some((idx, rmse, pkt)) => Ok(Some((
                idx,
                rmse,
                pkt.timestamp,
                pkt.frame_len,
                pkt.src_ip.clone(),
                pkt.src_proto.clone(),
                pkt.dst_ip.clone(),
                pkt.dst_proto.clone(),
            ))),
            None => Ok(None),
        }
    }

    /// Processes up to `batch_size` packets in Rust (releasing the GIL) and returns a 1D NumPy array.
    fn process_batch<'py>(
        &mut self,
        py: Python<'py>,
        batch_size: usize,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let kitsune = &mut self.inner;
        let scores = py
            .detach(|| {
                let mut out = Vec::with_capacity(batch_size.min(65536));
                for i in 0..batch_size {
                    check_batch_signals(i)?;
                    match kitsune.proc_next_packet().map_err(BatchError::Kitsune)? {
                        Some(r) => out.push(r),
                        None => break,
                    }
                }
                Ok::<Vec<f64>, BatchError>(out)
            })
            .map_err(BatchError::into_py_err)?;
        Ok(PyArray1::from_vec(py, scores))
    }

    /// Processes all remaining packets in Rust (releasing the GIL) and returns a 1D NumPy `float64` array.
    fn process_all<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let kitsune = &mut self.inner;
        let scores = py
            .detach(|| {
                let mut out = Vec::new();
                while let Some(r) = kitsune.proc_next_packet().map_err(BatchError::Kitsune)? {
                    out.push(r);
                    check_batch_signals(out.len())?;
                }
                Ok::<Vec<f64>, BatchError>(out)
            })
            .map_err(BatchError::into_py_err)?;
        Ok(PyArray1::from_vec(py, scores))
    }

    #[getter]
    fn format(&self) -> &'static str {
        self.inner.feature_extractor().format().as_str()
    }

    #[getter]
    fn mode(&self) -> &'static str {
        self.inner.feature_extractor().net_stat().mode().as_str()
    }

    #[getter]
    fn phase(&self) -> &'static str {
        self.inner.anom_detector().phase().as_str()
    }

    #[getter]
    fn max_train_rmse(&self) -> f64 {
        self.inner.anom_detector().max_train_rmse()
    }

    #[getter]
    fn cal_grace_period(&self) -> usize {
        self.inner.anom_detector().cal_grace_period()
    }

    #[getter]
    fn remaining_grace_packets(&self) -> usize {
        self.inner.anom_detector().remaining_grace_packets()
    }

    #[getter]
    fn n_skipped_contaminated(&self) -> usize {
        self.inner.anom_detector().n_skipped_contaminated()
    }

    #[getter]
    fn extend_grace_on_skip(&self) -> bool {
        self.inner.anom_detector().extend_grace_on_skip()
    }

    #[getter]
    fn n_effective_ad_trained(&self) -> usize {
        self.inner.anom_detector().n_effective_ad_trained()
    }

    #[getter]
    fn n_executed(&self) -> usize {
        self.inner.anom_detector().n_executed()
    }

    #[getter]
    fn max_entries(&self) -> Option<usize> {
        self.inner.feature_extractor().net_stat().max_entries()
    }

    #[getter]
    fn log_normal_mean(&self) -> Option<f64> {
        self.inner.anom_detector().log_normal_calibrator().mean()
    }

    #[getter]
    fn log_normal_std(&self) -> Option<f64> {
        self.inner.anom_detector().log_normal_calibrator().std()
    }

    /// Paper anomaly cutoff threshold `φ · β` (zero-clone direct query on the live detector).
    #[pyo3(signature = (beta = 1.0))]
    fn threshold_phi(&self, beta: f64) -> f64 {
        self.inner.anom_detector().threshold_phi(beta)
    }

    /// Returns `True` when `rmse >= φ · β` (zero-clone direct query on the live detector).
    #[pyo3(signature = (rmse, beta = 1.0))]
    fn is_anomaly_phi(&self, rmse: f64, beta: f64) -> bool {
        self.inner.anom_detector().is_anomaly_phi(rmse, beta)
    }

    /// Upper-tail log-normal anomaly p-value `P(S >= rmse)` (zero-clone direct query).
    fn anomaly_p_value(&self, rmse: f64) -> Option<f64> {
        self.inner.anom_detector().anomaly_p_value(rmse)
    }

    /// Log survival probability `ln(P(S >= rmse))` (zero-clone direct query).
    fn anomaly_log_prob(&self, rmse: f64) -> Option<f64> {
        self.inner.anom_detector().anomaly_log_prob(rmse)
    }

    /// RMSE anomaly threshold for false-alarm significance level `alpha` in `(0, 1)`.
    fn threshold_for_alpha(&self, alpha: f64) -> Option<f64> {
        self.inner.anom_detector().threshold_for_alpha(alpha)
    }

    /// Updates the live `KitNET` log-normal calibrator in place with a benign RMSE sample.
    fn calibrate_benign(&mut self, rmse: f64) {
        self.inner.calibrate_benign(rmse);
    }

    /// Sets or clears a hard global entry cap (`>= 7`) across all underlying AfterImage tables.
    fn set_max_entries(&mut self, max_entries: Option<usize>) -> PyResult<()> {
        self.inner.set_max_entries(max_entries).map_err(to_py_err)
    }

    /// Configures periodic decayed-record cleanup and on-full eviction across all underlying
    /// AfterImage tables.
    #[pyo3(signature = (cleanup_interval = None, cutoff_weight = 1e-3, evict_on_full = false))]
    fn set_eviction(
        &mut self,
        cleanup_interval: Option<usize>,
        cutoff_weight: f64,
        evict_on_full: bool,
    ) -> PyResult<()> {
        self.inner
            .set_eviction(cleanup_interval, cutoff_weight, evict_on_full)
            .map_err(to_py_err)
    }

    /// Decays all tracked AfterImage stream tables to `cur_time` and removes records with
    /// `weight <= cutoff_weight`. Returns the total number of 1D entries evicted.
    fn clean_old_records(&mut self, cutoff_weight: f64, cur_time: f64) -> usize {
        self.inner.clean_old_records(cutoff_weight, cur_time)
    }

    /// Serializes the live `KitNET` model to a JSON string without cloning.
    #[cfg(feature = "serde")]
    fn to_model_json(&self) -> PyResult<String> {
        self.inner.anom_detector().to_json().map_err(to_py_err)
    }

    /// Saves the live `KitNET` model to a JSON file on disk without cloning.
    #[cfg(feature = "serde")]
    fn save_model(&self, path: std::path::PathBuf) -> PyResult<()> {
        let json = self.inner.anom_detector().to_json().map_err(to_py_err)?;
        write_text_file(&path, &json)
    }

    /// Serializes both `KitNET` and live `NetStat` state to a warm-restart JSON string without cloning.
    #[cfg(feature = "serde")]
    fn to_state_json(&self) -> PyResult<String> {
        self.inner.snapshot_to_json().map_err(to_py_err)
    }

    /// Saves a complete warm-restart state snapshot (`KitNET` + `NetStat`) to disk without cloning.
    #[cfg(feature = "serde")]
    fn save_state(&self, path: std::path::PathBuf) -> PyResult<()> {
        let json = self.inner.snapshot_to_json().map_err(to_py_err)?;
        write_text_file(&path, &json)
    }

    /// Returns a cloned snapshot of the underlying AfterImage `NetStat` engine.
    ///
    /// Mutations to the returned object do not affect this live `Kitsune` pipeline.
    fn clone_net_stat(&self) -> PyNetStat {
        PyNetStat::owned(self.inner.feature_extractor().net_stat().clone())
    }

    #[getter]
    fn total_entries(&self) -> usize {
        self.inner.feature_extractor().net_stat().total_entries()
    }

    #[getter]
    fn packets_processed(&self) -> usize {
        self.inner.packets_processed()
    }

    /// Legacy `FeatureExtractor.py` alias for `packets_processed`.
    #[getter]
    #[pyo3(name = "curPacketIndx")]
    fn packets_processed_compat(&self) -> usize {
        self.inner.packets_processed()
    }

    #[getter]
    fn num_features(&self) -> usize {
        self.inner.num_features()
    }

    #[getter]
    fn feature_map(&self) -> Option<Vec<Vec<usize>>> {
        self.inner.anom_detector().feature_map().map(|s| s.to_vec())
    }

    #[getter]
    fn num_autoencoders(&self) -> usize {
        self.inner.anom_detector().num_autoencoders()
    }

    /// Returns a cloned snapshot of the underlying `KitNET` anomaly detector.
    ///
    /// Mutations to the returned object do not affect this live `Kitsune` pipeline.
    fn clone_anom_detector(&self) -> PyKitNET {
        PyKitNET::owned(self.inner.anom_detector().clone())
    }

    /// Legacy `Kitsune-py` alias returning a live `FeatureExtractor` view attached to this pipeline.
    ///
    /// Reads and advances the same underlying packet stream and `NetStat` state as this `Kitsune` instance.
    #[getter]
    #[pyo3(name = "FE")]
    fn fe_compat(slf: Bound<'_, Self>) -> PyFeatureExtractor {
        PyFeatureExtractor {
            inner: PyFeatureExtractorInner::Attached(slf.unbind()),
        }
    }

    /// Legacy `Kitsune-py` alias returning a live `KitNET` view attached to this pipeline.
    ///
    /// Reads and mutates the same underlying `KitNET` anomaly detector as this `Kitsune` instance.
    #[getter]
    #[pyo3(name = "AnomDetector")]
    fn anom_detector_compat(slf: Bound<'_, Self>) -> PyKitNET {
        PyKitNET {
            inner: PyKitNetInner::Attached(slf.unbind()),
        }
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self) -> PyResult<Option<f64>> {
        self.inner.proc_next_packet().map_err(to_py_err)
    }
}

#[cfg(feature = "cli")]
#[derive(Clone, Default)]
struct CliInterruptState {
    err: std::sync::Arc<std::sync::Mutex<Option<PyErr>>>,
}

#[cfg(feature = "cli")]
impl CliInterruptState {
    fn is_interrupted(&self) -> bool {
        self.err.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }

    fn record_err(&self, py_err: PyErr) {
        let mut slot = self.err.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(py_err);
        }
    }

    fn take_err(&self) -> Option<PyErr> {
        self.err.lock().unwrap_or_else(|e| e.into_inner()).take()
    }

    fn check_signals(&self) -> bool {
        if self.is_interrupted() {
            return true;
        }
        Python::attach(|py| match py.check_signals() {
            Ok(()) => false,
            Err(err) => {
                self.record_err(err);
                true
            }
        })
    }

    fn map_py_io_err(&self, py: Python<'_>, err: PyErr) -> io::Error {
        if err.is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>(py) {
            self.record_err(err);
            return io::Error::other("interrupted");
        }
        if err.is_instance_of::<pyo3::exceptions::PyBrokenPipeError>(py) {
            return io::Error::new(io::ErrorKind::BrokenPipe, err.to_string());
        }
        if let Err(sig_err) = py.check_signals() {
            self.record_err(sig_err);
            return io::Error::other("interrupted");
        }
        io::Error::other(err.to_string())
    }
}

#[cfg(feature = "cli")]
struct PyTextWriter {
    stream: Py<PyAny>,
    pending: Vec<u8>,
    interrupt: CliInterruptState,
}

#[cfg(feature = "cli")]
impl PyTextWriter {
    fn new(stream: Py<PyAny>, interrupt: CliInterruptState) -> Self {
        Self {
            stream,
            pending: Vec::new(),
            interrupt,
        }
    }

    fn write_str_to_py(&self, text: &str) -> io::Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        Python::attach(|py| {
            self.stream
                .bind(py)
                .call_method1("write", (text,))
                .map(|_| ())
                .map_err(|e| self.interrupt.map_py_io_err(py, e))
        })
    }
}

#[cfg(feature = "cli")]
impl Write for PyTextWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.pending.is_empty() {
            if let Ok(s) = std::str::from_utf8(buf) {
                self.write_str_to_py(s)?;
                return Ok(buf.len());
            }
        }

        self.pending.extend_from_slice(buf);
        let mut consumed = 0usize;
        let mut result = Ok(buf.len());
        while consumed < self.pending.len() {
            match std::str::from_utf8(&self.pending[consumed..]) {
                Ok(s) => {
                    if let Err(e) = self.write_str_to_py(s) {
                        result = Err(e);
                        break;
                    }
                    consumed = self.pending.len();
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        if let Ok(valid) =
                            std::str::from_utf8(&self.pending[consumed..consumed + valid_up_to])
                        {
                            if let Err(e) = self.write_str_to_py(valid) {
                                result = Err(e);
                                break;
                            }
                        }
                        consumed += valid_up_to;
                    }
                    if let Some(invalid_len) = err.error_len() {
                        if let Err(e) = self.write_str_to_py("\u{FFFD}") {
                            result = Err(e);
                            break;
                        }
                        consumed += invalid_len;
                    } else {
                        break;
                    }
                }
            }
        }
        if consumed > 0 {
            self.pending.drain(..consumed);
        }
        result
    }

    fn flush(&mut self) -> io::Result<()> {
        if !self.pending.is_empty() {
            let lossy = String::from_utf8_lossy(&self.pending).into_owned();
            self.pending.clear();
            self.write_str_to_py(&lossy)?;
        }
        Python::attach(|py| {
            let bound = self.stream.bind(py);
            if bound.hasattr("flush").unwrap_or(false) {
                bound
                    .call_method0("flush")
                    .map(|_| ())
                    .map_err(|e| self.interrupt.map_py_io_err(py, e))
            } else {
                Ok(())
            }
        })
    }
}

#[cfg(feature = "cli")]
enum CliWriter {
    NativeStdout(io::Stdout, CliInterruptState),
    NativeStderr(io::Stderr, CliInterruptState),
    Python(PyTextWriter),
    Sink(io::Sink),
}

#[cfg(feature = "cli")]
fn retry_eintr<T>(
    interrupt: &CliInterruptState,
    mut op: impl FnMut() -> io::Result<T>,
) -> io::Result<T> {
    loop {
        match op() {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {
                if interrupt.check_signals() {
                    return Err(io::Error::other("interrupted"));
                }
            }
            other => return other,
        }
    }
}

#[cfg(feature = "cli")]
impl Write for CliWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::NativeStdout(w, interrupt) => retry_eintr(interrupt, || w.write(buf)),
            Self::NativeStderr(w, interrupt) => retry_eintr(interrupt, || w.write(buf)),
            Self::Python(w) => w.write(buf),
            Self::Sink(w) => w.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::NativeStdout(w, interrupt) => retry_eintr(interrupt, || w.flush()),
            Self::NativeStderr(w, interrupt) => retry_eintr(interrupt, || w.flush()),
            Self::Python(w) => w.flush(),
            Self::Sink(w) => w.flush(),
        }
    }
}

#[cfg(feature = "cli")]
struct PyByteReader {
    stream: Py<PyAny>,
    is_binary: bool,
    buf: Vec<u8>,
    pos: usize,
    interrupt: CliInterruptState,
}

#[cfg(feature = "cli")]
impl PyByteReader {
    fn new(stream: Py<PyAny>, is_binary: bool, interrupt: CliInterruptState) -> Self {
        Self {
            stream,
            is_binary,
            buf: Vec::new(),
            pos: 0,
            interrupt,
        }
    }
}

#[cfg(feature = "cli")]
impl Read for PyByteReader {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        if self.pos < self.buf.len() {
            let n = (self.buf.len() - self.pos).min(out.len());
            out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
            self.pos += n;
            return Ok(n);
        }
        self.buf.clear();
        self.pos = 0;

        let to_read = out.len().max(65536);
        let chunk: Vec<u8> = Python::attach(|py| {
            let bound = self.stream.bind(py);
            let data = bound
                .call_method1("read", (to_read,))
                .map_err(|e| self.interrupt.map_py_io_err(py, e))?;
            if self.is_binary {
                data.extract::<Vec<u8>>()
                    .map_err(|e| self.interrupt.map_py_io_err(py, e))
            } else if let Ok(bytes) = data.extract::<Vec<u8>>() {
                Ok(bytes)
            } else {
                let s = data
                    .extract::<String>()
                    .map_err(|e| self.interrupt.map_py_io_err(py, e))?;
                Ok(s.into_bytes())
            }
        })?;

        if chunk.is_empty() {
            return Ok(0);
        }
        let n = chunk.len().min(out.len());
        out[..n].copy_from_slice(&chunk[..n]);
        if n < chunk.len() {
            self.buf = chunk;
            self.pos = n;
        }
        Ok(n)
    }
}

#[cfg(feature = "cli")]
enum CliReader {
    NativeStdin(io::Stdin, CliInterruptState),
    Python(PyByteReader),
    Empty(io::Empty),
}

#[cfg(feature = "cli")]
impl Read for CliReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::NativeStdin(r, interrupt) => {
                if interrupt.check_signals() {
                    return Err(io::Error::other("interrupted"));
                }
                retry_eintr(interrupt, || r.read(buf))
            }
            Self::Python(r) => r.read(buf),
            Self::Empty(r) => r.read(buf),
        }
    }
}

#[cfg(feature = "cli")]
fn build_cli_writer(
    py: Python<'_>,
    attr: &str,
    orig_attr: &str,
    is_stdout: bool,
    interrupt: CliInterruptState,
) -> PyResult<CliWriter> {
    let sys = py.import("sys")?;
    let stream = sys.getattr(attr)?;
    if stream.is_none() {
        return Ok(CliWriter::Sink(io::sink()));
    }
    let orig = sys.getattr(orig_attr)?;
    if stream.is(&orig) {
        let _ = stream.call_method0("flush");
        return Ok(if is_stdout {
            CliWriter::NativeStdout(io::stdout(), interrupt)
        } else {
            CliWriter::NativeStderr(io::stderr(), interrupt)
        });
    }
    Ok(CliWriter::Python(PyTextWriter::new(
        stream.unbind(),
        interrupt,
    )))
}

#[cfg(feature = "cli")]
fn build_cli_reader(py: Python<'_>, interrupt: CliInterruptState) -> PyResult<CliReader> {
    let sys = py.import("sys")?;
    let stream = sys.getattr("stdin")?;
    if stream.is_none() {
        return Ok(CliReader::Empty(io::empty()));
    }
    let orig = sys.getattr("__stdin__")?;
    if stream.is(&orig) {
        return Ok(CliReader::NativeStdin(io::stdin(), interrupt));
    }
    if let Ok(buffer) = stream.getattr("buffer") {
        if !buffer.is_none() {
            return Ok(CliReader::Python(PyByteReader::new(
                buffer.unbind(),
                true,
                interrupt,
            )));
        }
    }
    Ok(CliReader::Python(PyByteReader::new(
        stream.unbind(),
        false,
        interrupt,
    )))
}

/// Runs the shared native Rust `kitsune` CLI with the given arguments (excluding `argv[0]`).
#[cfg(feature = "cli")]
#[pyfunction]
fn _run_cli(py: Python<'_>, argv: Vec<std::ffi::OsString>) -> PyResult<i32> {
    let interrupt = CliInterruptState::default();
    let mut stdin = build_cli_reader(py, interrupt.clone())?;
    let mut stdout = build_cli_writer(py, "stdout", "__stdout__", true, interrupt.clone())?;
    let mut stderr = build_cli_writer(py, "stderr", "__stderr__", false, interrupt.clone())?;

    let mut full_args = Vec::with_capacity(argv.len() + 1);
    full_args.push(std::ffi::OsString::from("kitsune"));
    full_args.extend(argv);

    let outcome = py.detach(|| {
        let mut check_interrupt = || interrupt.check_signals();
        crate::cli::run_with_io(
            full_args,
            &mut stdin,
            &mut stdout,
            &mut stderr,
            &mut check_interrupt,
        )
    });

    if let Some(err) = interrupt.take_err() {
        return Err(err);
    }
    match outcome {
        crate::cli::CliOutcome::Exit(code) => Ok(code),
        crate::cli::CliOutcome::Interrupted => Ok(130),
    }
}

/// Native Rust extension module (`kitsune_rs._kitsune_rs`).
#[pymodule]
fn _kitsune_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<PyKitsune>()?;
    m.add_class::<PyKitNET>()?;
    m.add_class::<PyLogNormalCalibrator>()?;
    m.add_class::<PyFeatureExtractor>()?;
    m.add_class::<PyNetStat>()?;
    m.add_class::<PyIncStatDB>()?;
    m.add_class::<PyCorClust>()?;
    m.add_class::<PyDenoisingAutoencoder>()?;
    #[cfg(feature = "cli")]
    m.add_function(wrap_pyfunction!(_run_cli, m)?)?;
    Ok(())
}
