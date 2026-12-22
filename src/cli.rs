//! Shared command-line interface (`kitsune`) implementation.
//!
//! This module powers both the standalone native `kitsune` binary and the Python
//! console entry point (`kitsune` / `python -m kitsune_rs`), guaranteeing identical
//! argument parsing, validation, alerting, and CSV formatting across both frontends.

use crate::{
    AfterImageMode, CaptureFormat, FeatureExtractor, KitNetPhase, Kitsune, KitsuneConfig,
    KitsuneError,
};
#[cfg(feature = "serde")]
use crate::{KitNET, KitsuneSnapshot};
use clap::{Parser, Subcommand};
use std::ffi::OsString;
use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::{self, BufRead, BufWriter, Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

/// Outcome of executing the `kitsune` command-line interface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CliOutcome {
    /// Completed (including `--help`, `--version`, argument errors, or runtime errors)
    /// with the given process exit code.
    Exit(i32),
    /// Stopped early because the caller's interruption hook reported a pending interrupt
    /// (for example `SIGINT` / Python `KeyboardInterrupt`).
    Interrupted,
}

enum CliRunError {
    Kitsune(KitsuneError),
    Interrupted,
}

impl From<KitsuneError> for CliRunError {
    fn from(err: KitsuneError) -> Self {
        Self::Kitsune(err)
    }
}

impl From<io::Error> for CliRunError {
    fn from(err: io::Error) -> Self {
        Self::Kitsune(KitsuneError::Io(err))
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "kitsune",
    version,
    about = "High-performance online unsupervised network intrusion detection system (AfterImage + KitNET)",
    long_about = None
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(clap::Args, Debug)]
struct RunArgs {
    /// Path to input .pcap, .pcapng, or .tsv file ('-' reads from stdin)
    input: PathBuf,

    /// Explicit capture format override (pcap, pcapng, tsv); auto-detected if omitted
    #[arg(long)]
    format: Option<String>,

    /// AfterImage feature mode: compat (20*L; default 100-dim Kitsune-py) or paper (23*L; default 115-dim NDSS'18)
    #[arg(long, default_value = "compat")]
    mode: String,

    /// Optional CSV output path for per-packet RMSE scores (defaults to summary + alerts)
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Maximum number of packets to process (default: all)
    #[arg(short, long)]
    limit: Option<usize>,

    /// Maximum size of any autoencoder in the KitNET ensemble layer (m)
    #[arg(short = 'm', long, default_value_t = 10)]
    max_ae: usize,

    /// Feature-mapping grace period (packets used to learn feature clusters)
    #[arg(long, default_value_t = 5_000)]
    fm_grace: usize,

    /// Anomaly-detector training grace period (packets used to train autoencoders)
    #[arg(long, default_value_t = 50_000)]
    ad_grace: usize,

    /// Optional post-training frozen-weight calibration window for φ and log-normal thresholds
    #[arg(long, default_value_t = 0)]
    cal_grace: usize,

    /// Optional contamination-guard RMSE threshold during AD training (NDSS'18 Section VI)
    #[arg(long)]
    train_threshold: Option<f64>,

    /// When set with --train-threshold, skipped contaminated packets do not consume --ad-grace
    #[arg(long)]
    extend_grace_on_skip: bool,

    /// Stochastic gradient descent learning rate
    #[arg(long, default_value_t = 0.1)]
    learning_rate: f64,

    /// Ratio of hidden to visible neurons (typically in (0, 1])
    #[arg(long, default_value_t = 0.75)]
    hidden_ratio: f64,

    /// Deterministic PRNG seed for autoencoder weight initialization
    #[arg(long, default_value_t = 1234)]
    seed: u32,

    /// Comma-separated custom AfterImage decay factors λ (default: 5,3,1,0.1,0.01)
    #[arg(long)]
    lambdas: Option<String>,

    /// Hard global entry cap across all AfterImage sub-tables (recommended anti-DoS bound)
    #[arg(long)]
    max_entries: Option<usize>,

    /// Optional AfterImage host table capacity limit (anti-DoS memory bound)
    #[arg(long)]
    host_limit: Option<usize>,

    /// Optional AfterImage host-simplex session limit
    #[arg(long)]
    session_limit: Option<usize>,

    /// Optional periodic decayed-record cleanup interval in packets
    #[arg(long)]
    cleanup_interval: Option<usize>,

    /// Decayed weight cutoff below which old AfterImage records are reclaimed
    #[arg(long, default_value_t = 1e-3)]
    cutoff_weight: f64,

    /// Evict expired / lowest-weight AfterImage records when a capacity limit is reached
    #[arg(long)]
    evict_on_full: bool,

    /// Optional fixed RMSE threshold (>=) at which individual alerts are printed
    #[arg(short, long)]
    threshold: Option<f64>,

    /// Optional paper sensitivity multiplier β (positive, typically >= 1.0): alert when RMSE >= φ * β
    #[arg(long)]
    beta: Option<f64>,

    /// Optional log-normal significance level α in (0, 1): alert when p-value <= α
    #[arg(long)]
    alpha: Option<f64>,

    /// Alert output format: text (human-readable) or jsonl (structured JSON Lines for SIEM)
    #[arg(long, default_value = "text")]
    alert_format: String,

    /// Optional path to a pre-trained KitNET JSON model (skips training and scores immediately)
    #[cfg(feature = "serde")]
    #[arg(long)]
    load_model: Option<PathBuf>,

    /// Optional path to save the trained KitNET model as JSON
    #[cfg(feature = "serde")]
    #[arg(long)]
    save_model: Option<PathBuf>,

    /// Optional path to load a full warm-restart state snapshot (KitNET + NetStat)
    #[cfg(feature = "serde")]
    #[arg(long)]
    load_state: Option<PathBuf>,

    /// Optional path to save a full warm-restart state snapshot (KitNET + NetStat)
    #[cfg(feature = "serde")]
    #[arg(long)]
    save_state: Option<PathBuf>,

    /// Suppress progress messages on stderr
    #[arg(short, long)]
    quiet: bool,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Run Kitsune anomaly detection on a .pcap, .pcapng, .tsv file, or '-' for stdin
    Run(Box<RunArgs>),

    /// Extract AfterImage network feature vectors to CSV (supports '-' for stdin)
    Extract {
        /// Path to input .pcap, .pcapng, or .tsv file ('-' reads from stdin)
        input: PathBuf,

        /// Explicit capture format override (pcap, pcapng, tsv); auto-detected if omitted
        #[arg(long)]
        format: Option<String>,

        /// AfterImage feature mode: compat (20*L; default 100-dim) or paper (23*L; default 115-dim)
        #[arg(long, default_value = "compat")]
        mode: String,

        /// Comma-separated custom AfterImage decay factors λ (default: 5,3,1,0.1,0.01)
        #[arg(long)]
        lambdas: Option<String>,

        /// Hard global entry cap across all AfterImage sub-tables
        #[arg(long)]
        max_entries: Option<usize>,

        /// Evict expired / lowest-weight AfterImage records when capacity is reached
        #[arg(long)]
        evict_on_full: bool,

        /// Output CSV file path (writes to stdout if omitted)
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Maximum number of packets to extract (default: all)
        #[arg(short, long)]
        limit: Option<usize>,

        /// Omit the header row
        #[arg(long)]
        no_header: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AlertFormat {
    Text,
    Jsonl,
}

impl AlertFormat {
    fn parse(s: &str) -> crate::Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "text" | "plain" => Ok(Self::Text),
            "jsonl" | "json" => Ok(Self::Jsonl),
            _ => Err(KitsuneError::InvalidParameter(format!(
                "Invalid --alert-format '{s}' (expected 'text' or 'jsonl')"
            ))),
        }
    }
}

fn parse_lambdas_arg(raw: Option<&str>) -> crate::Result<Option<Vec<f64>>> {
    let Some(s) = raw else {
        return Ok(None);
    };
    let mut out = Vec::new();
    for part in s.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: f64 = trimmed.parse().map_err(|e| {
            KitsuneError::InvalidParameter(format!("Invalid lambda value '{trimmed}': {e}"))
        })?;
        out.push(val);
    }
    if out.is_empty() {
        return Err(KitsuneError::InvalidParameter(
            "--lambdas must contain at least one positive number".into(),
        ));
    }
    Ok(Some(out))
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn write_normalized_sci<W: Write + ?Sized>(w: &mut W, raw: &str) -> io::Result<()> {
    let Some((mantissa, exp)) = raw.split_once('e') else {
        return w.write_all(raw.as_bytes());
    };
    let (sign, digits) = if let Some(rest) = exp.strip_prefix('-') {
        ("-", rest)
    } else if let Some(rest) = exp.strip_prefix('+') {
        ("+", rest)
    } else {
        ("+", exp)
    };
    w.write_all(mantissa.as_bytes())?;
    w.write_all(b"e")?;
    w.write_all(sign.as_bytes())?;
    if digits.len() == 1 {
        w.write_all(b"0")?;
    }
    w.write_all(digits.as_bytes())
}

fn format_sci(val: f64, prec: usize) -> String {
    let raw = format!("{val:.prec$e}");
    let mut out = Vec::with_capacity(raw.len() + 2);
    let _ = write_normalized_sci(&mut out, &raw);
    String::from_utf8(out).unwrap_or(raw)
}

fn write_csv_f64<W: Write + ?Sized>(w: &mut W, val: f64, scratch: &mut String) -> io::Result<()> {
    if !val.is_finite() {
        return write!(w, "{val}");
    }
    if val == 0.0 {
        return if val.is_sign_negative() {
            w.write_all(b"-0.0")
        } else {
            w.write_all(b"0.0")
        };
    }
    scratch.clear();
    let abs = val.abs();
    if (1e-4..1e16).contains(&abs) {
        let _ = write!(scratch, "{val}");
        w.write_all(scratch.as_bytes())?;
        if !scratch.contains('.') {
            w.write_all(b".0")?;
        }
        Ok(())
    } else {
        let _ = write!(scratch, "{val:e}");
        write_normalized_sci(w, scratch)
    }
}

struct RunOptions {
    input_label: String,
    output: Option<PathBuf>,
    threshold: Option<f64>,
    beta: Option<f64>,
    alpha: Option<f64>,
    alert_format: AlertFormat,
    #[cfg(feature = "serde")]
    save_model: Option<PathBuf>,
    #[cfg(feature = "serde")]
    save_state: Option<PathBuf>,
    quiet: bool,
}

/// Runs the `kitsune` CLI using process command-line arguments and standard I/O streams.
pub fn run_from_env() -> ExitCode {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let stderr = io::stderr();
    let mut stdin_lock = stdin.lock();
    let mut stdout_lock = stdout.lock();
    let mut stderr_lock = stderr.lock();
    let mut never_interrupt = || false;

    match run_with_io(
        std::env::args_os(),
        &mut stdin_lock,
        &mut stdout_lock,
        &mut stderr_lock,
        &mut never_interrupt,
    ) {
        CliOutcome::Exit(code) => ExitCode::from(u8::try_from(code).unwrap_or(1)),
        CliOutcome::Interrupted => ExitCode::from(130),
    }
}

/// Runs the `kitsune` CLI with caller-provided arguments, I/O streams, and interruption hook.
///
/// `args` must include the program name as its first element (matching `argv[0]`).
pub fn run_with_io<I, T>(
    args: I,
    stdin: &mut dyn Read,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
    check_interrupt: &mut dyn FnMut() -> bool,
) -> CliOutcome
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let cli = match Cli::try_parse_from(args) {
        Ok(cli) => cli,
        Err(err) => {
            let stream: &mut dyn Write = if err.use_stderr() { stderr } else { stdout };
            let _ = write!(stream, "{err}");
            let _ = stream.flush();
            return CliOutcome::Exit(err.exit_code());
        }
    };

    let result = run(cli, stdin, stdout, stderr, check_interrupt);
    let _ = stdout.flush();
    match result {
        Ok(()) => {
            let _ = stderr.flush();
            CliOutcome::Exit(0)
        }
        Err(CliRunError::Interrupted) => {
            let _ = stderr.flush();
            CliOutcome::Interrupted
        }
        Err(CliRunError::Kitsune(_)) if check_interrupt() => {
            let _ = stderr.flush();
            CliOutcome::Interrupted
        }
        Err(CliRunError::Kitsune(KitsuneError::Io(ref err)))
            if err.kind() == io::ErrorKind::BrokenPipe =>
        {
            let _ = stderr.flush();
            CliOutcome::Exit(0)
        }
        Err(CliRunError::Kitsune(err)) => {
            let _ = writeln!(stderr, "error: {err}");
            let _ = stderr.flush();
            CliOutcome::Exit(1)
        }
    }
}

fn run(
    cli: Cli,
    stdin: &mut dyn Read,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
    check_interrupt: &mut dyn FnMut() -> bool,
) -> std::result::Result<(), CliRunError> {
    match cli.command {
        Commands::Run(run_args) => {
            let RunArgs {
                input,
                format,
                mode,
                output,
                limit,
                max_ae,
                fm_grace,
                ad_grace,
                cal_grace,
                train_threshold,
                extend_grace_on_skip,
                learning_rate,
                hidden_ratio,
                seed,
                lambdas,
                max_entries,
                host_limit,
                session_limit,
                cleanup_interval,
                cutoff_weight,
                evict_on_full,
                threshold,
                beta,
                alpha,
                alert_format,
                #[cfg(feature = "serde")]
                load_model,
                #[cfg(feature = "serde")]
                save_model,
                #[cfg(feature = "serde")]
                load_state,
                #[cfg(feature = "serde")]
                save_state,
                quiet,
            } = *run_args;
            if let Some(th) = threshold {
                if !th.is_finite() {
                    return Err(KitsuneError::InvalidParameter(format!(
                        "--threshold must be a finite number, got {th}"
                    ))
                    .into());
                }
            }
            if let Some(b) = beta {
                if !b.is_finite() || b <= 0.0 {
                    return Err(KitsuneError::InvalidParameter(format!(
                        "--beta must be a positive finite number, got {b}"
                    ))
                    .into());
                }
            }
            if let Some(a) = alpha {
                if !a.is_finite() || a <= 0.0 || a >= 1.0 {
                    return Err(KitsuneError::InvalidParameter(format!(
                        "--alpha must be in (0.0, 1.0), got {a}"
                    ))
                    .into());
                }
            }
            #[cfg(feature = "serde")]
            if load_model.is_some() && load_state.is_some() {
                return Err(KitsuneError::InvalidParameter(
                    "Cannot specify both --load-model and --load-state".into(),
                )
                .into());
            }

            let parsed_alert_format = AlertFormat::parse(&alert_format)?;
            let parsed_lambdas = parse_lambdas_arg(lambdas.as_deref())?;
            let feature_mode = AfterImageMode::parse(&mode)?;
            let parsed_format = match format.as_deref() {
                Some(f) => Some(CaptureFormat::parse(f)?),
                None => None,
            };

            let config = KitsuneConfig {
                limit,
                max_autoencoder_size: max_ae,
                fm_grace_period: Some(fm_grace),
                ad_grace_period: ad_grace,
                cal_grace_period: cal_grace,
                train_threshold,
                extend_grace_on_skip,
                learning_rate,
                hidden_ratio,
                lambdas: parsed_lambdas,
                feature_mode,
                max_entries,
                host_limit,
                host_simplex_limit: session_limit,
                cleanup_interval,
                cutoff_weight,
                evict_on_full,
                seed,
                ..Default::default()
            };

            #[cfg(feature = "serde")]
            let preloaded_model = match load_model {
                Some(ref model_path) => {
                    let json = std::fs::read_to_string(model_path)?;
                    Some(KitNET::from_json(&json)?)
                }
                None => None,
            };

            #[cfg(feature = "serde")]
            let preloaded_state = match load_state {
                Some(ref state_path) => {
                    let json = std::fs::read_to_string(state_path)?;
                    Some(KitsuneSnapshot::from_json(&json)?)
                }
                None => None,
            };

            let is_stdin = input.as_os_str() == "-";
            let opts = RunOptions {
                input_label: if is_stdin {
                    "<stdin>".into()
                } else {
                    input.display().to_string()
                },
                output,
                threshold,
                beta,
                alpha,
                alert_format: parsed_alert_format,
                #[cfg(feature = "serde")]
                save_model,
                #[cfg(feature = "serde")]
                save_state,
                quiet,
            };

            if is_stdin {
                #[cfg(feature = "serde")]
                let mut kitsune = match (preloaded_state, preloaded_model, parsed_format) {
                    (Some(snap), _, Some(fmt)) => {
                        Kitsune::from_reader_with_snapshot(stdin, fmt, snap, limit)?
                    }
                    (Some(snap), _, None) => {
                        Kitsune::from_reader_auto_with_snapshot(stdin, snap, limit)?
                    }
                    (None, Some(model), Some(fmt)) => {
                        Kitsune::from_reader_with_model(stdin, fmt, model, config)?
                    }
                    (None, Some(model), None) => {
                        Kitsune::from_reader_auto_with_model(stdin, model, config)?
                    }
                    (None, None, Some(fmt)) => Kitsune::from_reader(stdin, fmt, config)?,
                    (None, None, None) => Kitsune::from_reader_auto(stdin, config)?,
                };
                #[cfg(not(feature = "serde"))]
                let mut kitsune = match parsed_format {
                    Some(fmt) => Kitsune::from_reader(stdin, fmt, config)?,
                    None => Kitsune::from_reader_auto(stdin, config)?,
                };
                execute_pipeline(&mut kitsune, &opts, stdout, stderr, check_interrupt)
            } else if let Some(fmt) = parsed_format {
                let file = File::open(&input).map_err(|e| {
                    KitsuneError::Io(io::Error::new(
                        e.kind(),
                        format!("{}: {e}", input.display()),
                    ))
                })?;
                #[cfg(feature = "serde")]
                let mut kitsune = match (preloaded_state, preloaded_model) {
                    (Some(snap), _) => Kitsune::from_reader_with_snapshot(file, fmt, snap, limit)?,
                    (None, Some(model)) => {
                        Kitsune::from_reader_with_model(file, fmt, model, config)?
                    }
                    (None, None) => Kitsune::from_reader(file, fmt, config)?,
                };
                #[cfg(not(feature = "serde"))]
                let mut kitsune = Kitsune::from_reader(file, fmt, config)?;
                execute_pipeline(&mut kitsune, &opts, stdout, stderr, check_interrupt)
            } else {
                #[cfg(feature = "serde")]
                let mut kitsune = match (preloaded_state, preloaded_model) {
                    (Some(snap), _) => Kitsune::from_path_with_snapshot(&input, snap, limit)?,
                    (None, Some(model)) => Kitsune::from_path_with_model(&input, model, config)?,
                    (None, None) => Kitsune::from_path(&input, config)?,
                };
                #[cfg(not(feature = "serde"))]
                let mut kitsune = Kitsune::from_path(&input, config)?;
                execute_pipeline(&mut kitsune, &opts, stdout, stderr, check_interrupt)
            }
        }

        Commands::Extract {
            input,
            format,
            mode,
            lambdas,
            max_entries,
            evict_on_full,
            output,
            limit,
            no_header,
        } => {
            let feature_mode = AfterImageMode::parse(&mode)?;
            let parsed_lambdas = parse_lambdas_arg(lambdas.as_deref())?;
            let parsed_format = match format.as_deref() {
                Some(f) => Some(CaptureFormat::parse(f)?),
                None => None,
            };
            let config = KitsuneConfig {
                limit,
                lambdas: parsed_lambdas,
                feature_mode,
                max_entries,
                evict_on_full,
                ..Default::default()
            };
            let nstat = config.build_net_stat()?;

            let is_stdin = input.as_os_str() == "-";
            if is_stdin {
                let mut fe = match parsed_format {
                    Some(fmt) => {
                        FeatureExtractor::from_reader_with_net_stat(stdin, fmt, limit, nstat)?
                    }
                    None => FeatureExtractor::from_reader_auto(stdin, limit, nstat)?,
                };
                write_extracted_features(&mut fe, output, no_header, stdout, check_interrupt)
            } else if let Some(fmt) = parsed_format {
                let file = File::open(&input).map_err(|e| {
                    KitsuneError::Io(io::Error::new(
                        e.kind(),
                        format!("{}: {e}", input.display()),
                    ))
                })?;
                let mut fe = FeatureExtractor::from_reader_with_net_stat(file, fmt, limit, nstat)?;
                write_extracted_features(&mut fe, output, no_header, stdout, check_interrupt)
            } else {
                let mut fe = FeatureExtractor::open_with_net_stat(&input, limit, nstat)?;
                write_extracted_features(&mut fe, output, no_header, stdout, check_interrupt)
            }
        }
    }
}

fn execute_pipeline<R: BufRead>(
    kitsune: &mut Kitsune<R>,
    opts: &RunOptions,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
    check_interrupt: &mut dyn FnMut() -> bool,
) -> std::result::Result<(), CliRunError> {
    let start = Instant::now();
    if !opts.quiet {
        let ad = kitsune.anom_detector();
        writeln!(
            stderr,
            "[kitsune] opened '{}' (format={}, mode={}, features={}, max_ae={}, fm_grace={}, ad_grace={}, cal_grace={}, phase={})",
            opts.input_label,
            kitsune.feature_extractor().format().as_str(),
            kitsune.feature_extractor().net_stat().mode().as_str(),
            kitsune.num_features(),
            ad.max_autoencoder_size(),
            ad.fm_grace_period(),
            ad.ad_grace_period(),
            ad.cal_grace_period(),
            ad.phase().as_str(),
        )?;
        stderr.flush()?;
    }

    let mut csv_writer: Option<BufWriter<File>> = match opts.output {
        Some(ref path) => {
            let mut w = BufWriter::new(File::create(path)?);
            writeln!(
                w,
                "packet_index,timestamp,frame_len,src_ip,src_proto,dst_ip,dst_proto,rmse"
            )?;
            Some(w)
        }
        None => None,
    };

    let mut max_rmse = 0.0_f64;
    let mut sum_exec_rmse = 0.0_f64;
    let mut exec_count = 0usize;
    let mut alert_count = 0usize;
    let mut iter_count = 0usize;

    loop {
        if (iter_count & 255) == 0 && check_interrupt() {
            if let Some(mut w) = csv_writer {
                let _ = w.flush();
            }
            return Err(CliRunError::Interrupted);
        }
        iter_count += 1;

        let was_executing = kitsune.anom_detector().phase() == KitNetPhase::Executing;
        let Some(rmse) = (match kitsune.proc_next_packet() {
            Ok(v) => v,
            Err(err) => {
                if check_interrupt() {
                    if let Some(mut w) = csv_writer {
                        let _ = w.flush();
                    }
                    return Err(CliRunError::Interrupted);
                }
                return Err(err.into());
            }
        }) else {
            break;
        };
        let idx = kitsune.packets_processed();
        let meta = kitsune.feature_extractor().last_packet();

        if let Some(w) = csv_writer.as_mut() {
            writeln!(
                w,
                "{idx},{:.9},{},{},{},{},{},{:.10}",
                meta.timestamp,
                meta.frame_len,
                meta.src_ip,
                meta.src_proto,
                meta.dst_ip,
                meta.dst_proto,
                rmse
            )?;
        }

        if was_executing {
            exec_count += 1;
            sum_exec_rmse += rmse;
            if rmse > max_rmse {
                max_rmse = rmse;
            }

            let triggered_fixed = opts.threshold.is_some_and(|th| rmse >= th);
            let triggered_beta = opts
                .beta
                .is_some_and(|b| kitsune.anom_detector().is_anomaly_phi(rmse, b));
            let p_val = opts
                .alpha
                .and_then(|_| kitsune.anom_detector().anomaly_p_value(rmse));
            let triggered_alpha = opts.alpha.is_some_and(|a| p_val.is_some_and(|p| p <= a));

            if triggered_fixed || triggered_beta || triggered_alpha {
                alert_count += 1;
                match opts.alert_format {
                    AlertFormat::Text => {
                        let p_suffix = match p_val {
                            Some(p) if p.is_finite() => format!(" p={}", format_sci(p, 3)),
                            _ => String::new(),
                        };
                        writeln!(
                            stdout,
                            "[ALERT] pkt=#{idx} ts={:.6} {}:{} -> {}:{} len={} rmse={rmse:.6}{p_suffix}",
                            meta.timestamp,
                            meta.src_ip,
                            meta.src_proto,
                            meta.dst_ip,
                            meta.dst_proto,
                            meta.frame_len
                        )?;
                    }
                    AlertFormat::Jsonl => {
                        let ts_field = if meta.timestamp.is_finite() {
                            format!("{:.9}", meta.timestamp)
                        } else {
                            "null".to_string()
                        };
                        let rmse_field = if rmse.is_finite() {
                            format!("{rmse:.10}")
                        } else {
                            "null".to_string()
                        };
                        let p_field = match p_val {
                            Some(p) if p.is_finite() => {
                                format!(",\"p_value\":{}", format_sci(p, 6))
                            }
                            _ => String::new(),
                        };
                        writeln!(
                            stdout,
                            "{{\"event\":\"alert\",\"packet_index\":{idx},\"timestamp\":{ts_field},\"src_ip\":\"{}\",\"src_proto\":\"{}\",\"dst_ip\":\"{}\",\"dst_proto\":\"{}\",\"frame_len\":{},\"rmse\":{rmse_field}{p_field}}}",
                            json_escape(&meta.src_ip),
                            json_escape(&meta.src_proto),
                            json_escape(&meta.dst_ip),
                            json_escape(&meta.dst_proto),
                            meta.frame_len
                        )?;
                    }
                }
                stdout.flush()?;
            }
        }

        if !opts.quiet && idx % 50_000 == 0 {
            let elapsed = start.elapsed().as_secs_f64();
            let rate = (idx as f64) / elapsed.max(1e-9);
            writeln!(
                stderr,
                "[kitsune] processed {idx} packets ({rate:.0} pkt/s)"
            )?;
            stderr.flush()?;
        }
    }

    if let Some(mut w) = csv_writer {
        w.flush()?;
    }

    #[cfg(feature = "serde")]
    if let Some(ref model_path) = opts.save_model {
        let json = kitsune.anom_detector().to_json()?;
        std::fs::write(model_path, json)?;
        if !opts.quiet {
            writeln!(
                stderr,
                "[kitsune] saved KitNET model to '{}'",
                model_path.display()
            )?;
            stderr.flush()?;
        }
    }

    #[cfg(feature = "serde")]
    if let Some(ref state_path) = opts.save_state {
        let json = kitsune.snapshot().to_json()?;
        std::fs::write(state_path, json)?;
        if !opts.quiet {
            writeln!(
                stderr,
                "[kitsune] saved full Kitsune state snapshot to '{}'",
                state_path.display()
            )?;
            stderr.flush()?;
        }
    }

    let elapsed = start.elapsed().as_secs_f64();
    let total = kitsune.packets_processed();
    let rate = (total as f64) / elapsed.max(1e-9);
    let mean_rmse = if exec_count > 0 {
        sum_exec_rmse / (exec_count as f64)
    } else {
        0.0
    };

    if !opts.quiet {
        let phi = kitsune.anom_detector().max_train_rmse();
        let active_entries = kitsune.feature_extractor().net_stat().total_entries();
        writeln!(
            stderr,
            "[kitsune] complete: {total} packets in {elapsed:.3}s ({rate:.0} pkt/s) | autoencoders={} | executed={exec_count} | phi={phi:.6} | mean_rmse={mean_rmse:.6} | max_rmse={max_rmse:.6} | alerts={alert_count} | fe_entries={active_entries}",
            kitsune.anom_detector().num_autoencoders()
        )?;
        stderr.flush()?;
    }
    Ok(())
}

fn write_extracted_features<R: BufRead>(
    fe: &mut FeatureExtractor<R>,
    output: Option<PathBuf>,
    no_header: bool,
    stdout: &mut dyn Write,
    check_interrupt: &mut dyn FnMut() -> bool,
) -> std::result::Result<(), CliRunError> {
    match output {
        Some(path) => {
            let mut writer = BufWriter::new(File::create(path)?);
            write_extracted_features_to(fe, &mut writer, no_header, check_interrupt)
        }
        None => {
            let mut writer = BufWriter::new(stdout);
            write_extracted_features_to(fe, &mut writer, no_header, check_interrupt)
        }
    }
}

fn write_extracted_features_to<R: BufRead, W: Write>(
    fe: &mut FeatureExtractor<R>,
    writer: &mut W,
    no_header: bool,
    check_interrupt: &mut dyn FnMut() -> bool,
) -> std::result::Result<(), CliRunError> {
    if !no_header {
        let headers = fe.feature_headers();
        writeln!(writer, "{}", headers.join(","))?;
    }

    let mut buf = vec![0.0; fe.num_features()];
    let mut scratch = String::with_capacity(32);
    let mut row_idx = 0usize;
    loop {
        if (row_idx & 255) == 0 && check_interrupt() {
            let _ = writer.flush();
            return Err(CliRunError::Interrupted);
        }
        row_idx += 1;
        match fe.next_vector_into(&mut buf) {
            Ok(true) => {}
            Ok(false) => break,
            Err(err) => {
                if check_interrupt() {
                    let _ = writer.flush();
                    return Err(CliRunError::Interrupted);
                }
                return Err(err.into());
            }
        }
        for (i, &val) in buf.iter().enumerate() {
            if i > 0 {
                writer.write_all(b",")?;
            }
            write_csv_f64(writer, val, &mut scratch)?;
        }
        writer.write_all(b"\n")?;
    }
    writer.flush()?;
    Ok(())
}
