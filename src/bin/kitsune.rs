//! Command-line interface (`kitsune`) for online network intrusion detection
//! and AfterImage feature extraction.

#![forbid(unsafe_code)]

use std::process::ExitCode;

fn main() -> ExitCode {
    kitsune_rs::cli::run_from_env()
}
