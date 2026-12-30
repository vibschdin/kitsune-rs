//! Pure-Rust streaming parser for classic libpcap (`.pcap`) capture files.

use crate::error::{KitsuneError, Result};
use crate::parser::ethernet::decode_frame_into;
use crate::parser::PacketRecord;
use std::io::{self, Read};

/// Timestamp precision selected by the PCAP global header magic number.
#[derive(Clone, Copy, Debug)]
enum TsPrecision {
    /// Microsecond precision (`0xa1b2c3d4` / `0xd4c3b2a1`, `10^-6` s).
    Microsecond,
    /// Nanosecond precision (`0xa1b23c4d` / `0x4d3cb2a1`, `10^-9` s).
    Nanosecond,
}

impl TsPrecision {
    /// Converts `(ts_sec, ts_sub)` to Unix epoch seconds (`f64`).
    ///
    /// Divides by the exact `f64` integer scale (`10^6` / `10^9`) instead of multiplying by the
    /// inexact reciprocal (`1e-6` / `1e-9`) and combines ticks into a single exact integer
    /// whenever `total <= 2^53`, preserving bit-for-bit parity with `tshark` `.tsv` decimal
    /// timestamps parsed via `str::parse::<f64>()` and with `.pcapng`.
    #[inline]
    fn decode_timestamp(self, ts_sec: u32, ts_sub: u32) -> f64 {
        const MAX_EXACT_F64_INT: u64 = 1u64 << 53;
        match self {
            Self::Microsecond => {
                // `u32::MAX * 10^6 + u32::MAX < 2^53`, so both `total` and `1_000_000.0` are
                // exact in `f64`; a single IEEE 754 division yields the exact rounded value.
                let total = u64::from(ts_sec) * 1_000_000 + u64::from(ts_sub);
                (total as f64) / 1_000_000.0
            }
            Self::Nanosecond => {
                // `u32::MAX * 10^9 + u32::MAX < 4.3e18 < u64::MAX`, so `total` never overflows.
                let total = u64::from(ts_sec) * 1_000_000_000 + u64::from(ts_sub);
                if total <= MAX_EXACT_F64_INT {
                    (total as f64) / 1_000_000_000.0
                } else if ts_sub < 1_000_000_000 {
                    (ts_sec as f64) + (ts_sub as f64) / 1_000_000_000.0
                } else {
                    let secs = total / 1_000_000_000;
                    let sub = total % 1_000_000_000;
                    (secs as f64) + (sub as f64) / 1_000_000_000.0
                }
            }
        }
    }
}

/// Pure-Rust streaming reader for classic libpcap (`.pcap`) files.
///
/// Supports both little-endian and big-endian headers as well as microsecond
/// (`0xa1b2c3d4`) and nanosecond (`0xa1b23c4d`) timestamp precision.
pub struct PcapReader<R: Read> {
    reader: R,
    is_le: bool,
    ts_precision: TsPrecision,
    linktype: u32,
    buf: Vec<u8>,
}

impl<R: Read> PcapReader<R> {
    /// Creates a `PcapReader` when the first 4 magic bytes have already been read.
    pub(super) fn with_magic(mut reader: R, magic_bytes: [u8; 4]) -> Result<Self> {
        let (is_le, ts_precision) = match magic_bytes {
            [0xd4, 0xc3, 0xb2, 0xa1] => (true, TsPrecision::Microsecond),
            [0xa1, 0xb2, 0xc3, 0xd4] => (false, TsPrecision::Microsecond),
            [0x4d, 0x3c, 0xb2, 0xa1] => (true, TsPrecision::Nanosecond),
            [0xa1, 0xb2, 0x3c, 0x4d] => (false, TsPrecision::Nanosecond),
            _ => {
                return Err(KitsuneError::Parse(format!(
                    "Invalid PCAP magic bytes: {:02x?}",
                    magic_bytes
                )))
            }
        };

        let mut rest = [0u8; 20];
        reader.read_exact(&mut rest)?;
        let snaplen = read_u32(&rest[12..16], is_le) as usize;
        let network = read_u32(&rest[16..20], is_le);
        // Low 28 bits hold the link-layer header type (RFC / libpcap spec)
        let linktype = network & 0x0fff_ffff;

        Ok(Self {
            reader,
            is_le,
            ts_precision,
            linktype,
            buf: Vec::with_capacity(snaplen.clamp(2048, 65536)),
        })
    }

    /// Creates a `PcapReader` from any [`Read`] stream starting at byte 0.
    pub fn new(mut reader: R) -> Result<Self> {
        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic)?;
        Self::with_magic(reader, magic)
    }

    /// Reads and decodes the next packet into `rec`. Returns `Ok(false)` on clean EOF.
    pub fn next_packet_into(&mut self, rec: &mut PacketRecord) -> Result<bool> {
        let mut phdr = [0u8; 16];
        if !read_exact_or_eof(&mut self.reader, &mut phdr)? {
            return Ok(false);
        }

        let ts_sec = read_u32(&phdr[0..4], self.is_le);
        let ts_sub = read_u32(&phdr[4..8], self.is_le);
        let incl_len = read_u32(&phdr[8..12], self.is_le) as usize;
        let orig_len = read_u32(&phdr[12..16], self.is_le);

        if incl_len > 16 * 1024 * 1024 {
            return Err(KitsuneError::Parse(format!(
                "PCAP packet incl_len too large: {incl_len} bytes"
            )));
        }

        if self.buf.len() < incl_len {
            self.buf.resize(incl_len, 0);
        }
        self.reader.read_exact(&mut self.buf[..incl_len])?;

        let timestamp = self.ts_precision.decode_timestamp(ts_sec, ts_sub);
        decode_frame_into(
            &self.buf[..incl_len],
            self.linktype,
            orig_len,
            timestamp,
            rec,
        );
        Ok(true)
    }
}

#[inline]
pub(super) fn read_u32(b: &[u8], is_le: bool) -> u32 {
    let arr = [b[0], b[1], b[2], b[3]];
    if is_le {
        u32::from_le_bytes(arr)
    } else {
        u32::from_be_bytes(arr)
    }
}

#[inline]
pub(super) fn read_u16(b: &[u8], is_le: bool) -> u16 {
    let arr = [b[0], b[1]];
    if is_le {
        u16::from_le_bytes(arr)
    } else {
        u16::from_be_bytes(arr)
    }
}

/// Reads `buf.len()` bytes, returning `Ok(false)` if clean EOF occurs at byte 0.
pub(super) fn read_exact_or_eof<R: Read>(reader: &mut R, buf: &mut [u8]) -> io::Result<bool> {
    let mut read = 0;
    while read < buf.len() {
        match reader.read(&mut buf[read..]) {
            Ok(0) if read == 0 => return Ok(false),
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated packet header",
                ))
            }
            Ok(n) => read += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcap_timestamps_match_decimal_string_parse_bit_for_bit() {
        // Microsecond timestamps (including cases that previously suffered 1-ULP drift under
        // `ts_sec as f64 + ts_sub as f64 * 1e-6`, plus u32::MAX and subsecond carry).
        for (sec, sub) in [
            (0_u32, 609_034_u32),
            (0, 918_784),
            (1, 609_034),
            (1_000, 258_578),
            (1_540_446_382, 3),
            (1_540_446_382, 4),
            (1_540_446_382, 123_456),
            (1_700_000_000, 999_999),
            (u32::MAX, 999_999),
        ] {
            let expected: f64 = format!("{sec}.{sub:06}").parse().unwrap();
            let actual = TsPrecision::Microsecond.decode_timestamp(sec, sub);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "us mismatch for {sec}.{sub:06}: actual={actual:?} expected={expected:?}"
            );
        }

        // Non-canonical ts_sub >= 1_000_000 carries cleanly into seconds.
        let expected_us_carry: f64 = "1700000001.234567".parse().unwrap();
        assert_eq!(
            TsPrecision::Microsecond
                .decode_timestamp(1_700_000_000, 1_234_567)
                .to_bits(),
            expected_us_carry.to_bits()
        );

        // Nanosecond timestamps (spanning below and above the 2^53 raw-tick threshold at
        // ~9_007_199 s, typical epoch timestamps, and u32::MAX).
        for (sec, sub) in [
            (0_u32, 903_660_650_u32),
            (1, 678_644_718),
            (1_000, 413_785_292),
            (9_007_199, 254_740_992),
            (9_007_199, 254_740_993),
            (9_007_200, 123_456_789),
            (1_540_446_382, 123_456_789),
            (1_700_000_000, 26_855_092),
            (1_700_000_000, 295_310_485),
            (1_700_000_000, 999_999_999),
            (u32::MAX, 999_999_999),
        ] {
            let expected: f64 = format!("{sec}.{sub:09}").parse().unwrap();
            let actual = TsPrecision::Nanosecond.decode_timestamp(sec, sub);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "ns mismatch for {sec}.{sub:09}: actual={actual:?} expected={expected:?}"
            );
        }

        // Non-canonical ts_sub >= 1_000_000_000 carries cleanly into seconds.
        let expected_ns_carry: f64 = "1700000001.295310485".parse().unwrap();
        assert_eq!(
            TsPrecision::Nanosecond
                .decode_timestamp(1_700_000_000, 1_295_310_485)
                .to_bits(),
            expected_ns_carry.to_bits()
        );
    }
}
