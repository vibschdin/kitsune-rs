//! Pure-Rust streaming parser for PCAP Next Generation (`.pcapng`) capture files.

use crate::error::{KitsuneError, Result};
use crate::parser::ethernet::{decode_frame_into, LINKTYPE_ETHERNET};
use crate::parser::pcap::{read_exact_or_eof, read_u16, read_u32};
use crate::parser::PacketRecord;
use std::io::Read;

const BT_IDB: u32 = 0x0000_0001;
const BT_PB: u32 = 0x0000_0002;
const BT_SPB: u32 = 0x0000_0003;
const BT_EPB: u32 = 0x0000_0006;

/// Timestamp resolution parsed from a PCAPNG IDB `if_tsresol` option.
#[derive(Clone, Copy, Debug)]
enum TsResolution {
    /// Decimal resolution `10^-exp` with `0 <= exp <= 19` (`scale = 10^exp` fits in `u64`).
    ///
    /// Splitting `ts_raw` into integer seconds and subsecond ticks (and dividing by the exact
    /// `f64` integer `10^exp` rather than multiplying by the inexact reciprocal `10^-exp`)
    /// preserves full 64-bit integer precision for nanosecond captures and aligns bit-for-bit
    /// with `tshark` `.tsv` decimal timestamps parsed via `str::parse::<f64>()`.
    Decimal { scale: u64, scale_f64: f64 },
    /// Binary resolution `2^-exp`, or decimal `10^-exp` with `exp >= 20` (where `u64::MAX < 10^exp`
    /// so `ts_raw` carries no whole-second component).
    Float(f64),
}

impl Default for TsResolution {
    fn default() -> Self {
        // Default PCAPNG resolution when `if_tsresol` is omitted is 10^-6 s.
        Self::Decimal {
            scale: 1_000_000,
            scale_f64: 1_000_000.0,
        }
    }
}

#[derive(Clone, Copy)]
struct InterfaceInfo {
    linktype: u32,
    ts_resol: TsResolution,
    ts_offset: i64,
}

impl Default for InterfaceInfo {
    fn default() -> Self {
        Self {
            linktype: LINKTYPE_ETHERNET,
            ts_resol: TsResolution::default(),
            ts_offset: 0,
        }
    }
}

impl InterfaceInfo {
    /// Converts a raw 64-bit PCAPNG packet timestamp to Unix epoch seconds (`f64`).
    #[inline]
    fn decode_timestamp(&self, ts_raw: u64) -> f64 {
        const MAX_EXACT_F64_INT: u64 = 1u64 << 53;
        match self.ts_resol {
            TsResolution::Decimal { scale, scale_f64 } => {
                if self.ts_offset == 0 && ts_raw <= MAX_EXACT_F64_INT {
                    // Both `ts_raw` and `scale = 10^exp` (exp <= 19 <= 22) are exact in `f64`,
                    // so a single IEEE 754 division yields the exact correctly-rounded value.
                    (ts_raw as f64) / scale_f64
                } else {
                    let whole = ts_raw / scale;
                    let sub = ts_raw % scale;
                    let secs = (self.ts_offset as i128) + (whole as i128);
                    let total = secs * (scale as i128) + (sub as i128);
                    if total.unsigned_abs() <= MAX_EXACT_F64_INT as u128 {
                        (total as f64) / scale_f64
                    } else {
                        (secs as f64) + (sub as f64) / scale_f64
                    }
                }
            }
            TsResolution::Float(scale) => (self.ts_offset as f64) + (ts_raw as f64) * scale,
        }
    }
}

/// Pure-Rust streaming reader for PCAP Next Generation (`.pcapng`) files.
///
/// Handles multiple sections, endianness markers (`0x1A2B3C4D`), Interface Description
/// Blocks (`if_tsresol` binary/decimal resolutions and `if_tsoffset` offsets), Enhanced
/// Packet Blocks (`EPB`), Simple Packet Blocks (`SPB`), and obsolete Packet Blocks (`PB`).
pub struct PcapNgReader<R: Read> {
    reader: R,
    is_le: bool,
    interfaces: Vec<InterfaceInfo>,
    buf: Vec<u8>,
}

impl<R: Read> PcapNgReader<R> {
    fn parse_shb(
        reader: &mut R,
        len_bytes: [u8; 4],
        bom: [u8; 4],
        buf: &mut Vec<u8>,
    ) -> Result<bool> {
        let is_le = match bom {
            [0x4d, 0x3c, 0x2b, 0x1a] => true,
            [0x1a, 0x2b, 0x3c, 0x4d] => false,
            _ => {
                return Err(KitsuneError::Parse(format!(
                    "Invalid PCAPNG byte-order magic: {:02x?}",
                    bom
                )))
            }
        };
        let total_len = read_u32(&len_bytes, is_le) as usize;
        if !(28..=16 * 1024 * 1024).contains(&total_len) {
            return Err(KitsuneError::Parse(format!(
                "Invalid PCAPNG SHB total length: {total_len}"
            )));
        }
        let rem = total_len - 12;
        if buf.len() < rem {
            buf.resize(rem, 0);
        }
        reader.read_exact(&mut buf[..rem])?;
        Ok(is_le)
    }

    fn decode_timed_packet_block(
        interfaces: &[InterfaceInfo],
        body: &[u8],
        is_le: bool,
        block_name: &str,
        iface_id: usize,
        rec: &mut PacketRecord,
    ) -> Result<()> {
        let ts_high = read_u32(&body[4..8], is_le) as u64;
        let ts_low = read_u32(&body[8..12], is_le) as u64;
        let cap_len = read_u32(&body[12..16], is_le) as usize;
        let orig_len = read_u32(&body[16..20], is_le);

        if cap_len > body.len() - 20 {
            return Err(KitsuneError::Parse(format!(
                "PCAPNG {block_name} captured length exceeds block size"
            )));
        }
        let iface = interfaces.get(iface_id).copied().unwrap_or_default();
        let ts_raw = (ts_high << 32) | ts_low;
        let timestamp = iface.decode_timestamp(ts_raw);

        decode_frame_into(
            &body[20..20 + cap_len],
            iface.linktype,
            orig_len,
            timestamp,
            rec,
        );
        Ok(())
    }

    /// Creates a `PcapNgReader` when the initial 4-byte SHB type `0x0A0D0D0A` has already been read.
    pub(super) fn with_magic(mut reader: R, magic_bytes: [u8; 4]) -> Result<Self> {
        if magic_bytes != [0x0a, 0x0d, 0x0d, 0x0a] {
            return Err(KitsuneError::Parse(format!(
                "Invalid PCAPNG Section Header Block magic: {:02x?}",
                magic_bytes
            )));
        }

        let mut shb_head = [0u8; 8];
        reader.read_exact(&mut shb_head)?;

        let mut buf = vec![0u8; 4096];
        let is_le = Self::parse_shb(
            &mut reader,
            [shb_head[0], shb_head[1], shb_head[2], shb_head[3]],
            [shb_head[4], shb_head[5], shb_head[6], shb_head[7]],
            &mut buf,
        )?;

        Ok(Self {
            reader,
            is_le,
            interfaces: Vec::new(),
            buf,
        })
    }

    /// Creates a `PcapNgReader` from any [`Read`] stream starting at byte 0.
    pub fn new(mut reader: R) -> Result<Self> {
        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic)?;
        Self::with_magic(reader, magic)
    }

    /// Reads blocks until the next packet block is decoded into `rec`, or returns `Ok(false)` on EOF.
    pub fn next_packet_into(&mut self, rec: &mut PacketRecord) -> Result<bool> {
        let mut bhdr = [0u8; 8];
        loop {
            if !read_exact_or_eof(&mut self.reader, &mut bhdr)? {
                return Ok(false);
            }

            // A new Section Header Block can change endianness mid-stream
            if bhdr[0..4] == [0x0a, 0x0d, 0x0d, 0x0a] {
                let mut bom = [0u8; 4];
                self.reader.read_exact(&mut bom)?;
                self.is_le = Self::parse_shb(
                    &mut self.reader,
                    [bhdr[4], bhdr[5], bhdr[6], bhdr[7]],
                    bom,
                    &mut self.buf,
                )?;
                self.interfaces.clear();
                continue;
            }

            let block_type = read_u32(&bhdr[0..4], self.is_le);
            let total_len = read_u32(&bhdr[4..8], self.is_le) as usize;
            if !(12..=32 * 1024 * 1024).contains(&total_len) {
                return Err(KitsuneError::Parse(format!(
                    "Invalid PCAPNG block length {total_len} for type {block_type:#x}"
                )));
            }

            let body_and_trailer = total_len - 8;
            if self.buf.len() < body_and_trailer {
                self.buf.resize(body_and_trailer, 0);
            }
            self.reader.read_exact(&mut self.buf[..body_and_trailer])?;
            // Block payload excludes the trailing 4-byte block total length
            let body = &self.buf[..body_and_trailer - 4];

            match block_type {
                BT_IDB => {
                    if body.len() < 8 {
                        return Err(KitsuneError::Parse("Truncated PCAPNG IDB block".into()));
                    }
                    let linktype = read_u16(&body[0..2], self.is_le) as u32;
                    let (ts_resol, ts_offset) = Self::parse_idb_options(&body[8..], self.is_le);
                    self.interfaces.push(InterfaceInfo {
                        linktype,
                        ts_resol,
                        ts_offset,
                    });
                }
                BT_EPB => {
                    if body.len() < 20 {
                        return Err(KitsuneError::Parse("Truncated PCAPNG EPB block".into()));
                    }
                    let iface_id = read_u32(&body[0..4], self.is_le) as usize;
                    Self::decode_timed_packet_block(
                        &self.interfaces,
                        body,
                        self.is_le,
                        "EPB",
                        iface_id,
                        rec,
                    )?;
                    return Ok(true);
                }
                BT_SPB => {
                    if body.len() < 4 {
                        return Err(KitsuneError::Parse("Truncated PCAPNG SPB block".into()));
                    }
                    let orig_len = read_u32(&body[0..4], self.is_le);
                    let cap_len = (body.len() - 4).min(orig_len as usize);
                    let iface = self.interfaces.first().copied().unwrap_or_default();
                    decode_frame_into(&body[4..4 + cap_len], iface.linktype, orig_len, 0.0, rec);
                    return Ok(true);
                }
                BT_PB => {
                    if body.len() < 20 {
                        return Err(KitsuneError::Parse("Truncated PCAPNG PB block".into()));
                    }
                    let iface_id = read_u16(&body[0..2], self.is_le) as usize;
                    Self::decode_timed_packet_block(
                        &self.interfaces,
                        body,
                        self.is_le,
                        "PB",
                        iface_id,
                        rec,
                    )?;
                    return Ok(true);
                }
                _ => {
                    // Ignore statistics, name resolution, or custom vendor blocks
                }
            }
        }
    }

    fn parse_idb_options(mut opts: &[u8], is_le: bool) -> (TsResolution, i64) {
        let mut ts_resol = TsResolution::default(); // Default PCAPNG resolution is 10^-6 s
        let mut ts_offset = 0_i64;
        while opts.len() >= 4 {
            let code = read_u16(&opts[0..2], is_le);
            let len = read_u16(&opts[2..4], is_le) as usize;
            opts = &opts[4..];
            if code == 0 {
                break; // opt_endofopt
            }
            if opts.len() < len {
                break;
            }
            match code {
                9 if len >= 1 => {
                    // if_tsresol option
                    let v = opts[0];
                    ts_resol = if (v & 0x80) == 0 {
                        let exp = u32::from(v);
                        if exp <= 19 {
                            let scale = 10_u64.pow(exp);
                            TsResolution::Decimal {
                                scale,
                                scale_f64: scale as f64,
                            }
                        } else {
                            TsResolution::Float(10.0_f64.powi(-(exp as i32)))
                        }
                    } else {
                        TsResolution::Float(2.0_f64.powi(-i32::from(v & 0x7f)))
                    };
                }
                14 if len == 8 => {
                    // if_tsoffset option (signed 64-bit integer offset in seconds)
                    let arr = [
                        opts[0], opts[1], opts[2], opts[3], opts[4], opts[5], opts[6], opts[7],
                    ];
                    ts_offset = if is_le {
                        i64::from_le_bytes(arr)
                    } else {
                        i64::from_be_bytes(arr)
                    };
                }
                _ => {}
            }
            let padded = (len + 3) & !3;
            if opts.len() < padded {
                break;
            }
            opts = &opts[padded..];
        }
        (ts_resol, ts_offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn iface_decimal(exp: u32, ts_offset: i64) -> InterfaceInfo {
        let ts_resol = if exp <= 19 {
            let scale = 10_u64.pow(exp);
            TsResolution::Decimal {
                scale,
                scale_f64: scale as f64,
            }
        } else {
            TsResolution::Float(10.0_f64.powi(-(exp as i32)))
        };
        InterfaceInfo {
            linktype: LINKTYPE_ETHERNET,
            ts_resol,
            ts_offset,
        }
    }

    #[test]
    fn decimal_tsresol_matches_decimal_string_parse_bit_for_bit() {
        // Microsecond timestamps that previously suffered 1-ULP drift under `ts_raw as f64 * 1e-6`
        let us_iface = iface_decimal(6, 0);
        for (sec, sub) in [
            (0_u64, 609_034_u64),
            (0, 918_784),
            (1, 609_034),
            (1_000, 258_578),
            (1_540_446_382, 3),
            (1_540_446_382, 4),
            (1_540_446_382, 123_456),
            (1_700_000_000, 999_999),
        ] {
            let ts_raw = sec * 1_000_000 + sub;
            let expected: f64 = format!("{sec}.{sub:06}").parse().unwrap();
            let actual = us_iface.decode_timestamp(ts_raw);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "10^-6 mismatch for {sec}.{sub:06}: actual={actual:?} expected={expected:?}"
            );
        }

        // Nanosecond timestamps exceed 2^53 in raw ticks (`~1.7e18`), requiring whole/sub split
        let ns_iface = iface_decimal(9, 0);
        for (sec, sub) in [
            (0_u64, 903_660_650_u64),
            (1, 678_644_718),
            (1_000, 413_785_292),
            (1_700_000_000, 26_855_092),
            (1_700_000_000, 295_310_485),
            (1_700_000_000, 999_999_999),
        ] {
            let ts_raw = sec * 1_000_000_000 + sub;
            let expected: f64 = format!("{sec}.{sub:09}").parse().unwrap();
            let actual = ns_iface.decode_timestamp(ts_raw);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "10^-9 mismatch for {sec}.{sub:09}: actual={actual:?} expected={expected:?}"
            );
        }

        // Millisecond and whole-second resolutions plus non-zero positive and negative offsets
        let ms_iface = iface_decimal(3, 1_700_000_000);
        let expected_ms: f64 = "1700000001.785".parse().unwrap();
        assert_eq!(
            ms_iface.decode_timestamp(1_785).to_bits(),
            expected_ms.to_bits()
        );

        let sec_iface = iface_decimal(0, 1_700_000_000);
        assert_eq!(
            sec_iface.decode_timestamp(42).to_bits(),
            1_700_000_042.0_f64.to_bits()
        );

        let neg_off_iface = iface_decimal(6, -10);
        let expected_neg: f64 = "-9.642760".parse().unwrap();
        assert_eq!(
            neg_off_iface.decode_timestamp(357_240).to_bits(),
            expected_neg.to_bits()
        );

        // Extreme decimal resolution (exp >= 20) and binary resolution fall back to float scaling
        let exp20_iface = iface_decimal(20, 1_700_000_000);
        assert!(
            (exp20_iface.decode_timestamp(5_000_000_000_000_000_000) - 1_700_000_000.05).abs()
                < 1e-9
        );

        let bin_iface = InterfaceInfo {
            linktype: LINKTYPE_ETHERNET,
            ts_resol: TsResolution::Float(2.0_f64.powi(-10)),
            ts_offset: 0,
        };
        assert_eq!(
            bin_iface
                .decode_timestamp(1_700_000_000 * 1024 + 512)
                .to_bits(),
            1_700_000_000.5_f64.to_bits()
        );
    }
}
