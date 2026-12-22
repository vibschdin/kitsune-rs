//! Pure-Rust streaming parser for PCAP Next Generation (`.pcapng`) capture files.

use crate::error::{KitsuneError, Result};
use crate::parser::ethernet::{decode_frame_into, LINKTYPE_ETHERNET};
use crate::parser::pcap::{read_exact_or_eof, read_u16, read_u32};
use crate::parser::PacketRecord;
use std::io::Read;

const BT_SHB: u32 = 0x0a0d_0d0a;
const BT_IDB: u32 = 0x0000_0001;
const BT_PB: u32 = 0x0000_0002;
const BT_SPB: u32 = 0x0000_0003;
const BT_EPB: u32 = 0x0000_0006;

#[derive(Clone, Copy)]
struct InterfaceInfo {
    linktype: u32,
    ts_resol: f64,
    ts_offset: i64,
}

impl Default for InterfaceInfo {
    fn default() -> Self {
        Self {
            linktype: LINKTYPE_ETHERNET,
            ts_resol: 1e-6,
            ts_offset: 0,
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
    /// Creates a `PcapNgReader` when the initial 4-byte SHB type `0x0A0D0D0A` has already been read.
    pub(crate) fn with_magic(mut reader: R, magic_bytes: [u8; 4]) -> Result<Self> {
        if magic_bytes != [0x0a, 0x0d, 0x0d, 0x0a] {
            return Err(KitsuneError::Parse(format!(
                "Invalid PCAPNG Section Header Block magic: {:02x?}",
                magic_bytes
            )));
        }

        let mut shb_head = [0u8; 8];
        reader.read_exact(&mut shb_head)?;

        let bom = [shb_head[4], shb_head[5], shb_head[6], shb_head[7]];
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

        let total_len = read_u32(&shb_head[0..4], is_le) as usize;
        if !(28..=16 * 1024 * 1024).contains(&total_len) {
            return Err(KitsuneError::Parse(format!(
                "Invalid PCAPNG SHB total length: {total_len}"
            )));
        }
        let rem = total_len - 12;
        let mut buf = vec![0u8; rem.max(4096)];
        reader.read_exact(&mut buf[..rem])?;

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
                self.is_le = match bom {
                    [0x4d, 0x3c, 0x2b, 0x1a] => true,
                    [0x1a, 0x2b, 0x3c, 0x4d] => false,
                    _ => {
                        return Err(KitsuneError::Parse(format!(
                            "Invalid PCAPNG SHB byte-order magic: {:02x?}",
                            bom
                        )))
                    }
                };
                let total_len = read_u32(&bhdr[4..8], self.is_le) as usize;
                if !(28..=16 * 1024 * 1024).contains(&total_len) {
                    return Err(KitsuneError::Parse(format!(
                        "Invalid PCAPNG SHB length: {total_len}"
                    )));
                }
                let rem = total_len - 12;
                if self.buf.len() < rem {
                    self.buf.resize(rem, 0);
                }
                self.reader.read_exact(&mut self.buf[..rem])?;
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
                    let ts_high = read_u32(&body[4..8], self.is_le) as u64;
                    let ts_low = read_u32(&body[8..12], self.is_le) as u64;
                    let cap_len = read_u32(&body[12..16], self.is_le) as usize;
                    let orig_len = read_u32(&body[16..20], self.is_le);

                    if cap_len > body.len() - 20 {
                        return Err(KitsuneError::Parse(
                            "PCAPNG EPB captured length exceeds block size".into(),
                        ));
                    }
                    let iface = self.interfaces.get(iface_id).copied().unwrap_or_default();
                    let ts_raw = (ts_high << 32) | ts_low;
                    let timestamp = (iface.ts_offset as f64) + (ts_raw as f64) * iface.ts_resol;

                    decode_frame_into(
                        &body[20..20 + cap_len],
                        iface.linktype,
                        orig_len,
                        timestamp,
                        rec,
                    );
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
                    let ts_high = read_u32(&body[4..8], self.is_le) as u64;
                    let ts_low = read_u32(&body[8..12], self.is_le) as u64;
                    let cap_len = read_u32(&body[12..16], self.is_le) as usize;
                    let orig_len = read_u32(&body[16..20], self.is_le);

                    if cap_len > body.len() - 20 {
                        return Err(KitsuneError::Parse(
                            "PCAPNG PB captured length exceeds block size".into(),
                        ));
                    }
                    let iface = self.interfaces.get(iface_id).copied().unwrap_or_default();
                    let ts_raw = (ts_high << 32) | ts_low;
                    let timestamp = (iface.ts_offset as f64) + (ts_raw as f64) * iface.ts_resol;

                    decode_frame_into(
                        &body[20..20 + cap_len],
                        iface.linktype,
                        orig_len,
                        timestamp,
                        rec,
                    );
                    return Ok(true);
                }
                BT_SHB => {}
                _ => {
                    // Ignore statistics, name resolution, or custom vendor blocks
                }
            }
        }
    }

    fn parse_idb_options(mut opts: &[u8], is_le: bool) -> (f64, i64) {
        let mut ts_resol = 1e-6; // Default PCAPNG resolution is 10^-6 s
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
                        10.0_f64.powi(-(v as i32))
                    } else {
                        2.0_f64.powi(-((v & 0x7f) as i32))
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
