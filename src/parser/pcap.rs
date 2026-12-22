//! Pure-Rust streaming parser for classic libpcap (`.pcap`) capture files.

use crate::error::{KitsuneError, Result};
use crate::parser::ethernet::decode_frame_into;
use crate::parser::PacketRecord;
use std::io::{self, Read};

/// Pure-Rust streaming reader for classic libpcap (`.pcap`) files.
///
/// Supports both little-endian and big-endian headers as well as microsecond
/// (`0xa1b2c3d4`) and nanosecond (`0xa1b23c4d`) timestamp precision.
pub struct PcapReader<R: Read> {
    reader: R,
    is_le: bool,
    ts_scale: f64,
    linktype: u32,
    buf: Vec<u8>,
}

impl<R: Read> PcapReader<R> {
    /// Creates a `PcapReader` when the first 4 magic bytes have already been read.
    pub(crate) fn with_magic(mut reader: R, magic_bytes: [u8; 4]) -> Result<Self> {
        let (is_le, ts_scale) = match magic_bytes {
            [0xd4, 0xc3, 0xb2, 0xa1] => (true, 1e-6),
            [0xa1, 0xb2, 0xc3, 0xd4] => (false, 1e-6),
            [0x4d, 0x3c, 0xb2, 0xa1] => (true, 1e-9),
            [0xa1, 0xb2, 0x3c, 0x4d] => (false, 1e-9),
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
            ts_scale,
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

    /// Link-layer header type reported by the PCAP global header.
    #[inline]
    pub fn linktype(&self) -> u32 {
        self.linktype
    }

    /// Reads and decodes the next packet into `rec`. Returns `Ok(false)` on clean EOF.
    pub fn next_packet_into(&mut self, rec: &mut PacketRecord) -> Result<bool> {
        let mut phdr = [0u8; 16];
        if !read_exact_or_eof(&mut self.reader, &mut phdr)? {
            return Ok(false);
        }

        let ts_sec = read_u32(&phdr[0..4], self.is_le) as f64;
        let ts_sub = read_u32(&phdr[4..8], self.is_le) as f64;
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

        let timestamp = ts_sec + ts_sub * self.ts_scale;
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
pub(crate) fn read_u32(b: &[u8], is_le: bool) -> u32 {
    let arr = [b[0], b[1], b[2], b[3]];
    if is_le {
        u32::from_le_bytes(arr)
    } else {
        u32::from_be_bytes(arr)
    }
}

#[inline]
pub(crate) fn read_u16(b: &[u8], is_le: bool) -> u16 {
    let arr = [b[0], b[1]];
    if is_le {
        u16::from_le_bytes(arr)
    } else {
        u16::from_be_bytes(arr)
    }
}

/// Reads `buf.len()` bytes, returning `Ok(false)` if clean EOF occurs at byte 0.
pub(crate) fn read_exact_or_eof<R: Read>(reader: &mut R, buf: &mut [u8]) -> io::Result<bool> {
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
