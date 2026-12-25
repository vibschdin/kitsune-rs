//! Pure-Rust, zero-C-dependency streaming packet parsers (`.pcap`, `.pcapng`, and `.tsv`)
//! and AfterImage [`FeatureExtractor`] (`FE` in `FeatureExtractor.py`).

mod ethernet;
pub mod pcap;
pub mod pcapng;
pub mod tsv;

pub use pcap::PcapReader;
pub use pcapng::PcapNgReader;
pub use tsv::TsvReader;

use crate::after_image::NetStat;
use crate::error::{KitsuneError, Result};
use std::fs::File;
use std::io::{BufRead, BufReader, Cursor, Read};
use std::path::Path;

/// Detected input packet capture format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureFormat {
    /// Classic libpcap capture (`.pcap`).
    Pcap,
    /// PCAP Next Generation capture (`.pcapng`).
    PcapNg,
    /// Pre-parsed Wireshark / `tshark` 19-column tab-separated file (`.tsv`).
    Tsv,
}

impl CaptureFormat {
    /// Canonical lowercase name of this capture format (`"pcap"`, `"pcapng"`, or `"tsv"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pcap => "pcap",
            Self::PcapNg => "pcapng",
            Self::Tsv => "tsv",
        }
    }

    /// Parses a capture format name (`"pcap"`, `"pcapng"`, or `"tsv"`).
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pcap" => Ok(Self::Pcap),
            "pcapng" => Ok(Self::PcapNg),
            "tsv" => Ok(Self::Tsv),
            _ => Err(KitsuneError::InvalidParameter(format!(
                "Invalid capture format '{s}' (expected 'pcap', 'pcapng', or 'tsv')"
            ))),
        }
    }
}

/// Decoded per-packet header metadata consumed by [`NetStat`].
#[derive(Debug, Clone)]
pub struct PacketRecord {
    /// Source Ethernet MAC address (`xx:xx:xx:xx:xx:xx` or empty on raw L3 links).
    pub src_mac: String,
    /// Destination Ethernet MAC address (`xx:xx:xx:xx:xx:xx` or empty on raw L3 links).
    pub dst_mac: String,
    /// Source IPv4/IPv6 address (or fallback MAC address for pure L2 frames).
    pub src_ip: String,
    /// Source TCP/UDP port number, `"arp"`, `"icmp"`, or empty string.
    pub src_proto: String,
    /// Destination IPv4/IPv6 address (or fallback MAC address for pure L2 frames).
    pub dst_ip: String,
    /// Destination TCP/UDP port number, `"arp"`, `"icmp"`, or empty string.
    pub dst_proto: String,
    /// Original on-wire frame length in bytes.
    pub frame_len: u32,
    /// Packet arrival epoch timestamp in seconds.
    pub timestamp: f64,
    /// `true` iff the packet's outer transport header is TCP or UDP (false for ARP, ICMP,
    /// including ICMP/ICMPv6 errors that quote an inner TCP/UDP packet).
    pub has_socket: bool,
}

impl Default for PacketRecord {
    /// Creates a `PacketRecord` with pre-allocated field buffers for zero-allocation reuse.
    fn default() -> Self {
        Self {
            src_mac: String::with_capacity(20),
            dst_mac: String::with_capacity(20),
            src_ip: String::with_capacity(48),
            src_proto: String::with_capacity(12),
            dst_ip: String::with_capacity(48),
            dst_proto: String::with_capacity(12),
            frame_len: 0,
            timestamp: 0.0,
            has_socket: false,
        }
    }
}

impl PacketRecord {
    #[inline]
    fn reset(&mut self, frame_len: u32, timestamp: f64) {
        self.src_mac.clear();
        self.dst_mac.clear();
        self.src_ip.clear();
        self.src_proto.clear();
        self.dst_ip.clear();
        self.dst_proto.clear();
        self.frame_len = frame_len;
        self.timestamp = timestamp;
        self.has_socket = false;
    }
}

/// Small stack-buffered prefix reader used when auto-detecting text/TSV streams
/// without requiring a single `fill_buf()` call to return all probe bytes.
struct PrefixedBufReader<R> {
    prefix: [u8; 24],
    prefix_pos: usize,
    prefix_len: usize,
    inner: R,
}

impl<R> PrefixedBufReader<R> {
    #[inline]
    fn new(inner: R, bytes: &[u8]) -> Self {
        debug_assert!(bytes.len() <= 24);
        let mut prefix = [0u8; 24];
        prefix[..bytes.len()].copy_from_slice(bytes);
        Self {
            prefix,
            prefix_pos: 0,
            prefix_len: bytes.len(),
            inner,
        }
    }
}

impl<R: Read> Read for PrefixedBufReader<R> {
    #[inline]
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.prefix_pos < self.prefix_len {
            let avail = self.prefix_len - self.prefix_pos;
            let n = avail.min(buf.len());
            buf[..n].copy_from_slice(&self.prefix[self.prefix_pos..self.prefix_pos + n]);
            self.prefix_pos += n;
            return Ok(n);
        }
        self.inner.read(buf)
    }
}

impl<R: BufRead> BufRead for PrefixedBufReader<R> {
    #[inline]
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        if self.prefix_pos < self.prefix_len {
            Ok(&self.prefix[self.prefix_pos..self.prefix_len])
        } else {
            self.inner.fill_buf()
        }
    }

    #[inline]
    fn consume(&mut self, amt: usize) {
        if self.prefix_pos < self.prefix_len {
            self.prefix_pos = (self.prefix_pos + amt).min(self.prefix_len);
        } else {
            self.inner.consume(amt);
        }
    }
}

fn read_probe_up_to<R: Read>(
    reader: &mut R,
    buf: &mut [u8],
    filled: &mut usize,
    target: usize,
) -> std::io::Result<()> {
    let target = target.min(buf.len());
    while *filled < target {
        match reader.read(&mut buf[*filled..target]) {
            Ok(0) => break,
            Ok(n) => *filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

enum SourceKind<R: BufRead> {
    Pcap(PcapReader<R>),
    PcapNg(PcapNgReader<R>),
    Tsv(TsvReader<PrefixedBufReader<R>>),
    Closed,
}

/// Unified streaming packet reader supporting `.pcap`, `.pcapng`, and `.tsv` inputs.
pub struct PacketSource<R: BufRead> {
    format: CaptureFormat,
    inner: SourceKind<R>,
}

impl PacketSource<BufReader<File>> {
    /// Opens a `.pcap`, `.pcapng`, or `.tsv` file from disk, auto-detecting the format from magic bytes.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path_ref = path.as_ref();
        let reader = BufReader::with_capacity(256 * 1024, open_file(path_ref)?);
        Self::from_buf_read_with_format(reader, None, Some(path_ref))
    }
}

fn open_file(path: &Path) -> Result<File> {
    File::open(path).map_err(|e| {
        KitsuneError::Io(std::io::Error::new(
            e.kind(),
            format!("{}: {e}", path.display()),
        ))
    })
}

#[cfg(any(feature = "cli", feature = "python"))]
pub(crate) enum PathOrStream<R> {
    File(File),
    Stream(R),
}

#[cfg(any(feature = "cli", feature = "python"))]
impl<R: Read> Read for PathOrStream<R> {
    #[inline]
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::File(file) => file.read(buf),
            Self::Stream(stream) => stream.read(buf),
        }
    }
}

#[cfg(any(feature = "cli", feature = "python"))]
pub(crate) fn open_path_or_stream<R: Read>(
    path: &Path,
    format: Option<CaptureFormat>,
    stream: impl FnOnce() -> R,
) -> Result<PacketSource<BufReader<PathOrStream<R>>>> {
    if path.as_os_str() == "-" {
        let reader = BufReader::with_capacity(128 * 1024, PathOrStream::Stream(stream()));
        PacketSource::from_buf_read_with_format(reader, format, None)
    } else {
        let reader = BufReader::with_capacity(256 * 1024, PathOrStream::File(open_file(path)?));
        PacketSource::from_buf_read_with_format(reader, format, Some(path))
    }
}

impl<'a> PacketSource<Cursor<&'a [u8]>> {
    /// Creates an in-memory `PacketSource` from raw `.pcap`, `.pcapng`, or `.tsv` bytes.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self> {
        Self::from_buf_read_auto(Cursor::new(bytes), None)
    }
}

impl<R: BufRead> PacketSource<R> {
    /// Wraps any [`BufRead`] stream with explicit [`CaptureFormat`].
    pub fn with_format(reader: R, format: CaptureFormat) -> Result<Self> {
        let inner = match format {
            CaptureFormat::Pcap => SourceKind::Pcap(PcapReader::new(reader)?),
            CaptureFormat::PcapNg => SourceKind::PcapNg(PcapNgReader::new(reader)?),
            CaptureFormat::Tsv => {
                SourceKind::Tsv(TsvReader::new(PrefixedBufReader::new(reader, &[])))
            }
        };
        Ok(Self { format, inner })
    }

    /// Auto-detects [`CaptureFormat`] from leading magic/header bytes of any [`BufRead`] stream
    /// (resilient to short reads on pipes and network streams).
    pub fn from_buf_read(reader: R) -> Result<Self> {
        Self::from_buf_read_auto(reader, None)
    }

    fn from_buf_read_with_format(
        reader: R,
        format: Option<CaptureFormat>,
        path: Option<&Path>,
    ) -> Result<Self> {
        match format {
            Some(fmt) => Self::with_format(reader, fmt),
            None => Self::from_buf_read_auto(reader, path),
        }
    }

    /// Auto-detects [`CaptureFormat`] by reading the leading magic/header bytes of `reader`
    /// (resilient to short reads on pipes/streams, falling back to `path` extension for `.tsv`).
    fn from_buf_read_auto(mut reader: R, path: Option<&Path>) -> Result<Self> {
        const UTF8_BOM: &[u8; 3] = b"\xef\xbb\xbf";
        const TSV_PREFIX: &[u8; 16] = b"frame.time_epoch";
        let mut probe = [0u8; 24];
        let mut n = 0usize;
        read_probe_up_to(&mut reader, &mut probe, &mut n, 4)?;

        if n >= 4 {
            let magic = [probe[0], probe[1], probe[2], probe[3]];
            match magic {
                [0xd4, 0xc3, 0xb2, 0xa1]
                | [0xa1, 0xb2, 0xc3, 0xd4]
                | [0x4d, 0x3c, 0xb2, 0xa1]
                | [0xa1, 0xb2, 0x3c, 0x4d] => {
                    return Ok(Self {
                        format: CaptureFormat::Pcap,
                        inner: SourceKind::Pcap(PcapReader::with_magic(reader, magic)?),
                    });
                }
                [0x0a, 0x0d, 0x0d, 0x0a] => {
                    return Ok(Self {
                        format: CaptureFormat::PcapNg,
                        inner: SourceKind::PcapNg(PcapNgReader::with_magic(reader, magic)?),
                    });
                }
                _ => {}
            }
        }

        // Check if TSV by extension or header prefix
        let ext = path
            .and_then(|p| p.extension())
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase());

        let is_tsv = matches!(ext.as_deref(), Some("tsv")) || {
            let bom_len = if n >= 3 && &probe[..3] == UTF8_BOM {
                3
            } else {
                0
            };
            let target = bom_len + TSV_PREFIX.len();
            let prefix_matches = n > bom_len
                && probe[bom_len..n] == TSV_PREFIX[..(n - bom_len).min(TSV_PREFIX.len())];
            if prefix_matches {
                read_probe_up_to(&mut reader, &mut probe, &mut n, target)?;
                n >= target && &probe[bom_len..target] == TSV_PREFIX
            } else {
                false
            }
        };

        if is_tsv {
            return Ok(Self {
                format: CaptureFormat::Tsv,
                inner: SourceKind::Tsv(TsvReader::new(PrefixedBufReader::new(reader, &probe[..n]))),
            });
        }

        let name = path
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "<stream>".into());
        Err(KitsuneError::Parse(format!(
            "Unsupported or unrecognized capture format for '{name}' (expected .pcap, .pcapng, or .tsv)"
        )))
    }

    /// Detected format of the underlying capture stream.
    #[inline]
    pub fn format(&self) -> CaptureFormat {
        self.format
    }

    /// Decodes the next packet into `rec`, returning `Ok(false)` at EOF or if closed.
    #[inline]
    pub fn next_packet_into(&mut self, rec: &mut PacketRecord) -> Result<bool> {
        match &mut self.inner {
            SourceKind::Pcap(r) => r.next_packet_into(rec),
            SourceKind::PcapNg(r) => r.next_packet_into(rec),
            SourceKind::Tsv(r) => r.next_packet_into(rec),
            SourceKind::Closed => Ok(false),
        }
    }

    /// Closes the underlying reader, immediately releasing any OS file handles and buffers.
    ///
    /// Subsequent reads return `Ok(false)` (EOF).
    #[inline]
    pub fn close(&mut self) {
        self.inner = SourceKind::Closed;
    }

    /// Returns `true` if [`close`](Self::close) has been called on this packet source.
    #[inline]
    pub fn is_closed(&self) -> bool {
        matches!(self.inner, SourceKind::Closed)
    }
}

/// Streaming packet feature extractor (`FE` in `FeatureExtractor.py`).
///
/// Combines a streaming [`PacketSource`] with an AfterImage [`NetStat`] engine to yield
/// `20 * L` (`Compat`, `100` for the default 5 λ windows) or `23 * L` (`Paper`, `115`
/// for the default 5 λ windows) incremental network statistics vectors one packet at a time.
pub struct FeatureExtractor<R: BufRead = BufReader<File>> {
    source: PacketSource<R>,
    limit: Option<usize>,
    cur_packet_idx: usize,
    nstat: NetStat,
    record: PacketRecord,
}

impl FeatureExtractor<BufReader<File>> {
    /// Opens a `.pcap`, `.pcapng`, or `.tsv` file with an optional packet `limit`.
    pub fn open<P: AsRef<Path>>(path: P, limit: Option<usize>) -> Result<Self> {
        Self::open_with_net_stat(path, limit, NetStat::default())
    }

    /// Opens a capture file with a custom [`NetStat`] configuration (custom `lambdas` and table limits).
    pub fn open_with_net_stat<P: AsRef<Path>>(
        path: P,
        limit: Option<usize>,
        nstat: NetStat,
    ) -> Result<Self> {
        let source = PacketSource::open(path)?;
        Ok(Self::from_source(source, limit, nstat))
    }
}

impl<R: Read> FeatureExtractor<BufReader<R>> {
    /// Creates a `FeatureExtractor` from an arbitrary [`Read`] stream and [`CaptureFormat`].
    pub fn from_reader(reader: R, format: CaptureFormat, limit: Option<usize>) -> Result<Self> {
        Self::from_reader_with_net_stat(reader, format, limit, NetStat::default())
    }

    /// Creates a `FeatureExtractor` from an arbitrary [`Read`] stream, [`CaptureFormat`], and custom [`NetStat`].
    pub fn from_reader_with_net_stat(
        reader: R,
        format: CaptureFormat,
        limit: Option<usize>,
        nstat: NetStat,
    ) -> Result<Self> {
        let buf_reader = BufReader::with_capacity(128 * 1024, reader);
        let source = PacketSource::with_format(buf_reader, format)?;
        Ok(Self::from_source(source, limit, nstat))
    }
}

impl<R: BufRead> FeatureExtractor<R> {
    /// Constructs a `FeatureExtractor` from an existing [`PacketSource`] and [`NetStat`].
    pub fn from_source(source: PacketSource<R>, limit: Option<usize>, nstat: NetStat) -> Self {
        Self {
            source,
            limit,
            cur_packet_idx: 0,
            nstat,
            record: PacketRecord::default(),
        }
    }

    /// Detected capture format (`.pcap`, `.pcapng`, or `.tsv`).
    #[inline]
    pub fn format(&self) -> CaptureFormat {
        self.source.format()
    }

    /// Number of features produced per packet (`100` in `Compat`,
    /// `115` in `Paper` for the default 5 decay windows).
    #[inline]
    pub fn num_features(&self) -> usize {
        self.nstat.num_features()
    }

    /// Ordered feature names matching `netStat.py::getNetStatHeaders()`.
    #[inline]
    pub fn feature_headers(&self) -> Vec<String> {
        self.nstat.get_net_stat_headers()
    }

    /// Number of packets processed so far.
    #[inline]
    pub fn packets_processed(&self) -> usize {
        self.cur_packet_idx
    }

    /// Reference to the most recently decoded packet header metadata.
    #[inline]
    pub fn last_packet(&self) -> &PacketRecord {
        &self.record
    }

    /// Immutable access to the underlying [`NetStat`] engine.
    #[inline]
    pub fn net_stat(&self) -> &NetStat {
        &self.nstat
    }

    /// Mutable access to the underlying [`NetStat`] engine for live Python
    /// `FeatureExtractor.nstat` views.
    #[cfg(feature = "python")]
    #[inline]
    pub(crate) fn net_stat_mut(&mut self) -> &mut NetStat {
        &mut self.nstat
    }

    /// Sets or clears a hard global entry cap (`>= 7`) across all underlying AfterImage tables.
    #[inline]
    pub fn set_max_entries(&mut self, max_entries: Option<usize>) -> Result<()> {
        self.nstat.set_max_entries(max_entries)
    }

    /// Configures periodic decayed-record cleanup and on-full eviction across all underlying
    /// AfterImage tables.
    #[inline]
    pub fn set_eviction(
        &mut self,
        cleanup_interval: Option<usize>,
        cutoff_weight: f64,
        evict_on_full: bool,
    ) -> Result<()> {
        self.nstat
            .set_eviction(cleanup_interval, cutoff_weight, evict_on_full)
    }

    /// Decays all tracked AfterImage stream tables to `cur_time` and removes records with
    /// `weight <= cutoff_weight`. Returns the total number of 1D entries evicted.
    #[inline]
    pub fn clean_old_records(&mut self, cutoff_weight: f64, cur_time: f64) -> usize {
        self.nstat.clean_old_records(cutoff_weight, cur_time)
    }

    /// Extracts the next packet's feature vector directly into `out` (`out.len() == self.num_features()`).
    /// Returns `Ok(false)` when EOF or `limit` is reached.
    pub fn next_vector_into(&mut self, out: &mut [f64]) -> Result<bool> {
        let expected = self.num_features();
        if out.len() != expected {
            return Err(KitsuneError::InvalidParameter(format!(
                "FeatureExtractor expected output slice of length {expected}, got {}",
                out.len()
            )));
        }
        if let Some(lim) = self.limit {
            if self.cur_packet_idx >= lim {
                return Ok(false);
            }
        }

        if !self.source.next_packet_into(&mut self.record)? {
            return Ok(false);
        }
        self.cur_packet_idx += 1;

        self.nstat.update_get_stats_record_into(&self.record, out)?;
        Ok(true)
    }

    /// Closes the underlying packet source, immediately releasing any OS file handles.
    ///
    /// Already extracted metadata and `NetStat` state remain accessible; subsequent reads yield EOF.
    #[inline]
    pub fn close(&mut self) {
        self.source.close();
    }

    /// Extracts and returns the next packet's feature vector, or `Ok(None)` at EOF / `limit`.
    pub fn next_vector(&mut self) -> Result<Option<Vec<f64>>> {
        let mut buf = vec![0.0; self.num_features()];
        if self.next_vector_into(&mut buf)? {
            Ok(Some(buf))
        } else {
            Ok(None)
        }
    }
}
