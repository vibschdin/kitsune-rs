//! Streaming parser for Wireshark / `tshark` 19-column tab-separated packet exports (`.tsv`).

use crate::error::{KitsuneError, Result};
use crate::parser::PacketRecord;
use std::io::BufRead;

/// Streaming reader for Wireshark / `tshark` tab-separated packet exports (`.tsv`),
/// matching `FeatureExtractor.py`'s 19-column format:
///
/// `0: frame.time_epoch`, `1: frame.len`, `2: eth.src`, `3: eth.dst`,
/// `4: ip.src`, `5: ip.dst`, `6: tcp.srcport`, `7: tcp.dstport`,
/// `8: udp.srcport`, `9: udp.dstport`, `10: icmp.type`, `11: icmp.code`,
/// `12: arp.opcode`, `13: arp.src.hw_mac`, `14: arp.src.proto_ipv4`,
/// `15: arp.dst.hw_mac`, `16: arp.dst.proto_ipv4`, `17: ipv6.src`, `18: ipv6.dst`.
pub struct TsvReader<R: BufRead> {
    reader: R,
    line_buf: String,
    header_consumed: bool,
}

impl<R: BufRead> TsvReader<R> {
    /// Wraps a buffered reader as a streaming `TsvReader`.
    pub fn new(reader: R) -> Self {
        Self {
            reader,
            line_buf: String::with_capacity(256),
            header_consumed: false,
        }
    }

    /// Reads and parses the next packet row into `rec` with zero per-row heap allocations.
    /// Automatically skips the initial header row (`frame.time_epoch\t...`).
    pub fn next_packet_into(&mut self, rec: &mut PacketRecord) -> Result<bool> {
        loop {
            self.line_buf.clear();
            let n = self.reader.read_line(&mut self.line_buf)?;
            if n == 0 {
                return Ok(false);
            }

            let line = self.line_buf.trim_end_matches(['\r', '\n']);
            if line.is_empty() {
                continue;
            }

            if !self.header_consumed {
                self.header_consumed = true;
                if line.starts_with("frame.time_epoch") {
                    continue;
                }
            }

            let mut cols = [""; 19];
            for (idx, field) in line.split('\t').enumerate() {
                if idx < 19 {
                    cols[idx] = field;
                } else {
                    break;
                }
            }

            let timestamp: f64 = cols[0].parse().map_err(|e| {
                KitsuneError::Parse(format!("Invalid TSV timestamp '{}': {e}", cols[0]))
            })?;
            if !timestamp.is_finite() {
                return Err(KitsuneError::Parse(format!(
                    "Non-finite TSV timestamp '{}'",
                    cols[0]
                )));
            }
            let frame_len: u32 = cols[1].parse().map_err(|e| {
                KitsuneError::Parse(format!("Invalid TSV frame.len '{}': {e}", cols[1]))
            })?;

            rec.reset(frame_len, timestamp);
            rec.src_mac.push_str(cols[2]);
            rec.dst_mac.push_str(cols[3]);

            if !cols[4].is_empty() {
                rec.src_ip.push_str(cols[4]);
                rec.dst_ip.push_str(cols[5]);
                rec.ip_type = Some(0);
            } else if !cols[17].is_empty() {
                rec.src_ip.push_str(cols[17]);
                rec.dst_ip.push_str(cols[18]);
                rec.ip_type = Some(1);
            }

            rec.src_proto.push_str(cols[6]);
            rec.src_proto.push_str(cols[8]);
            rec.dst_proto.push_str(cols[7]);
            rec.dst_proto.push_str(cols[9]);
            rec.has_socket = cols[10].is_empty()
                && cols[12].is_empty()
                && !rec.src_proto.is_empty()
                && !rec.dst_proto.is_empty();

            if rec.src_proto.is_empty() {
                if !cols[12].is_empty() {
                    rec.src_proto.push_str("arp");
                    rec.dst_proto.push_str("arp");
                    rec.src_ip.clear();
                    rec.src_ip.push_str(cols[14]);
                    rec.dst_ip.clear();
                    rec.dst_ip.push_str(cols[16]);
                    rec.ip_type = Some(0);
                } else if !cols[10].is_empty() {
                    rec.src_proto.push_str("icmp");
                    rec.dst_proto.push_str("icmp");
                    rec.ip_type = Some(0);
                } else if rec.src_ip.is_empty() && rec.dst_ip.is_empty() && rec.dst_proto.is_empty()
                {
                    rec.src_ip.push_str(cols[2]);
                    rec.dst_ip.push_str(cols[3]);
                }
            }

            return Ok(true);
        }
    }
}
