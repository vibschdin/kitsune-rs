//! Zero-allocation link-layer, network-layer, and transport-layer frame decoder.
//!
//! Decodes raw packet payloads from Ethernet, IEEE 802.1Q/802.1ad VLAN, Linux cooked
//! capture (SLL / SLL2), BSD loopback, and Raw IP into [`PacketRecord`].

use crate::parser::PacketRecord;
use std::fmt::Write as _;
use std::net::Ipv6Addr;

const HEX: &[u8; 16] = b"0123456789abcdef";

/// BSD loopback encapsulation (`DLT_NULL`, link-layer header type `0`).
pub const LINKTYPE_NULL: u32 = 0;
/// IEEE 802.3 Ethernet (`DLT_EN10MB`, link-layer header type `1`).
pub const LINKTYPE_ETHERNET: u32 = 1;
/// Raw IPv4/IPv6 packets (`DLT_RAW` on OpenBSD, link-layer header type `12`).
pub const LINKTYPE_RAW_ALT1: u32 = 12;
/// Raw IPv4/IPv6 packets (`DLT_RAW` on BSD/macOS, link-layer header type `14`).
pub const LINKTYPE_RAW_ALT2: u32 = 14;
/// Standard libpcap Raw IPv4/IPv6 packets (`LINKTYPE_RAW`, link-layer header type `101`).
pub const LINKTYPE_RAW: u32 = 101;
/// OpenBSD loopback encapsulation (`DLT_LOOP`, link-layer header type `108`).
pub const LINKTYPE_LOOP: u32 = 108;
/// Linux cooked-mode capture v1 (`DLT_LINUX_SLL`, link-layer header type `113`).
pub const LINKTYPE_LINUX_SLL: u32 = 113;
/// Linux cooked-mode capture v2 (`DLT_LINUX_SLL2`, link-layer header type `276`).
pub const LINKTYPE_LINUX_SLL2: u32 = 276;

#[inline]
pub(crate) fn write_mac(out: &mut String, bytes: &[u8]) {
    out.clear();
    if bytes.len() < 6 {
        return;
    }
    let mut buf = [0u8; 17];
    for i in 0..6 {
        let b = bytes[i];
        buf[i * 3] = HEX[(b >> 4) as usize];
        buf[i * 3 + 1] = HEX[(b & 0x0f) as usize];
        if i < 5 {
            buf[i * 3 + 2] = b':';
        }
    }
    // `buf` contains only ASCII hex digits and ':'
    out.push_str(std::str::from_utf8(&buf).expect("valid ASCII MAC"));
}

#[inline]
pub(crate) fn write_u16_dec(out: &mut String, mut val: u16) {
    out.clear();
    if val == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 5];
    let mut pos = 5;
    while val > 0 {
        pos -= 1;
        buf[pos] = b'0' + (val % 10) as u8;
        val /= 10;
    }
    out.push_str(std::str::from_utf8(&buf[pos..]).expect("valid ASCII u16"));
}

#[inline]
pub(crate) fn write_ipv4(out: &mut String, bytes: [u8; 4]) {
    out.clear();
    let mut buf = [0u8; 15];
    let mut len = 0;
    for (idx, &octet) in bytes.iter().enumerate() {
        if idx > 0 {
            buf[len] = b'.';
            len += 1;
        }
        if octet >= 100 {
            buf[len] = b'0' + octet / 100;
            buf[len + 1] = b'0' + (octet / 10) % 10;
            buf[len + 2] = b'0' + octet % 10;
            len += 3;
        } else if octet >= 10 {
            buf[len] = b'0' + octet / 10;
            buf[len + 1] = b'0' + octet % 10;
            len += 2;
        } else {
            buf[len] = b'0' + octet;
            len += 1;
        }
    }
    out.push_str(std::str::from_utf8(&buf[..len]).expect("valid ASCII IPv4"));
}

#[inline]
pub(crate) fn write_ipv6(out: &mut String, bytes: &[u8]) {
    out.clear();
    if let Ok(arr) = <[u8; 16]>::try_from(bytes) {
        let addr = Ipv6Addr::from(arr);
        let _ = write!(out, "{addr}");
    }
}

/// Decodes a raw captured frame under `linktype` into `rec` with zero per-packet heap allocations,
/// replicating the exact protocol extraction rules of `FeatureExtractor.py` (`tshark` / `scapy`).
pub fn decode_frame_into(
    buf: &[u8],
    linktype: u32,
    orig_len: u32,
    timestamp: f64,
    rec: &mut PacketRecord,
) {
    rec.reset(orig_len, timestamp);

    let (mut ethertype, mut off): (u16, usize) = match linktype {
        LINKTYPE_ETHERNET => {
            if buf.len() < 14 {
                return;
            }
            write_mac(&mut rec.dst_mac, &buf[0..6]);
            write_mac(&mut rec.src_mac, &buf[6..12]);
            (u16::from_be_bytes([buf[12], buf[13]]), 14)
        }
        LINKTYPE_RAW | LINKTYPE_RAW_ALT1 | LINKTYPE_RAW_ALT2 => {
            if buf.is_empty() {
                return;
            }
            let ver = buf[0] >> 4;
            let et = match ver {
                4 => 0x0800,
                6 => 0x86dd,
                _ => 0,
            };
            (et, 0)
        }
        LINKTYPE_LINUX_SLL => {
            if buf.len() < 16 {
                return;
            }
            let halen = u16::from_be_bytes([buf[4], buf[5]]) as usize;
            if halen >= 6 {
                write_mac(&mut rec.src_mac, &buf[6..12]);
            }
            (u16::from_be_bytes([buf[14], buf[15]]), 16)
        }
        LINKTYPE_LINUX_SLL2 => {
            if buf.len() < 20 {
                return;
            }
            let halen = buf[11] as usize;
            if halen >= 6 {
                write_mac(&mut rec.src_mac, &buf[12..18]);
            }
            (u16::from_be_bytes([buf[0], buf[1]]), 20)
        }
        LINKTYPE_NULL | LINKTYPE_LOOP => {
            if buf.len() < 4 {
                return;
            }
            let fam_le = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
            let fam_be = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]);
            let fam = if fam_le <= 64 { fam_le } else { fam_be };
            let et = match fam {
                2 => 0x0800,
                10 | 24 | 28 | 30 => 0x86dd,
                _ => 0,
            };
            (et, 4)
        }
        _ => return,
    };

    // Unwrap IEEE 802.1Q / 802.1ad VLAN tags (up to 3 stacked tags)
    for _ in 0..3 {
        if matches!(ethertype, 0x8100 | 0x88a8 | 0x9100) && buf.len() >= off + 4 {
            ethertype = u16::from_be_bytes([buf[off + 2], buf[off + 3]]);
            off += 4;
        } else {
            break;
        }
    }

    let mut is_arp = false;
    let mut is_icmp = false;
    let mut arp_sip = [0u8; 4];
    let mut arp_dip = [0u8; 4];

    match ethertype {
        0x0800 if buf.len() >= off + 20 => {
            rec.ip_type = Some(0);
            let ihl = ((buf[off] & 0x0f) as usize) * 4;
            let proto = buf[off + 9];
            let frag_off = u16::from_be_bytes([buf[off + 6], buf[off + 7]]) & 0x1fff;
            write_ipv4(
                &mut rec.src_ip,
                [buf[off + 12], buf[off + 13], buf[off + 14], buf[off + 15]],
            );
            write_ipv4(
                &mut rec.dst_ip,
                [buf[off + 16], buf[off + 17], buf[off + 18], buf[off + 19]],
            );

            if ihl >= 20 && frag_off == 0 && buf.len() >= off + ihl {
                let l4 = off + ihl;
                if matches!(proto, 6 | 17) && buf.len() >= l4 + 4 {
                    let sp = u16::from_be_bytes([buf[l4], buf[l4 + 1]]);
                    let dp = u16::from_be_bytes([buf[l4 + 2], buf[l4 + 3]]);
                    write_u16_dec(&mut rec.src_proto, sp);
                    write_u16_dec(&mut rec.dst_proto, dp);
                    rec.has_socket = true;
                } else if proto == 1 && buf.len() >= l4 + 4 {
                    is_icmp = true;
                    let ic_type = buf[l4];
                    // ICMP error messages (Destination Unreachable=3, Source Quench=4,
                    // Redirect=5, Time Exceeded=11, Parameter Problem=12) carry the original
                    // IPv4 header + first 8 bytes of L4 header; both tshark (`-E occurrence=f`)
                    // and scapy (`haslayer(TCP|UDP)`) extract those inner TCP/UDP ports.
                    if matches!(ic_type, 3 | 4 | 5 | 11 | 12) && buf.len() >= l4 + 8 + 20 {
                        let in_off = l4 + 8;
                        if (buf[in_off] >> 4) == 4 {
                            let in_ihl = ((buf[in_off] & 0x0f) as usize) * 4;
                            let in_frag =
                                u16::from_be_bytes([buf[in_off + 6], buf[in_off + 7]]) & 0x1fff;
                            let in_proto = buf[in_off + 9];
                            let in_l4 = in_off + in_ihl;
                            if in_ihl >= 20
                                && in_frag == 0
                                && matches!(in_proto, 6 | 17)
                                && buf.len() >= in_l4 + 4
                            {
                                let sp = u16::from_be_bytes([buf[in_l4], buf[in_l4 + 1]]);
                                let dp = u16::from_be_bytes([buf[in_l4 + 2], buf[in_l4 + 3]]);
                                write_u16_dec(&mut rec.src_proto, sp);
                                write_u16_dec(&mut rec.dst_proto, dp);
                            }
                        }
                    }
                }
            }
        }
        0x86dd if buf.len() >= off + 40 => {
            rec.ip_type = Some(1);
            let mut nh = buf[off + 6];
            write_ipv6(&mut rec.src_ip, &buf[off + 8..off + 24]);
            write_ipv6(&mut rec.dst_ip, &buf[off + 24..off + 40]);

            let mut l4 = off + 40;
            let mut first_frag = true;
            for _ in 0..8 {
                match nh {
                    0 | 43 | 60 if buf.len() >= l4 + 8 => {
                        nh = buf[l4];
                        l4 += (buf[l4 + 1] as usize + 1) * 8;
                    }
                    44 if buf.len() >= l4 + 8 => {
                        let frag_field = u16::from_be_bytes([buf[l4 + 2], buf[l4 + 3]]);
                        if (frag_field & 0xfff8) != 0 {
                            first_frag = false;
                        }
                        nh = buf[l4];
                        l4 += 8;
                    }
                    51 if buf.len() >= l4 + 8 => {
                        // IPv6 Authentication Header (RFC 4302): length in 32-bit words minus 2
                        nh = buf[l4];
                        l4 += (buf[l4 + 1] as usize + 2) * 4;
                    }
                    _ => break,
                }
            }

            if first_frag {
                if matches!(nh, 6 | 17) && buf.len() >= l4 + 4 {
                    let sp = u16::from_be_bytes([buf[l4], buf[l4 + 1]]);
                    let dp = u16::from_be_bytes([buf[l4 + 2], buf[l4 + 3]]);
                    write_u16_dec(&mut rec.src_proto, sp);
                    write_u16_dec(&mut rec.dst_proto, dp);
                    rec.has_socket = true;
                } else if nh == 58 && buf.len() >= l4 + 8 + 40 {
                    // ICMPv6 error messages (1..=4) embedding an inner IPv6 TCP/UDP packet
                    let ic6_type = buf[l4];
                    if matches!(ic6_type, 1..=4) {
                        let in_off = l4 + 8;
                        if (buf[in_off] >> 4) == 6 {
                            let in_nh = buf[in_off + 6];
                            let in_l4 = in_off + 40;
                            if matches!(in_nh, 6 | 17) && buf.len() >= in_l4 + 4 {
                                let sp = u16::from_be_bytes([buf[in_l4], buf[in_l4 + 1]]);
                                let dp = u16::from_be_bytes([buf[in_l4 + 2], buf[in_l4 + 3]]);
                                write_u16_dec(&mut rec.src_proto, sp);
                                write_u16_dec(&mut rec.dst_proto, dp);
                            }
                        }
                    }
                }
            }
        }
        0x0806 if buf.len() >= off + 28 => {
            is_arp = true;
            arp_sip = [buf[off + 14], buf[off + 15], buf[off + 16], buf[off + 17]];
            arp_dip = [buf[off + 24], buf[off + 25], buf[off + 26], buf[off + 27]];
        }
        _ => {}
    }

    // L2 / L3 non-port protocol fallback (exact parity with FeatureExtractor.py lines 136-150)
    if rec.src_proto.is_empty() {
        if is_arp {
            rec.src_proto.push_str("arp");
            rec.dst_proto.push_str("arp");
            write_ipv4(&mut rec.src_ip, arp_sip);
            write_ipv4(&mut rec.dst_ip, arp_dip);
            rec.ip_type = Some(0);
        } else if is_icmp {
            rec.src_proto.push_str("icmp");
            rec.dst_proto.push_str("icmp");
            rec.ip_type = Some(0);
        } else if rec.src_ip.is_empty() && rec.dst_ip.is_empty() && rec.dst_proto.is_empty() {
            rec.src_ip.push_str(&rec.src_mac);
            rec.dst_ip.push_str(&rec.dst_mac);
        }
    }
}
