//! Audio sources: WAV (PCM 16/24/32-bit, IEEE float 32/64, WAVE_FORMAT_EXTENSIBLE) or headerless raw PCM.
//! Reads are by frame range and seekable, so a 2-hour call never has to sit in memory and
//! embeddings can pull any span back from disk. Multi-channel input is averaged to mono.
use serde_json::Value;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SampleFmt {
    S16,
    S24,
    S32,
    F32,
    F64,
}

impl SampleFmt {
    fn bytes(self) -> usize {
        match self {
            SampleFmt::S16 => 2,
            SampleFmt::S24 => 3,
            SampleFmt::S32 | SampleFmt::F32 => 4,
            SampleFmt::F64 => 8,
        }
    }
}

pub struct AudioSource {
    file: File,
    pub path: String,
    pub sample_rate: u32,
    pub channels: usize,
    pub fmt: SampleFmt,
    data_offset: u64,
    /// Total frames available (one frame = one sample per channel).
    pub frames: u64,
}

fn u16le(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}
fn u32le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// Open a source path only if it is a regular file. A FIFO, socket or device would block `open`/`read`
/// indefinitely (no cancellation can reach a thread stuck in those calls), so they are refused up front;
/// `metadata` (stat) itself does not block on a FIFO.
fn open_regular(p: &str) -> Result<File, String> {
    let md = std::fs::metadata(p).map_err(|e| format!("cannot open {p}: {e}"))?;
    if !md.is_file() {
        return Err(format!("{p} is not a regular file (FIFOs, sockets and devices are refused)"));
    }
    let f = File::open(p).map_err(|e| format!("cannot open {p}: {e}"))?;
    let md2 = f.metadata().map_err(|e| e.to_string())?;
    if !md2.is_file() {
        return Err(format!("{p} is not a regular file"));
    }
    Ok(f)
}

pub const MAX_CHANNELS: usize = 16;
/// Largest single read (seconds of audio); callers read longer spans in pieces.
pub const MAX_READ_SEC: u64 = 30;

impl AudioSource {
    /// `src` is the protocol's source object: {"wav": path} or {"raw": path, "format": "s16le"|"f32le", "sample_rate": n, "channels": n}.
    pub fn open(src: &Value) -> Result<AudioSource, String> {
        if let Some(p) = src.get("wav").and_then(|v| v.as_str()) {
            return Self::open_wav(p);
        }
        if let Some(p) = src.get("raw").and_then(|v| v.as_str()) {
            let fmt = match src.get("format").and_then(|v| v.as_str()).unwrap_or("s16le") {
                "s16le" => SampleFmt::S16,
                "f32le" => SampleFmt::F32,
                other => return Err(format!("unsupported raw format {other:?} (s16le or f32le)")),
            };
            let sr = src.get("sample_rate").and_then(|v| v.as_u64()).ok_or("raw source needs sample_rate")? as u32;
            let ch = src.get("channels").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
            if !(8000..=96000).contains(&sr) || ch == 0 || ch > MAX_CHANNELS {
                return Err(format!("bad raw sample_rate {sr} or channels {ch}"));
            }
            let file = open_regular(p)?;
            let len = file.metadata().map_err(|e| e.to_string())?.len();
            let frames = len / (fmt.bytes() * ch) as u64;
            return Ok(AudioSource { file, path: p.into(), sample_rate: sr, channels: ch, fmt, data_offset: 0, frames });
        }
        Err("source needs \"wav\" or \"raw\"".into())
    }

    pub fn open_wav(p: &str) -> Result<AudioSource, String> {
        let mut file = open_regular(p)?;
        let flen = file.metadata().map_err(|e| e.to_string())?.len();
        let mut hdr = [0u8; 12];
        file.read_exact(&mut hdr).map_err(|_| format!("{p}: too short for a WAV header"))?;
        if &hdr[0..4] != b"RIFF" || &hdr[8..12] != b"WAVE" {
            return Err(format!("{p}: not a RIFF/WAVE file"));
        }
        let mut fmt: Option<(u16, u16, u32, u16, u16)> = None; // tag, channels, rate, bits, subtag
        let mut pos = 12u64;
        let mut chunks = 0;
        loop {
            chunks += 1;
            if chunks > 1000 {
                return Err(format!("{p}: too many WAV chunks before data"));
            }
            let mut ch = [0u8; 8];
            if file.read_exact(&mut ch).is_err() {
                return Err(format!("{p}: no data chunk"));
            }
            let id = &ch[0..4];
            let size = u32le(&ch[4..8]) as u64;
            pos += 8;
            if id == b"fmt " {
                let mut f = vec![0u8; size.min(64) as usize];
                file.read_exact(&mut f).map_err(|_| format!("{p}: truncated fmt chunk"))?;
                if f.len() < 16 {
                    return Err(format!("{p}: fmt chunk too small"));
                }
                let tag = u16le(&f[0..2]);
                let subtag = if tag == 0xFFFE && f.len() >= 26 { u16le(&f[24..26]) } else { tag };
                fmt = Some((tag, u16le(&f[2..4]), u32le(&f[4..8]), u16le(&f[14..16]), subtag));
                let skip = size + (size & 1) - f.len() as u64;
                file.seek(SeekFrom::Current(skip as i64)).map_err(|e| e.to_string())?;
                pos += size + (size & 1);
            } else if id == b"data" {
                let (_, channels, rate, bits, sub) = fmt.ok_or(format!("{p}: data before fmt"))?;
                let sf = match (sub, bits) {
                    (1, 16) => SampleFmt::S16,
                    (1, 24) => SampleFmt::S24,
                    (1, 32) => SampleFmt::S32,
                    (3, 32) => SampleFmt::F32,
                    (3, 64) => SampleFmt::F64,
                    _ => return Err(format!("{p}: unsupported WAV encoding (format {sub}, {bits} bit)")),
                };
                if channels == 0 || channels as usize > MAX_CHANNELS || !(8000..=96000).contains(&rate) {
                    return Err(format!("{p}: unsupported channels {channels} / rate {rate}"));
                }
                // A file still being written (or written by a streaming encoder) may carry size 0 or 0xFFFFFFFF.
                let avail = flen.saturating_sub(pos);
                let dsize = if size == 0 || size == 0xFFFF_FFFF || size > avail { avail } else { size };
                let frames = dsize / (sf.bytes() * channels as usize) as u64;
                return Ok(AudioSource { file, path: p.into(), sample_rate: rate, channels: channels as usize, fmt: sf, data_offset: pos, frames });
            } else {
                file.seek(SeekFrom::Current((size + (size & 1)) as i64)).map_err(|e| e.to_string())?;
                pos += size + (size & 1);
            }
        }
    }

    /// Mono f32 samples for frames [start, start+n) (clipped to the file). At most `MAX_READ_SEC` per call.
    pub fn read(&mut self, start: u64, n: u64) -> Result<Vec<f32>, String> {
        if start >= self.frames {
            return Ok(Vec::new());
        }
        if n > MAX_READ_SEC * self.sample_rate as u64 {
            return Err(format!("read of {n} frames exceeds the {MAX_READ_SEC} s limit per read"));
        }
        let n = n.min(self.frames - start) as usize;
        let bpf = self.fmt.bytes() * self.channels;
        let mut raw = vec![0u8; n * bpf];
        self.file.seek(SeekFrom::Start(self.data_offset + start * bpf as u64)).map_err(|e| e.to_string())?;
        self.file.read_exact(&mut raw).map_err(|e| format!("read {}: {e}", self.path))?;
        let ch = self.channels;
        let bs = self.fmt.bytes();
        let mut out = Vec::with_capacity(n);
        for f in 0..n {
            let mut acc = 0f32;
            for c in 0..ch {
                let b = &raw[(f * ch + c) * bs..];
                acc += match self.fmt {
                    SampleFmt::S16 => i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0,
                    SampleFmt::S24 => (((b[2] as i32) << 24 | (b[1] as i32) << 16 | (b[0] as i32) << 8) >> 8) as f32 / 8388608.0,
                    SampleFmt::S32 => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2147483648.0,
                    SampleFmt::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                    SampleFmt::F64 => f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32,
                };
            }
            let v = acc / ch as f32;
            out.push(if v.is_finite() { v } else { 0.0 });
        }
        Ok(out)
    }
}

/// Decode little-endian s16 PCM bytes (mono) to f32.
pub fn s16le_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect()
}
pub fn f32le_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| {
            let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            if v.is_finite() { v.clamp(-4.0, 4.0) } else { 0.0 }
        })
        .collect()
}
