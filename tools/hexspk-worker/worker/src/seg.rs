//! Frame probabilities -> per-slot speech segments.
//!
//! Same semantics as NeMo-Speech.cpp's `diar_segments_from_probs` (NeMo ts_vad / pyannote binarize):
//! onset/offset hysteresis -> pad edges -> fill gaps shorter than min_off -> drop segments shorter
//! than min_on. Implemented as a streaming state machine so live and after-call use one code path:
//! a segment is handed out ("final") as soon as no future frame can extend, merge or drop it.
//! Tests check it against a direct batch implementation.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SegParams {
    pub onset: f32,
    pub offset: f32,
    pub pad_onset: f64,
    pub pad_offset: f64,
    pub min_on: f64,
    pub min_off: f64,
}

impl SegParams {
    /// NeMo-Speech.cpp library defaults (NeMo's callhome values for Sortformer v2).
    pub const LIBRARY_DEFAULT: SegParams = SegParams { onset: 0.641, offset: 0.561, pad_onset: 0.229, pad_offset: 0.079, min_on: 0.511, min_off: 0.296 };

    /// Seconds after a frame arrives before a segment ending there can be final.
    pub fn finalize_lag(&self) -> f64 {
        self.pad_onset + self.min_off
    }
    pub fn validate(&self) -> Result<(), String> {
        let ok = self.onset > 0.0 && self.onset < 1.0 && self.offset > 0.0 && self.offset <= self.onset
            && self.pad_onset >= 0.0 && self.pad_offset >= 0.0 && self.min_on >= 0.0 && self.min_off >= 0.0
            && self.pad_onset <= 2.0 && self.pad_offset <= 2.0 && self.min_on <= 5.0 && self.min_off <= 5.0;
        if ok { Ok(()) } else { Err(format!("invalid segmentation parameters {self:?} (need 0<offset<=onset<1, pads/durations 0..2/5 s)")) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seg {
    pub t0: f64,
    pub t1: f64,
    pub slot: usize,
}

#[derive(Clone, Debug, Default)]
struct SlotState {
    active: bool,
    start: i64,
    pending: Option<(f64, f64)>,
}

#[derive(Clone)]
pub struct Segmenter {
    pub p: SegParams,
    k: usize,
    spf: f64,
    pub frames: i64,
    slots: Vec<SlotState>,
}

impl Segmenter {
    pub fn new(k: usize, spf: f64, p: SegParams) -> Segmenter {
        Segmenter { p, k, spf, frames: 0, slots: vec![SlotState::default(); k] }
    }

    fn add_raw(p: &SegParams, st: &mut SlotState, slot: usize, raw: (f64, f64), out: &mut Vec<Seg>) {
        match st.pending {
            Some(ref mut pend) if raw.0 - pend.1 < p.min_off => pend.1 = pend.1.max(raw.1),
            _ => {
                if let Some((a, b)) = st.pending.take() {
                    if b - a >= p.min_on {
                        out.push(Seg { t0: a, t1: b, slot });
                    }
                }
                st.pending = Some(raw);
            }
        }
    }

    /// Feed frame-major probabilities (k per frame). Returns segments that became final.
    pub fn feed(&mut self, probs: &[f32]) -> Vec<Seg> {
        let k = self.k;
        let p = self.p;
        let mut out = Vec::new();
        for fr in probs.chunks_exact(k) {
            let f = self.frames;
            for (s, &pr) in fr.iter().enumerate() {
                let st = &mut self.slots[s];
                if !st.active && pr > p.onset {
                    st.active = true;
                    st.start = f;
                } else if st.active && pr < p.offset {
                    st.active = false;
                    let raw = ((st.start as f64 * self.spf - p.pad_onset).max(0.0), f as f64 * self.spf + p.pad_offset);
                    Self::add_raw(&p, st, s, raw, &mut out);
                }
            }
            self.frames += 1;
        }
        // Time-based finalisation: any future raw segment starts at or after `horizon`.
        let horizon = self.frames as f64 * self.spf - p.pad_onset;
        for (s, st) in self.slots.iter_mut().enumerate() {
            if let Some((a, b)) = st.pending {
                let next_start = if st.active { (st.start as f64 * self.spf - p.pad_onset).max(0.0) } else { horizon };
                if next_start - b >= p.min_off {
                    st.pending = None;
                    if b - a >= p.min_on {
                        out.push(Seg { t0: a, t1: b, slot: s });
                    }
                }
            }
        }
        out
    }

    /// End of stream: close open segments at the end of audio and release everything.
    pub fn finish(&mut self) -> Vec<Seg> {
        let p = self.p;
        let total = self.frames as f64 * self.spf;
        let mut out = Vec::new();
        for (s, st) in self.slots.iter_mut().enumerate() {
            if st.active {
                st.active = false;
                let raw = ((st.start as f64 * self.spf - p.pad_onset).max(0.0), total);
                Self::add_raw(&p, st, s, raw, &mut out);
            }
            if let Some((a, b)) = st.pending.take() {
                let b = b.min(total);
                if b - a >= p.min_on {
                    out.push(Seg { t0: a, t1: b, slot: s });
                }
            }
        }
        out
    }

    /// Segments that are not final yet (may still grow, merge or be dropped).
    pub fn provisional(&self) -> Vec<Seg> {
        let p = self.p;
        let now = self.frames as f64 * self.spf;
        let mut out = Vec::new();
        for (s, st) in self.slots.iter().enumerate() {
            let open = if st.active { Some(((st.start as f64 * self.spf - p.pad_onset).max(0.0), now)) } else { None };
            match (st.pending, open) {
                (Some(pd), Some(op)) if op.0 - pd.1 < p.min_off => out.push(Seg { t0: pd.0, t1: op.1.max(pd.1), slot: s }),
                (pd, op) => {
                    if let Some((a, b)) = pd {
                        out.push(Seg { t0: a, t1: b, slot: s });
                    }
                    if let Some((a, b)) = op {
                        out.push(Seg { t0: a, t1: b, slot: s });
                    }
                }
            }
        }
        out
    }
}

/// Direct batch implementation (mirror of NeMo-Speech.cpp), used by tests.
#[cfg(test)]
pub fn batch_segments(probs: &[f32], k: usize, spf: f64, p: &SegParams) -> Vec<Seg> {
    let n = probs.len() / k;
    let total = n as f64 * spf;
    let mut out = Vec::new();
    for s in 0..k {
        let mut segs: Vec<(f64, f64)> = Vec::new();
        let (mut active, mut start) = (false, 0usize);
        for f in 0..n {
            let pr = probs[f * k + s];
            if !active && pr > p.onset {
                active = true;
                start = f;
            } else if active && pr < p.offset {
                active = false;
                segs.push(((start as f64 * spf - p.pad_onset).max(0.0), (f as f64 * spf + p.pad_offset).min(total)));
            }
        }
        if active {
            segs.push(((start as f64 * spf - p.pad_onset).max(0.0), total));
        }
        let mut merged: Vec<(f64, f64)> = Vec::new();
        for sg in segs {
            match merged.last_mut() {
                Some(m) if sg.0 - m.1 < p.min_off => m.1 = m.1.max(sg.1),
                _ => merged.push(sg),
            }
        }
        for (a, b) in merged {
            if b - a >= p.min_on {
                out.push(Seg { t0: a, t1: b, slot: s });
            }
        }
    }
    out.sort_by(|a, b| a.t0.partial_cmp(&b.t0).unwrap().then(a.slot.cmp(&b.slot)));
    out
}

/// Intervals of `span` not covered by any of `others` (all on the same clock).
pub fn subtract(span: (f64, f64), others: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut cuts: Vec<(f64, f64)> = others.iter().filter(|o| o.1 > span.0 && o.0 < span.1).cloned().collect();
    cuts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let mut out = Vec::new();
    let mut cur = span.0;
    for (a, b) in cuts {
        if a > cur {
            out.push((cur, a.min(span.1)));
        }
        cur = cur.max(b);
        if cur >= span.1 {
            break;
        }
    }
    if cur < span.1 {
        out.push((cur, span.1));
    }
    out.retain(|(a, b)| b - a > 1e-6);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32) / (u32::MAX >> 1) as f32
    }

    #[test]
    fn streaming_equals_batch() {
        // Random smooth probability tracks, fed in random-sized pieces, many parameter sets.
        for (case, p) in [SegParams::LIBRARY_DEFAULT, SegParams { onset: 0.3, offset: 0.3, pad_onset: 0.1, pad_offset: 0.2, min_on: 0.2, min_off: 0.6 }, SegParams { onset: 0.5, offset: 0.2, pad_onset: 0.0, pad_offset: 0.0, min_on: 0.0, min_off: 0.0 }].iter().enumerate() {
            let k = 4;
            let n = 6000;
            let mut seed = 7 + case as u64;
            let mut probs = vec![0f32; n * k];
            let mut lvl = vec![0f32; k];
            for f in 0..n {
                for s in 0..k {
                    lvl[s] = (lvl[s] * 0.93 + (lcg(&mut seed) - 0.5) * 0.35).clamp(-0.4, 1.4);
                    probs[f * k + s] = lvl[s].clamp(0.0, 1.0);
                }
            }
            let batch = batch_segments(&probs, k, 0.01, p);
            let mut sg = Segmenter::new(k, 0.01, *p);
            let mut got = Vec::new();
            let mut i = 0;
            while i < n {
                let step = 1 + (lcg(&mut seed) * 150.0) as usize;
                let j = (i + step).min(n);
                got.extend(sg.feed(&probs[i * k..j * k]));
                i = j;
            }
            got.extend(sg.finish());
            got.sort_by(|a, b| a.t0.partial_cmp(&b.t0).unwrap().then(a.slot.cmp(&b.slot)));
            assert_eq!(got.len(), batch.len(), "case {case}");
            for (a, b) in got.iter().zip(batch.iter()) {
                assert_eq!(a.slot, b.slot);
                assert!((a.t0 - b.t0).abs() < 1e-9 && (a.t1 - b.t1).abs() < 1e-9, "case {case}: {a:?} vs {b:?}");
            }
        }
    }

    #[test]
    fn subtract_works() {
        assert_eq!(subtract((0.0, 10.0), &[(2.0, 3.0), (2.5, 4.0), (9.0, 12.0)]), vec![(0.0, 2.0), (4.0, 9.0)]);
        assert_eq!(subtract((1.0, 2.0), &[(0.0, 5.0)]), vec![]);
    }
}
