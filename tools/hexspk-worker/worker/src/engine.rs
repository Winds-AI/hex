//! One diarization stream's bookkeeping: frame probabilities -> final/provisional spans ->
//! speaker ids (with the embedding identity layer) -> attribution of arbitrary time ranges.
//! Used unchanged for after-call jobs and for each live track.
use crate::ident::{IdParams, Tracker};
use crate::seg::{subtract, Seg, SegParams, Segmenter};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Copy, Debug)]
pub struct AttribParams {
    /// Frames whose strongest slot is below this are treated as non-speech when averaging.
    pub speech_floor: f32,
    /// Abstain ("no_speech") if the winning slot's mean activity is below this.
    pub min_activity: f32,
    /// Abstain ("ambiguous") if the runner-up is within this margin of the winner.
    pub min_margin: f32,
}
impl Default for AttribParams {
    fn default() -> Self {
        AttribParams { speech_floor: 0.2, min_activity: 0.3, min_margin: 0.1 }
    }
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct SpanOut {
    /// Stable span id within one job/track instance (an upsert with the same sid replaces the span).
    pub sid: u64,
    pub start: f64,
    pub end: f64,
    pub speaker: u32,
    /// Global diarizer slot index: epoch * num_slots + local slot.
    pub slot: usize,
    pub epoch: usize,
    pub score: f64,
    pub overlap: bool,
    pub overlap_sec: f64,
    /// Live only: "provisional" (anything about it may still change: an update with the same sid, a removal, or
    /// a merge of its speaker id) or "final" (never changes again: times, speaker, score, overlap).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state: Option<&'static str>,
}

/// Changes to the span set since the last diff (live).
#[derive(Default, Debug)]
pub struct SpanDiff {
    pub upserts: Vec<SpanOut>,
    pub retract: Vec<u64>,
    /// Stream clock (add `offset` for the track clock).
    pub settled_until: f64,
}

fn r3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

#[derive(Clone)]
pub struct StreamProc {
    pub k: usize,
    pub spf: f64,
    /// Added to every output time (start of the analysed range on the source clock).
    pub offset: f64,
    pub seg: Segmenter,
    pub probs: Vec<f32>,
    per_slot: Vec<Vec<(f64, f64)>>,
    pub ident: Tracker,
    pub attrib: AttribParams,
    /// Length of the analysed audio (stream clock); spans are clipped to it (the model pads the last chunk).
    pub audio_end: Option<f64>,
    // Diarizer restarts ("epochs"): a fresh stream after slot overflow. Slots of epoch e are e*k..e*k+k.
    pub epoch: usize,
    epoch_t0: f64,
    /// (first global frame, slot base) per epoch.
    epochs: Vec<(usize, usize)>,
    diffuse: std::collections::VecDeque<bool>,
    diffuse_n: usize,
    pub ov: OverflowParams,
    pub restarts: Vec<f64>,
    /// Per global slot: clean speech up to this time (stream clock) was already handed to the identity layer.
    clean_upto: Vec<f64>,
    sid_of: HashMap<(usize, i64), u64>,
    pub next_sid: u64,
    /// Last version of every span sent to the host (live), by sid.
    sent: HashMap<u64, SpanOut>,
    /// Per slot: how many leading final segments are also final for the host (segmentation, overlap and
    /// identity all settled). Their spans were published with state "final" and never change.
    nfinal: Vec<usize>,
    settled: f64,
    /// sids published as final (live), with the exact span sent.
    pub finals: HashMap<u64, SpanOut>,
    pub live: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct OverflowParams {
    pub enabled: bool,
    /// Share of recent frames whose strongest slot sits between 0.1 and 0.5 (speech the model cannot place).
    pub ratio: f64,
    pub window_sec: f64,
    /// Minimum epoch length before another restart.
    pub min_epoch_sec: f64,
    /// Audio before the restart point fed to the new stream as warm-up (its frames are discarded).
    pub warmup_sec: f64,
}
impl Default for OverflowParams {
    fn default() -> Self {
        OverflowParams { enabled: true, ratio: 0.3, window_sec: 20.0, min_epoch_sec: 60.0, warmup_sec: 10.0 }
    }
}

/// One embedding and the intervals of audio it was really computed from (stream clock). A caller that could
/// only fetch part of the requested audio (live: the part that has left the ring buffer) reports the part it used.
/// Identity decisions and the evidence reported to the host both count only the audio actually embedded (0.1.2).
pub struct Embedded {
    pub vec: Vec<f32>,
    pub used: Vec<(f64, f64)>,
}
impl Embedded {
    pub fn used_sec(&self) -> f64 {
        self.used.iter().map(|(a, b)| b - a).sum()
    }
}

pub type EmbedFn<'a> = dyn FnMut(&[(f64, f64)]) -> Option<Embedded> + 'a;

impl StreamProc {
    pub fn new(k: usize, spf: f64, offset: f64, sp: SegParams, ip: IdParams, ap: AttribParams) -> StreamProc {
        StreamProc { k, spf, offset, seg: Segmenter::new(k, spf, sp), probs: Vec::new(), per_slot: vec![Vec::new(); k], ident: Tracker::new(k, ip), attrib: ap, audio_end: None,
            epoch: 0, epoch_t0: 0.0, epochs: vec![(0, 0)], diffuse: std::collections::VecDeque::new(), diffuse_n: 0, ov: OverflowParams::default(), restarts: Vec::new(),
            clean_upto: vec![0.0; k], sid_of: HashMap::new(), next_sid: 1, sent: HashMap::new(), nfinal: vec![0; k], settled: 0.0, finals: HashMap::new(), live: false }
    }

    pub fn frontier(&self) -> f64 {
        self.epoch_t0 + self.seg.frames as f64 * self.spf
    }

    fn base(&self) -> usize {
        self.epoch * self.k
    }

    /// Segmenter output (epoch-local times and slots) -> stream clock and global slot index.
    fn lift(&self, v: Vec<Seg>) -> Vec<Seg> {
        let (t, b) = (self.epoch_t0, self.base());
        v.into_iter().map(|g| Seg { t0: g.t0 + t, t1: g.t1 + t, slot: g.slot + b }).collect()
    }

    pub fn provisional(&self) -> Vec<Seg> {
        self.lift(self.seg.provisional())
    }

    fn slot_base_at_frame(&self, f: usize) -> usize {
        let mut b = 0;
        for &(f0, base) in &self.epochs {
            if f0 <= f { b = base } else { break }
        }
        b
    }

    /// True when the current diarizer stream has run out of slots: every slot of this epoch has carried
    /// speech and a large share of recent speech-like frames has no slot above 0.5.
    pub fn overflow_due(&self) -> bool {
        if !self.ov.enabled || !self.ident.p.enabled {
            return false;
        }
        let w = (self.ov.window_sec / self.spf) as usize;
        if self.diffuse.len() < w || (self.diffuse_n as f64) < self.ov.ratio * w as f64 {
            return false;
        }
        if (self.seg.frames as f64 * self.spf) < self.ov.min_epoch_sec {
            return false;
        }
        (self.base()..self.base() + self.k).all(|s| !self.per_slot[s].is_empty())
    }

    /// Close the current epoch at the frontier and start counting a fresh diarizer stream's slots.
    /// The caller opens the new stream, feeds it warm-up audio and discards frames before `frontier()`.
    pub fn restart(&mut self, embed: &mut EmbedFn) -> Vec<Seg> {
        let segs = self.seg.finish();
        let segs = self.lift(segs);
        let flushed = self.accept(segs, embed, true);
        for s in self.base()..self.base() + self.k {
            if let Some(iv) = self.ident.add_clean(s, &[], true) {
                if let Some(e) = embed(&iv) {
                    self.ident.observe(s, &iv, &e.vec, e.used_sec());
                }
            }
        }
        let t = self.frontier();
        self.restarts.push(t + self.offset);
        let old = self.base()..self.base() + self.k;
        let nb = self.ident.add_slots(self.k, old);
        self.per_slot.extend(std::iter::repeat(Vec::new()).take(self.k));
        self.clean_upto.extend(std::iter::repeat(0.0).take(self.k));
        self.nfinal.extend(std::iter::repeat(0).take(self.k));
        self.epoch += 1;
        debug_assert_eq!(nb, self.base());
        self.epoch_t0 = t;
        self.epochs.push((self.probs.len() / self.k, nb));
        self.seg = Segmenter::new(self.k, self.spf, self.seg.p);
        self.diffuse.clear();
        self.diffuse_n = 0;
        flushed
    }

    fn others(&self, slot: usize, t0: f64, t1: f64, prov: &[Seg]) -> Vec<(f64, f64)> {
        let mut v = Vec::new();
        for (s, segs) in self.per_slot.iter().enumerate() {
            if s == slot {
                continue;
            }
            for &(a, b) in segs.iter().rev() {
                if b <= t0 - 30.0 {
                    break;
                }
                if b > t0 && a < t1 {
                    v.push((a, b));
                }
            }
        }
        for p in prov {
            if p.slot != slot && p.t1 > t0 && p.t0 < t1 {
                v.push((p.t0, p.t1));
            }
        }
        v
    }

    fn accept(&mut self, mut segs: Vec<Seg>, embed: &mut EmbedFn, end_of_stream: bool) -> Vec<Seg> {
        segs.sort_by(|a, b| a.t0.partial_cmp(&b.t0).unwrap());
        let prov = if end_of_stream { Vec::new() } else { self.provisional() };
        for sg in &segs {
            self.per_slot[sg.slot].push((sg.t0, sg.t1));
        }
        for sg in &segs {
            self.ident.ensure_slot(sg.slot, sg.t0);
            let lo = sg.t0.max(self.clean_upto[sg.slot]);
            if sg.t1 > lo {
                self.clean_upto[sg.slot] = sg.t1;
                let clean = subtract((lo, sg.t1), &self.others(sg.slot, lo, sg.t1, &prov));
                if let Some(iv) = self.ident.add_clean(sg.slot, &clean, false) {
                    if let Some(e) = embed(&iv) {
                        self.ident.observe(sg.slot, &iv, &e.vec, e.used_sec());
                    }
                }
            }
        }
        segs
    }

    /// Provisional speech gets a (provisional) speaker id at once, and long open turns feed the identity
    /// check while they are still running (every `emb_target_sec` of clean speech), not only once final.
    fn provisional_identity(&mut self, embed: &mut EmbedFn) {
        let prov = self.provisional();
        for sg in &prov {
            self.ident.ensure_slot(sg.slot, sg.t0);
        }
        for sg in &prov {
            if sg.t1 - sg.t0 < 1.0 {
                continue; // may still be dropped (min_duration_on)
            }
            let lo = sg.t0.max(self.clean_upto[sg.slot]);
            let hi = sg.t1 - 0.3; // the open edge may still move by the offset padding
            if hi - lo < 0.5 {
                continue;
            }
            self.clean_upto[sg.slot] = hi;
            let clean = subtract((lo, hi), &self.others(sg.slot, lo, hi, &prov));
            if let Some(iv) = self.ident.add_clean(sg.slot, &clean, false) {
                if let Some(e) = embed(&iv) {
                    self.ident.observe(sg.slot, &iv, &e.vec, e.used_sec());
                }
            }
        }
    }

    /// New frames from the diarizer. Returns the segments that became final.
    pub fn ingest(&mut self, frames: &[f32], embed: &mut EmbedFn) -> Vec<Seg> {
        self.probs.extend_from_slice(frames);
        let w = (self.ov.window_sec / self.spf) as usize;
        for fr in frames.chunks_exact(self.k) {
            let mx = fr.iter().cloned().fold(0f32, f32::max);
            let d = mx > 0.1 && mx <= 0.5;
            self.diffuse.push_back(d);
            self.diffuse_n += d as usize;
            while self.diffuse.len() > w {
                if self.diffuse.pop_front() == Some(true) {
                    self.diffuse_n -= 1;
                }
            }
        }
        self.ident.diffuse_ratio = self.diffuse_n as f64 / self.diffuse.len().max(1) as f64;
        let segs = self.seg.feed(frames);
        let segs = self.lift(segs);
        let out = self.accept(segs, embed, false);
        self.provisional_identity(embed);
        out
    }

    pub fn finish(&mut self, embed: &mut EmbedFn) -> Vec<Seg> {
        let segs = self.seg.finish();
        let segs = self.lift(segs);
        let out = self.accept(segs, embed, true);
        for s in self.base()..self.base() + self.k {
            if let Some(iv) = self.ident.add_clean(s, &[], true) {
                if let Some(e) = embed(&iv) {
                    self.ident.observe(s, &iv, &e.vec, e.used_sec());
                }
            }
        }
        out
    }

    fn score(&self, slot: usize, t0: f64, t1: f64) -> f32 {
        let n = self.probs.len() / self.k;
        let f0 = ((t0 / self.spf).floor() as usize).min(n);
        let f1 = ((t1 / self.spf).ceil() as usize).min(n);
        if f1 <= f0 {
            return 0.0;
        }
        let ls = slot % self.k;
        let s: f32 = (f0..f1).map(|f| self.probs[f * self.k + ls]).sum();
        s / (f1 - f0) as f32
    }

    fn overlap_sec(&self, slot: usize, t0: f64, t1: f64, prov: &[Seg]) -> f64 {
        let mut iv = self.others(slot, t0, t1, prov);
        iv.iter_mut().for_each(|x| {
            x.0 = x.0.max(t0);
            x.1 = x.1.min(t1)
        });
        iv.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let (mut tot, mut cur) = (0.0, f64::MIN);
        for (a, b) in iv {
            let a = a.max(cur);
            if b > a {
                tot += b - a;
                cur = b;
            }
        }
        tot
    }

    /// Split [a, b) of `slot` wherever that slot's speaker id changes; pieces shorter than 0.2 s join a
    /// neighbour. Returns (start, end, resolved speaker id).
    pub fn pieces(&self, slot: usize, a: f64, b: f64) -> Vec<(f64, f64, u32)> {
        let mut cuts = vec![a];
        for &(from, _) in self.ident.hist(slot) {
            if from > a + 1e-6 && from < b - 1e-6 {
                cuts.push(from);
            }
        }
        cuts.push(b);
        let mut out: Vec<(f64, f64, u32)> = Vec::new();
        for w in cuts.windows(2) {
            let id = self.ident.id_at(slot, 0.5 * (w[0] + w[1])).unwrap_or(0);
            match out.last_mut() {
                Some(l) if l.2 == id => l.1 = w[1],
                _ => out.push((w[0], w[1], id)),
            }
        }
        // absorb tiny pieces
        let mut i = 0;
        while out.len() > 1 && i < out.len() {
            if out[i].1 - out[i].0 < 0.2 {
                if i > 0 {
                    out[i - 1].1 = out[i].1;
                } else {
                    out[1].0 = out[0].0;
                }
                out.remove(i);
                let mut j = 1;
                while j < out.len() {
                    if out[j].2 == out[j - 1].2 { out[j - 1].1 = out[j].1; out.remove(j); } else { j += 1; }
                }
                i = 0;
            } else {
                i += 1;
            }
        }
        out
    }

    fn sid(&mut self, slot: usize, t0: f64) -> u64 {
        let key = (slot, (t0 * 1000.0).round() as i64);
        if let Some(s) = self.sid_of.get(&key) {
            return *s;
        }
        let s = self.next_sid;
        self.next_sid += 1;
        self.sid_of.insert(key, s);
        s
    }

    fn make_span(&self, slot: usize, a: f64, b: f64, speaker: u32, prov: &[Seg], sid: u64) -> SpanOut {
        let ov = self.overlap_sec(slot, a, b, prov);
        SpanOut { sid, start: r3(a + self.offset), end: r3(b + self.offset), speaker, slot, epoch: slot / self.k, score: (self.score(slot, a, b) as f64 * 1000.0).round() / 1000.0,
            overlap: ov >= 0.2, overlap_sec: r3(ov), state: None }
    }

    /// Every final span split by identity changes: (slot, start, end, speaker) on the stream clock.
    pub fn final_pieces(&self) -> Vec<(usize, f64, f64, u32)> {
        let end = self.audio_end.unwrap_or(f64::INFINITY);
        let mut v = Vec::new();
        for (slot, segs) in self.per_slot.iter().enumerate() {
            for &(a, b) in segs {
                let b = b.min(end);
                if b - a > 1e-3 {
                    for (x, y, id) in self.pieces(slot, a, b) {
                        v.push((slot, x, y, id));
                    }
                }
            }
        }
        v.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap().then(a.0.cmp(&b.0)));
        v
    }

    /// Every final span, time ordered, with exact overlap (call after finish for the complete set).
    pub fn all_spans(&mut self) -> Vec<SpanOut> {
        let fp = self.final_pieces();
        let mut v = Vec::with_capacity(fp.len());
        for (slot, a, b, id) in fp {
            let sid = self.sid(slot, a);
            v.push(self.make_span(slot, a, b, id, &[], sid));
        }
        v
    }

    /// Earliest stream time any future segment of the current diarizer stream can start (open turns included).
    fn seg_horizon(&self, prov: &[Seg]) -> f64 {
        let mut t = self.frontier() - self.seg.p.pad_onset - 1e-6;
        for p in prov {
            t = t.min(p.t0);
        }
        t
    }

    /// Live: what changed since the last call. Spans are keyed by sid; an upsert replaces the span with that
    /// sid; a removed sid no longer exists and is never used again. A span is sent as "final" only once nothing
    /// about it can change any more:
    ///  - its segment is final in the segmenter, and no other slot's segment that could overlap it is still open
    ///    (so its overlap is fixed),
    ///  - its slot belongs to a closed diarizer epoch, or (identity) no pending embedding of its slot can rebind
    ///    any time before its end and every speaker id on it has passed its first-embedding (returning-voice)
    ///    check, so no merge can touch it,
    ///  - every earlier segment of its slot is final too.
    /// Final spans are never recomputed for the host; `all_spans` at close recomputes them and the caller checks
    /// they are unchanged.
    pub fn diff(&mut self) -> SpanDiff {
        let prov = self.provisional();
        let t_seg = self.seg_horizon(&prov);
        let end = self.audio_end.unwrap_or(f64::INFINITY);
        let base = self.base();
        let id_on = self.ident.p.enabled;
        let mut cur: Vec<(usize, f64, f64, u32, bool)> = Vec::new();
        for slot in 0..self.per_slot.len() {
            let retired = slot < base;
            let hz = if retired || !id_on { f64::INFINITY } else { self.ident.horizon(slot) };
            let mut prefix = true;
            for i in self.nfinal[slot]..self.per_slot[slot].len() {
                let (a, b) = self.per_slot[slot][i];
                let b = b.min(end);
                let pcs = if b - a > 1e-3 { self.pieces(slot, a, b) } else { Vec::new() };
                let settled = prefix
                    && b <= t_seg + 1e-9
                    && (retired || !id_on || (b <= hz + 1e-9 && pcs.iter().all(|p| self.ident.id_settled(p.2))));
                if settled {
                    self.nfinal[slot] = i + 1;
                } else {
                    prefix = false;
                }
                for (x, y, id) in pcs {
                    cur.push((slot, x, y, id, settled));
                }
            }
        }
        for sg in &prov {
            for (x, y, id) in self.pieces(sg.slot, sg.t0, sg.t1) {
                cur.push((sg.slot, x, y, id, false));
            }
        }
        let mut d = SpanDiff::default();
        let mut present = std::collections::HashSet::new();
        for (slot, a, b, id, fin) in cur {
            let sid = self.sid(slot, a);
            if self.finals.contains_key(&sid) {
                present.insert(sid);
                continue; // published as final: never changes
            }
            let mut so = self.make_span(slot, a, b, id, &prov, sid);
            so.state = Some(if fin { "final" } else { "provisional" });
            present.insert(sid);
            if fin {
                // final: sent once more (now with state final) and then never looked at again
                self.sent.remove(&sid);
                self.finals.insert(sid, so.clone());
                d.upserts.push(so);
            } else if self.sent.get(&sid) != Some(&so) {
                self.sent.insert(sid, so.clone());
                d.upserts.push(so);
            }
        }
        let gone: Vec<u64> = self.sent.keys().filter(|s| !present.contains(s)).cloned().collect();
        for sid in gone {
            self.sent.remove(&sid);
            self.sid_of.retain(|_, v| *v != sid); // a removed sid is never used again
            d.retract.push(sid);
        }
        d.retract.sort();
        d.upserts.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap().then(a.sid.cmp(&b.sid)));
        d.settled_until = self.settled_until(&prov, t_seg);
        d
    }

    pub fn settled_until_now(&self) -> f64 {
        self.settled
    }

    /// Stream time before which nothing can change any more: every span (existing or future) starting before it
    /// is final. Never decreases.
    fn settled_until(&mut self, prov: &[Seg], t_seg: f64) -> f64 {
        let mut t = t_seg;
        for p in prov {
            t = t.min(p.t0);
        }
        for (slot, segs) in self.per_slot.iter().enumerate() {
            if let Some(&(a, _)) = segs.get(self.nfinal[slot]) {
                t = t.min(a);
            }
        }
        let t = t.max(0.0).max(self.settled);
        self.settled = t;
        t
    }

    /// (start time on the source clock, first slot index) of every diarizer epoch.
    pub fn epochs_out(&self) -> Vec<(f64, usize)> {
        self.epochs.iter().map(|&(f0, b)| (r3(f0 as f64 * self.spf + self.offset), b)).collect()
    }


    /// Co-activity (seconds) between speaker ids and speech per id, from final spans.
    pub fn coactivity(&self) -> (BTreeMap<(u32, u32), f64>, BTreeMap<u32, f64>) {
        let spans: Vec<SpanOut> = self.final_pieces().into_iter().map(|(slot, a, b, id)| SpanOut { sid: 0, start: a, end: b, speaker: id, slot, epoch: 0, score: 0.0, overlap: false, overlap_sec: 0.0, state: None }).collect();
        let mut co = BTreeMap::new();
        let mut speech = BTreeMap::new();
        for (i, a) in spans.iter().enumerate() {
            *speech.entry(a.speaker).or_insert(0.0) += a.end - a.start;
            for b in spans[i + 1..].iter() {
                if b.start >= a.end {
                    break;
                }
                if a.speaker != b.speaker {
                    let ov = a.end.min(b.end) - a.start.max(b.start);
                    if ov > 0.0 {
                        let key = (a.speaker.min(b.speaker), a.speaker.max(b.speaker));
                        *co.entry(key).or_insert(0.0) += ov;
                    }
                }
            }
        }
        (co, speech)
    }

    /// Which speaker said [t0, t1] (source clock)? Uses frame probabilities, so speech below the span
    /// threshold still counts. Every frame's slots are first resolved to the person (speaker id) they carry at
    /// that moment, so two slots of one person never compete and an identity change inside the range is
    /// honoured. Never answers for audio that has not been analysed yet. Abstains with a reason instead of guessing.
    pub fn attribute(&self, t0: f64, t1: f64) -> Value {
        // Requested range on the stream clock; the analysed audio is [0, avail) on that clock.
        let (ra, rb) = (t0 - self.offset, t1 - self.offset);
        if !(rb > ra) {
            return json!({"speaker": null, "reason": "empty_range"});
        }
        let closed = self.audio_end.is_some();
        let avail = match self.audio_end { Some(e) => e.min(self.frontier()), None => self.frontier() };
        let open_live = self.live && !closed;
        let analysed = json!({"start": r3(self.offset), "end": r3(avail + self.offset)});
        // Entirely before the analysed audio, or entirely after it: nothing to score, never a guess.
        if rb <= 1e-9 {
            return json!({"speaker": null, "reason": "out_of_range", "analysed": analysed});
        }
        if ra >= avail - 1e-9 {
            return if open_live {
                json!({"speaker": null, "reason": "not_yet_available", "frontier": r3(self.frontier() + self.offset)})
            } else {
                json!({"speaker": null, "reason": "out_of_range", "analysed": analysed})
            };
        }
        if open_live && rb > avail + 0.005 {
            return json!({"speaker": null, "reason": "not_yet_available", "frontier": r3(self.frontier() + self.offset)});
        }
        // Score only the intersection with the analysed audio; say so when that is less than was asked.
        let a = ra.max(0.0);
        let b = rb.min(avail);
        let clipped = a > ra + 0.005 || b < rb - 0.005;
        let n = self.probs.len() / self.k;
        let f0 = ((a / self.spf).floor() as usize).min(n);
        let f1 = ((b / self.spf).ceil() as usize).min(n).max(f0 + 1).min(n);
        if f1 <= f0 {
            return json!({"speaker": null, "reason": "out_of_range", "analysed": analysed});
        }
        let k = self.k;
        let ap = self.attrib;
        let mut sum: BTreeMap<u32, f64> = BTreeMap::new();
        let mut active: BTreeMap<u32, usize> = BTreeMap::new();
        let mut cnt = 0usize;
        let mut per: Vec<(u32, f32)> = Vec::with_capacity(k);
        for f in f0..f1 {
            let fr = &self.probs[f * k..f * k + k];
            let base = self.slot_base_at_frame(f);
            let t = (f as f64 + 0.5) * self.spf;
            let mx = fr.iter().cloned().fold(0f32, f32::max);
            per.clear();
            for s in 0..k {
                if fr[s] < 0.01 {
                    continue;
                }
                if let Some(id) = self.ident.id_at(base + s, t) {
                    match per.iter_mut().find(|x| x.0 == id) {
                        Some(x) => x.1 = x.1.max(fr[s]),
                        None => per.push((id, fr[s])),
                    }
                }
            }
            for &(id, p) in &per {
                if p >= 0.5 {
                    *active.entry(id).or_insert(0) += 1;
                }
            }
            if mx >= ap.speech_floor {
                cnt += 1;
                for &(id, p) in &per {
                    *sum.entry(id).or_insert(0.0) += p as f64;
                }
            }
        }
        let speech_sec = cnt as f64 * self.spf;
        let scored = json!({"start": r3(a + self.offset), "end": r3(b + self.offset), "clipped": clipped});
        if cnt == 0 {
            return json!({"speaker": null, "reason": "no_speech", "speech_sec": 0.0, "scored": scored});
        }
        let mut order: Vec<(u32, f64)> = sum.iter().map(|(id, s)| (*id, s / cnt as f64)).collect();
        order.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap().then(x.0.cmp(&y.0)));
        let (id1, m1) = order.first().cloned().unwrap_or((0, 0.0));
        let (id2, m2) = order.get(1).cloned().map(|(i, m)| (Some(i), m)).unwrap_or((None, 0.0));
        let bd: Vec<Value> = active.iter().map(|(id, n)| json!({"speaker": id, "sec": r3(*n as f64 * self.spf)})).collect();
        let second = json!({"speaker": id2, "activity": (m2 * 1000.0).round() / 1000.0});
        let reason = if id1 == 0 || m1 < ap.min_activity as f64 {
            Some("low_activity")
        } else if m1 - m2 < ap.min_margin as f64 {
            Some("ambiguous")
        } else {
            None
        };
        let best = if id1 == 0 { Value::Null } else { json!(id1) };
        match reason {
            Some(r) => json!({"speaker": null, "reason": r, "best": {"speaker": best, "activity": (m1 * 1000.0).round() / 1000.0}, "second": second,
                              "margin": r3(m1 - m2), "speech_sec": r3(speech_sec), "breakdown": bd, "scored": scored}),
            None => json!({"speaker": id1, "activity": (m1 * 1000.0).round() / 1000.0, "second": second, "margin": r3(m1 - m2),
                           "speech_sec": r3(speech_sec), "breakdown": bd, "scored": scored}),
        }
    }
}

#[cfg(test)]
mod tests {
    //! The reviewer's harness cases (review/engine-review-work/harness), on synthetic frame probabilities and
    //! synthetic voices: an embedding is a one-hot vector of the person who owns most of the embedded time.
    use super::*;
    use crate::ident::IdParams;
    use crate::seg::SegParams;

    const K: usize = 8;
    const SPF: f64 = 0.01;
    const SEG: SegParams = SegParams { onset: 0.6, offset: 0.561, pad_onset: 0.229, pad_offset: 0.2, min_on: 0.511, min_off: 0.6 };

    fn idp() -> IdParams {
        IdParams { t_same: 0.64, t_diff: 0.29, t_return: 0.58, t_merge: 0.78, emb_target_sec: 4.0, emb_min_sec: 1.5, emb_max_sec: 10.0, emb_sparse_sec: 48.0, mature_sec: 36.0, sparse_diffuse_max: 0.15, trust_sec: 8.0, enabled: true, merge: true }
    }

    /// frames: per 10 ms frame, (slot, prob) pairs; voice(t) = person speaking at t
    fn run(n_frames: usize, act: &dyn Fn(usize) -> Vec<(usize, f32)>, voice: &'static dyn Fn(f64) -> usize, live: bool, chunk: usize) -> (StreamProc, Vec<SpanDiff>) {
        let mut p = StreamProc::new(K, SPF, 0.0, SEG, idp(), AttribParams::default());
        p.live = live;
        let mut embed = |iv: &[(f64, f64)]| -> Option<Embedded> {
            let mut w = vec![0f32; 16];
            for &(a, b) in iv {
                let mut t = a;
                while t < b {
                    w[voice(t)] += 1.0;
                    t += 0.05;
                }
            }
            let m = w.iter().cloned().fold(0f32, f32::max);
            if m == 0.0 { return None; }
            let i = w.iter().position(|x| *x == m).unwrap();
            let mut e = vec![0.05f32; 16];
            e[i] = 1.0;
            let n = e.iter().map(|x| x * x).sum::<f32>().sqrt();
            Some(Embedded { vec: e.iter().map(|x| x / n).collect(), used: iv.to_vec() })
        };
        let mut diffs = Vec::new();
        let mut f = 0;
        while f < n_frames {
            let g = (f + chunk).min(n_frames);
            let mut fr = vec![0f32; (g - f) * K];
            for i in f..g {
                for (s, pr) in act(i) {
                    fr[(i - f) * K + s] = pr;
                }
            }
            p.ingest(&fr, &mut embed);
            if live {
                diffs.push(p.diff());
            }
            f = g;
        }
        (p, diffs)
    }

    fn apply(diffs: &[SpanDiff]) -> HashMap<u64, SpanOut> {
        let mut m = HashMap::new();
        for d in diffs {
            for s in &d.upserts { m.insert(s.sid, s.clone()); }
            for r in &d.retract { m.remove(r); }
        }
        m
    }

    #[test]
    fn b1_long_first_turn_has_an_id_while_still_speaking() {
        // 30 s of slot 0 at 0.99: reviewed code gave provisional speaker 0 and attribute -> no_speech
        let (p, diffs) = run(3000, &|_| vec![(0, 0.99)], &|_| 1, true, 104);
        let m = apply(&diffs);
        let prov: Vec<&SpanOut> = m.values().filter(|s| s.state == Some("provisional")).collect();
        assert_eq!(prov.len(), 1);
        assert!(prov[0].speaker >= 1, "provisional speaker {}", prov[0].speaker);
        let first = diffs.iter().position(|d| d.upserts.iter().any(|s| s.speaker >= 1)).unwrap();
        assert!(first <= 1, "first id only in update {first}");
        let a = p.attribute(10.0, 11.0);
        assert_eq!(a["speaker"].as_u64(), Some(prov[0].speaker as u64), "{a}");
        assert!(p.ident.embeddings_computed >= 5, "identity checked only {} times during a 30 s turn", p.ident.embeddings_computed);
    }

    #[test]
    fn s1_end_past_frontier_is_not_answered() {
        let (p, _) = run(1000, &|_| vec![(0, 0.99)], &|_| 1, true, 104);
        let a = p.attribute(8.0, 60.0);
        assert!(a["speaker"].is_null() && a["reason"] == "not_yet_available", "{a}");
    }

    #[test]
    fn s1_merged_slots_are_one_person() {
        // slot 0 speaks 0-4 s, slot 1 speaks 6-10 s; the two ids are then merged (same person)
        let (mut p, _) = run(1100, &|i| if i < 400 { vec![(0, 0.95)] } else if (600..1000).contains(&i) { vec![(1, 0.9)] } else { vec![] }, &|_| 1, false, 104);
        let mut e = |_: &[(f64, f64)]| -> Option<Embedded> { None };
        p.finish(&mut e);
        p.audio_end = Some(11.0);
        let a_id = p.ident.id_at(0, 1.0).unwrap();
        let b_id = p.ident.id_at(1, 7.0).unwrap();
        if a_id != b_id {
            p.ident.globals[(b_id - 1) as usize].merged_into = Some(a_id); // same person (merge)
        }
        let r = p.attribute(0.0, 10.0);
        assert_eq!(r["speaker"].as_u64(), Some(p.ident.resolve(a_id) as u64), "ambiguous between a person and themself? {r}");
    }

    #[test]
    fn s1_identity_change_inside_range_is_split() {
        // one slot, person 1 for 0-30 s then person 2 for 30-60 s (no pause): the layer rebinds the slot
        let (mut p, diffs) = run(6000, &|_| vec![(0, 0.97)], &|t| if t < 30.0 { 1 } else { 2 }, true, 104);
        let m = apply(&diffs);
        let mut e = |_: &[(f64, f64)]| -> Option<Embedded> { None };
        p.finish(&mut e);
        let ids: std::collections::BTreeSet<u32> = m.values().map(|s| s.speaker).collect();
        assert!(ids.len() >= 2, "voice change on a slot not reflected in live spans: {ids:?}");
        let r = p.attribute(20.0, 40.0);
        let bd = r["breakdown"].as_array().unwrap();
        assert!(bd.len() >= 2, "a range crossing the change credits one id only: {r}");
        let late = p.attribute(50.0, 55.0)["speaker"].as_u64().unwrap();
        let early = p.attribute(5.0, 10.0)["speaker"].as_u64().unwrap();
        assert_ne!(late, early);
    }

    /// Host-side map with the protocol-3 invariant checked on every update: a sid sent as final is never sent again.
    fn apply_checked(diffs: &[SpanDiff]) -> HashMap<u64, SpanOut> {
        let mut m: HashMap<u64, SpanOut> = HashMap::new();
        let mut fin: HashMap<u64, SpanOut> = HashMap::new();
        let mut settled = 0.0;
        for d in diffs {
            for s in &d.upserts {
                assert!(!fin.contains_key(&s.sid), "final span re-sent: was {:?}, now {:?}", fin[&s.sid], s);
                assert!(s.start >= settled - 1e-9 || s.state == Some("final"), "provisional span {s:?} starts before settled_until {settled}");
                if s.state == Some("final") {
                    fin.insert(s.sid, s.clone());
                }
                m.insert(s.sid, s.clone());
            }
            for r in &d.retract {
                assert!(!fin.contains_key(r), "final span {r} removed");
                m.remove(r);
            }
            assert!(d.settled_until >= settled - 1e-9);
            settled = d.settled_until;
        }
        m
    }

    #[test]
    fn s2_restart_flush_is_sent_as_final() {
        // slot 0 speaks the whole time; at 30 s the epoch is restarted: the open turn is flushed as a final segment
        let mut p = StreamProc::new(K, SPF, 0.0, SEG, idp(), AttribParams::default());
        p.live = true;
        let mut e = |iv: &[(f64, f64)]| -> Option<Embedded> { Some(Embedded { vec: vec![1.0; 4], used: iv.to_vec() }) };
        let fr = vec![0.97f32; 3000 * K].iter().enumerate().map(|(i, x)| if i % K == 0 { *x } else { 0.0 }).collect::<Vec<f32>>();
        let mut diffs = Vec::new();
        for ch in fr.chunks(104 * K) {
            p.ingest(ch, &mut e);
            diffs.push(p.diff());
        }
        let before: Vec<u64> = apply_checked(&diffs).values().filter(|s| s.state == Some("final")).map(|s| s.sid).collect();
        assert!(before.is_empty(), "nothing final before the restart in this fixture");
        p.restart(&mut e);
        diffs.push(p.diff());
        for ch in fr.chunks(104 * K).take(5) {
            p.ingest(ch, &mut e);
            diffs.push(p.diff());
        }
        let m = apply_checked(&diffs);
        let fin: Vec<&SpanOut> = m.values().filter(|s| s.state == Some("final") && s.epoch == 0).collect();
        assert_eq!(fin.len(), 1, "restart-flushed span not sent as final: {m:?}");
        assert!((fin[0].start - 0.0).abs() < 1e-6 && (fin[0].end - 30.0).abs() < 0.01, "{:?}", fin[0]);
        // the close result contains every final span unchanged
        p.finish(&mut e);
        p.audio_end = Some(p.frontier());
        let closed = p.all_spans();
        for s in m.values().filter(|s| s.state == Some("final")) {
            assert!(closed.iter().any(|c| c.sid == s.sid && c.start == s.start && c.end == s.end && c.speaker == s.speaker), "final {s:?} missing at close");
        }
    }

    #[test]
    fn n5_final_span_never_changes_when_a_later_turn_confirms_a_voice_change() {
        // The second review's harness case (engine-review-2 N5): one slot active 0-19 s, silent 19-21 s, active
        // 21-29 s; the voice changes at 15 s; the next turn's foreign embedding confirms the change. Reviewed-2
        // published [0, 19.079] as final and later changed it to [0, 13.7].
        let ip = IdParams { t_same: 0.64, t_diff: 0.29, t_return: 0.58, t_merge: 0.78, ..IdParams::default() };
        let mut p = StreamProc::new(8, 0.01, 0.0, SegParams::LIBRARY_DEFAULT, ip, AttribParams::default());
        p.live = true;
        let mut emb = |iv: &[(f64, f64)]| {
            let a = iv.iter().map(|(a, b)| (b - a) * if *a < 15. { 1. } else { 0. }).sum::<f64>();
            let z = iv.iter().map(|(a, b)| b - a).sum::<f64>();
            Some(Embedded { vec: if a > z / 2. { vec![1., 0.] } else { vec![0., 1.] }, used: iv.to_vec() })
        };
        let mut diffs = Vec::new();
        for ch in 0..30 {
            let mut f = vec![0.; 800];
            if ch < 19 || (21..29).contains(&ch) {
                for i in 0..100 {
                    f[i * 8] = 0.99;
                }
            }
            p.ingest(&f, &mut emb);
            diffs.push(p.diff());
        }
        let m = apply_checked(&diffs);
        p.finish(&mut emb);
        p.audio_end = Some(p.frontier());
        let closed = p.all_spans();
        for s in m.values().filter(|s| s.state == Some("final")) {
            let c = closed.iter().find(|c| c.sid == s.sid).unwrap_or_else(|| panic!("final {s:?} missing at close"));
            assert_eq!((c.start, c.end, c.speaker, c.score, c.overlap_sec), (s.start, s.end, s.speaker, s.score, s.overlap_sec));
        }
        let ids: std::collections::BTreeSet<u32> = closed.iter().map(|s| s.speaker).collect();
        assert!(ids.len() >= 2, "the voice change was not detected at all: {closed:?}");
    }

    #[test]
    fn n4_attribution_never_answers_outside_the_analysed_interval() {
        // an analysis of source [60 s, 120 s] (offset 60): reviewed-2 answered [0, 50] with speaker 1, activity 1.0
        let mut p = StreamProc::new(K, SPF, 60.0, SEG, idp(), AttribParams::default());
        let mut e = |_: &[(f64, f64)]| -> Option<Embedded> { None };
        let fr: Vec<f32> = (0..6000 * K).map(|i| if i % K == 0 { 0.95 } else { 0.0 }).collect();
        p.ingest(&fr, &mut e);
        p.finish(&mut e);
        p.audio_end = Some(60.0);
        let before = p.attribute(0.0, 50.0);
        assert!(before["speaker"].is_null() && before["reason"] == "out_of_range", "{before}");
        let at_start = p.attribute(0.0, 60.0);
        assert!(at_start["speaker"].is_null() && at_start["reason"] == "out_of_range", "{at_start}");
        let part = p.attribute(0.0, 90.0);
        assert_eq!(part["speaker"].as_u64(), Some(1), "{part}");
        assert_eq!(part["scored"]["start"].as_f64(), Some(60.0), "{part}");
        assert_eq!(part["scored"]["clipped"], json!(true), "{part}");
        let after = p.attribute(130.0, 140.0);
        assert!(after["speaker"].is_null() && after["reason"] == "out_of_range", "{after}");
        let inside = p.attribute(70.0, 80.0);
        assert_eq!(inside["scored"]["clipped"], json!(false), "{inside}");
    }

    #[test]
    fn live_diff_reconstructs_close_result() {
        // two people alternating on two slots with pauses; host-side map == close set (sids, times)
        let act = |i: usize| -> Vec<(usize, f32)> {
            let t = i as f64 * SPF;
            let c = (t / 7.0) as usize;
            if t % 7.0 > 5.5 { vec![] } else if c % 2 == 0 { vec![(0, 0.9)] } else { vec![(1, 0.85)] }
        };
        let (mut p, diffs) = run(12000, &act, &|t| if ((t / 7.0) as usize) % 2 == 0 { 1 } else { 2 }, true, 104);
        let m = apply_checked(&diffs);
        let settled = diffs.last().unwrap().settled_until;
        assert!(settled > 100.0, "settled_until lags far behind: {settled}");
        let mut e = |_: &[(f64, f64)]| -> Option<Embedded> { None };
        p.finish(&mut e);
        p.audio_end = Some(p.frontier());
        let closed = p.all_spans();
        for c in &closed {
            if c.start < settled {
                let s = m.get(&c.sid).unwrap_or_else(|| panic!("closed span {c:?} never sent"));
                assert_eq!((s.start, s.end, s.speaker, s.state), (c.start, c.end, c.speaker, Some("final")));
            }
        }
        assert!(m.values().all(|s| s.speaker >= 1));
    }
}

#[cfg(test)]
mod cadence_engine_tests {
    use super::*;
    use crate::seg::SegParams;

    const K: usize = 8;
    const SPF: f64 = 0.01;
    const SEG: SegParams = SegParams { onset: 0.6, offset: 0.561, pad_onset: 0.229, pad_offset: 0.2, min_on: 0.511, min_off: 0.6 };

    fn run(sparse: f64, n_frames: usize, act: &dyn Fn(usize) -> Vec<(usize, f32)>, voice: &dyn Fn(f64) -> usize) -> StreamProc {
        let ip = IdParams { t_same: 0.64, t_diff: 0.29, t_return: 0.58, t_merge: 0.78, emb_target_sec: 4.0, emb_min_sec: 1.5, emb_max_sec: 10.0, emb_sparse_sec: sparse, mature_sec: 36.0, sparse_diffuse_max: 0.15, trust_sec: 8.0, enabled: true, merge: true };
        let mut p = StreamProc::new(K, SPF, 0.0, SEG, ip, AttribParams::default());
        let mut embed = |iv: &[(f64, f64)]| -> Option<Embedded> {
            let mut w = vec![0f32; 16];
            for &(a, b) in iv {
                let mut t = a;
                while t < b {
                    w[voice(t)] += 1.0;
                    t += 0.05;
                }
            }
            let m = w.iter().cloned().fold(0f32, f32::max);
            if m == 0.0 { return None; }
            let i = w.iter().position(|x| *x == m).unwrap();
            let mut e = vec![0.05f32; 16];
            e[i] = 1.0;
            let n = e.iter().map(|x| x * x).sum::<f32>().sqrt();
            Some(Embedded { vec: e.iter().map(|x| x / n).collect(), used: iv.to_vec() })
        };
        let mut f = 0;
        while f < n_frames {
            let g = (f + 104).min(n_frames);
            let mut fr = vec![0f32; (g - f) * K];
            for i in f..g {
                for (s, pr) in act(i) {
                    fr[(i - f) * K + s] = pr;
                }
            }
            p.ingest(&fr, &mut embed);
            f = g;
        }
        let mut e2 = embed;
        p.finish(&mut e2);
        p
    }

    /// Two people alternating on two slots for 10 minutes; at 400 s slot 0 silently starts carrying a third voice.
    fn two_alternating(t: f64) -> Vec<(usize, f32)> {
        let c = (t / 7.0) as usize;
        if t % 7.0 > 5.5 { vec![] } else if c % 2 == 0 { vec![(0, 0.9)] } else { vec![(1, 0.85)] }
    }
    fn voices(t: f64) -> usize {
        let c = (t / 7.0) as usize;
        if c % 2 == 1 { 2 } else if t >= 400.0 { 3 } else { 1 }
    }

    #[test]
    fn sparse_cadence_cuts_embeddings_and_still_catches_a_slot_slip() {
        let act = |i: usize| two_alternating(i as f64 * SPF);
        let dense = run(0.0, 60000, &act, &voices);
        let sparse = run(48.0, 60000, &act, &voices);
        let (nd, ns) = (dense.ident.embeddings_computed, sparse.ident.embeddings_computed);
        assert!(ns * 2 < nd, "sparse {ns} vs dense {nd} embeddings");
        assert!(sparse.ident.embed_audio_sec < dense.ident.embed_audio_sec * 0.5);
        for p in [&dense, &sparse] {
            let r: Vec<_> = p.ident.relabels.iter().filter(|r| r.slot == 0 && r.reason == "new_voice_on_slot").collect();
            assert_eq!(r.len(), 1, "{:?}", p.ident.relabels);
            assert!(r[0].from_time >= 390.0 && r[0].from_time < 470.0, "slip dated {}", r[0].from_time);
        }
        let dense_from = dense.ident.relabels[0].from_time;
        let sparse_from = sparse.ident.relabels[0].from_time;
        eprintln!("dense {nd} emb ({:.0} s), slip at {dense_from}; sparse {ns} emb ({:.0} s), slip at {sparse_from}", dense.ident.embed_audio_sec, sparse.ident.embed_audio_sec);
    }

    #[test]
    fn diffuse_frames_keep_the_stream_dense() {
        // one clear speaker plus a constant diffuse background frame pattern (40 % of frames with max 0.3)
        let act = |i: usize| if i % 5 < 2 { vec![(0, 0.3)] } else { vec![(0, 0.95)] };
        let p = run(48.0, 30000, &act, &|_| 1);
        assert!(p.ident.diffuse_ratio >= 0.15);
        let q = run(0.0, 30000, &act, &|_| 1);
        assert_eq!(p.ident.embeddings_computed, q.ident.embeddings_computed, "diffuse stream must not go sparse");
    }
}
