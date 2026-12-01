//! Whole-call speaker identity on top of the diarizer's slots.
//!
//! Nemotron-3 keeps up to 8 speaker slots consistent across its windows through its own speaker
//! cache. This layer adds a voice embedding check so that
//!  - a slot that starts carrying a different voice (more voices than slots, or a cache slip)
//!    gets a new meeting-local speaker id instead of silently reusing the old one,
//!  - a voice that comes back on another slot gets its earlier id back,
//!  - (after the call) two ids with the same voice that never talk at the same time are merged.
//! Speaker ids are meeting-local integers starting at 1. Thresholds are cosine similarities of
//! L2-normalised embeddings and depend on the embedding model (see report.md for the measured table).
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug)]
pub struct IdParams {
    /// Same voice if cosine to the speaker's centroid >= this.
    pub t_same: f32,
    /// Different voice if cosine < this (two consecutive such embeddings confirm a change).
    pub t_diff: f32,
    /// A changed/new slot gets an earlier speaker id back if cosine to that speaker >= this.
    pub t_return: f32,
    /// After the call: merge two ids whose centroids are >= this and that (almost) never overlap.
    pub t_merge: f32,
    /// Clean (non-overlapped) speech collected per slot before computing one embedding.
    pub emb_target_sec: f64,
    /// Shortest clean speech that may be embedded at the end of a turn run.
    pub emb_min_sec: f64,
    pub emb_max_sec: f64,
    /// A speaker's centroid must hold this much embedded speech before it is used to detect a change.
    pub trust_sec: f64,
    /// Turn embedding checks off entirely (slots map 1:1 to ids).
    pub enabled: bool,
    pub merge: bool,
}

impl Default for IdParams {
    fn default() -> Self {
        // Values for wespeaker ResNet34-LM; replaced by the measured table (report.md section 5).
        IdParams { t_same: 0.45, t_diff: 0.20, t_return: 0.55, t_merge: 0.70, emb_target_sec: 4.0, emb_min_sec: 1.5, emb_max_sec: 10.0, trust_sec: 8.0, enabled: true, merge: true }
    }
}

#[derive(Clone, Debug)]
pub struct Global {
    pub id: u32,
    pub sum: Vec<f32>,
    /// Seconds of audio actually embedded for this voice (0.1.2: decisions and the reported evidence both use this;
    /// audio that had left a live track's ring buffer before it could be embedded is not counted).
    pub emb_sec: f64,
    pub n_emb: u32,
    pub merged_into: Option<u32>,
}

impl Global {
    pub fn centroid(&self) -> Option<Vec<f32>> {
        let n = self.sum.iter().map(|x| x * x).sum::<f32>().sqrt();
        if self.n_emb == 0 || n == 0.0 { None } else { Some(self.sum.iter().map(|x| x / n).collect()) }
    }
}

pub fn cos(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Relabel {
    pub slot: usize,
    pub from_time: f64,
    pub old_speaker: u32,
    pub new_speaker: u32,
    pub reason: &'static str,
}

#[derive(Clone, Debug)]
struct Suspect {
    emb: Vec<f32>,
    from: f64,
    weight: f64,
}

#[derive(Clone)]
pub struct Tracker {
    pub p: IdParams,
    pub globals: Vec<Global>,
    slot_bind: Vec<Option<u32>>,
    /// Per slot: (from_time, speaker id) in time order.
    slot_hist: Vec<Vec<(f64, u32)>>,
    buf: Vec<Vec<(f64, f64)>>,
    buf_sec: Vec<f64>,
    suspect: Vec<Option<Suspect>>,
    pub relabels: Vec<Relabel>,
    pub embeddings_computed: u64,
    /// Seconds of audio really embedded, in all.
    pub embed_audio_sec: f64,
    /// Bumped whenever any span's speaker id may have changed (rebinding, returning voice, merge).
    pub version: u64,
}

impl Tracker {
    pub fn new(k: usize, p: IdParams) -> Tracker {
        Tracker { p, globals: Vec::new(), slot_bind: vec![None; k], slot_hist: vec![Vec::new(); k], buf: vec![Vec::new(); k], buf_sec: vec![0.0; k], suspect: vec![None; k], relabels: Vec::new(), embeddings_computed: 0, embed_audio_sec: 0.0, version: 0 }
    }

    fn new_global(&mut self, dim_hint: usize) -> u32 {
        let id = self.globals.len() as u32 + 1;
        self.globals.push(Global { id, sum: vec![0.0; dim_hint], emb_sec: 0.0, n_emb: 0, merged_into: None });
        id
    }
    fn g(&mut self, id: u32) -> &mut Global {
        &mut self.globals[(id - 1) as usize]
    }
    pub fn resolve(&self, mut id: u32) -> u32 {
        while let Some(m) = self.globals[(id - 1) as usize].merged_into {
            id = m;
        }
        id
    }
    fn bind(&mut self, slot: usize, id: u32, from: f64) {
        self.version += 1;
        self.slot_bind[slot] = Some(id);
        let h = &mut self.slot_hist[slot];
        while h.last().map_or(false, |&(t, _)| t >= from) {
            h.pop();
        }
        h.push((from, id));
    }
    fn add_emb(&mut self, id: u32, e: &[f32], sec: f64) {
        let g = self.g(id);
        if g.sum.len() != e.len() {
            g.sum = vec![0.0; e.len()];
        }
        let w = sec.min(10.0) as f32;
        g.sum.iter_mut().zip(e).for_each(|(s, x)| *s += x * w);
        g.emb_sec += sec;
        g.n_emb += 1;
    }

    /// Speaker id of `slot` at time `t` (before resolving merges).
    pub fn id_at(&self, slot: usize, t: f64) -> Option<u32> {
        let h = &self.slot_hist[slot];
        let mut id = h.first().map(|x| x.1)?;
        for &(from, g) in h {
            if from <= t + 1e-9 { id = g } else { break }
        }
        Some(self.resolve(id))
    }

    /// Bound slots get an id the moment they produce their first final span.
    pub fn ensure_slot(&mut self, slot: usize, t: f64) -> u32 {
        if let Some(id) = self.slot_bind[slot] {
            return self.resolve(id);
        }
        let id = self.new_global(0);
        self.bind(slot, id, t);
        id
    }

    fn bound_elsewhere(&self, id: u32, slot: usize) -> bool {
        self.slot_bind.iter().enumerate().any(|(s, b)| s != slot && b.map(|x| self.resolve(x)) == Some(id))
    }

    fn best_match(&self, e: &[f32], slot: usize, exclude: u32) -> Option<(u32, f32)> {
        let mut best: Option<(u32, f32)> = None;
        for g in &self.globals {
            if g.merged_into.is_some() || g.id == exclude || self.bound_elsewhere(g.id, slot) {
                continue;
            }
            if let Some(c) = g.centroid() {
                let s = cos(e, &c);
                if best.map_or(true, |b| s > b.1) {
                    best = Some((g.id, s));
                }
            }
        }
        best
    }

    /// Add clean speech of `slot`; returns embedding requests (slot, intervals) that are due.
    pub fn add_clean(&mut self, slot: usize, clean: &[(f64, f64)], force: bool) -> Option<Vec<(f64, f64)>> {
        for &(a, b) in clean {
            if b - a >= 0.25 {
                self.buf[slot].push((a, b));
                self.buf_sec[slot] += b - a;
            }
        }
        let due = self.buf_sec[slot] >= self.p.emb_target_sec || (force && self.buf_sec[slot] >= self.p.emb_min_sec);
        if !self.p.enabled || !due {
            if force && self.buf_sec[slot] < self.p.emb_min_sec {
                // A short turn run ends: keep its speech for the next embedding of this slot.
            }
            return None;
        }
        let mut iv = std::mem::take(&mut self.buf[slot]);
        self.buf_sec[slot] = 0.0;
        // Cap to the newest emb_max_sec seconds.
        let mut acc = 0.0;
        let mut keep = Vec::new();
        for &(a, b) in iv.iter().rev() {
            if acc >= self.p.emb_max_sec {
                break;
            }
            let take = (b - a).min(self.p.emb_max_sec - acc);
            keep.push((b - take, b));
            acc += take;
        }
        keep.reverse();
        iv.clear();
        Some(keep)
    }

    /// Decide on one embedding of `slot` covering `iv` (time order). Emits relabels on changes.
    /// `iv` is what was asked to be embedded (its start dates a change of voice); `sec` is the length of the audio that
    /// was actually embedded, and every decision weighs the embedding by it (0.1.2; up to 0.1.1 decisions used the
    /// requested length even when part of it had left a live track's ring buffer).
    pub fn observe(&mut self, slot: usize, iv: &[(f64, f64)], e: &[f32], sec: f64) {
        let from = iv.first().map(|x| x.0).unwrap_or(0.0);
        self.embeddings_computed += 1;
        self.embed_audio_sec += sec;
        let cur = match self.slot_bind[slot] {
            Some(id) => self.resolve(id),
            None => self.ensure_slot(slot, from),
        };
        let cur_g = self.globals[(cur - 1) as usize].clone();
        // First embeddings of a fresh id: is it really an earlier voice coming back on a new slot?
        if cur_g.n_emb == 0 {
            if let Some((g2, s)) = self.best_match(e, slot, cur) {
                if s >= self.p.t_return {
                    self.g(cur).merged_into = Some(g2);
                    self.version += 1;
                    self.relabels.push(Relabel { slot, from_time: self.slot_hist[slot].iter().rev().find(|x| x.1 == cur).map(|x| x.0).unwrap_or(from), old_speaker: cur, new_speaker: g2, reason: "returning_voice" });
                    self.add_emb(g2, e, sec);
                    return;
                }
            }
            self.add_emb(cur, e, sec);
            return;
        }
        let c = cur_g.centroid().unwrap();
        let s = cos(e, &c);
        if cur_g.emb_sec < self.p.trust_sec {
            // Still learning this voice: only refuse clearly foreign audio.
            if s >= self.p.t_diff {
                self.add_emb(cur, e, sec);
            }
            return;
        }
        if s >= self.p.t_same {
            self.suspect[slot] = None;
            self.add_emb(cur, e, sec);
            return;
        }
        if s >= self.p.t_diff {
            return; // ambiguous: keep the id, do not learn from it
        }
        // Foreign voice on this slot. Confirm with a second consistent embedding.
        match self.suspect[slot].take() {
            None => {
                self.suspect[slot] = Some(Suspect { emb: e.to_vec(), from, weight: sec });
            }
            Some(sus) => {
                if cos(&sus.emb, e) < self.p.t_same {
                    // Two foreign but mutually different pieces: inconclusive, start over from this one.
                    self.suspect[slot] = Some(Suspect { emb: e.to_vec(), from, weight: sec });
                    return;
                }
                let mut pooled: Vec<f32> = sus.emb.iter().zip(e).map(|(a, b)| a * sus.weight as f32 + b * sec as f32).collect();
                let n = pooled.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
                pooled.iter_mut().for_each(|x| *x /= n);
                let (new_id, reason) = match self.best_match(&pooled, slot, cur) {
                    Some((g2, s2)) if s2 >= self.p.t_return => (g2, "returning_voice"),
                    _ => (self.new_global(e.len()), "new_voice_on_slot"),
                };
                self.bind(slot, new_id, sus.from);
                self.add_emb(new_id, &pooled, sus.weight + sec);
                self.relabels.push(Relabel { slot, from_time: sus.from, old_speaker: cur, new_speaker: new_id, reason });
            }
        }
    }

    /// After the call: merge ids with the same voice that never overlap. `co` = overlap seconds per id pair,
    /// `speech` = speech seconds per id. Returns (merged_from, merged_into, cosine) list.
    pub fn merge_pass(&mut self, co: &BTreeMap<(u32, u32), f64>, speech: &BTreeMap<u32, f64>, forbid: &dyn Fn(u32, u32) -> bool) -> Vec<(u32, u32, f32)> {
        let mut done = Vec::new();
        if !self.p.merge || !self.p.enabled {
            return done;
        }
        loop {
            let live: Vec<u32> = self.globals.iter().filter(|g| g.merged_into.is_none() && g.n_emb > 0).map(|g| g.id).collect();
            let mut best: Option<(u32, u32, f32)> = None;
            for (i, &a) in live.iter().enumerate() {
                for &b in &live[i + 1..] {
                    let (ca, cb) = (self.globals[(a - 1) as usize].centroid().unwrap(), self.globals[(b - 1) as usize].centroid().unwrap());
                    let s = cos(&ca, &cb);
                    // Both voices must be well measured: the diarizer itself rarely splits one person.
                    let (ea, eb) = (self.globals[(a - 1) as usize].emb_sec, self.globals[(b - 1) as usize].emb_sec);
                    if s < self.p.t_merge || ea.min(eb) < self.p.trust_sec || forbid(a, b) {
                        continue;
                    }
                    let ov: f64 = co.iter().filter(|((x, y), _)| (self.resolve(*x) == a && self.resolve(*y) == b) || (self.resolve(*x) == b && self.resolve(*y) == a)).map(|(_, v)| v).sum();
                    let small = speech.iter().filter(|(id, _)| self.resolve(**id) == a).map(|x| x.1).sum::<f64>().min(speech.iter().filter(|(id, _)| self.resolve(**id) == b).map(|x| x.1).sum::<f64>());
                    if ov > 1.0 || ov > 0.05 * small {
                        continue;
                    }
                    if best.map_or(true, |x| s > x.2) {
                        best = Some((a, b, s));
                    }
                }
            }
            match best {
                None => break,
                Some((a, b, s)) => {
                    // Keep the older (smaller) id.
                    let (keep, drop) = (a.min(b), a.max(b));
                    let sum = self.globals[(drop - 1) as usize].sum.clone();
                    let (es, ne) = (self.globals[(drop - 1) as usize].emb_sec, self.globals[(drop - 1) as usize].n_emb);
                    let g = self.g(keep);
                    g.sum.iter_mut().zip(&sum).for_each(|(x, y)| *x += y);
                    g.emb_sec += es;
                    g.n_emb += ne;
                    self.g(drop).merged_into = Some(keep);
                    self.version += 1;
                    done.push((drop, keep, s));
                }
            }
        }
        done
    }

    /// A restarted diarizer stream brings fresh slots; the old ones stop being "bound" so their voices can be
    /// matched by later slots. Returns the index of the first new slot.
    pub fn add_slots(&mut self, n: usize, retire: std::ops::Range<usize>) -> usize {
        for s in retire {
            self.slot_bind[s] = None;
            self.suspect[s] = None;
        }
        let base = self.slot_bind.len();
        self.slot_bind.extend(std::iter::repeat(None).take(n));
        self.slot_hist.extend(std::iter::repeat(Vec::new()).take(n));
        self.buf.extend(std::iter::repeat(Vec::new()).take(n));
        self.buf_sec.extend(std::iter::repeat(0.0).take(n));
        self.suspect.extend(std::iter::repeat(None).take(n));
        base
    }

    pub fn hist(&self, slot: usize) -> &[(f64, u32)] {
        &self.slot_hist[slot]
    }

    pub fn n_slots(&self) -> usize {
        self.slot_bind.len()
    }

    pub fn slot_used(&self, slot: usize) -> bool {
        !self.slot_hist[slot].is_empty()
    }

    pub fn slots_of(&self, id: u32) -> Vec<usize> {
        let mut v: Vec<usize> = (0..self.slot_hist.len()).filter(|&s| self.slot_hist[s].iter().any(|&(_, g)| self.resolve(g) == id)).collect();
        v.dedup();
        v
    }
}

impl Tracker {
    /// Earliest stream time from which a future embedding decision on `slot` can rebind it: the start of a
    /// pending suspect embedding or of buffered, not yet embedded clean speech. Infinity if nothing is pending.
    pub fn horizon(&self, slot: usize) -> f64 {
        let mut t = f64::INFINITY;
        if let Some(s) = &self.suspect[slot] {
            t = t.min(s.from);
        }
        if let Some(&(a, _)) = self.buf[slot].first() {
            t = t.min(a);
        }
        t
    }

    /// An id can no longer be merged into another: it has passed its first-embedding (returning voice) check.
    /// (During a call merges happen only on an id's first embedding; the after-call merge pass is not applied
    /// to live tracks.)
    pub fn id_settled(&self, id: u32) -> bool {
        if id == 0 || id as usize > self.globals.len() {
            return false;
        }
        let r = self.resolve(id);
        self.globals[(r - 1) as usize].n_emb > 0
    }

    pub fn n_ids(&self) -> u32 {
        self.globals.len() as u32
    }
}
