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

/// Dense checks every slot owes after a new slot or voice appears (adaptive cadence).
const DENSE_AFTER_NEW: u32 = 2;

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
    /// Adaptive cadence (0.1.3): a mature, calm slot is only drift-checked once per this many seconds of clean
    /// speech: it skips (does not buffer) clean speech until `emb_sparse_sec - emb_target_sec` has passed, then
    /// collects and embeds the next `emb_target_sec` as usual. Each check is therefore an ordinary ~4 s call, and
    /// skipped speech never pins live finality. <= emb_target_sec turns it off.
    pub emb_sparse_sec: f64,
    /// A slot's voice counts as mature once its id holds this much embedded speech.
    pub mature_sec: f64,
    /// Sparse cadence only while the share of recent "diffuse" frames (speech no slot holds) is below this.
    pub sparse_diffuse_max: f64,
    /// A speaker's centroid must hold this much embedded speech before it is used to detect a change.
    pub trust_sec: f64,
    /// Turn embedding checks off entirely (slots map 1:1 to ids).
    pub enabled: bool,
    pub merge: bool,
}

impl Default for IdParams {
    fn default() -> Self {
        // Values for wespeaker ResNet34-LM; replaced by the measured table (report.md section 5).
        IdParams { t_same: 0.45, t_diff: 0.20, t_return: 0.55, t_merge: 0.70, emb_target_sec: 4.0, emb_min_sec: 1.5, emb_max_sec: 10.0, emb_sparse_sec: 48.0, mature_sec: 36.0, sparse_diffuse_max: 0.15, trust_sec: 8.0, enabled: true, merge: true }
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
    /// Clean speech skipped (sparse cadence) since the slot's last embedding.
    skip_sec: Vec<f64>,
    /// Dense checks each slot still owes after a new slot / new voice appeared (sparse cadence waits for 0).
    dense_owed: Vec<u32>,
    suspect: Vec<Option<Suspect>>,
    pub relabels: Vec<Relabel>,
    pub embeddings_computed: u64,
    /// Seconds of audio really embedded, in all.
    pub embed_audio_sec: f64,
    /// Bumped whenever any span's speaker id may have changed (rebinding, returning voice, merge).
    pub version: u64,
    /// Slots per diarizer stream (epoch).
    k: usize,
    /// Share of recent diffuse frames, set by the stream processor before each batch of decisions.
    pub diffuse_ratio: f64,
}

impl Tracker {
    pub fn new(k: usize, p: IdParams) -> Tracker {
        Tracker { p, globals: Vec::new(), slot_bind: vec![None; k], slot_hist: vec![Vec::new(); k], buf: vec![Vec::new(); k], buf_sec: vec![0.0; k], skip_sec: vec![0.0; k], dense_owed: vec![0; k], suspect: vec![None; k], relabels: Vec::new(), embeddings_computed: 0, embed_audio_sec: 0.0, version: 0, k, diffuse_ratio: 0.0 }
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
        self.rearm();
        id
    }

    /// A new slot or a new voice appeared: every slot does `DENSE_AFTER_NEW` dense checks before it may go sparse
    /// again (a voice that left a mature slot for the new one is caught quickly).
    fn rearm(&mut self) {
        self.dense_owed.iter_mut().for_each(|x| *x = DENSE_AFTER_NEW);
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
        let skip_to = self.p.emb_sparse_sec - self.p.emb_target_sec;
        let sparse = self.p.enabled && self.sparse_ok(slot);
        for &(mut a, b) in clean {
            if b - a < 0.25 {
                continue;
            }
            if sparse && self.buf[slot].is_empty() && self.skip_sec[slot] < skip_to {
                let skip = (b - a).min(skip_to - self.skip_sec[slot]);
                self.skip_sec[slot] += skip;
                a += skip;
                if b - a < 0.25 {
                    continue;
                }
            }
            self.buf[slot].push((a, b));
            self.buf_sec[slot] += b - a;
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
        self.skip_sec[slot] = 0.0;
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

    /// Clean speech between two embeddings of `slot` (adaptive cadence, 0.1.3). Dense (`emb_target_sec`)
    /// unless every condition for calm holds: this slot's voice is mature, no slot has a suspect pending, the slot
    /// has done its dense checks since the last new slot / new voice appeared, the stream still has a free slot, and
    /// few frames are diffuse. Any of those failing re-arms the dense cadence at once (the next clean speech
    /// triggers a check).
    #[allow(dead_code)] // reporting / tests
    pub fn target_sec(&self, slot: usize) -> f64 {
        if self.sparse_ok(slot) { self.p.emb_sparse_sec } else { self.p.emb_target_sec }
    }

    pub fn sparse_ok(&self, slot: usize) -> bool {
        let p = &self.p;
        if p.emb_sparse_sec <= p.emb_target_sec || self.diffuse_ratio >= p.sparse_diffuse_max || self.suspect.iter().any(|s| s.is_some()) {
            return false;
        }
        let gsec = |id: u32| self.globals[(self.resolve(id) - 1) as usize].emb_sec;
        let Some(id) = self.slot_bind[slot] else { return false };
        if gsec(id) < p.mature_sec {
            return false;
        }
        self.dense_owed[slot] == 0 && self.slot_bind.iter().flatten().count() < self.k
    }

    /// Decide on one embedding of `slot` covering `iv` (time order). Emits relabels on changes.
    /// `iv` is what was asked to be embedded (its start dates a change of voice); `sec` is the length of the audio that
    /// was actually embedded, and every decision weighs the embedding by it (0.1.2; up to 0.1.1 decisions used the
    /// requested length even when part of it had left a live track's ring buffer).
    pub fn observe(&mut self, slot: usize, iv: &[(f64, f64)], e: &[f32], sec: f64) {
        let from = iv.first().map(|x| x.0).unwrap_or(0.0);
        self.embeddings_computed += 1;
        self.embed_audio_sec += sec;
        self.dense_owed[slot] = self.dense_owed[slot].saturating_sub(1);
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
                self.rearm();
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
        self.skip_sec.extend(std::iter::repeat(0.0).take(n));
        self.dense_owed.extend(std::iter::repeat(0).take(n));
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
        // Only the newest emb_max_sec of the buffer is ever embedded (add_clean caps it), and the buffer only
        // grows forward, so a rebinding from buffered speech can start no earlier than that window does.
        let mut acc = 0.0;
        let mut start = None;
        for &(a, b) in self.buf[slot].iter().rev() {
            if acc >= self.p.emb_max_sec {
                break;
            }
            let take = (b - a).min(self.p.emb_max_sec - acc);
            start = Some(b - take);
            acc += take;
        }
        if let Some(a) = start {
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

#[cfg(test)]
mod cadence_tests {
    //! Adaptive embedding cadence (0.1.3).
    use super::*;

    fn p() -> IdParams {
        IdParams { t_same: 0.64, t_diff: 0.29, t_return: 0.58, t_merge: 0.78, emb_target_sec: 4.0, emb_min_sec: 1.5, emb_max_sec: 10.0, emb_sparse_sec: 48.0, mature_sec: 36.0, sparse_diffuse_max: 0.15, trust_sec: 8.0, enabled: true, merge: true }
    }
    fn voice(i: usize) -> Vec<f32> {
        let mut e = vec![0.05f32; 16];
        e[i] = 1.0;
        let n = e.iter().map(|x| x * x).sum::<f32>().sqrt();
        e.iter().map(|x| x / n).collect()
    }
    /// Feed `sec` seconds of clean speech of voice `v` on `slot` from `*t` in 1 s pieces, embedding whatever
    /// becomes due. Returns the requests that were embedded.
    fn speak(tr: &mut Tracker, slot: usize, v: usize, t: &mut f64, sec: f64) -> Vec<Vec<(f64, f64)>> {
        tr.ensure_slot(slot, *t);
        let mut reqs = Vec::new();
        let end = *t + sec;
        while *t < end - 1e-9 {
            let b = (*t + 1.0).min(end);
            if let Some(iv) = tr.add_clean(slot, &[(*t, b)], false) {
                let used: f64 = iv.iter().map(|(a, b)| b - a).sum();
                tr.observe(slot, &iv, &voice(v), used);
                reqs.push(iv);
            }
            *t = b;
        }
        reqs
    }

    #[test]
    fn mature_calm_slot_goes_sparse_and_each_check_stays_bounded() {
        let mut tr = Tracker::new(8, p());
        let mut t = 0.0;
        speak(&mut tr, 0, 1, &mut t, 32.0);
        assert_eq!(tr.target_sec(0), 4.0, "not mature yet (32 s embedded)");
        speak(&mut tr, 0, 1, &mut t, 4.0);
        assert_eq!(tr.target_sec(0), 48.0, "36 s embedded, calm");
        let before = tr.embeddings_computed;
        let reqs = speak(&mut tr, 0, 1, &mut t, 47.0);
        assert!(reqs.is_empty() && tr.embeddings_computed == before, "no check before 48 s of new clean speech");
        let reqs = speak(&mut tr, 0, 1, &mut t, 1.0);
        assert_eq!(reqs.len(), 1);
        let used: f64 = reqs[0].iter().map(|(a, b)| b - a).sum();
        assert!((used - 4.0).abs() < 1e-9 && (reqs[0][0].0 - (t - 4.0)).abs() < 1e-9, "the drift check embeds the newest 4 s: {:?}", reqs[0]);
        // 9 dense checks of 4 s, then one sparse check of 4 s; the 44 s skipped are not counted
        assert!((tr.embed_audio_sec - 40.0).abs() < 1e-9, "embedded audio {}", tr.embed_audio_sec);
        assert!((tr.globals[0].emb_sec - 40.0).abs() < 1e-9);
        assert_eq!(tr.horizon(0), f64::INFINITY, "skipped speech pins nothing");
    }

    #[test]
    fn sparse_off_keeps_the_dense_cadence() {
        let mut q = p();
        q.emb_sparse_sec = 0.0;
        let mut tr = Tracker::new(8, q);
        let mut t = 0.0;
        speak(&mut tr, 0, 1, &mut t, 120.0);
        assert_eq!(tr.embeddings_computed, 30);
        assert_eq!(tr.target_sec(0), 4.0);
    }

    #[test]
    fn a_suspect_rearms_the_dense_cadence_and_a_slip_is_still_caught() {
        let mut tr = Tracker::new(8, p());
        let mut t = 0.0;
        speak(&mut tr, 0, 1, &mut t, 36.0);
        assert_eq!(tr.target_sec(0), 48.0);
        // the slot starts carrying voice 2: the next sparse check sees it, sets a suspect, cadence goes dense
        speak(&mut tr, 0, 2, &mut t, 48.0);
        assert!(tr.suspect[0].is_some());
        let check = t - 4.0;
        assert_eq!(tr.target_sec(0), 4.0, "suspect pending");
        let n = tr.embeddings_computed;
        speak(&mut tr, 0, 2, &mut t, 4.0);
        assert_eq!(tr.embeddings_computed, n + 1, "confirmed after 4 s, not 48 s");
        assert_eq!(tr.relabels.len(), 1);
        assert_eq!(tr.relabels[0].reason, "new_voice_on_slot");
        assert!((tr.relabels[0].from_time - check).abs() < 1e-9, "dated from the start of the checked window, {}", tr.relabels[0].from_time);
    }

    #[test]
    fn a_suspect_on_any_slot_rearms_every_slot() {
        let mut tr = Tracker::new(8, p());
        let mut t = 0.0;
        speak(&mut tr, 0, 1, &mut t, 40.0);
        speak(&mut tr, 1, 2, &mut t, 40.0);
        speak(&mut tr, 0, 1, &mut t, 8.0); // checks owed for slot 1's activation
        assert_eq!((tr.target_sec(0), tr.target_sec(1)), (48.0, 48.0));
        tr.observe(1, &[(t, t + 4.0)], &voice(3), 4.0);
        assert!(tr.suspect[1].is_some());
        assert_eq!(tr.target_sec(0), 4.0);
    }

    #[test]
    fn a_new_slot_rearms_two_dense_checks_on_every_slot() {
        let mut tr = Tracker::new(8, p());
        let mut t = 0.0;
        speak(&mut tr, 0, 1, &mut t, 40.0);
        assert_eq!(tr.target_sec(0), 48.0);
        speak(&mut tr, 3, 4, &mut t, 1.0); // slot 3 activates
        assert_eq!(tr.target_sec(0), 4.0, "new slot active");
        // a new slot that never says much (a spurious slot) must not pin every slot dense for the rest of the call
        let n = tr.embeddings_computed;
        speak(&mut tr, 0, 1, &mut t, 8.0);
        assert_eq!(tr.embeddings_computed, n + 2, "two dense checks on slot 0");
        assert_eq!(tr.target_sec(0), 48.0, "then sparse again although slot 3 is still young");
        speak(&mut tr, 0, 1, &mut t, 47.0);
        assert_eq!(tr.embeddings_computed, n + 2);
    }

    #[test]
    fn a_confirmed_new_voice_rearms_every_slot() {
        let mut tr = Tracker::new(8, p());
        let mut t = 0.0;
        speak(&mut tr, 0, 1, &mut t, 36.0);
        speak(&mut tr, 1, 2, &mut t, 44.0);
        speak(&mut tr, 0, 1, &mut t, 8.0); // slot 0 pays off the checks owed for slot 1's activation
        assert_eq!((tr.target_sec(0), tr.target_sec(1)), (48.0, 48.0));
        speak(&mut tr, 1, 3, &mut t, 52.0); // slot 1 slips to voice 3: suspect, confirm, new id
        assert_eq!(tr.relabels.len(), 1);
        assert_eq!(tr.target_sec(0), 4.0, "slot 0 re-checks after the new voice");
    }

    #[test]
    fn all_slots_bound_rearms_dense_for_overflow_detection() {
        let mut tr = Tracker::new(8, p());
        let mut t = 0.0;
        for s in 0..7 {
            speak(&mut tr, s, s + 1, &mut t, 40.0);
        }
        speak(&mut tr, 0, 1, &mut t, 8.0);
        assert_eq!(tr.target_sec(0), 48.0, "7 of 8 slots bound");
        speak(&mut tr, 7, 8, &mut t, 40.0);
        assert!((0..8).all(|s| tr.target_sec(s) == 4.0), "all 8 slots bound: dense everywhere");
        // a diarizer restart retires the old slots: the fresh epoch's slots start dense (immature) anyway
        let b = tr.add_slots(8, 0..8);
        assert_eq!(b, 8);
        speak(&mut tr, 8, 1, &mut t, 4.0);
        assert_eq!(tr.relabels.last().unwrap().reason, "returning_voice", "a known voice on the new epoch is linked");
        speak(&mut tr, 9, 12, &mut t, 4.0);
        assert_eq!(tr.target_sec(9), 4.0, "an unknown voice on the new epoch starts dense");
        assert_eq!(tr.target_sec(8), 4.0, "and keeps every slot dense until it is trusted");
    }

    #[test]
    fn diffuse_frames_rearm_the_dense_cadence() {
        let mut tr = Tracker::new(8, p());
        let mut t = 0.0;
        speak(&mut tr, 0, 1, &mut t, 40.0);
        tr.diffuse_ratio = 0.14;
        assert_eq!(tr.target_sec(0), 48.0);
        tr.diffuse_ratio = 0.15;
        assert_eq!(tr.target_sec(0), 4.0);
        // mid-skip, a re-arm makes the very next 4 s of speech a check
        tr.diffuse_ratio = 0.0;
        let n = tr.embeddings_computed;
        speak(&mut tr, 0, 1, &mut t, 20.0);
        assert_eq!(tr.embeddings_computed, n);
        tr.diffuse_ratio = 0.3;
        let r = speak(&mut tr, 0, 1, &mut t, 4.0);
        assert_eq!((r.len(), tr.embeddings_computed), (1, n + 1));
    }

    #[test]
    fn horizon_is_the_start_of_the_window_that_will_be_embedded() {
        let mut tr = Tracker::new(8, p());
        let mut t = 0.0;
        tr.diffuse_ratio = 0.5; // dense throughout
        speak(&mut tr, 0, 1, &mut t, 36.0);
        assert_eq!(tr.horizon(0), f64::INFINITY);
        let t0 = t;
        speak(&mut tr, 0, 1, &mut t, 3.0);
        assert!((tr.horizon(0) - t0).abs() < 1e-9);
        // one long piece of clean speech: only its newest 10 s will be embedded, so only they can rebind
        tr.add_clean(0, &[(t, t + 30.0)], false).map(|iv| assert!((iv[0].0 - (t + 20.0)).abs() < 1e-9));
        assert_eq!(tr.horizon(0), f64::INFINITY);
    }
}
