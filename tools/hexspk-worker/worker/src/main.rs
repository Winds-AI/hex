//! hexspk-worker: Hex's local speaker engine. One child process, JSON lines on stdin/stdout.
//! Protocol: see ../PROTOCOL.md (version 3). The worker is a function from audio (plus read-only inputs: model
//! files, settings, seed voices) to model evidence. It holds no human decisions: no names, no anchors, no
//! checkpoints. Never opens a network connection; never writes anything but protocol lines to stdout (stdout is
//! moved to a private descriptor at start and fd 1 is pointed at stderr, so a stray printf in a native library
//! cannot corrupt the protocol).
//!
//! Threads: a reader (stdin -> bounded request queue; acts on cancel/abort/pause/EOF at once), the main thread
//! (requests in order, live tracks; every request has a small bounded cost), a job thread (after-call analyses
//! and bulk embedding, one at a time, cancellable) and a writer (bounded event queue -> stdout). Every queue has
//! a byte budget, so memory stays bounded whatever the host does; a watchdog guarantees exit after EOF or
//! `shutdown` even if a native call or a full stdout pipe never returns.
mod audio;
mod engine;
mod ffi;
mod ident;
mod queue;
mod seg;

use audio::AudioSource;
use base64::Engine as _;
use engine::{AttribParams, StreamProc};
use ffi::{DiarModel, Embedder};
use ident::IdParams;
use queue::BQueue;
use seg::SegParams;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io::{Read, Write};
use std::os::unix::io::FromRawFd;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const PROTOCOL: u32 = 3;
/// Additive revisions of protocol 3 (see PROTOCOL.md section 12): 1 = the round-3 review fixes. Reported in `ready`.
pub const PROTOCOL_MINOR: u32 = 1;
/// Largest request line. Longer lines are skipped without being buffered (`request_too_large`).
const MAX_LINE: usize = 4 << 20;
/// Bytes of requests read from stdin but not yet handled. When full the reader stops reading and the
/// host's writes block in the OS pipe.
const IN_BUDGET: usize = 8 << 20;
/// Bytes of events not yet written to stdout. When full, producers wait (live processing pauses).
const OUT_BUDGET: usize = 16 << 20;
/// Queued + running jobs (after-call analyses and embedding jobs).
const MAX_JOBS: usize = 16;
const MAX_TRACKS: usize = 8;
/// Retained analyses (finished jobs and closed tracks) kept for attribute/embed until released.
const MAX_RETAINED: usize = 32;
const MAX_RANGES: usize = 20000;
/// Total seconds of ranges one `attribute` request may score (bounds its cost: ~0.1 s at most).
const MAX_ATTR_SEC: f64 = 7200.0;
const MAX_EMBED_SPANS: usize = 512;
/// Audio one synchronous `embed` may cover (~0.3 s of CPU); larger requests run as an embedding job.
const MAX_EMBED_SYNC_SEC: f64 = 20.0;
/// Audio one embedding job may cover.
const MAX_EMBED_JOB_SEC: f64 = 6.0 * 3600.0;
/// Embeddings over longer audio are computed in pieces of at most this length and averaged.
const EMB_PIECE_SEC: f64 = 20.0;
const MAX_SEEDS: usize = 256;
/// Longest audio piece one `live_audio` request may carry (its processing cost is bounded by this).
const MAX_LIVE_PIECE_SEC: f64 = 30.0;
/// Admitted live audio is pushed to the diarizer in pieces of at most this length.
const LIVE_QUANTUM_SEC: f64 = 0.5;
/// Live audio kept behind the frontier (for embeddings and diarizer restarts).
const RING_SEC: f64 = 120.0;
const EOF_GRACE_MS: u64 = 1500;

const PROFILE_SHA: &str = "98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5";
const PROFILE_NAME: &str = "3dspeaker_speech_campplus_sv_en_voxceleb_16k";
const PROFILE_PARAMS: IdParams = IdParams { t_same: 0.64, t_diff: 0.29, t_return: 0.58, t_merge: 0.78, emb_target_sec: 4.0, emb_min_sec: 1.5, emb_max_sec: 10.0, emb_sparse_sec: 48.0, mature_sec: 36.0, sparse_diffuse_max: 0.15, trust_sec: 8.0, enabled: true, merge: true };

/// Tuned on AMI dev + VoxConverse dev (report.md section 3). Overridable per job/track via options.segmentation.
pub const SEG_DEFAULT: SegParams = SegParams { onset: 0.6, offset: 0.561, pad_onset: 0.229, pad_offset: 0.2, min_on: 0.511, min_off: 0.6 };


// ---------------------------------------------------------------- output

#[derive(Clone)]
struct Out {
    q: Arc<BQueue<String>>,
    seq: Arc<Mutex<u64>>,
    exiting: Arc<AtomicBool>,
}
impl Out {
    /// Every event gets a strictly increasing `seq`, in the order it is written.
    fn send(&self, mut v: Value) {
        let mut seq = self.seq.lock().unwrap();
        *seq += 1;
        v["seq"] = json!(*seq);
        let s = v.to_string();
        let n = s.len() + 1;
        // Wait for room (backpressure), but wake up regularly: once the worker is exiting, a host that
        // stopped reading must not keep any thread here.
        let mut item = s;
        loop {
            match self.q.push(item, n, Some(Instant::now() + Duration::from_millis(200))) {
                Ok(()) => return,
                Err(back) => {
                    if self.exiting.load(Ordering::SeqCst) {
                        return;
                    }
                    item = back;
                }
            }
        }
    }
    fn error(&self, id: &Value, code: &str, msg: impl Into<String>, extra: Value) {
        let mut v = json!({"event": "error", "code": code, "message": msg.into(), "fatal": false});
        if !id.is_null() {
            v["id"] = id.clone();
        }
        if let Value::Object(m) = extra {
            for (k, x) in m {
                v[k] = x;
            }
        }
        self.send(v);
    }
}

fn spawn_writer(mut w: std::fs::File, q: Arc<BQueue<String>>) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        while let Some(line) = q.pop() {
            if w.write_all(line.as_bytes()).and_then(|_| w.write_all(b"\n")).and_then(|_| w.flush()).is_err() {
                eprintln!("hexspk-worker: stdout closed, exiting");
                unsafe { ffi::_exit(3) }
            }
        }
    })
}

/// Exit no later than `ms` from now, whatever any other thread is blocked in.
fn watchdog(ms: u64, why: &'static str) {
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(ms));
        eprintln!("hexspk-worker: {why}: exit deadline of {ms} ms reached, exiting (code 4)");
        unsafe { ffi::_exit(4) }
    });
}

// ---------------------------------------------------------------- resources

#[repr(C)]
struct Timeval {
    sec: i64,
    usec: i64,
}
#[repr(C)]
struct Rusage {
    utime: Timeval,
    stime: Timeval,
    maxrss: i64,
    rest: [i64; 13],
}
extern "C" {
    fn getrusage(who: i32, r: *mut Rusage) -> i32;
}
fn rusage() -> Value {
    let mut r: Rusage = unsafe { std::mem::zeroed() };
    unsafe { getrusage(0, &mut r) };
    let peak_mb = if cfg!(target_os = "macos") { r.maxrss as f64 / 1048576.0 } else { r.maxrss as f64 / 1024.0 };
    json!({"peak_rss_mb": (peak_mb * 10.0).round() / 10.0,
           "cpu_user_sec": r.utime.sec as f64 + r.utime.usec as f64 * 1e-6,
           "cpu_sys_sec": r.stime.sec as f64 + r.stime.usec as f64 * 1e-6})
}

fn new_instance() -> String {
    let mut b = [0u8; 16];
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        let _ = f.read_exact(&mut b);
    }
    b.iter().map(|x| format!("{x:02x}")).collect()
}

// ---------------------------------------------------------------- models

struct Models {
    after: Option<DiarModel>,
    live: Option<DiarModel>,
    emb: Option<Mutex<Embedder>>,
    emb_sha: Option<String>,
    emb_dim: usize,
    diar_sha: Option<String>,
    k: usize,
    spf: f64,
    device: &'static str,
}
impl Models {
    fn info(&self, preset: &str) -> Value {
        json!({"diarizer_sha256": self.diar_sha, "embedder_sha256": self.emb_sha, "preset": preset, "device": self.device,
               "worker": format!("hexspk-worker {}", env!("CARGO_PKG_VERSION")), "protocol": PROTOCOL})
    }
}

fn sha256_file(path: &str, exiting: &AtomicBool) -> Result<String, String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("cannot open {path}: {e}"))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        if exiting.load(Ordering::SeqCst) {
            return Err("interrupted (exiting)".into());
        }
        let n = f.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

fn check_model(v: &Value, what: &str, exiting: &AtomicBool) -> Result<(String, String, u64), (String, String)> {
    let path = v.get("path").and_then(|x| x.as_str()).ok_or(("bad_request".to_string(), format!("{what}.path missing")))?;
    let want = v.get("sha256").and_then(|x| x.as_str()).ok_or(("bad_request".to_string(), format!("{what}.sha256 missing (hash verification is mandatory)")))?.to_lowercase();
    let md = std::fs::metadata(path).map_err(|e| ("model_missing".to_string(), format!("{what}: {path}: {e}")))?;
    if !md.is_file() {
        return Err(("model_missing".into(), format!("{what}: {path} is not a regular file")));
    }
    let t = Instant::now();
    let got = sha256_file(path, exiting).map_err(|e| ("io".to_string(), e))?;
    if got != want {
        return Err(("model_hash_mismatch".into(), format!("{what}: {path} has sha256 {got}, expected {want}")));
    }
    Ok((path.to_string(), got, t.elapsed().as_millis() as u64))
}

// ---------------------------------------------------------------- option parsing (validated)

/// A numeric option: absent -> None; present but not a finite number within [lo, hi] -> error.
fn num(o: &Value, key: &str, lo: f64, hi: f64) -> Result<Option<f64>, String> {
    match o.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => match v.as_f64() {
            Some(x) if x.is_finite() && x >= lo && x <= hi => Ok(Some(x)),
            _ => Err(format!("{key} must be a number in [{lo}, {hi}], got {v}")),
        },
    }
}
fn boolean(o: &Value, key: &str) -> Result<Option<bool>, String> {
    match o.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(v) => Err(format!("{key} must be true or false, got {v}")),
    }
}
fn obj<'a>(v: Option<&'a Value>, what: &str) -> Result<Option<&'a Value>, String> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(x @ Value::Object(_)) => Ok(Some(x)),
        Some(x) => Err(format!("{what} must be an object, got {x}")),
    }
}

fn parse_seg(v: Option<&Value>, base: SegParams) -> Result<SegParams, String> {
    let mut p = base;
    if let Some(o) = obj(v, "options.segmentation")? {
        allow(o, "options.segmentation", &["preset", "onset", "offset", "pad_onset", "pad_offset", "min_duration_on", "min_duration_off"])?;
        if let Some(name) = o.get("preset") {
            p = match name.as_str() {
                Some("default") => SEG_DEFAULT,
                Some("nemo_library") => SegParams::LIBRARY_DEFAULT,
                _ => return Err(format!("unknown segmentation preset {name}")),
            };
        }
        if let Some(x) = num(o, "onset", 0.0, 1.0)? { p.onset = x as f32 }
        if let Some(x) = num(o, "offset", 0.0, 1.0)? { p.offset = x as f32 }
        if let Some(x) = num(o, "pad_onset", 0.0, 2.0)? { p.pad_onset = x }
        if let Some(x) = num(o, "pad_offset", 0.0, 2.0)? { p.pad_offset = x }
        if let Some(x) = num(o, "min_duration_on", 0.0, 5.0)? { p.min_on = x }
        if let Some(x) = num(o, "min_duration_off", 0.0, 5.0)? { p.min_off = x }
    }
    p.validate()?;
    Ok(p)
}

/// Identity thresholds measured per embedding model (report.md). Keyed by model SHA-256.
pub fn id_profile(sha: Option<&str>) -> (IdParams, &'static str) {
    let mut p = IdParams::default();
    match sha.unwrap_or("") {
        PROFILE_SHA => (PROFILE_PARAMS, PROFILE_NAME),
        "" => (p, "none"),
        _ => {
            p.merge = false;
            p.t_return = 0.80;
            p.t_diff = 0.05;
            (p, "unmeasured-fallback")
        }
    }
}

fn parse_id(v: Option<&Value>, have_emb: bool, sha: Option<&str>) -> Result<IdParams, String> {
    let mut p = id_profile(sha).0;
    if let Some(o) = obj(v, "options.identity")? {
        allow(o, "options.identity", &["enabled", "merge", "t_same", "t_diff", "t_return", "t_merge", "embed_target_sec", "embed_min_sec", "embed_sparse_sec", "trust_sec", "restart_on_overflow", "overflow_ratio", "overflow_window_sec", "min_epoch_sec"])?;
        if let Some(x) = num(o, "t_same", -1.0, 1.0)? { p.t_same = x as f32 }
        if let Some(x) = num(o, "t_diff", -1.0, 1.0)? { p.t_diff = x as f32 }
        if let Some(x) = num(o, "t_return", -1.0, 1.0)? { p.t_return = x as f32 }
        if let Some(x) = num(o, "t_merge", -1.0, 1.0)? { p.t_merge = x as f32 }
        if let Some(x) = num(o, "embed_target_sec", 0.5, 30.0)? { p.emb_target_sec = x }
        if let Some(x) = num(o, "embed_min_sec", 0.3, 30.0)? { p.emb_min_sec = x }
        // 0 (or anything <= embed_target_sec) keeps the dense cadence everywhere (behaviour up to 0.1.2).
        if let Some(x) = num(o, "embed_sparse_sec", 0.0, 600.0)? { p.emb_sparse_sec = x }
        if let Some(x) = num(o, "trust_sec", 0.0, 3600.0)? { p.trust_sec = x }
        if let Some(x) = boolean(o, "enabled")? { p.enabled = x }
        if let Some(x) = boolean(o, "merge")? { p.merge = x }
    }
    if !have_emb {
        p.enabled = false;
    }
    Ok(p)
}

fn parse_attr(v: Option<&Value>) -> Result<AttribParams, String> {
    let mut p = AttribParams::default();
    if let Some(o) = obj(v, "options.attribution")? {
        allow(o, "options.attribution", &["speech_floor", "min_activity", "min_margin"])?;
        if let Some(x) = num(o, "min_activity", 0.0, 1.0)? { p.min_activity = x as f32 }
        if let Some(x) = num(o, "min_margin", 0.0, 1.0)? { p.min_margin = x as f32 }
        if let Some(x) = num(o, "speech_floor", 0.0, 1.0)? { p.speech_floor = x as f32 }
    }
    Ok(p)
}

fn parse_overflow(v: Option<&Value>, p: &mut engine::OverflowParams) -> Result<(), String> {
    if let Some(o) = obj(v, "options.identity")? {
        if let Some(x) = boolean(o, "restart_on_overflow")? { p.enabled = x }
        if let Some(x) = num(o, "overflow_ratio", 0.05, 1.0)? { p.ratio = x }
        if let Some(x) = num(o, "overflow_window_sec", 2.0, 120.0)? { p.window_sec = x }
        if let Some(x) = num(o, "min_epoch_sec", 5.0, 36000.0)? { p.min_epoch_sec = x }
    }
    Ok(())
}


/// [{start, end}] list, validated: finite, start >= 0, end >= start (end > start unless allow_empty).
fn parse_ranges(v: Option<&Value>, what: &str, max: usize) -> Result<Vec<(f64, f64)>, String> {
    let arr = v.and_then(|x| x.as_array()).ok_or(format!("{what} must be an array of {{start, end}}"))?;
    if arr.len() > max {
        return Err(format!("{what}: at most {max} entries per request, got {}", arr.len()));
    }
    let mut out = Vec::with_capacity(arr.len());
    for (i, r) in arr.iter().enumerate() {
        let a = r.get("start").and_then(|x| x.as_f64());
        let b = r.get("end").and_then(|x| x.as_f64());
        match (a, b) {
            (Some(a), Some(b)) if a.is_finite() && b.is_finite() && a >= 0.0 && b >= a && b <= 1e7 => out.push((a, b)),
            _ => return Err(format!("{what}[{i}] needs numeric start >= 0 and end >= start, got {r}")),
        }
    }
    Ok(out)
}


/// Strict field check: every key of `v` must be one of `allowed` (fields removed in protocol 3 get a pointer).
fn allow(v: &Value, what: &str, allowed: &[&str]) -> Result<(), String> {
    if let Value::Object(m) = v {
        for k in m.keys() {
            if !allowed.contains(&k.as_str()) {
                let why = match k.as_str() {
                    "anchors" | "profiles" | "resolve" => " (removed in protocol 3: the worker holds no human decisions; naming is Hex's, see NAMING-RULES.md; pass known voices as seeds)",
                    "resume" | "checkpoint_every_sec" => " (removed in protocol 3: after a worker restart open a new live generation with t0_sec and the earlier voices as seeds)",
                    _ => "",
                };
                return Err(format!("{what}: unknown field {k:?}{why}"));
            }
        }
    }
    Ok(())
}

/// Known voices the host passes in: (opaque key, L2-normalised embedding). Scored, never used to rename.
type Seeds = Vec<(String, Vec<f32>)>;

fn parse_seeds(v: Option<&Value>, models: &Models) -> Result<Seeds, String> {
    let Some(v) = v.filter(|x| !x.is_null()) else { return Ok(Vec::new()) };
    allow(v, "seeds", &["embedder_sha256", "voices"])?;
    let Some(sha) = models.emb_sha.as_deref() else { return Err("seeds need the embedder loaded".into()) };
    let got = v.get("embedder_sha256").and_then(|x| x.as_str()).ok_or("seeds.embedder_sha256 missing (seed embeddings are only comparable within one embedder)")?;
    if got.to_lowercase() != sha {
        return Err(format!("seeds were made with embedder {got}, the loaded embedder is {sha}"));
    }
    let arr = v.get("voices").and_then(|x| x.as_array()).ok_or("seeds.voices must be an array of {key, embedding}")?;
    if arr.len() > MAX_SEEDS {
        return Err(format!("at most {MAX_SEEDS} seed voices"));
    }
    let mut out = Vec::new();
    for (i, x) in arr.iter().enumerate() {
        allow(x, &format!("seeds.voices[{i}]"), &["key", "embedding"])?;
        let k = x.get("key").and_then(|y| y.as_str()).filter(|s| !s.is_empty() && s.len() <= 256).ok_or(format!("seeds.voices[{i}].key must be a non-empty string (at most 256 bytes)"))?;
        if out.iter().any(|(o, _): &(String, Vec<f32>)| o == k) {
            return Err(format!("seeds.voices[{i}].key {k:?} repeated"));
        }
        let e = x.get("embedding").and_then(|y| y.as_array()).ok_or(format!("seeds.voices[{i}].embedding missing"))?;
        if e.len() != models.emb_dim {
            return Err(format!("seeds.voices[{i}].embedding has {} values, the loaded embedder has {}", e.len(), models.emb_dim));
        }
        let raw: Vec<f64> = e.iter().map(|y| y.as_f64().filter(|z| z.is_finite())).collect::<Option<_>>().ok_or(format!("seeds.voices[{i}].embedding has a non-number"))?;
        let w = normalize_seed(&raw).map_err(|m| format!("seeds.voices[{i}].embedding {m}"))?;
        out.push((k.to_string(), w));
    }
    Ok(out)
}

/// Seed vectors need a largest absolute component within these bounds (a unit vector's is between 0.04 and 1).
/// Outside them the vector is garbage (overflow in single precision, nothing left after rounding), not a voice.
const SEED_MAX_ABS_LO: f64 = 1e-20;
const SEED_MAX_ABS_HI: f64 = 1e20;

/// L2-normalise a seed vector in double precision, scaled by its largest component so that no square can overflow
/// or vanish. Errors (never panics, never returns a non-finite or non-unit vector) for a zero vector, a vector whose
/// largest component is outside [1e-20, 1e20], or any non-finite input.
fn normalize_seed(raw: &[f64]) -> Result<Vec<f32>, String> {
    let m = raw.iter().fold(0.0f64, |a, x| if x.is_finite() { a.max(x.abs()) } else { f64::NAN });
    if raw.iter().any(|x| !x.is_finite()) {
        return Err("has a non-finite value".into());
    }
    if m == 0.0 {
        return Err("is all zero".into());
    }
    if !(m >= SEED_MAX_ABS_LO && m <= SEED_MAX_ABS_HI) {
        return Err(format!("is out of range (its largest component is {m:e}; it must be between {SEED_MAX_ABS_LO:e} and {SEED_MAX_ABS_HI:e}; send a unit vector)"));
    }
    let n = raw.iter().map(|x| (x / m) * (x / m)).sum::<f64>().sqrt();
    let w: Vec<f32> = raw.iter().map(|x| ((x / m) / n) as f32).collect();
    let n32 = w.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
    if !w.iter().all(|x| x.is_finite()) || !(n32 > 0.999 && n32 < 1.001) {
        return Err("cannot be normalised".into());
    }
    Ok(w)
}

/// A single-precision setting as the shortest decimal that identifies it: `0.6` for the f32 nearest 0.6 and
/// `0.60001` for the f32 nearest 0.60001. A host reading it as a double and casting to f32 gets exactly the value
/// the worker used, so two settings that run differently are never echoed alike.
fn f32_json(x: f32) -> Value {
    json!(format!("{x}").parse::<f64>().unwrap_or(x as f64))
}

/// The effective settings of a job or track (provenance: with the model hashes and the audio fingerprint this
/// is everything its result depends on).
fn settings_json(sp: &SegParams, ip: &IdParams, ap: &AttribParams, ov: &engine::OverflowParams, n_seeds: usize) -> Value {
    json!({"segmentation": {"onset": f32_json(sp.onset), "offset": f32_json(sp.offset), "pad_onset": sp.pad_onset, "pad_offset": sp.pad_offset, "min_duration_on": sp.min_on, "min_duration_off": sp.min_off},
           "identity": {"enabled": ip.enabled, "merge": ip.merge, "t_same": f32_json(ip.t_same), "t_diff": f32_json(ip.t_diff), "t_return": f32_json(ip.t_return), "t_merge": f32_json(ip.t_merge),
                        "embed_target_sec": ip.emb_target_sec, "embed_min_sec": ip.emb_min_sec, "embed_sparse_sec": ip.emb_sparse_sec, "trust_sec": ip.trust_sec,
                        "restart_on_overflow": ov.enabled, "overflow_ratio": ov.ratio, "overflow_window_sec": ov.window_sec, "min_epoch_sec": ov.min_epoch_sec},
           "attribution": {"speech_floor": f32_json(ap.speech_floor), "min_activity": f32_json(ap.min_activity), "min_margin": f32_json(ap.min_margin)},
           "seeds": n_seeds})
}

// ---------------------------------------------------------------- generations and terminal events

/// One admitted job or one opened live track. Exactly one terminal event is ever written for it, whoever
/// (job thread, main thread at close/abort/failure, or the exit path) gets there first.
struct Gen {
    id: String,
    terminal: AtomicBool,
}
fn new_gen() -> Arc<Gen> {
    Arc::new(Gen { id: new_instance(), terminal: AtomicBool::new(false) })
}
impl Out {
    /// Write `v` as the generation's terminal event unless one was already written. Returns true if written.
    fn terminal(&self, g: &Gen, mut v: Value) -> bool {
        if g.terminal.swap(true, Ordering::SeqCst) {
            return false;
        }
        v["generation"] = json!(g.id);
        v["terminal"] = json!(true);
        self.send(v);
        true
    }
    /// A non-terminal event of generation `g`. Written only while `g` has no terminal event yet: once the terminal is
    /// claimed (by the job, the close, or the exit path) nothing else of that generation follows it. The check and the
    /// write happen under the sequence lock that `terminal` also takes, so the order on the wire is the order decided
    /// here. Returns false (and writes nothing) if the terminal was already claimed.
    fn send_gen(&self, g: &Gen, mut v: Value) -> bool {
        let mut seq = self.seq.lock().unwrap();
        if g.terminal.load(Ordering::SeqCst) {
            return false;
        }
        *seq += 1;
        v["seq"] = json!(*seq);
        let s = v.to_string();
        let n = s.len() + 1;
        let mut item = s;
        loop {
            match self.q.push(item, n, Some(Instant::now() + Duration::from_millis(200))) {
                Ok(()) => return true,
                Err(back) => {
                    if self.exiting.load(Ordering::SeqCst) {
                        return true;
                    }
                    item = back;
                }
            }
        }
    }
    /// From the reader thread. It must never wait anywhere without also watching for stdin hang-up: when the host
    /// stops reading stdout, another thread can hold the sequence lock while it waits for room in the event queue,
    /// so this neither blocks on that lock nor waits for room; it retries every 20 ms and gives up (false) once
    /// stdin is hung up or the worker is exiting.
    fn send_from_reader(&self, mut v: Value) -> bool {
        loop {
            if let Ok(mut seq) = self.seq.try_lock() {
                v["seq"] = json!(*seq + 1);
                let s = v.to_string();
                let n = s.len() + 1;
                if self.q.push(s, n, Some(Instant::now())).is_ok() {
                    *seq += 1;
                    return true;
                }
            }
            if self.exiting.load(Ordering::SeqCst) || ffi::stdin_hung_up() {
                return false;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

// ---------------------------------------------------------------- shared state

/// A finished job's or a closed track's analysis, kept for attribute / embed until released.
struct Retained {
    proc_: StreamProc,
    gen: String,
    /// After-call results renumber ids 1..N by first appearance: internal id -> external id.
    ext: HashMap<u32, u32>,
}
impl Retained {
    fn to_ext(&self, v: &mut Value) {
        if self.ext.is_empty() {
            return;
        }
        fn walk(v: &mut Value, p: &StreamProc, ext: &HashMap<u32, u32>) {
            match v {
                Value::Object(m) => {
                    for (k, x) in m.iter_mut() {
                        if k == "speaker" && x.is_u64() {
                            let n = x.as_u64().unwrap() as u32;
                            let r = if n >= 1 && n <= p.ident.n_ids() { p.ident.resolve(n) } else { n };
                            if let Some(m) = ext.get(&r) {
                                *x = json!(m);
                            }
                        } else {
                            walk(x, p, ext);
                        }
                    }
                }
                Value::Array(a) => a.iter_mut().for_each(|x| walk(x, p, ext)),
                _ => {}
            }
        }
        walk(v, &self.proc_, &self.ext);
    }
}

struct JobEntry {
    cancel: AtomicBool,
    gen: Arc<Gen>,
    /// Set by the main thread once the job is admitted (queued); rejected requests never get here.
    admitted: AtomicBool,
}

struct Shared {
    models: Mutex<Option<Arc<Models>>>,
    /// Queued or running jobs by name (registered by the reader as soon as the request is read).
    jobs: Mutex<HashMap<String, Arc<JobEntry>>>,
    done: Mutex<HashMap<String, Arc<Mutex<Retained>>>>,
    jobs_pending: AtomicUsize,
    exiting: Arc<AtomicBool>,
    /// live_abort requests read but not yet handled, per track: audio for those tracks is dropped unprocessed.
    aborting: Mutex<HashMap<String, u32>>,
    /// jobs_pause / jobs_resume: job work waits between pieces while set (Hex sets it while dictating).
    paused: AtomicBool,
}

enum Msg {
    Req(Value, bool),
    Bad(&'static str, String),
    Eof,
}


/// Drop the first `skip` frames (warm-up of a restarted diarizer stream).
fn drop_skip(mut fr: Vec<f32>, skip: &mut usize, k: usize) -> Vec<f32> {
    if *skip == 0 || fr.is_empty() {
        return fr;
    }
    let n = fr.len() / k;
    let d = (*skip).min(n);
    *skip -= d;
    fr.split_off(d * k)
}

/// Duration-weighted mean of embeddings of `audio` in pieces of at most EMB_PIECE_SEC.
fn embed_long(e: &Embedder, audio: &[f32], sr: u32) -> Option<Vec<f32>> {
    let piece = (EMB_PIECE_SEC * sr as f64) as usize;
    if audio.len() <= piece {
        return e.embed(audio, sr as i32);
    }
    let mut acc: Vec<f32> = Vec::new();
    for ch in audio.chunks(piece) {
        if ch.len() < sr as usize {
            continue;
        }
        if let Some(v) = e.embed(ch, sr as i32) {
            if acc.is_empty() {
                acc = vec![0.0; v.len()];
            }
            let w = ch.len() as f32 / sr as f32;
            acc.iter_mut().zip(&v).for_each(|(a, x)| *a += x * w);
        }
    }
    let n = acc.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 { Some(acc.iter().map(|x| x / n).collect()) } else { None }
}

/// Read intervals (seconds on the file clock) from a source, at most `cap_sec` in total.
fn read_intervals(src: &mut AudioSource, iv: &[(f64, f64)], cap_sec: f64) -> Result<Vec<f32>, String> {
    let sr = src.sample_rate as f64;
    let mut out = Vec::new();
    let mut left = cap_sec;
    for &(a, b) in iv {
        let b = b.min(a + left);
        if b <= a {
            break;
        }
        left -= b - a;
        let (mut f0, f1) = ((a.max(0.0) * sr) as u64, (b.max(0.0) * sr) as u64);
        while f0 < f1 {
            let n = (f1 - f0).min(audio::MAX_READ_SEC * sr as u64);
            let x = src.read(f0, n)?;
            if x.is_empty() {
                break;
            }
            f0 += x.len() as u64;
            out.extend(x);
        }
    }
    Ok(out)
}


fn source_fingerprint(src: &Value, start: u64, end: u64, sr: u32, audio_sha: Option<String>) -> Value {
    let path = src.get("wav").or(src.get("raw")).and_then(|x| x.as_str()).unwrap_or("");
    let md = std::fs::metadata(path).ok();
    let mtime = md.as_ref().and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs_f64());
    json!({"path": path, "bytes": md.map(|m| m.len()), "mtime_unix": mtime, "range": {"start_sample": start, "end_sample": end}, "sample_rate": sr,
           "audio_sha256": audio_sha})
}

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

fn round5(v: &[f32]) -> Vec<f64> {
    v.iter().map(|x| (*x as f64 * 1e5).round() / 1e5).collect()
}

/// Scores of one voice against the host's seed voices: best first (at most 3), each with its cosine.
fn seed_scores(c: Option<&Vec<f32>>, seeds: &Seeds) -> Value {
    let Some(c) = c else { return json!([]) };
    // A non-finite score (impossible for validated seeds and finite voices) is left out rather than trusted or panicked on.
    let mut sc: Vec<(&str, f32)> = seeds.iter().map(|(k, e)| (k.as_str(), ident::cos(c, e))).filter(|x| x.1.is_finite()).collect();
    sc.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));
    json!(sc.iter().take(3).map(|(k, s)| json!({"key": k, "cosine": (*s as f64 * 1e4).round() / 1e4})).collect::<Vec<_>>())
}

/// Evidence for one model voice: its embedding (L2-normalised duration-weighted mean), how much clean speech
/// it rests on, and how it scores against the seeds.
fn voice_json(p: &StreamProc, raw: u32, ext: u32, seeds: &Seeds, speech: Option<(f64, u32)>) -> Value {
    let g = &p.ident.globals[(raw - 1) as usize];
    let c = g.centroid();
    let mut v = json!({"speaker": ext, "embedding": c.as_ref().map(|c| round5(c)), "embedding_sec": (g.emb_sec * 10.0).round() / 10.0,
        "n_embeddings": g.n_emb, "identity_confident": g.emb_sec >= p.ident.p.trust_sec, "seeds": seed_scores(c.as_ref(), seeds)});
    if let Some((sp, n)) = speech {
        v["speech_sec"] = json!((sp * 1000.0).round() / 1000.0);
        v["spans"] = json!(n);
        v["slots"] = json!(p.ident.slots_of(raw));
    }
    v
}

fn warnings_of(p: &StreamProc, models: &Models, n_ids: usize) -> Vec<Value> {
    let mut warnings = Vec::new();
    let used_slots = (0..p.ident.n_slots()).filter(|&s| p.ident.slot_used(s)).count();
    let changes = p.ident.relabels.iter().filter(|r| r.reason == "new_voice_on_slot").count();
    if used_slots >= models.k {
        warnings.push(json!({"code": "all_slots_used", "message": format!("all {} diarizer speaker slots were used; voices beyond that are separated only by voice embeddings", models.k)}));
    }
    if changes > 0 {
        warnings.push(json!({"code": "slot_reuse_detected", "count": changes, "message": "a diarizer slot started carrying a different voice; it was given another speaker id by the embedding check"}));
    }
    if n_ids > models.k {
        warnings.push(json!({"code": "more_voices_than_slots", "count": n_ids, "message": format!("{} speaker ids for a {}-slot model: identities beyond the slots come from embeddings and are less reliable", n_ids, models.k)}));
    }
    if !p.restarts.is_empty() {
        warnings.push(json!({"code": "diarizer_restarted", "count": p.restarts.len(), "at_sec": p.restarts.iter().map(|t| (t * 1000.0).round() / 1000.0).collect::<Vec<_>>(),
            "message": "the diarizer ran out of speaker slots (more voices than it can hold); it was restarted and voices were linked across restarts by embedding only, which is less reliable"}));
    }
    if !p.ident.p.enabled {
        warnings.push(json!({"code": "identity_layer_off", "message": "no embedding model loaded or identity disabled: speaker ids are the diarizer's slots; more than 8 voices cannot be separated"}));
    }
    warnings
}

/// After-call result arrays: applies the after-call merge pass, renumbers ids 1..N by first appearance and
/// returns (spans, voices, warnings, merges, internal->external id map).
fn finish_aftercall(p: &mut StreamProc, models: &Models, seeds: &Seeds) -> (Vec<Value>, Vec<Value>, Vec<Value>, Vec<Value>, HashMap<u32, u32>) {
    let (co, speech) = p.coactivity();
    let merges = p.ident.merge_pass(&co, &speech, &|_, _| false);
    let mut spans = p.all_spans();
    let mut map: HashMap<u32, u32> = HashMap::new();
    for s in &spans {
        let n = map.len() as u32 + 1;
        map.entry(s.speaker).or_insert(n);
    }
    for s in spans.iter_mut() {
        s.speaker = map[&s.speaker];
    }
    let mut per: BTreeMap<u32, (f64, u32)> = BTreeMap::new();
    for s in &spans {
        let e = per.entry(s.speaker).or_insert((0.0, 0));
        e.0 += s.end - s.start;
        e.1 += 1;
    }
    let inv: HashMap<u32, u32> = map.iter().map(|(a, b)| (*b, *a)).collect();
    let voices: Vec<Value> = per.iter().map(|(id, sp)| voice_json(p, inv[id], *id, seeds, Some(*sp))).collect();
    let warnings = warnings_of(p, models, per.len());
    // A merged-away cluster has no number of its own in the result: report what it was merged into and how close.
    let merges: Vec<Value> = merges.iter().map(|(_, b, s)| json!({"into": map.get(&p.ident.resolve(*b)), "cosine": (*s as f64 * 1e4).round() / 1e4, "reason": "same_voice_after_call"})).collect();
    (spans.iter().map(|s| json!(s)).collect(), voices, warnings, merges, map)
}

// ---------------------------------------------------------------- jobs (after-call analysis, bulk embedding)

struct Job {
    req: Value,
    entry: Arc<JobEntry>,
}

fn wait_paused(shared: &Shared, cancelled: &dyn Fn() -> bool) {
    while shared.paused.load(Ordering::SeqCst) && !cancelled() {
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn run_analyze(job: &Job, models: Arc<Models>, out: &Out, shared: &Arc<Shared>) {
    let req = &job.req;
    let g = &job.entry.gen;
    let id = req.get("id").cloned().unwrap_or(Value::Null);
    let name = req.get("job").and_then(|x| x.as_str()).unwrap_or("").to_string();
    let fail = |code: &str, msg: String| {
        out.terminal(g, json!({"event": "error", "code": code, "message": msg, "fatal": false, "id": id, "job": name}));
    };
    let cancelled = || job.entry.cancel.load(Ordering::SeqCst) || shared.exiting.load(Ordering::SeqCst);
    let diar = match &models.after {
        Some(d) => d,
        None => return fail("not_loaded", "after-call diarizer not loaded (load with after_call: true)".into()),
    };
    let src_v = req.get("source").cloned().unwrap_or(Value::Null);
    let mut src = match AudioSource::open(&src_v) {
        Ok(s) => s,
        Err(e) => return fail("bad_audio", e),
    };
    let mut src2 = match AudioSource::open(&src_v) {
        Ok(s) => s,
        Err(e) => return fail("bad_audio", e),
    };
    let sr = src.sample_rate;
    let range = req.get("range").filter(|x| !x.is_null());
    let geti = |k: &str| -> Result<Option<u64>, String> {
        match range.and_then(|r| r.get(k)) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => v.as_u64().map(Some).ok_or(format!("range.{k} must be a non-negative integer, got {v}")),
        }
    };
    let (start, end) = match (geti("start_sample"), geti("end_sample")) {
        (Ok(a), Ok(b)) => (a.unwrap_or(0), b.unwrap_or(src.frames).min(src.frames)),
        (Err(e), _) | (_, Err(e)) => return fail("bad_request", e),
    };
    if end <= start {
        return fail("bad_request", format!("empty range {start}..{end} (file has {} frames)", src.frames));
    }
    let opts = req.get("options").cloned().unwrap_or(json!({}));
    let parsed = (|| -> Result<_, String> {
        let sp = parse_seg(opts.get("segmentation"), SEG_DEFAULT)?;
        let ip = parse_id(opts.get("identity"), models.emb.is_some(), models.emb_sha.as_deref())?;
        let ap = parse_attr(opts.get("attribution"))?;
        let pe = num(&opts, "progress_interval_sec", 0.0, 3600.0)?.unwrap_or(1.0);
        let retain = boolean(&opts, "retain")?.unwrap_or(true);
        let seeds = parse_seeds(opts.get("seeds"), &models)?;
        Ok((sp, ip, ap, pe, retain, seeds))
    })();
    let (sp, ip, ap, progress_every, retain, seeds) = match parsed {
        Ok(x) => x,
        Err(e) => return fail("bad_request", e),
    };
    let probs_out = opts.get("probs_out").and_then(|x| x.as_str()).map(|s| s.to_string());
    let probs_in = opts.get("probs_in").and_then(|x| x.as_str()).map(|s| s.to_string());
    let offset = start as f64 / sr as f64;
    let total_sec = (end - start) as f64 / sr as f64;
    let mut stream = match diar.open_stream() {
        Ok(s) => s,
        Err(e) => return fail("runtime", e),
    };
    let mut proc_ = StreamProc::new(models.k, models.spf, offset, sp, ip, ap);
    if let Err(e) = parse_overflow(opts.get("identity"), &mut proc_.ov) {
        return fail("bad_request", e);
    }
    let settings = settings_json(&sp, &ip, &ap, &proc_.ov, seeds.len());
    let emb = models.emb.as_ref();
    let mut embed = |iv: &[(f64, f64)]| -> Option<engine::Embedded> {
        let e = emb?;
        let shifted: Vec<(f64, f64)> = iv.iter().map(|(a, b)| (a + offset, b + offset)).collect();
        let audio = read_intervals(&mut src2, &shifted, 60.0).ok()?;
        let g = e.lock().unwrap();
        // The recording is whole: every requested interval is there.
        Some(engine::Embedded { vec: embed_long(&g, &audio, sr)?, used: iv.to_vec() })
    };
    let t0 = Instant::now();
    let mut last_prog = Instant::now();
    let model_info = models.info(&diar.preset);
    out.send_gen(g, json!({"event": "started", "job": name, "id": id, "generation": g.id, "total_sec": total_sec, "sample_rate": sr}));
    let cancel_ev = |done: f64| json!({"event": "cancelled", "job": name, "id": id, "done_sec": done, "reason": if shared.exiting.load(Ordering::SeqCst) {"worker_exit"} else {"requested"}});
    let mut hasher = Sha256::new();
    if let Some(pin) = &probs_in {
        let md = std::fs::metadata(pin);
        if md.as_ref().map(|m| !m.is_file() || m.len() > (8u64 << 30)).unwrap_or(true) {
            return fail("io", format!("probs_in {pin}: not a regular file (or larger than 8 GB)"));
        }
        let bytes = match std::fs::read(pin) {
            Ok(b) => b,
            Err(e) => return fail("io", format!("probs_in {pin}: {e}")),
        };
        let all = audio::f32le_to_f32(&bytes);
        drop(bytes);
        for ch in all.chunks(200 * models.k) {
            wait_paused(shared, &cancelled);
            if cancelled() {
                out.terminal(g, cancel_ev(0.0));
                return;
            }
            proc_.ingest(ch, &mut embed);
        }
        proc_.ov.enabled = false; // a replay cannot re-run the diarizer
    }
    let piece = (sr as u64) * 2;
    let mut pos = if probs_in.is_some() { end } else { start };
    let mut skip = 0usize;
    let k = models.k;
    while pos < end {
        // jobs_pause: wait between pieces (a piece is ~10-40 ms of GPU work), so dictation gets the GPU.
        wait_paused(shared, &cancelled);
        if cancelled() {
            out.terminal(g, cancel_ev((pos - start) as f64 / sr as f64));
            return;
        }
        let n = piece.min(end - pos);
        let samples = match src.read(pos, n) {
            Ok(s) => s,
            Err(e) => return fail("io", e),
        };
        if samples.is_empty() {
            break;
        }
        samples.iter().for_each(|x| hasher.update(x.to_le_bytes()));
        if let Err(e) = stream.push(&samples, sr as i32) {
            return fail("runtime", e);
        }
        pos += samples.len() as u64;
        match stream.take_new_frames() {
            Ok(fr) => {
                proc_.ingest(&drop_skip(fr, &mut skip, k), &mut embed);
            }
            Err(e) => return fail("runtime", e),
        }
        if proc_.overflow_due() {
            // More voices than slots: open a fresh diarizer stream first (so a failure leaves the old one
            // running), then close the epoch and warm the new stream on the previous audio (frames discarded).
            let mut ns = match diar.open_stream() {
                Ok(s) => s,
                Err(e) => {
                    proc_.ov.enabled = false;
                    out.send_gen(g, json!({"event": "warning", "code": "restart_failed", "job": name, "generation": g.id, "message": format!("could not open a fresh diarizer stream ({e}); continuing without restarts")}));
                    continue;
                }
            };
            proc_.restart(&mut embed);
            let f = proc_.frontier();
            let warm0 = (f - proc_.ov.warmup_sec).max(0.0);
            skip = ((f - warm0) / models.spf).round() as usize;
            let mut q = start + (warm0 * sr as f64).round() as u64;
            while q < pos {
                wait_paused(shared, &cancelled);
                if cancelled() {
                    out.terminal(g, cancel_ev((pos - start) as f64 / sr as f64));
                    return;
                }
                let n = piece.min(pos - q);
                let x = match src.read(q, n) {
                    Ok(x) => x,
                    Err(e) => return fail("io", e),
                };
                if let Err(e) = ns.push(&x, sr as i32) {
                    return fail("runtime", e);
                }
                q += n;
                match ns.take_new_frames() {
                    Ok(fr) => {
                        proc_.ingest(&drop_skip(fr, &mut skip, k), &mut embed);
                    }
                    Err(e) => return fail("runtime", e),
                }
            }
            stream = ns;
            out.send_gen(g, json!({"event": "progress", "job": name, "generation": g.id, "done_sec": ((pos - start) as f64 / sr as f64 * 100.0).round() / 100.0, "total_sec": total_sec, "note": "diarizer restarted (more voices than slots)", "restart_at": (f + offset)}));
        }
        if last_prog.elapsed().as_secs_f64() >= progress_every {
            last_prog = Instant::now();
            out.send_gen(g, json!({"event": "progress", "job": name, "generation": g.id, "done_sec": ((pos - start) as f64 / sr as f64 * 100.0).round() / 100.0, "total_sec": total_sec}));
        }
    }
    if cancelled() {
        out.terminal(g, cancel_ev(total_sec));
        return;
    }
    if probs_in.is_none() {
        if let Err(e) = stream.finish() {
            return fail("runtime", e);
        }
        match stream.take_new_frames() {
            Ok(fr) => {
                proc_.ingest(&drop_skip(fr, &mut skip, k), &mut embed);
            }
            Err(e) => return fail("runtime", e),
        }
    }
    proc_.finish(&mut embed);
    proc_.audio_end = Some(total_sec);
    let _ = &embed; // closure borrows end here
    if cancelled() {
        out.terminal(g, cancel_ev(total_sec));
        return;
    }
    if let Some(path) = probs_out {
        let mut b = Vec::with_capacity(proc_.probs.len() * 4);
        proc_.probs.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
        if let Err(e) = std::fs::write(&path, b) {
            out.send_gen(g, json!({"event": "warning", "code": "io", "job": name, "generation": g.id, "message": format!("probs_out {path}: {e}")}));
        }
    }
    let (spans, voices, warnings, merges, ext) = finish_aftercall(&mut proc_, &models, &seeds);
    let wall = t0.elapsed().as_secs_f64();
    let stats = json!({"embeddings": proc_.ident.embeddings_computed, "embedded_audio_sec": (proc_.ident.embed_audio_sec * 10.0).round() / 10.0,
        "epochs": proc_.epochs_out().iter().map(|(t, b)| json!({"start": t, "slot_base": b})).collect::<Vec<_>>(),
        "merges": merges, "wall_sec": (wall * 1000.0).round() / 1000.0, "audio_sec": total_sec,
        "speed_x_realtime": ((total_sec / wall.max(1e-6)) * 10.0).round() / 10.0, "frames": proc_.probs.len() / models.k, "resources": rusage()});
    let audio_sha = if probs_in.is_none() { Some(hex(&hasher.finalize())) } else { None };
    let mut retained = false;
    if retain {
        let mut d = shared.done.lock().unwrap();
        let key = format!("job:{name}");
        if d.contains_key(&key) || d.len() < MAX_RETAINED {
            d.insert(key, Arc::new(Mutex::new(Retained { proc_, gen: g.id.clone(), ext })));
            retained = true;
        }
    }
    let mut warnings = warnings;
    if retain && !retained {
        warnings.push(json!({"code": "retain_limit", "message": format!("at most {MAX_RETAINED} analyses are retained; release some to attribute against this one")}));
    }
    out.terminal(g, json!({"event": "result", "job": name, "id": id, "complete": true, "retained": retained,
        "spans": spans, "voices": voices, "warnings": warnings, "stats": stats,
        "model": model_info, "settings": settings, "source": source_fingerprint(&src_v, start, end, sr, audio_sha),
        "frame_sec": (models.spf * 1e6).round() / 1e6, "num_slots": models.k}));
}

/// Embedding job: the embedding of any time ranges of a recording, in <= 20 s pieces, cancellable and paused
/// like an analysis.
fn run_embed_job(job: &Job, models: Arc<Models>, out: &Out, shared: &Arc<Shared>) {
    let req = &job.req;
    let g = &job.entry.gen;
    let id = req.get("id").cloned().unwrap_or(Value::Null);
    let name = req.get("job").and_then(|x| x.as_str()).unwrap_or("").to_string();
    let fail = |code: &str, msg: String| {
        out.terminal(g, json!({"event": "error", "code": code, "message": msg, "fatal": false, "id": id, "job": name}));
    };
    let cancelled = || job.entry.cancel.load(Ordering::SeqCst) || shared.exiting.load(Ordering::SeqCst);
    let Some(emb) = models.emb.as_ref() else { return fail("not_loaded", "no embedder loaded".into()) };
    let iv = match parse_ranges(req.get("spans"), "spans", MAX_EMBED_SPANS) {
        Ok(r) => r,
        Err(e) => return fail("bad_request", e),
    };
    let pool = boolean(req, "pool").ok().flatten().unwrap_or(false);
    let mut s = match AudioSource::open(req.get("source").unwrap_or(&Value::Null)) {
        Ok(s) => s,
        Err(e) => return fail("bad_audio", e),
    };
    let sr = s.sample_rate;
    let total: f64 = iv.iter().map(|(a, b)| b - a).sum();
    out.send_gen(g, json!({"event": "started", "job": name, "id": id, "generation": g.id, "total_sec": total}));
    let mut vecs: Vec<Option<Vec<f32>>> = Vec::new();
    let mut weights = Vec::new();
    let mut done = 0.0;
    let mut last_prog = Instant::now();
    for &(a, b) in &iv {
        let mut acc: Vec<f32> = Vec::new();
        let mut w = 0f32;
        let mut t = a;
        while t < b {
            wait_paused(shared, &cancelled);
            if cancelled() {
                out.terminal(g, json!({"event": "cancelled", "job": name, "id": id, "done_sec": done, "reason": if shared.exiting.load(Ordering::SeqCst) {"worker_exit"} else {"requested"}}));
                return;
            }
            let e_ = (t + EMB_PIECE_SEC).min(b);
            let audio = match read_intervals(&mut s, &[(t, e_)], EMB_PIECE_SEC) {
                Ok(x) => x,
                Err(e) => return fail("io", e),
            };
            if (b - a) <= EMB_PIECE_SEC || audio.len() >= sr as usize {
                if let Some(v) = emb.lock().unwrap().embed(&audio, sr as i32) {
                    let wt = audio.len() as f32 / sr as f32;
                    if acc.is_empty() {
                        acc = vec![0.0; v.len()];
                    }
                    acc.iter_mut().zip(&v).for_each(|(x, y)| *x += y * wt);
                    w += wt;
                }
            }
            done += e_ - t;
            t = e_;
            if last_prog.elapsed().as_secs_f64() >= 1.0 {
                last_prog = Instant::now();
                out.send_gen(g, json!({"event": "progress", "job": name, "generation": g.id, "done_sec": (done * 100.0).round() / 100.0, "total_sec": total}));
            }
        }
        let n = acc.iter().map(|x| x * x).sum::<f32>().sqrt();
        vecs.push(if n > 0.0 { Some(acc.iter().map(|x| x / n).collect()) } else { None });
        weights.push(w);
    }
    let body = embeddings_body(&models, vecs, weights, pool);
    let mut ev = json!({"event": "embeddings", "job": name, "id": id});
    for (k, v) in body.as_object().unwrap() {
        ev[k] = v.clone();
    }
    out.terminal(g, ev);
}

fn embeddings_body(models: &Models, vecs: Vec<Option<Vec<f32>>>, weights: Vec<f32>, pool: bool) -> Value {
    if pool {
        // duration-weighted mean of per-span embeddings (each span itself in pieces of <= 20 s)
        let mut acc: Vec<f32> = Vec::new();
        for (v_, w) in vecs.iter().zip(&weights) {
            if let Some(x) = v_ {
                if acc.is_empty() {
                    acc = vec![0.0; x.len()];
                }
                acc.iter_mut().zip(x).for_each(|(a, y)| *a += y * w);
            }
        }
        let n = acc.iter().map(|x| x * x).sum::<f32>().sqrt();
        let pooled = if n > 0.0 { Some(round5(&acc.iter().map(|x| x / n).collect::<Vec<f32>>())) } else { None };
        json!({"dim": models.emb_dim, "model_sha256": models.emb_sha, "pooled": true, "seconds": weights.iter().sum::<f32>(), "vectors": [pooled]})
    } else {
        let vs: Vec<Value> = vecs.into_iter().map(|x| json!(x.map(|v| round5(&v)))).collect();
        json!({"dim": models.emb_dim, "model_sha256": models.emb_sha, "pooled": false, "seconds": weights, "vectors": vs})
    }
}


#[derive(Default)]
struct LoadMeter {
    win: VecDeque<(Instant, f64)>,
    last_warn: Option<Instant>,
}
impl LoadMeter {
    fn add(&mut self, secs: f64) -> f64 {
        let now = Instant::now();
        self.win.push_back((now, secs));
        while self.win.front().map_or(false, |(t, _)| now.duration_since(*t).as_secs_f64() > 10.0) {
            self.win.pop_front();
        }
        let span = self.win.front().map(|(t, _)| now.duration_since(*t).as_secs_f64()).unwrap_or(0.0).max(1.0);
        self.win.iter().map(|x| x.1).sum::<f64>() / span
    }
}


// ---------------------------------------------------------------- live tracks

struct Live {
    gen: Arc<Gen>,
    stream: ffi::DiarStream,
    /// Frames of a restarted diarizer stream still to discard (warm-up).
    skip: usize,
    /// Diarizer frames not yet processed. They are processed in blocks of exactly `block` frames, whatever the
    /// size of the audio pieces the host sends, so identities and spans do not depend on piece size.
    pending: Vec<f32>,
    block: usize,
    proc_: StreamProc,
    sr: u32,
    fmt_f32: bool,
    /// Audio from (frontier - RING_SEC) on: evicted only behind the frontier, never before it was analysed.
    ring: VecDeque<f32>,
    ring_base: u64,
    received: u64,
    arrivals: VecDeque<(u64, Instant)>,
    lag_samples: Vec<f64>,
    compute: Duration,
    /// Set when the diarizer failed mid-call: the track accepts no more audio; close returns complete:false.
    failed: Option<String>,
    preset: String,
    seeds: Seeds,
    /// Per voice id: number of embeddings behind the evidence last sent.
    voices_sent: HashMap<u32, u32>,
    merges_sent: usize,
    hasher: Sha256,
    settings: Value,
}

/// The intervals (stream clock) lying wholly inside a live ring, and their audio. Intervals not fully inside it
/// (audio that has been evicted, or not yet received) are left out: they are not in the returned list either.
fn ring_audio(ring: &VecDeque<f32>, base: u64, sr: u32, iv: &[(f64, f64)]) -> (Vec<(f64, f64)>, Vec<f32>) {
    let (mut used, mut v) = (Vec::new(), Vec::new());
    for &(a, b) in iv {
        let f0 = (a.max(0.0) * sr as f64) as u64;
        let f1 = (b.max(0.0) * sr as f64) as u64;
        if f0 < base || f1 > base + ring.len() as u64 || f1 <= f0 {
            continue;
        }
        v.extend(ring.range((f0 - base) as usize..(f1 - base) as usize));
        used.push((a, b));
    }
    (used, v)
}

/// Whether what is left of a live embedding request (`used`, the part still in the ring) is worth embedding: something
/// is left, and if part of the request is gone, at least `min_sec` of it is left.
fn worth_embedding(used: &[(f64, f64)], requested: &[(f64, f64)], min_sec: f64) -> bool {
    !used.is_empty() && (used.len() == requested.len() || used.iter().map(|(a, b)| b - a).sum::<f64>() >= min_sec)
}

fn fetch_ring(ring: &VecDeque<f32>, base: u64, sr: u32, iv: &[(f64, f64)]) -> Vec<f32> {
    ring_audio(ring, base, sr, iv).1
}

/// The identity layer's embedding request on a live track: embeds the part of `iv` that is still in the ring and says
/// which part that was, so only embedded audio is weighed and counted. When part of the request has left the ring (a
/// voice's pending speech across more than two minutes of silence) and what is left is shorter than `min_sec` (the
/// shortest speech the identity layer embeds), nothing is embedded at all: no evidence is better than evidence from a
/// sliver. (0.1.2; 0.1.1 embedded the sliver and weighed it by the requested length.)
fn ring_embed(e: &Mutex<Embedder>, ring: &VecDeque<f32>, base: u64, sr: u32, min_sec: f64, iv: &[(f64, f64)]) -> Option<engine::Embedded> {
    let (used, audio) = ring_audio(ring, base, sr, iv);
    if !worth_embedding(&used, iv, min_sec) {
        return None;
    }
    let vec = e.lock().unwrap().embed(&audio, sr as i32)?;
    Some(engine::Embedded { vec, used })
}

/// Process every complete block of pending frames (and, when finishing, the rest): identity, diarizer restart,
/// then one `live_update` per block. Err = the track failed (restart warm-up).
fn live_process(lt: &mut Live, models: &Models, out: &Out, track: &str, finishing: bool) -> Result<(), String> {
    let k = models.k;
    loop {
        let need = lt.block * k;
        if lt.pending.len() < need && !(finishing && !lt.pending.is_empty()) {
            return Ok(());
        }
        let n = need.min(lt.pending.len());
        let blk: Vec<f32> = lt.pending.drain(..n).collect();
        let tc = Instant::now();
        let emb = models.emb.as_ref();
        let (ring, base, sr) = (&lt.ring, lt.ring_base, lt.sr);
        let min_sec = lt.proc_.ident.p.emb_min_sec;
        let mut embed = |iv: &[(f64, f64)]| -> Option<engine::Embedded> { ring_embed(emb?, ring, base, sr, min_sec, iv) };
        lt.proc_.ingest(&blk, &mut embed);
        let mut restarted = None;
        let mut fail_msg = None;
        if !finishing && lt.proc_.overflow_due() {
            if let Some(lm) = models.live.as_ref() {
                match lm.open_stream() {
                    Ok(mut ns) => {
                        // The old epoch's open turns are flushed to final segments here; the diff below sends them.
                        lt.proc_.restart(&mut embed);
                        let f = lt.proc_.frontier();
                        let warm0 = (f - lt.proc_.ov.warmup_sec).max(base as f64 / sr as f64);
                        let audio = fetch_ring(ring, base, sr, &[(warm0, (base + ring.len() as u64) as f64 / sr as f64)]);
                        let mut skip = ((f - warm0) / models.spf).round() as usize;
                        match ns.push(&audio, sr as i32).and_then(|_| ns.take_new_frames()) {
                            Ok(fr) => {
                                let fr = drop_skip(fr, &mut skip, k);
                                restarted = Some((ns, skip, fr, f));
                            }
                            Err(e) => fail_msg = Some(format!("diarizer restart warm-up failed: {e}")),
                        }
                    }
                    Err(e) => {
                        lt.proc_.ov.enabled = false;
                        out.send(json!({"event": "warning", "code": "restart_failed", "track": track, "generation": lt.gen.id, "message": format!("could not open a fresh diarizer stream ({e}); continuing without restarts")}));
                    }
                }
            }
        }
        let _ = &embed; // closure borrows end here
        if let Some((ns, skip, fr, f)) = restarted {
            // Frames the old stream produced past the restart point are discarded; the new stream's take over.
            lt.stream = ns;
            lt.skip = skip;
            lt.pending = fr;
            out.send(json!({"event": "warning", "code": "diarizer_restarted", "track": track, "generation": lt.gen.id, "at_sec": ((f + lt.proc_.offset) * 1000.0).round() / 1000.0,
                "message": "more voices than diarizer slots: restarted; new voices get new ids, returning voices are matched by embedding (merges/updates follow)"}));
        }
        emit_update(lt, out, track, tc);
        // Keep RING_SEC of audio behind the frontier (eviction depends only on analysed audio, never on piece size).
        let keep_from = ((lt.proc_.frontier() - RING_SEC).max(0.0) * lt.sr as f64) as u64;
        if keep_from > lt.ring_base {
            let d = ((keep_from - lt.ring_base) as usize).min(lt.ring.len());
            lt.ring.drain(..d);
            lt.ring_base += d as u64;
        }
        if let Some(m) = fail_msg {
            return Err(m);
        }
    }
}

fn emit_update(lt: &mut Live, out: &Out, track: &str, tc: Instant) {
    let d = lt.proc_.diff();
    // merges: a fresh id found to be an earlier voice (its first embedding). Its spans were provisional and
    // are re-sent above with the earlier id.
    let mut merges = Vec::new();
    let rl = &lt.proc_.ident.relabels;
    for r in &rl[lt.merges_sent.min(rl.len())..] {
        if lt.proc_.ident.globals[(r.old_speaker - 1) as usize].merged_into.is_some() {
            merges.push(json!({"from": r.old_speaker, "into": lt.proc_.ident.resolve(r.new_speaker), "reason": r.reason}));
        }
    }
    lt.merges_sent = rl.len();
    // voice evidence that changed (a new embedding was added)
    let mut voices = Vec::new();
    for g in &lt.proc_.ident.globals {
        if g.merged_into.is_some() || g.n_emb == 0 {
            continue;
        }
        if lt.voices_sent.get(&g.id) != Some(&g.n_emb) {
            lt.voices_sent.insert(g.id, g.n_emb);
            voices.push(voice_json(&lt.proc_, g.id, g.id, &lt.seeds, None));
        }
    }
    let frontier = lt.proc_.frontier();
    let fsamp = (frontier * lt.sr as f64) as u64;
    let mut lag = None;
    while let Some(&(n, t)) = lt.arrivals.front() {
        if n <= fsamp {
            lt.arrivals.pop_front();
            lag = Some(t);
        } else {
            if lag.is_none() {
                lag = Some(t);
            }
            break;
        }
    }
    let now = Instant::now();
    lt.lag_samples.push(lag.map(|t| now.duration_since(t).as_secs_f64()).unwrap_or(0.0));
    lt.compute += tc.elapsed();
    let off = lt.proc_.offset;
    let r3 = |x: f64| (x * 1000.0).round() / 1000.0;
    out.send(json!({"event": "live_update", "track": track, "generation": lt.gen.id, "frontier": r3(frontier + off), "settled_until": r3(d.settled_until + off),
        "received": r3(lt.received as f64 / lt.sr as f64 + off), "accepted_samples": lt.received,
        "spans": d.upserts, "remove": d.retract, "merges": merges, "voices": voices, "compute_ms": (tc.elapsed().as_secs_f64() * 1e4).round() / 10.0}));
}


// ---------------------------------------------------------------- main loop

fn main() {
    let proto_fd = unsafe { ffi::dup(1) };
    if proto_fd < 0 || unsafe { ffi::dup2(2, 1) } < 0 {
        eprintln!("hexspk-worker: cannot set up the protocol descriptor");
        std::process::exit(2);
    }
    let proto = unsafe { std::fs::File::from_raw_fd(proto_fd) };
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--version") {
        let mut p = proto;
        let _ = writeln!(p, "hexspk-worker {} protocol {} nemo-speech {}", env!("CARGO_PKG_VERSION"), PROTOCOL, ffi::nemo_version());
        return;
    }
    let exiting = Arc::new(AtomicBool::new(false));
    let outq: Arc<BQueue<String>> = Arc::new(BQueue::new(OUT_BUDGET));
    let writer = spawn_writer(proto, outq.clone());
    let out = Out { q: outq.clone(), seq: Arc::new(Mutex::new(0)), exiting: exiting.clone() };
    let shared = Arc::new(Shared { models: Mutex::new(None), jobs: Mutex::new(HashMap::new()), done: Mutex::new(HashMap::new()), jobs_pending: AtomicUsize::new(0), exiting: exiting.clone(), aborting: Mutex::new(HashMap::new()), paused: AtomicBool::new(false) });
    let inq: Arc<BQueue<Msg>> = Arc::new(BQueue::new(IN_BUDGET));

    // Reader: incremental, size-limited framing; acts on cancel / live_abort / pause / shutdown / EOF at once.
    {
        let shared = shared.clone();
        let inq = inq.clone();
        let out = out.clone();
        std::thread::spawn(move || {
            let stdin = std::io::stdin();
            let mut lock = stdin.lock();
            let mut buf = vec![0u8; 1 << 16];
            let mut line: Vec<u8> = Vec::new();
            let mut skipping: Option<usize> = None;
            let handle = |l: &[u8]| -> bool {
                let s = String::from_utf8_lossy(l);
                let s = s.trim();
                if s.is_empty() {
                    return true;
                }
                let msg = match serde_json::from_str::<Value>(s) {
                    Ok(v) if v.is_object() => {
                        let op = v.get("op").and_then(|x| x.as_str()).unwrap_or("");
                        let mut reg = false;
                        // The reader acts at once, so it must act only on a request the main thread will also
                        // accept: a rejected control (unknown field) has no effect at all, it just gets its error.
                        let valid = op_fields(op).map_or(true, |f| allow(&v, op, f).is_ok());
                        match op {
                            "cancel" if valid => {
                                if let Some(j) = v.get("job").and_then(|x| x.as_str()) {
                                    if let Some(f) = shared.jobs.lock().unwrap().get(j) {
                                        f.cancel.store(true, Ordering::SeqCst);
                                    }
                                }
                            }
                            "analyze" | "embed" if valid => {
                                if let Some(j) = v.get("job").and_then(|x| x.as_str()).filter(|j| !j.is_empty() && j.len() <= 256) {
                                    let mut c = shared.jobs.lock().unwrap();
                                    if !c.contains_key(j) && c.len() < MAX_JOBS {
                                        c.insert(j.to_string(), Arc::new(JobEntry { cancel: AtomicBool::new(false), gen: new_gen(), admitted: AtomicBool::new(false) }));
                                        reg = true;
                                    }
                                }
                            }
                            "live_abort" if valid => {
                                // Only a name the main thread will look up too (it ignores empty and over-long names).
                                if let Some(t) = track_name(&v) {
                                    *shared.aborting.lock().unwrap().entry(t).or_insert(0) += 1;
                                }
                            }
                            "jobs_pause" | "jobs_resume" if valid => {
                                // A flag, acted on and acknowledged here: never waits behind other requests.
                                let p = op == "jobs_pause";
                                shared.paused.store(p, Ordering::SeqCst);
                                let ok = out.send_from_reader(json!({"event": if p {"jobs_paused"} else {"jobs_resumed"}, "id": v.get("id"), "paused": p}));
                                return ok || !ffi::stdin_hung_up();
                            }
                            "shutdown" if valid => {
                                let d = v.get("deadline_sec").and_then(|x| x.as_f64()).filter(|x| x.is_finite()).unwrap_or(10.0).clamp(0.5, 120.0);
                                watchdog((d * 1000.0) as u64, "shutdown requested");
                            }
                            _ => {}
                        }
                        Msg::Req(v, reg)
                    }
                    Ok(_) => Msg::Bad("bad_request", "message must be a JSON object".into()),
                    Err(e) => Msg::Bad("bad_request", format!("invalid JSON: {e}")),
                };
                // Blocks while the request queue is full (the host's own write then blocks in the pipe). While
                // blocked, watch for the host closing stdin: that is EOF even if unread requests remain.
                let mut item = msg;
                loop {
                    match inq.push(item, l.len() + 256, Some(Instant::now() + Duration::from_millis(200))) {
                        Ok(()) => return true,
                        Err(back) => {
                            if ffi::stdin_hung_up() {
                                return false;
                            }
                            item = back;
                        }
                    }
                }
            };
            'outer: loop {
                let n = match lock.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => n,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                };
                let mut s0 = 0;
                for i in 0..n {
                    if buf[i] != b'\n' {
                        continue;
                    }
                    match skipping.take() {
                        Some(sk) => {
                            let total = sk + (i - s0);
                            if inq.push(Msg::Bad("request_too_large", format!("request line of {total} bytes exceeds the {MAX_LINE}-byte limit; skipped")), 256, Some(Instant::now() + Duration::from_secs(5))).is_err() && ffi::stdin_hung_up() {
                                break 'outer;
                            }
                        }
                        None => {
                            line.extend_from_slice(&buf[s0..i]);
                            if !handle(&line) {
                                break 'outer;
                            }
                        }
                    }
                    line.clear();
                    s0 = i + 1;
                }
                match skipping.as_mut() {
                    Some(sk) => *sk += n - s0,
                    None => {
                        line.extend_from_slice(&buf[s0..n]);
                        if line.len() > MAX_LINE {
                            skipping = Some(line.len());
                            line = Vec::new();
                        }
                    }
                }
            }
            // EOF: the parent is gone (or closed our input). Stop everything now, whatever is still queued.
            shared.exiting.store(true, Ordering::SeqCst);
            watchdog(EOF_GRACE_MS, "stdin closed");
            for f in shared.jobs.lock().unwrap().values() {
                f.cancel.store(true, Ordering::SeqCst);
            }
            inq.push_force(Msg::Eof);
        });
    }

    // Job thread: jobs one at a time in arrival order.
    let (jtx, jrx): (SyncSender<Job>, Receiver<Job>) = sync_channel(MAX_JOBS);
    let (done_tx, done_rx) = sync_channel::<()>(1);
    {
        let out = out.clone();
        let shared = shared.clone();
        std::thread::spawn(move || {
            // Job work is not urgent: let dictation (user-interactive QoS in Hex) win the CPU.
            let qos = ffi::lower_thread_qos();
            eprintln!("hexspk-worker: job thread at utility QoS: {qos}");
            for job in jrx {
                let name = job.req.get("job").and_then(|x| x.as_str()).unwrap_or("").to_string();
                let op = job.req.get("op").and_then(|x| x.as_str()).unwrap_or("").to_string();
                let id = job.req.get("id").cloned().unwrap_or(Value::Null);
                let models = shared.models.lock().unwrap().clone();
                let g = job.entry.gen.clone();
                if job.entry.cancel.load(Ordering::SeqCst) || shared.exiting.load(Ordering::SeqCst) {
                    out.terminal(&g, json!({"event": "cancelled", "job": name, "id": id, "done_sec": 0.0, "reason": if shared.exiting.load(Ordering::SeqCst) {"worker_exit"} else {"requested"}}));
                } else if let Some(m) = models {
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| if op == "embed" { run_embed_job(&job, m, &out, &shared) } else { run_analyze(&job, m, &out, &shared) }));
                    if r.is_err() {
                        out.terminal(&g, json!({"event": "error", "code": "internal", "message": "job panicked", "fatal": false, "id": id, "job": name}));
                    }
                } else {
                    out.terminal(&g, json!({"event": "error", "code": "not_loaded", "message": "models were unloaded before the job started", "fatal": false, "id": id, "job": name}));
                }
                // Every path above writes the terminal; this is a guard against a path that forgot.
                out.terminal(&g, json!({"event": "error", "code": "internal", "message": "job ended without a terminal event", "fatal": false, "id": id, "job": name}));
                {
                    let mut j = shared.jobs.lock().unwrap();
                    if j.get(&name).map_or(false, |e| Arc::ptr_eq(e, &job.entry)) {
                        j.remove(&name);
                    }
                }
                shared.jobs_pending.fetch_sub(1, Ordering::SeqCst);
            }
            let _ = done_tx.send(());
        });
    }

    out.send(json!({"event": "ready", "protocol": PROTOCOL, "protocol_minor": PROTOCOL_MINOR, "worker": format!("hexspk-worker {}", env!("CARGO_PKG_VERSION")),
        "runtime": {"nemo_speech": ffi::nemo_version(), "sherpa_onnx": "2.0.3", "os": std::env::consts::OS, "arch": std::env::consts::ARCH},
        "limits": {"max_line_bytes": MAX_LINE, "input_queue_bytes": IN_BUDGET, "output_queue_bytes": OUT_BUDGET, "max_jobs": MAX_JOBS, "max_tracks": MAX_TRACKS,
                   "max_retained": MAX_RETAINED, "max_ranges": MAX_RANGES, "max_attribute_sec": MAX_ATTR_SEC, "max_embed_spans": MAX_EMBED_SPANS,
                   "max_embed_sync_sec": MAX_EMBED_SYNC_SEC, "max_embed_job_sec": MAX_EMBED_JOB_SEC, "max_seeds": MAX_SEEDS,
                   "max_live_piece_sec": MAX_LIVE_PIECE_SEC, "live_ring_sec": RING_SEC, "eof_exit_ms": EOF_GRACE_MS},
        "pid": std::process::id()}));

    let mut live: HashMap<String, Live> = HashMap::new();
    let mut meter = LoadMeter::default();
    let started = Instant::now();
    loop {
        let msg = inq.pop();
        if shared.exiting.load(Ordering::SeqCst) {
            break;
        }
        let (v, reg) = match msg {
            None | Some(Msg::Eof) => break,
            Some(Msg::Bad(code, e)) => {
                out.error(&Value::Null, code, e, json!({}));
                continue;
            }
            Some(Msg::Req(v, reg)) => (v, reg),
        };
        let id = v.get("id").cloned().unwrap_or(Value::Null);
        let op = v.get("op").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> bool {
            if let Some(fields) = op_fields(&op) {
                if let Err(e) = allow(&v, &op, fields) {
                    if reg {
                        unregister(&shared, &v);
                    }
                    out.error(&id, "bad_request", e, json!({"rejected": true}));
                    return true;
                }
            }
            match op.as_str() {
                "hello" | "ping" => out.send(json!({"event": if op == "hello" {"hello"} else {"pong"}, "id": id, "protocol": PROTOCOL, "uptime_sec": started.elapsed().as_secs_f64()})),
                "shutdown" => return false,
                "load" => handle_load(&v, &id, &out, &shared, &live),
                "analyze" => admit_job(&v, &id, reg, &out, &shared, &jtx),
                "embed" if v.get("job").is_some() => admit_job(&v, &id, reg, &out, &shared, &jtx),
                "embed" => handle_embed(&v, &id, &out, &shared, &live),
                "cancel" => {
                    let job = v.get("job").and_then(|x| x.as_str()).unwrap_or("");
                    let unknown = || out.error(&id, "unknown_job", format!("no queued or running job {job:?}"), json!({"job": job}));
                    match cancellable(&shared, job) {
                        Some(e) => {
                            e.cancel.store(true, Ordering::SeqCst);
                            // `cancelling` is itself ordered before the generation's terminal: if the job finished
                            // in the meantime there is nothing left to cancel.
                            if !out.send_gen(&e.gen, json!({"event": "cancelling", "id": id, "job": job, "generation": e.gen.id})) {
                                unknown();
                            }
                        }
                        None => unknown(),
                    }
                }
                "release" => {
                    let key = match (v.get("job").and_then(|x| x.as_str()), track_name(&v)) {
                        (Some(j), None) => format!("job:{j}"),
                        (None, Some(t)) => format!("track:{t}"),
                        _ => {
                            out.error(&id, "bad_request", "release needs job or track", json!({}));
                            return true;
                        }
                    };
                    let mut d = shared.done.lock().unwrap();
                    let want = v.get("generation").and_then(|x| x.as_str());
                    let had = match d.get(&key) {
                        Some(r) if want.map_or(true, |w| r.lock().unwrap().gen == w) => d.remove(&key).is_some(),
                        _ => false,
                    };
                    out.send(json!({"event": "released", "id": id, "job": v.get("job"), "track": v.get("track"), "existed": had}));
                }
                "live_open" => handle_live_open(&v, &id, &out, &shared, &mut live),
                "live_audio" => handle_live_audio(&v, &id, &out, &shared, &mut live, &mut meter),
                "live_close" => handle_live_close(&v, &id, &out, &shared, &mut live),
                "live_abort" => {
                    let t = track_name(&v).unwrap_or_default();
                    {
                        let mut ab = shared.aborting.lock().unwrap();
                        if let Some(c) = ab.get_mut(&t) {
                            *c = c.saturating_sub(1);
                            if *c == 0 {
                                ab.remove(&t);
                            }
                        }
                    }
                    match live.remove(&t) {
                        Some(lt) => {
                            out.terminal(&lt.gen, json!({"event": "live_aborted", "id": id, "track": t, "reason": "requested", "accepted_samples": lt.received}));
                        }
                        None => out.error(&id, "unknown_track", format!("track {t:?} is not open"), json!({"track": t})),
                    }
                }
                "attribute" => handle_attribute(&v, &id, &out, &shared, &live),
                "stats" => out.send(json!({"event": "stats", "id": id, "uptime_sec": started.elapsed().as_secs_f64(), "resources": rusage(),
                    "models_loaded": shared.models.lock().unwrap().is_some(),
                    "live_tracks": live.iter().map(|(k, l)| json!({"track": k, "generation": l.gen.id})).collect::<Vec<_>>(), "jobs_pending": shared.jobs_pending.load(Ordering::SeqCst),
                    "retained": shared.done.lock().unwrap().keys().cloned().collect::<Vec<_>>(),
                    "queues": {"input_bytes": inq.bytes(), "output_bytes": outq.bytes()}})),
                "resolve" | "live_checkpoint" => out.error(&id, "unknown_op", format!("{op:?} was removed in protocol 3: the worker holds no human decisions and no resumable state (see PROTOCOL.md section 9)"), json!({"rejected": true})),
                "" => out.error(&id, "bad_request", "message has no op", json!({})),
                other => out.error(&id, "unknown_op", format!("unknown op {other:?}"), json!({})),
            }
            true
        }));
        match r {
            Ok(true) => {}
            Ok(false) => break,
            Err(_) => out.error(&id, "internal", format!("handler for {op:?} panicked"), json!({})),
        }
    }
    // Shutdown or EOF: every admitted job and every open track gets its terminal event (unless it already has
    // one), then bye. Native resources are reclaimed by the OS (_exit skips C++ static destructors).
    let entries: Vec<Arc<JobEntry>> = shared.jobs.lock().unwrap().values().cloned().collect();
    for e in &entries {
        e.cancel.store(true, Ordering::SeqCst);
    }
    shared.exiting.store(true, Ordering::SeqCst);
    for e in &entries {
        if e.admitted.load(Ordering::SeqCst) {
            out.terminal(&e.gen, json!({"event": "cancelled", "done_sec": null, "reason": "worker_exit"}));
        }
    }
    for (t, lt) in live.iter() {
        out.terminal(&lt.gen, json!({"event": "live_aborted", "track": t, "reason": "worker_exit", "accepted_samples": lt.received}));
    }
    drop(jtx);
    let _ = done_rx.recv_timeout(Duration::from_millis(1000));
    drop(live);
    out.send(json!({"event": "bye"}));
    let drained = outq.drained(Duration::from_millis(400));
    outq.close();
    if drained {
        let _ = writer.join();
    }
    unsafe { ffi::_exit(0) }
}

/// The fields each op may carry (None: not a known op; it is answered `unknown_op` / `bad_request` by the main
/// thread). The reader and the main thread both use this, so a request is either rejected by both or accepted by both.
fn op_fields(op: &str) -> Option<&'static [&'static str]> {
    Some(match op {
        "hello" | "ping" | "stats" | "jobs_pause" | "jobs_resume" => &["op", "id"],
        "shutdown" => &["op", "id", "deadline_sec"],
        "load" => &["op", "id", "diarizer", "embedder", "device", "after_call", "live", "after_call_preset", "live_preset", "embed_threads"],
        "analyze" => &["op", "id", "job", "source", "range", "options"],
        "embed" => &["op", "id", "job", "source", "track", "generation", "spans", "pool"],
        "cancel" => &["op", "id", "job"],
        "release" | "attribute" => &["op", "id", "job", "track", "generation", "ranges"],
        "live_open" => &["op", "id", "track", "sample_rate", "format", "options"],
        "live_audio" => &["op", "id", "track", "data"],
        "live_close" | "live_abort" => &["op", "id", "track"],
        _ => return None,
    })
}

fn track_name(v: &Value) -> Option<String> {
    v.get("track").and_then(|x| x.as_str()).filter(|s| !s.is_empty() && s.len() <= 256).map(|s| s.to_string())
}

/// A job that is queued or running and has not ended: admitted, and no terminal event written yet (a finished job
/// stays in the table until its thread has cleaned up, so the terminal flag, not the table, says whether it ended).
fn cancellable(shared: &Shared, job: &str) -> Option<Arc<JobEntry>> {
    shared.jobs.lock().unwrap().get(job).cloned().filter(|e| e.admitted.load(Ordering::SeqCst) && !e.gen.terminal.load(Ordering::SeqCst))
}

fn unregister(shared: &Shared, v: &Value) {
    if let Some(j) = v.get("job").and_then(|x| x.as_str()) {
        let mut m = shared.jobs.lock().unwrap();
        if m.get(j).map_or(false, |e| !e.admitted.load(Ordering::SeqCst)) {
            m.remove(j);
        }
    }
}

/// Admission of an `analyze` or embedding job. A rejected request (error with "rejected": true) gets no
/// generation and no terminal event; an admitted one gets `queued` with its generation and, later, exactly one
/// terminal event.
fn admit_job(v: &Value, id: &Value, reg: bool, out: &Out, shared: &Arc<Shared>, jtx: &SyncSender<Job>) {
    let job = match v.get("job").and_then(|x| x.as_str()) {
        Some(j) if !j.is_empty() && j.len() <= 256 => j.to_string(),
        _ => return out.error(id, "bad_request", "a job needs a non-empty job name (at most 256 bytes)", json!({"rejected": true})),
    };
    let reject = |code: &str, msg: String| {
        unregister(shared, v);
        out.error(id, code, msg, json!({"job": job, "rejected": true}));
    };
    if !reg {
        let full = shared.jobs.lock().unwrap().len() >= MAX_JOBS;
        let msg = if full { format!("at most {MAX_JOBS} jobs may be queued or running") } else { format!("job {job:?} is already queued or running") };
        return out.error(id, if full { "busy" } else { "bad_request" }, msg, json!({"job": job, "rejected": true}));
    }
    let Some(models) = shared.models.lock().unwrap().clone() else { return reject("not_loaded", "load models first".into()) };
    // Cheap checks now, so an obviously bad request is rejected rather than admitted and failed.
    let op = v.get("op").and_then(|x| x.as_str()).unwrap_or("");
    let check = (|| -> Result<(), String> {
        if v.get("source").map_or(true, |s| !s.is_object()) {
            return Err(format!("{op} with a job needs source {{wav: path}} or {{raw: path, ...}}"));
        }
        if op == "embed" {
            if models.emb.is_none() {
                return Err("no embedder loaded".into());
            }
            let iv = parse_ranges(v.get("spans"), "spans", MAX_EMBED_SPANS)?;
            let total: f64 = iv.iter().map(|(a, b)| b - a).sum();
            if iv.is_empty() || iv.iter().any(|(a, b)| b <= a) || total > MAX_EMBED_JOB_SEC {
                return Err(format!("an embedding job needs 1..{MAX_EMBED_SPANS} non-empty spans totalling at most {MAX_EMBED_JOB_SEC} s"));
            }
            boolean(v, "pool")?;
        } else {
            let o = v.get("options").cloned().unwrap_or(json!({}));
            if !o.is_object() {
                return Err("options must be an object".into());
            }
            allow(&o, "options", &["segmentation", "identity", "attribution", "progress_interval_sec", "retain", "seeds", "probs_out", "probs_in"])?;
            parse_seg(o.get("segmentation"), SEG_DEFAULT)?;
            parse_id(o.get("identity"), models.emb.is_some(), models.emb_sha.as_deref())?;
            parse_attr(o.get("attribution"))?;
            parse_overflow(o.get("identity"), &mut engine::OverflowParams::default())?;
            num(&o, "progress_interval_sec", 0.0, 3600.0)?;
            boolean(&o, "retain")?;
            parse_seeds(o.get("seeds"), &models)?;
            if let Some(r) = v.get("range").filter(|x| !x.is_null()) {
                allow(r, "range", &["start_sample", "end_sample"])?;
            }
        }
        Ok(())
    })();
    if let Err(e) = check {
        return reject("bad_request", e);
    }
    let entry = shared.jobs.lock().unwrap().get(&job).cloned().unwrap();
    entry.admitted.store(true, Ordering::SeqCst);
    shared.jobs_pending.fetch_add(1, Ordering::SeqCst);
    match jtx.try_send(Job { req: v.clone(), entry: entry.clone() }) {
        Ok(()) => out.send(json!({"event": "queued", "id": id, "job": job, "generation": entry.gen.id})),
        Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {
            shared.jobs_pending.fetch_sub(1, Ordering::SeqCst);
            entry.admitted.store(false, Ordering::SeqCst);
            reject("busy", "job queue full".into());
        }
    }
}


fn handle_live_open(v: &Value, id: &Value, out: &Out, shared: &Arc<Shared>, live: &mut HashMap<String, Live>) {
    let Some(track) = track_name(v) else { return out.error(id, "bad_request", "live_open needs track (non-empty, at most 256 bytes)", json!({"rejected": true})) };
    let rej = |code: &str, msg: String| out.error(id, code, msg, json!({"track": track, "rejected": true}));
    if live.contains_key(&track) {
        return rej("bad_request", format!("track {track:?} already open"));
    }
    if live.len() >= MAX_TRACKS {
        return rej("busy", format!("at most {MAX_TRACKS} live tracks may be open"));
    }
    let Some(models) = shared.models.lock().unwrap().clone() else { return rej("not_loaded", "load models first".into()) };
    let Some(lm) = models.live.as_ref() else { return rej("not_loaded", "live diarizer not loaded (load with live: true)".into()) };
    let sr = match v.get("sample_rate") {
        None => 16000,
        Some(x) => match x.as_u64() {
            Some(n) if (8000..=96000).contains(&n) => n as u32,
            _ => return rej("bad_request", format!("sample_rate must be an integer 8000..96000, got {x}")),
        },
    };
    let fmt_f32 = match v.get("format").map(|x| x.as_str()) {
        None | Some(Some("s16le")) => false,
        Some(Some("f32le")) => true,
        Some(f) => return rej("bad_request", format!("format {f:?} (s16le|f32le)")),
    };
    let opts = v.get("options").cloned().unwrap_or(json!({}));
    let parsed = (|| -> Result<_, String> {
        if !opts.is_object() {
            return Err("options must be an object".into());
        }
        allow(&opts, "options", &["segmentation", "identity", "attribution", "t0_sec", "seeds"])?;
        let sp = parse_seg(opts.get("segmentation"), SEG_DEFAULT)?;
        let ip = parse_id(opts.get("identity"), models.emb.is_some(), models.emb_sha.as_deref())?;
        let ap = parse_attr(opts.get("attribution"))?;
        let t0 = num(&opts, "t0_sec", 0.0, 1e7)?.unwrap_or(0.0);
        let seeds = parse_seeds(opts.get("seeds"), &models)?;
        Ok((sp, ip, ap, t0, seeds))
    })();
    let (sp, ip, ap, t0, seeds) = match parsed {
        Ok(x) => x,
        Err(e) => return rej("bad_request", e),
    };
    let mut pr = StreamProc::new(models.k, models.spf, t0, sp, ip, ap);
    pr.live = true;
    if let Err(e) = parse_overflow(opts.get("identity"), &mut pr.ov) {
        return rej("bad_request", e);
    }
    let stream = match lm.open_stream() {
        Ok(s) => s,
        Err(e) => return rej("runtime", e),
    };
    shared.done.lock().unwrap().remove(&format!("track:{track}"));
    let gen = new_gen();
    let settings = settings_json(&sp, &ip, &ap, &pr.ov, seeds.len());
    let chunk = if lm.preset == "v3-streaming" { 1.04 } else { 1.04 };
    let block = ((chunk / models.spf).round() as usize).max(1);
    out.send(json!({"event": "live_opened", "id": id, "track": track, "generation": gen.id, "sample_rate": sr, "t0_sec": t0, "preset": lm.preset,
        "model": models.info(&lm.preset), "settings": settings,
        "delay": {"model_chunk_sec": chunk, "block_frames": block, "right_context_sec": 0.08, "finalize_extra_sec": (sp.finalize_lag() * 1000.0).round() / 1000.0,
                  "note": "frames are processed in blocks of one model chunk; speech gets a provisional speaker id in the first update that covers it; a span becomes final once nothing about it can change"}}));
    live.insert(track, Live { gen, stream, skip: 0, pending: Vec::new(), block, proc_: pr, sr, fmt_f32, ring: VecDeque::new(), ring_base: 0, received: 0, arrivals: VecDeque::new(),
        lag_samples: Vec::new(), compute: Duration::ZERO, failed: None, preset: lm.preset.clone(), seeds, voices_sent: HashMap::new(), merges_sent: 0, hasher: Sha256::new(), settings });
}

fn handle_live_audio(v: &Value, id: &Value, out: &Out, shared: &Arc<Shared>, live: &mut HashMap<String, Live>, meter: &mut LoadMeter) {
    let Some(track) = track_name(v) else { return out.error(id, "bad_request", "live_audio needs track", json!({})) };
    let aborting = || shared.aborting.lock().unwrap().get(&track).copied().unwrap_or(0) > 0;
    if aborting() {
        return; // an abort for this track is queued behind: drop the audio unprocessed
    }
    let Some(models) = shared.models.lock().unwrap().clone() else { return out.error(id, "not_loaded", "load models first", json!({})) };
    let Some(lt) = live.get_mut(&track) else { return out.error(id, "unknown_track", format!("track {track:?} is not open"), json!({"track": track})) };
    if let Some(f) = &lt.failed {
        return out.error(id, "track_failed", format!("track failed earlier ({f}); close or abort it"), json!({"track": track, "generation": lt.gen.id}));
    }
    let Some(data) = v.get("data").and_then(|x| x.as_str()) else { return out.error(id, "bad_request", "live_audio needs data (base64)", json!({"track": track})) };
    let bytes = match base64::engine::general_purpose::STANDARD.decode(data) {
        Ok(b) => b,
        Err(e) => return out.error(id, "bad_audio", format!("base64: {e}"), json!({"track": track})),
    };
    let unit = if lt.fmt_f32 { 4 } else { 2 };
    if bytes.len() % unit != 0 {
        return out.error(id, "bad_audio", format!("{} bytes is not a whole number of samples", bytes.len()), json!({"track": track}));
    }
    let samples = if lt.fmt_f32 { audio::f32le_to_f32(&bytes) } else { audio::s16le_to_f32(&bytes) };
    if samples.len() as f64 > MAX_LIVE_PIECE_SEC * lt.sr as f64 {
        return out.error(id, "bad_audio", format!("a live_audio piece may carry at most {MAX_LIVE_PIECE_SEC} s ({} samples at {} Hz), got {}", (MAX_LIVE_PIECE_SEC * lt.sr as f64) as u64, lt.sr, samples.len()), json!({"track": track}));
    }
    if samples.iter().any(|x| !x.is_finite()) {
        return out.error(id, "bad_audio", "f32le samples must be finite", json!({"track": track}));
    }
    if samples.is_empty() {
        return;
    }
    let tc = Instant::now();
    let q = ((LIVE_QUANTUM_SEC * lt.sr as f64) as usize).max(1);
    for piece in samples.chunks(q) {
        if aborting() {
            break; // abort read while this piece was being processed: stop here
        }
        lt.received += piece.len() as u64;
        lt.arrivals.push_back((lt.received, tc));
        lt.ring.extend(piece.iter());
        piece.iter().for_each(|x| lt.hasher.update(x.to_le_bytes()));
        if let Err(e) = lt.stream.push(piece, lt.sr as i32) {
            lt.failed = Some(e.clone());
            return out.error(id, "runtime", e, json!({"track": track, "generation": lt.gen.id, "track_failed": true}));
        }
        match lt.stream.take_new_frames() {
            Ok(f) => {
                let f = drop_skip(f, &mut lt.skip, models.k);
                lt.pending.extend(f);
            }
            Err(e) => {
                lt.failed = Some(e.clone());
                return out.error(id, "runtime", e, json!({"track": track, "generation": lt.gen.id, "track_failed": true}));
            }
        }
        if let Err(m) = live_process(lt, &models, out, &track, false) {
            lt.failed = Some(m.clone());
            return out.error(id, "runtime", m, json!({"track": track, "generation": lt.gen.id, "track_failed": true}));
        }
    }
    let received_sec = lt.received as f64 / lt.sr as f64;
    let frontier = lt.proc_.frontier();
    if received_sec - frontier > 5.0 {
        out.send(json!({"event": "warning", "code": "live_lagging", "track": track, "generation": lt.gen.id, "behind_sec": ((received_sec - frontier) * 100.0).round() / 100.0}));
    }
    let duty = meter.add(tc.elapsed().as_secs_f64());
    if duty > 0.9 && meter.last_warn.map_or(true, |t| t.elapsed().as_secs_f64() > 10.0) {
        meter.last_warn = Some(Instant::now());
        out.send(json!({"event": "warning", "code": "live_overloaded", "duty": (duty * 100.0).round() / 100.0,
            "message": "live processing uses more than 90% of real time across all tracks; audio is queuing and labels will fall behind (compare accepted_samples with what you sent)"}));
    }
}

/// Run `f`, which owns a generation's last act (writing its terminal event). If `f` panics, the generation still
/// gets exactly one terminal event, an `error` with `code: "internal"`, unless `f` had already written one. Returns
/// false if `f` panicked.
fn with_terminal_guard(out: &Out, g: &Gen, on_panic: Value, f: impl FnOnce()) -> bool {
    let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_ok();
    if !ok {
        out.terminal(g, on_panic);
    }
    ok
}

fn handle_live_close(v: &Value, id: &Value, out: &Out, shared: &Arc<Shared>, live: &mut HashMap<String, Live>) {
    let Some(track) = track_name(v) else { return out.error(id, "bad_request", "live_close needs track", json!({})) };
    let Some(lt) = live.remove(&track) else { return out.error(id, "unknown_track", format!("track {track:?} is not open"), json!({"track": track})) };
    // The track is out of the table from here on, so the exit path no longer sees it: its terminal must be written
    // here, even if closing it panics.
    let gen = lt.gen.clone();
    let err = json!({"event": "error", "code": "internal", "message": "closing the track panicked", "fatal": false, "id": id, "track": track});
    with_terminal_guard(out, &gen, err, || close_track(lt, &track, id, out, shared));
}

fn close_track(mut lt: Live, track: &str, id: &Value, out: &Out, shared: &Arc<Shared>) {
    let track = track.to_string();
    let models = shared.models.lock().unwrap().clone();
    let Some(models) = models else {
        // cannot happen while a track is open (load is refused then); keep the exactly-one-terminal promise
        out.terminal(&lt.gen, json!({"event": "error", "code": "not_loaded", "message": "models unloaded", "fatal": false, "id": id, "track": track}));
        return;
    };
    let mut problems: Vec<String> = Vec::new();
    if let Some(f) = &lt.failed {
        problems.push(f.clone());
    }
    if lt.failed.is_none() {
        match lt.stream.finish().and_then(|_| lt.stream.take_new_frames()) {
            Ok(f) => {
                let f = drop_skip(f, &mut lt.skip, models.k);
                lt.pending.extend(f);
            }
            Err(e) => problems.push(format!("finishing the diarizer stream failed: {e}")),
        }
        if let Err(m) = live_process(&mut lt, &models, out, &track, true) {
            problems.push(m);
        }
    }
    lt.pending.clear();
    {
        let emb = models.emb.as_ref();
        let (ring, base, sr) = (&lt.ring, lt.ring_base, lt.sr);
        let min_sec = lt.proc_.ident.p.emb_min_sec;
        let mut embed = |iv: &[(f64, f64)]| -> Option<engine::Embedded> { ring_embed(emb?, ring, base, sr, min_sec, iv) };
        lt.proc_.finish(&mut embed);
    }
    let audio_sec = lt.received as f64 / lt.sr as f64;
    lt.proc_.audio_end = Some(audio_sec.min(lt.proc_.frontier()));
    // No merge pass on a live track: spans published as final never change. Voices the after-call merge pass
    // would join are reported as evidence instead.
    let similar: Vec<Value> = {
        let mut c = lt.proc_.clone();
        let (co, speech) = c.coactivity();
        c.ident.merge_pass(&co, &speech, &|_, _| false).iter().map(|(a, b, s)| json!({"speaker": a, "similar_to": b, "cosine": (*s as f64 * 1e4).round() / 1e4})).collect()
    };
    let mut spans = lt.proc_.all_spans();
    let mut changed = Vec::new();
    for s in spans.iter_mut() {
        s.state = Some("final");
        if let Some(f) = lt.proc_.finals.get(&s.sid) {
            if f != s {
                changed.push(s.sid);
            }
        }
    }
    let present: std::collections::HashSet<u64> = spans.iter().map(|s| s.sid).collect();
    changed.extend(lt.proc_.finals.keys().filter(|s| !present.contains(s)));
    changed.sort();
    if !changed.is_empty() {
        problems.push(format!("internal: {} span(s) published as final differ at close: {:?}", changed.len(), changed));
    }
    let mut per: BTreeMap<u32, (f64, u32)> = BTreeMap::new();
    for s in &spans {
        let e = per.entry(s.speaker).or_insert((0.0, 0));
        e.0 += s.end - s.start;
        e.1 += 1;
    }
    let voices: Vec<Value> = per.iter().map(|(id, sp)| voice_json(&lt.proc_, *id, *id, &lt.seeds, Some(*sp))).collect();
    let warnings = warnings_of(&lt.proc_, &models, per.len());
    let mut lags = lt.lag_samples.clone();
    lags.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pct = |q: f64| if lags.is_empty() { 0.0 } else { lags[((lags.len() - 1) as f64 * q).round() as usize] };
    let p = &lt.proc_;
    let stats = json!({"embeddings": p.ident.embeddings_computed, "embedded_audio_sec": (p.ident.embed_audio_sec * 10.0).round() / 10.0,
        "epochs": p.epochs_out().iter().map(|(t, b)| json!({"start": t, "slot_base": b})).collect::<Vec<_>>(),
        "audio_sec": audio_sec, "compute_sec": lt.compute.as_secs_f64(), "lag_sec": {"p50": pct(0.5), "p90": pct(0.9), "max": pct(1.0), "n": lags.len()}, "resources": rusage()});
    let audio = json!({"t0_sec": p.offset, "sample_rate": lt.sr, "accepted_samples": lt.received, "sha256": hex(&lt.hasher.clone().finalize())});
    let gen = lt.gen.clone();
    let mut retained = false;
    {
        let mut d = shared.done.lock().unwrap();
        let key = format!("track:{track}");
        if d.contains_key(&key) || d.len() < MAX_RETAINED {
            retained = true;
        }
        let ev = json!({"event": "live_closed", "id": id, "track": track, "complete": problems.is_empty(), "problems": problems, "final_changed": changed,
            "retained": retained, "spans": spans, "voices": voices, "similar_voices": similar, "warnings": warnings, "stats": stats,
            "model": models.info(&lt.preset), "settings": lt.settings, "audio": audio});
        if retained {
            d.insert(key, Arc::new(Mutex::new(Retained { proc_: lt.proc_, gen: gen.id.clone(), ext: HashMap::new() })));
        }
        drop(d);
        out.terminal(&gen, ev);
    }
}

fn handle_attribute(v: &Value, id: &Value, out: &Out, shared: &Arc<Shared>, live: &HashMap<String, Live>) {
    let ranges = match parse_ranges(v.get("ranges"), "ranges", MAX_RANGES) {
        Ok(r) => r,
        Err(e) => return out.error(id, "bad_request", e, json!({})),
    };
    let total: f64 = ranges.iter().map(|(a, b)| b - a).sum();
    if total > MAX_ATTR_SEC {
        return out.error(id, "bad_request", format!("ranges total {total:.0} s; at most {MAX_ATTR_SEC} s per attribute request (split it)"), json!({}));
    }
    let want = v.get("generation").and_then(|x| x.as_str());
    let calc = |p: &StreamProc| -> Vec<Value> {
        ranges.iter().map(|&(a, b)| {
            let mut res = p.attribute(a, b);
            res["start"] = json!(a);
            res["end"] = json!(b);
            res
        }).collect()
    };
    let stale = |g: &str| want.map_or(false, |w| w != g);
    if let Some(track) = track_name(v) {
        if let Some(lt) = live.get(&track) {
            if stale(&lt.gen.id) {
                return out.error(id, "unknown_generation", format!("track {track:?} is now generation {}", lt.gen.id), json!({"track": track}));
            }
            return out.send(json!({"event": "attribution", "id": id, "track": track, "generation": lt.gen.id, "open": true,
                "settled_until": ((lt.proc_.settled_until_now() + lt.proc_.offset) * 1000.0).round() / 1000.0, "results": calc(&lt.proc_)}));
        }
        if let Some(r) = shared.done.lock().unwrap().get(&format!("track:{track}")).cloned() {
            let r = r.lock().unwrap();
            if stale(&r.gen) {
                return out.error(id, "unknown_generation", format!("track {track:?} is now generation {}", r.gen), json!({"track": track}));
            }
            return out.send(json!({"event": "attribution", "id": id, "track": track, "generation": r.gen, "open": false, "results": calc(&r.proc_)}));
        }
        return out.error(id, "unknown_track", format!("no live or closed track {track:?}"), json!({"track": track}));
    }
    if let Some(job) = v.get("job").and_then(|x| x.as_str()) {
        let p = shared.done.lock().unwrap().get(&format!("job:{job}")).cloned();
        return match p {
            Some(r) => {
                let r = r.lock().unwrap();
                if stale(&r.gen) {
                    return out.error(id, "unknown_generation", format!("job {job:?} is generation {}", r.gen), json!({"job": job}));
                }
                let mut res = json!(calc(&r.proc_));
                r.to_ext(&mut res);
                out.send(json!({"event": "attribution", "id": id, "job": job, "generation": r.gen, "results": res}))
            }
            None => out.error(id, "unknown_job", format!("no finished job {job:?} (still running, released, or retain: false)"), json!({"job": job})),
        };
    }
    out.error(id, "bad_request", "attribute needs job or track", json!({}))
}

/// Synchronous embedding: small requests only (at most MAX_EMBED_SYNC_SEC of audio); larger ones need a job.
fn handle_embed(v: &Value, id: &Value, out: &Out, shared: &Arc<Shared>, live: &HashMap<String, Live>) {
    let Some(models) = shared.models.lock().unwrap().clone() else { return out.error(id, "not_loaded", "load models first", json!({})) };
    let Some(emb) = models.emb.as_ref() else { return out.error(id, "not_loaded", "no embedder loaded", json!({})) };
    let iv = match parse_ranges(v.get("spans"), "spans", MAX_EMBED_SPANS) {
        Ok(r) => r,
        Err(e) => return out.error(id, "bad_request", e, json!({})),
    };
    let total: f64 = iv.iter().map(|(a, b)| b - a).sum();
    if iv.is_empty() || iv.iter().any(|(a, b)| b <= a) || total > MAX_EMBED_SYNC_SEC {
        return out.error(id, "bad_request", format!("embed without a job needs 1..{MAX_EMBED_SPANS} non-empty spans totalling at most {MAX_EMBED_SYNC_SEC} s (got {total:.1} s); give it a job name to embed more"), json!({}));
    }
    let pool = match boolean(v, "pool") {
        Ok(p) => p.unwrap_or(false),
        Err(e) => return out.error(id, "bad_request", e, json!({})),
    };
    let mut vecs: Vec<Option<Vec<f32>>> = Vec::new();
    let mut weights = Vec::new();
    let mut ctx = json!({});
    if let Some(track) = track_name(v) {
        let Some(lt) = live.get(&track) else { return out.error(id, "unknown_track", format!("track {track:?} is not open (embed from a closed track via its recording file)"), json!({"track": track})) };
        if v.get("generation").and_then(|x| x.as_str()).map_or(false, |w| w != lt.gen.id) {
            return out.error(id, "unknown_generation", format!("track {track:?} is now generation {}", lt.gen.id), json!({"track": track}));
        }
        let off = lt.proc_.offset;
        let lo = lt.ring_base as f64 / lt.sr as f64 + off;
        let hi = lt.received as f64 / lt.sr as f64 + off;
        for &(a, b) in &iv {
            if a < lo - 1e-6 || b > hi + 1e-6 {
                return out.error(id, "out_of_buffer", format!("span [{a:.2}, {b:.2}] is outside the live buffer [{lo:.2}, {hi:.2}]; embed from the recording file instead"), json!({"track": track}));
            }
        }
        let e = emb.lock().unwrap();
        for &(a, b) in &iv {
            let audio = fetch_ring(&lt.ring, lt.ring_base, lt.sr, &[(a - off, b - off)]);
            weights.push(audio.len() as f32 / lt.sr as f32);
            vecs.push(embed_long(&e, &audio, lt.sr));
        }
        ctx = json!({"track": track, "generation": lt.gen.id});
    } else if let Some(srcv) = v.get("source") {
        let mut s = match AudioSource::open(srcv) {
            Ok(s) => s,
            Err(e) => return out.error(id, "bad_audio", e, json!({})),
        };
        let sr = s.sample_rate;
        for &(a, b) in &iv {
            if shared.exiting.load(Ordering::SeqCst) {
                return;
            }
            let audio = match read_intervals(&mut s, &[(a, b)], MAX_EMBED_SYNC_SEC) {
                Ok(x) => x,
                Err(e) => return out.error(id, "io", e, json!({})),
            };
            weights.push(audio.len() as f32 / sr as f32);
            vecs.push(embed_long(&emb.lock().unwrap(), &audio, sr));
        }
    } else {
        return out.error(id, "bad_request", "embed needs source or track", json!({}));
    }
    let mut ev = json!({"event": "embeddings", "id": id});
    for (k, x) in embeddings_body(&models, vecs, weights, pool).as_object().unwrap() {
        ev[k] = x.clone();
    }
    for (k, x) in ctx.as_object().unwrap() {
        ev[k] = x.clone();
    }
    out.send(ev);
}


fn handle_load(v: &Value, id: &Value, out: &Out, shared: &Arc<Shared>, live: &HashMap<String, Live>) {
    if shared.jobs_pending.load(Ordering::SeqCst) > 0 || !live.is_empty() {
        return out.error(id, "busy", "cannot reload while jobs or live tracks are active (the current models stay loaded)", json!({"loaded": shared.models.lock().unwrap().is_some()}));
    }
    // Fail closed: from here on, any failure leaves nothing loaded (a host never runs on a model it did not
    // just verify). Retained analyses keep working for attribute/release, but nothing new runs until a load succeeds.
    *shared.models.lock().unwrap() = None;
    let fail = |code: &str, msg: String| out.error(id, code, msg, json!({"loaded": false}));
    let flags = (boolean(v, "after_call"), boolean(v, "live"));
    let (want_after, want_live) = match flags {
        (Ok(a), Ok(l)) => (a.unwrap_or(true), l.unwrap_or(true)),
        (Err(e), _) | (_, Err(e)) => return fail("bad_request", e),
    };
    let has_emb = v.get("embedder").map_or(false, |e| !e.is_null());
    // Embedder-only load (0.1.3): after_call and live both false with an embedder loads only the embedder (no
    // diarizer hash, no GPU init); `embed` works, `analyze` / `live_open` answer not_loaded. A diarizer given with
    // it is neither hashed nor loaded (the loaded event reports diarizer: null).
    let want_diar = want_after || want_live;
    if !want_diar && !has_emb {
        return fail("bad_request", "nothing to load (after_call and live both false and no embedder)".into());
    }
    let mut timings = json!({});
    let diar_checked = if want_diar {
        let Some(dv) = v.get("diarizer").filter(|x| !x.is_null()) else { return fail("bad_request", "load needs diarizer {path, sha256}".into()) };
        match check_model(dv, "diarizer", &shared.exiting) {
            Ok((p, sha, ms)) => {
                timings["diarizer_hash_ms"] = json!(ms);
                Some((p, sha))
            }
            Err((c, m)) => return fail(&c, m),
        }
    } else {
        None
    };
    let emb_checked = match v.get("embedder") {
        Some(e) if !e.is_null() => match check_model(e, "embedder", &shared.exiting) {
            Ok(x) => Some(x),
            Err((c, m)) => return fail(&c, m),
        },
        _ => None,
    };
    let device = v.get("device").and_then(|x| x.as_str()).unwrap_or("auto");
    let gpu = match (device, cfg!(target_os = "macos")) {
        ("cpu", _) => -1,
        ("gpu", false) => return fail("bad_request", "no GPU backend in this build (CPU only)".into()),
        ("auto", false) => -1,
        ("auto", true) | ("gpu", true) => 0,
        (d, _) => return fail("bad_request", format!("unknown device {d:?} (auto|cpu|gpu)")),
    };
    let preset_after = v.get("after_call_preset").and_then(|x| x.as_str()).unwrap_or("v3-offline").to_string();
    let preset_live = v.get("live_preset").and_then(|x| x.as_str()).unwrap_or("v3-streaming").to_string();
    let threads = match num(v, "embed_threads", 1.0, 8.0) {
        Ok(x) => x.unwrap_or(1.0) as i32,
        Err(e) => return fail("bad_request", e),
    };
    let dpath = diar_checked.as_ref().map(|x| x.0.clone()).unwrap_or_default();
    let t = Instant::now();
    let after = if want_after {
        match DiarModel::load(&dpath, gpu, &preset_after) {
            Ok(m) => Some(m),
            Err(e) => return fail("model_load_failed", format!("diarizer (after-call): {e}")),
        }
    } else {
        None
    };
    if want_after {
        timings["after_call_load_ms"] = json!(t.elapsed().as_millis() as u64);
    }
    let t = Instant::now();
    let livem = if want_live {
        match DiarModel::load(&dpath, gpu, &preset_live) {
            Ok(m) => Some(m),
            Err(e) => return fail("model_load_failed", format!("diarizer (live): {e}")),
        }
    } else {
        None
    };
    if want_live {
        timings["live_load_ms"] = json!(t.elapsed().as_millis() as u64);
    }
    // Embedder-only: no slots and no frame clock (nothing that needs them can run: analyze and live_open check
    // for their diarizer first).
    let (k, spf) = after.as_ref().or(livem.as_ref()).map_or((0, 0.0), |m| (m.num_speakers, m.sec_per_frame));
    let mut emb_info = Value::Null;
    let mut emb_dim = 0;
    let (emb, emb_sha) = match emb_checked {
        Some((p, sha, hms)) => {
            let t = Instant::now();
            match Embedder::load(&p, threads) {
                Ok(e) => {
                    timings["embedder_hash_ms"] = json!(hms);
                    timings["embedder_load_ms"] = json!(t.elapsed().as_millis() as u64);
                    let (ip, prof) = id_profile(Some(&sha));
                    emb_dim = e.dim;
                    emb_info = json!({"dim": e.dim, "sha256": sha, "threads": threads, "identity_profile": prof,
                        "identity_defaults": {"t_same": ip.t_same, "t_diff": ip.t_diff, "t_return": ip.t_return, "t_merge": ip.t_merge, "embed_target_sec": ip.emb_target_sec, "trust_sec": ip.trust_sec, "merge": ip.merge}});
                    (Some(Mutex::new(e)), Some(sha))
                }
                Err(e) => return fail("model_load_failed", format!("embedder: {e}")),
            }
        }
        None => (None, None),
    };
    let dev = if gpu >= 0 && want_diar { "metal" } else { "cpu" };
    let dsha = diar_checked.map(|x| x.1);
    let diar_info = match &dsha {
        Some(sha) => json!({"sha256": sha, "num_slots": k, "frame_sec": (spf * 1e6).round() / 1e6, "after_call_preset": if want_after {json!(preset_after)} else {Value::Null}, "live_preset": if want_live {json!(preset_live)} else {Value::Null}}),
        None => Value::Null,
    };
    *shared.models.lock().unwrap() = Some(Arc::new(Models { after, live: livem, emb, emb_sha, emb_dim, diar_sha: dsha, k, spf, device: dev }));
    out.send(json!({"event": "loaded", "id": id, "loaded": true, "device": dev,
        "diarizer": diar_info,
        "embedder": emb_info, "timings": timings, "resources": rusage()}));
}


#[cfg(test)]
mod tests {
    //! Round-3 review fixes (F2/F4 seeds, F4 echo, F5 ordering, F7 ring accounting) at unit level.
    use super::*;

    fn test_out() -> Out {
        Out { q: Arc::new(BQueue::new(1 << 20)), seq: Arc::new(Mutex::new(0)), exiting: Arc::new(AtomicBool::new(false)) }
    }
    /// Everything written so far (the queue is closed first so `pop` ends).
    fn drain(o: &Out) -> Vec<Value> {
        o.q.close();
        let mut v = Vec::new();
        while let Some(s) = o.q.pop() {
            v.push(serde_json::from_str(&s).unwrap());
        }
        v
    }

    #[test]
    fn seeds_that_cannot_be_normalised_are_refused_and_sane_ones_exact() {
        for (name, v) in [("1e300", vec![1e300; 512]), ("1e30", vec![1e30; 512]), ("1e300 + normal", [vec![1e300], vec![1.0; 511]].concat()), ("1e-300", vec![1e-300; 512]), ("zero", vec![0.0; 512]), ("1e21", vec![1e21; 4]), ("1e-21", vec![1e-21; 4])] {
            assert!(normalize_seed(&v).is_err(), "{name} accepted");
        }
        assert!(normalize_seed(&[1.0, f64::INFINITY]).is_err() && normalize_seed(&[1.0, f64::NAN]).is_err());
        for scale in [1.0, 1e19, 1e-19, 0.044] {
            let raw: Vec<f64> = (0..512).map(|i| ((i % 7) as f64 - 3.0 + 0.5) * scale).collect();
            let w = normalize_seed(&raw).unwrap();
            let n: f64 = w.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
            assert!((n - 1.0).abs() < 1e-6 && w.iter().all(|x| x.is_finite()), "scale {scale}: norm {n}");
        }
        let a = normalize_seed(&[3.0, 4.0]).unwrap();
        let b = normalize_seed(&[3e18, 4e18]).unwrap();
        assert_eq!(a, b);
        assert!((a[0] - 0.6).abs() < 1e-7 && (a[1] - 0.8).abs() < 1e-7);
    }

    #[test]
    fn seed_scores_never_panic_on_non_finite_scores() {
        let seeds: Seeds = vec![("a".into(), vec![f32::NAN, 0.0]), ("b".into(), vec![1.0, 0.0]), ("c".into(), vec![0.0, 1.0])];
        let v = seed_scores(Some(&vec![1.0, 0.0]), &seeds);
        let keys: Vec<&str> = v.as_array().unwrap().iter().map(|x| x["key"].as_str().unwrap()).collect();
        assert_eq!(keys, ["b", "c"], "{v}");
    }

    #[test]
    fn settings_are_echoed_so_that_distinct_values_stay_distinct() {
        for (a, b) in [(0.60001f32, 0.60004f32), (0.6, 0.600001), (0.561, 0.56100005)] {
            assert_ne!(f32_json(a), f32_json(b));
        }
        for x in [0.6f32, 0.60001, 0.60004, 0.561, 0.64, 0.29, 0.1, 0.987654321, 1e-7, 0.999999] {
            let e = f32_json(x).as_f64().unwrap();
            assert_eq!(e as f32, x, "{x} echoed as {e}");
        }
        assert_eq!(f32_json(0.6).to_string(), "0.6");
        assert_eq!(f32_json(0.561).to_string(), "0.561");
    }

    #[test]
    fn nothing_follows_a_generations_terminal() {
        let o = test_out();
        let g = new_gen();
        assert!(o.send_gen(&g, json!({"event": "progress"})));
        assert!(o.terminal(&g, json!({"event": "cancelled"})));
        assert!(!o.send_gen(&g, json!({"event": "progress"})), "progress accepted after the terminal");
        assert!(!o.terminal(&g, json!({"event": "result"})), "a second terminal");
        let ev: Vec<String> = drain(&o).iter().map(|e| e["event"].as_str().unwrap().to_string()).collect();
        assert_eq!(ev, ["progress", "cancelled"]);
    }

    #[test]
    fn a_job_that_has_ended_is_not_cancellable() {
        let shared = Shared { models: Mutex::new(None), jobs: Mutex::new(HashMap::new()), done: Mutex::new(HashMap::new()), jobs_pending: AtomicUsize::new(0), exiting: Arc::new(AtomicBool::new(false)), aborting: Mutex::new(HashMap::new()), paused: AtomicBool::new(false) };
        let e = Arc::new(JobEntry { cancel: AtomicBool::new(false), gen: new_gen(), admitted: AtomicBool::new(false) });
        shared.jobs.lock().unwrap().insert("j".into(), e.clone());
        assert!(cancellable(&shared, "j").is_none(), "not admitted yet");
        e.admitted.store(true, Ordering::SeqCst);
        assert!(cancellable(&shared, "j").is_some());
        test_out().terminal(&e.gen, json!({"event": "result"}));
        assert!(cancellable(&shared, "j").is_none(), "the job already wrote its terminal event (it is still in the table until its thread cleans up)");
    }

    #[test]
    fn a_panic_while_closing_a_track_still_gives_its_generation_one_terminal() {
        let o = test_out();
        let g = new_gen();
        let ok = with_terminal_guard(&o, &g, json!({"event": "error", "code": "internal"}), || panic!("boom"));
        assert!(!ok);
        // a close that wrote its terminal and then panicked adds no second one
        let g2 = new_gen();
        let o2 = &o;
        let g2c = g2.clone();
        with_terminal_guard(&o, &g2, json!({"event": "error", "code": "internal"}), move || {
            o2.terminal(&g2c, json!({"event": "live_closed"}));
            panic!("late");
        });
        // a clean close writes only its own
        let g3 = new_gen();
        let (o3, g3c) = (&o, g3.clone());
        assert!(with_terminal_guard(&o, &g3, json!({"event": "error"}), move || { o3.terminal(&g3c, json!({"event": "live_closed"})); }));
        let ev = drain(&o);
        let by = |g: &Gen| ev.iter().filter(|e| e["generation"] == json!(g.id)).map(|e| e["event"].as_str().unwrap().to_string()).collect::<Vec<_>>();
        assert_eq!(by(&g), ["error"]);
        assert_eq!(by(&g2), ["live_closed"]);
        assert_eq!(by(&g3), ["live_closed"]);
    }

    #[test]
    fn a_sliver_left_in_the_ring_is_not_embedded() {
        let req = [(1.0, 2.0), (3.0, 4.0), (5.0, 7.0)];
        assert!(worth_embedding(&req, &req, 1.5), "everything is still there");
        assert!(worth_embedding(&[(1.0, 1.4)], &[(1.0, 1.4)], 1.5), "a short request wholly in the ring is embedded as asked");
        assert!(worth_embedding(&[(5.0, 7.0)], &req, 1.5), "2 s left of 4 s");
        assert!(!worth_embedding(&[(3.0, 4.0)], &req, 1.5), "1 s left of 4 s: a sliver");
        assert!(!worth_embedding(&[], &req, 1.5), "nothing left");
    }

    #[test]
    fn only_audio_inside_the_ring_is_used_and_reported() {
        let sr = 100u32;
        let ring: VecDeque<f32> = (0..1000).map(|i| i as f32).collect(); // 10 s of "audio", the ring starts at 5 s
        let base = 500u64;
        let (used, audio) = ring_audio(&ring, base, sr, &[(1.0, 3.0), (4.8, 5.4), (5.0, 6.0), (14.0, 15.5), (9.0, 12.0)]);
        assert_eq!(used, vec![(5.0, 6.0), (9.0, 12.0)], "only intervals wholly inside [5, 15) count; partial ones are not used and not reported");
        assert_eq!(audio.len(), 400);
        assert_eq!(audio[0], 0.0);
        let (used, audio) = ring_audio(&ring, base, sr, &[(6.0, 7.0), (14.0, 15.0)]);
        assert_eq!((used.len(), audio.len()), (2, 200));
    }

    fn test_shared() -> Arc<Shared> {
        Arc::new(Shared { models: Mutex::new(None), jobs: Mutex::new(HashMap::new()), done: Mutex::new(HashMap::new()), jobs_pending: AtomicUsize::new(0), exiting: Arc::new(AtomicBool::new(false)), aborting: Mutex::new(HashMap::new()), paused: AtomicBool::new(false) })
    }
    const CAMPP: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx");
    const CAMPP_SHA: &str = "98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5";

    #[test]
    fn embedder_only_load_embeds_and_refuses_diarizer_work() {
        if !std::path::Path::new(CAMPP).exists() {
            eprintln!("skipped: {CAMPP} missing (./install-models.sh)");
            return;
        }
        let (o, shared, live) = (test_out(), test_shared(), HashMap::new());
        // nothing at all to load
        handle_load(&json!({"op": "load", "id": 1, "after_call": false, "live": false}), &json!(1), &o, &shared, &live);
        assert!(shared.models.lock().unwrap().is_none());
        // a diarizer is still required whenever a diarizer mode is asked for (default flags: both on)
        handle_load(&json!({"op": "load", "id": 2, "embedder": {"path": CAMPP, "sha256": CAMPP_SHA}}), &json!(2), &o, &shared, &live);
        assert!(shared.models.lock().unwrap().is_none());
        let t = Instant::now();
        handle_load(&json!({"op": "load", "id": 3, "after_call": false, "live": false, "diarizer": null, "embedder": {"path": CAMPP, "sha256": CAMPP_SHA}, "embed_threads": 2}), &json!(3), &o, &shared, &live);
        let load_ms = t.elapsed().as_millis();
        let m = shared.models.lock().unwrap().clone().expect("embedder-only load");
        assert!(m.after.is_none() && m.live.is_none() && m.emb.is_some() && m.diar_sha.is_none() && m.k == 0 && m.device == "cpu");
        // embed from a wav (2 s tone + noise, 16 kHz)
        let dir = std::env::temp_dir().join(format!("hexspk-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let wav = dir.join("t.wav");
        {
            let n = 32000u32;
            let mut b: Vec<u8> = Vec::new();
            b.extend(b"RIFF"); b.extend((36 + n * 2).to_le_bytes()); b.extend(b"WAVEfmt ");
            b.extend(16u32.to_le_bytes()); b.extend(1u16.to_le_bytes()); b.extend(1u16.to_le_bytes());
            b.extend(16000u32.to_le_bytes()); b.extend(32000u32.to_le_bytes()); b.extend(2u16.to_le_bytes()); b.extend(16u16.to_le_bytes());
            b.extend(b"data"); b.extend((n * 2).to_le_bytes());
            let mut x = 12345u32;
            for i in 0..n {
                x = x.wrapping_mul(1103515245).wrapping_add(12345);
                let v = (3000.0 * (i as f32 * 0.07).sin() + ((x >> 16) as f32 / 65536.0 - 0.5) * 2000.0) as i16;
                b.extend(v.to_le_bytes());
            }
            std::fs::write(&wav, b).unwrap();
        }
        let t = Instant::now();
        handle_embed(&json!({"op": "embed", "id": 4, "source": {"wav": wav.to_str().unwrap()}, "spans": [{"start": 0.0, "end": 2.0}]}), &json!(4), &o, &shared, &live);
        let embed_ms = t.elapsed().as_millis();
        // live_open: refused cleanly
        let mut live2 = HashMap::new();
        handle_live_open(&json!({"op": "live_open", "id": 5, "track": "mic", "sample_rate": 16000}), &json!(5), &o, &shared, &mut live2);
        assert!(live2.is_empty());
        // analyze: the job ends with not_loaded, never touching k / spf
        let entry = Arc::new(JobEntry { cancel: AtomicBool::new(false), gen: new_gen(), admitted: AtomicBool::new(true) });
        run_analyze(&Job { req: json!({"op": "analyze", "id": 6, "job": "a", "source": {"wav": wav.to_str().unwrap()}}), entry: entry.clone() }, m.clone(), &o, &shared);
        let _ = std::fs::remove_dir_all(&dir);
        let ev = drain(&o);
        let by_id = |i: i64| ev.iter().find(|e| e["id"] == json!(i)).cloned().unwrap_or(Value::Null);
        assert_eq!((by_id(1)["code"].as_str(), by_id(2)["code"].as_str()), (Some("bad_request"), Some("bad_request")), "{ev:?}");
        let l = by_id(3);
        assert_eq!(l["event"], "loaded", "{l}");
        assert!(l["diarizer"].is_null() && l["device"] == "cpu" && l["embedder"]["dim"].as_u64() > Some(0) && l["timings"].get("after_call_load_ms").is_none(), "{l}");
        let e = by_id(4);
        assert_eq!(e["event"], "embeddings", "{e}");
        assert_eq!(by_id(5)["code"], "not_loaded", "{ev:?}");
        let a = by_id(6);
        assert_eq!((a["event"].as_str(), a["code"].as_str()), (Some("error"), Some("not_loaded")), "{a}");
        eprintln!("embedder-only load {load_ms} ms, first embed {embed_ms} ms");
    }

}
