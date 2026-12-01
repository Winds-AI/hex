//! Hand-written bindings for the two C ABIs the worker uses.
//! NeMo-Speech.cpp 0.3.0 `include/nemo_speech/diar.h` (+ the two shared helpers from asr.h)
//! sherpa-onnx 2.0.3 `sherpa-onnx/c-api/c-api.h` (speaker embedding extractor only)
#![allow(non_camel_case_types, dead_code)]
use std::ffi::{c_char, c_int, c_void, CStr, CString};

// ---------------- NeMo-Speech.cpp diarization ----------------

#[repr(C)]
pub struct nemo_speech_diar_model_config {
    pub size: usize,
    pub model_path: *const c_char,
    pub gpu: i32,
    pub preset: *const c_char,
    pub chunk_frames: i32,
    pub right_context_frames: i32,
    pub left_context_frames: i32,
    pub fifo_frames: i32,
    pub spkcache_frames: i32,
    pub update_period_frames: i32,
}

extern "C" {
    fn nemo_speech_diar_create(cfg: *const nemo_speech_diar_model_config, out: *mut *mut c_void) -> c_int;
    fn nemo_speech_diar_destroy(model: *mut c_void);
    fn nemo_speech_diar_num_speakers(model: *const c_void) -> i32;
    fn nemo_speech_diar_seconds_per_frame(model: *const c_void) -> f64;
    fn nemo_speech_diar_stream_open(model: *mut c_void, out: *mut *mut c_void) -> c_int;
    fn nemo_speech_diar_stream_push_f32(s: *mut c_void, samples: *const f32, n: usize, sample_rate: i32) -> c_int;
    fn nemo_speech_diar_stream_finish(s: *mut c_void) -> c_int;
    fn nemo_speech_diar_stream_close(s: *mut c_void);
    fn nemo_speech_diar_frame_count(s: *const c_void) -> i64;
    fn nemo_speech_diar_frame_probs_start(s: *const c_void) -> i64;
    fn nemo_speech_diar_frame_probs(s: *const c_void, out: *mut f32, capacity: usize) -> c_int;
    fn nemo_speech_asr_last_error() -> *const c_char;
    fn nemo_speech_asr_version() -> *const c_char;
}

fn last_error(status: c_int) -> String {
    unsafe {
        let p = nemo_speech_asr_last_error();
        let msg = if p.is_null() { String::new() } else { CStr::from_ptr(p).to_string_lossy().into_owned() };
        format!("nemo-speech status {status}: {msg}")
    }
}

pub fn nemo_version() -> String {
    unsafe {
        let p = nemo_speech_asr_version();
        if p.is_null() { "unknown".into() } else { CStr::from_ptr(p).to_string_lossy().into_owned() }
    }
}

/// One loaded Sortformer/Nemotron model with one streaming geometry preset.
pub struct DiarModel {
    ptr: *mut c_void,
    pub num_speakers: usize,
    pub sec_per_frame: f64,
    pub preset: String,
}
// The C ABI allows one model handle to back streams on several threads (compute serialises inside).
unsafe impl Send for DiarModel {}
unsafe impl Sync for DiarModel {}

impl DiarModel {
    pub fn load(path: &str, gpu: i32, preset: &str) -> Result<DiarModel, String> {
        let cpath = CString::new(path).map_err(|_| "model path contains NUL".to_string())?;
        let cpreset = CString::new(preset).unwrap();
        let cfg = nemo_speech_diar_model_config {
            size: std::mem::size_of::<nemo_speech_diar_model_config>(),
            model_path: cpath.as_ptr(),
            gpu,
            preset: cpreset.as_ptr(),
            chunk_frames: 0,
            right_context_frames: 0,
            // 0 would override the preset's left context (0 is a valid explicit value): keep the preset.
            left_context_frames: -1,
            fifo_frames: 0,
            spkcache_frames: 0,
            update_period_frames: 0,
        };
        let mut out: *mut c_void = std::ptr::null_mut();
        let st = unsafe { nemo_speech_diar_create(&cfg, &mut out) };
        if st != 0 || out.is_null() {
            return Err(last_error(st));
        }
        let (k, spf) = unsafe { (nemo_speech_diar_num_speakers(out), nemo_speech_diar_seconds_per_frame(out)) };
        Ok(DiarModel { ptr: out, num_speakers: k.max(1) as usize, sec_per_frame: spf, preset: preset.to_string() })
    }

    pub fn open_stream(&self) -> Result<DiarStream, String> {
        let mut out: *mut c_void = std::ptr::null_mut();
        let st = unsafe { nemo_speech_diar_stream_open(self.ptr, &mut out) };
        if st != 0 || out.is_null() {
            return Err(last_error(st));
        }
        Ok(DiarStream { ptr: out, k: self.num_speakers, consumed: 0 })
    }
}

impl Drop for DiarModel {
    fn drop(&mut self) {
        unsafe { nemo_speech_diar_destroy(self.ptr) }
    }
}

/// A live or after-call stream. Frames emitted by push() are final for V3 models
/// (no preview/replay is used through the C ABI); `take_new_frames` hands out each frame once.
pub struct DiarStream {
    ptr: *mut c_void,
    k: usize,
    consumed: i64,
}
unsafe impl Send for DiarStream {}

impl DiarStream {
    pub fn push(&mut self, samples: &[f32], sample_rate: i32) -> Result<(), String> {
        let st = unsafe { nemo_speech_diar_stream_push_f32(self.ptr, samples.as_ptr(), samples.len(), sample_rate) };
        if st != 0 { Err(last_error(st)) } else { Ok(()) }
    }
    pub fn finish(&mut self) -> Result<(), String> {
        let st = unsafe { nemo_speech_diar_stream_finish(self.ptr) };
        if st != 0 { Err(last_error(st)) } else { Ok(()) }
    }
    pub fn frame_count(&self) -> i64 {
        unsafe { nemo_speech_diar_frame_count(self.ptr) }
    }
    /// Frame-major probabilities (k per frame) for frames not yet handed out.
    pub fn take_new_frames(&mut self) -> Result<Vec<f32>, String> {
        let n = self.frame_count();
        if n <= self.consumed {
            return Ok(Vec::new());
        }
        let base = unsafe { nemo_speech_diar_frame_probs_start(self.ptr) };
        if base > self.consumed {
            // Would only happen if the library compacted frames we never read (we read after every push).
            return Err(format!("diarizer dropped frames {}..{} before they were read", self.consumed, base));
        }
        let retained = ((n - base) as usize) * self.k;
        let mut buf = vec![0f32; retained];
        let st = unsafe { nemo_speech_diar_frame_probs(self.ptr, buf.as_mut_ptr(), retained) };
        if st != 0 {
            return Err(last_error(st));
        }
        let skip = ((self.consumed - base) as usize) * self.k;
        self.consumed = n;
        Ok(buf.split_off(skip))
    }
}

impl Drop for DiarStream {
    fn drop(&mut self) {
        unsafe { nemo_speech_diar_stream_close(self.ptr) }
    }
}

// ---------------- sherpa-onnx speaker embeddings ----------------

#[repr(C)]
struct SherpaOnnxSpeakerEmbeddingExtractorConfig {
    model: *const c_char,
    num_threads: i32,
    debug: i32,
    provider: *const c_char,
}

extern "C" {
    fn SherpaOnnxCreateSpeakerEmbeddingExtractor(c: *const SherpaOnnxSpeakerEmbeddingExtractorConfig) -> *const c_void;
    fn SherpaOnnxDestroySpeakerEmbeddingExtractor(p: *const c_void);
    fn SherpaOnnxSpeakerEmbeddingExtractorDim(p: *const c_void) -> i32;
    fn SherpaOnnxSpeakerEmbeddingExtractorCreateStream(p: *const c_void) -> *const c_void;
    fn SherpaOnnxSpeakerEmbeddingExtractorIsReady(p: *const c_void, s: *const c_void) -> i32;
    fn SherpaOnnxSpeakerEmbeddingExtractorComputeEmbedding(p: *const c_void, s: *const c_void) -> *const f32;
    fn SherpaOnnxSpeakerEmbeddingExtractorDestroyEmbedding(v: *const f32);
    fn SherpaOnnxOnlineStreamAcceptWaveform(s: *const c_void, sample_rate: i32, samples: *const f32, n: i32);
    fn SherpaOnnxOnlineStreamInputFinished(s: *const c_void);
    fn SherpaOnnxDestroyOnlineStream(s: *const c_void);
}

pub struct Embedder {
    ptr: *const c_void,
    pub dim: usize,
}
unsafe impl Send for Embedder {}

impl Embedder {
    pub fn load(path: &str, threads: i32) -> Result<Embedder, String> {
        let cpath = CString::new(path).map_err(|_| "model path contains NUL".to_string())?;
        let prov = CString::new("cpu").unwrap();
        let cfg = SherpaOnnxSpeakerEmbeddingExtractorConfig { model: cpath.as_ptr(), num_threads: threads, debug: 0, provider: prov.as_ptr() };
        let p = unsafe { SherpaOnnxCreateSpeakerEmbeddingExtractor(&cfg) };
        if p.is_null() {
            return Err("sherpa-onnx could not create the speaker embedding extractor (unsupported or corrupt model?)".into());
        }
        let dim = unsafe { SherpaOnnxSpeakerEmbeddingExtractorDim(p) };
        if dim <= 0 {
            unsafe { SherpaOnnxDestroySpeakerEmbeddingExtractor(p) };
            return Err("embedding model reports dimension 0".into());
        }
        Ok(Embedder { ptr: p, dim: dim as usize })
    }

    /// L2-normalised embedding of `samples` (mono, `sample_rate`), or None if the audio is too short.
    pub fn embed(&self, samples: &[f32], sample_rate: i32) -> Option<Vec<f32>> {
        if samples.is_empty() {
            return None;
        }
        unsafe {
            let s = SherpaOnnxSpeakerEmbeddingExtractorCreateStream(self.ptr);
            if s.is_null() {
                return None;
            }
            SherpaOnnxOnlineStreamAcceptWaveform(s, sample_rate, samples.as_ptr(), samples.len() as i32);
            SherpaOnnxOnlineStreamInputFinished(s);
            let mut out = None;
            if SherpaOnnxSpeakerEmbeddingExtractorIsReady(self.ptr, s) != 0 {
                let v = SherpaOnnxSpeakerEmbeddingExtractorComputeEmbedding(self.ptr, s);
                if !v.is_null() {
                    let mut e = std::slice::from_raw_parts(v, self.dim).to_vec();
                    SherpaOnnxSpeakerEmbeddingExtractorDestroyEmbedding(v);
                    let n = e.iter().map(|x| x * x).sum::<f32>().sqrt();
                    if n > 0.0 && n.is_finite() {
                        e.iter_mut().for_each(|x| *x /= n);
                        out = Some(e);
                    }
                }
            }
            SherpaOnnxDestroyOnlineStream(s);
            out
        }
    }
}

impl Drop for Embedder {
    fn drop(&mut self) {
        unsafe { SherpaOnnxDestroySpeakerEmbeddingExtractor(self.ptr) }
    }
}

// ---------------- libc bits for protecting the protocol stream ----------------
#[repr(C)]
struct PollFd {
    fd: c_int,
    events: i16,
    revents: i16,
}
extern "C" {
    fn poll(fds: *mut PollFd, n: u32, timeout: c_int) -> c_int;
}
/// macOS: run the calling thread at utility QoS (below the user-interactive QoS of Hex's dictation worker), so the
/// scheduler prefers dictation when both want the CPU. No-op elsewhere.
#[cfg(target_os = "macos")]
pub fn lower_thread_qos() -> bool {
    extern "C" {
        fn pthread_set_qos_class_self_np(qos: u32, rel: c_int) -> c_int;
    }
    unsafe { pthread_set_qos_class_self_np(0x11, 0) == 0 } // QOS_CLASS_UTILITY
}
#[cfg(not(target_os = "macos"))]
pub fn lower_thread_qos() -> bool {
    false
}

/// True if every writer of stdin has closed it (POLLHUP), even while unread data remains in the pipe.
pub fn stdin_hung_up() -> bool {
    let mut p = PollFd { fd: 0, events: 0x001, revents: 0 };
    let n = unsafe { poll(&mut p, 1, 0) };
    n > 0 && (p.revents & 0x010) != 0
}
extern "C" {
    pub fn dup(fd: c_int) -> c_int;
    pub fn dup2(src: c_int, dst: c_int) -> c_int;
    pub fn _exit(code: c_int) -> !;
}
