//! The live worker's closed track handed to the after-call pass
//! (`handoff`): reused when it heard exactly the saved call, the after-call
//! `analyze` otherwise, and never a worker left running.

#![cfg(unix)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use color_eyre::eyre::Result;

use super::super::super::{AudioPacket, MeetingSource};
use super::super::engine::{Gate, Progress, SpeakerEngine, TrackAnalysis};
use super::super::handoff::{self, Closed};
use super::super::live::{Launch, LiveSpeakers, Session, Why};
use super::super::worker::{Event, Worker};
use super::{FakeEngine, Meeting, call, span};

/// The parked worker is one slot for the whole process: these tests take
/// turns with it.
fn one_at_a_time() -> MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    TURN.lock().unwrap_or_else(|error| error.into_inner())
}

/// Samples of the call: five seconds at 16 kHz.
const SAMPLES: u64 = 80_000;

/// A live worker whose closed track has three voices (3 sounds like 1, and
/// the merge pass would join them), took in [`SAMPLES`] samples hashing to
/// `sha256`, and closes `complete` or not. It answers `attribute` on the
/// closed track with voice 1, 2, 3 for the call's three lines; it logs
/// every request and its pid.
fn closing_worker(sha256: &str, complete: bool) -> (PathBuf, PathBuf) {
    use std::os::unix::fs::PermissionsExt;
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let folder = std::env::temp_dir().join(format!(
        "hex-handoff-worker-{}-{}-{}",
        std::process::id(),
        crate::desktop::events::now_ms(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&folder).unwrap();
    let closed = serde_json::json!({
        "event": "live_closed", "track": "system", "generation": "g1", "terminal": true,
        "complete": complete, "retained": true, "problems": [], "final_changed": [],
        "spans": [
            {"sid": 1, "start": 0.0, "end": 2.0, "speaker": 1, "state": "final", "score": 0.9},
            {"sid": 2, "start": 4.0, "end": 6.0, "speaker": 2, "state": "final", "score": 0.9},
            {"sid": 3, "start": 10.0, "end": 12.0, "speaker": 3, "state": "final", "score": 0.9}
        ],
        "voices": [
            {"speaker": 1, "embedding": [1.0, 0.0], "embedding_sec": 9.0, "seeds": []},
            {"speaker": 2, "embedding": [0.0, 1.0], "embedding_sec": 9.0, "seeds": []},
            {"speaker": 3, "embedding": [0.98, 0.2], "embedding_sec": 9.0, "seeds": []}
        ],
        "similar_voices": [{"speaker": 3, "similar_to": 1, "cosine": 0.81}],
        "model": {"diarizer_sha256": "d", "embedder_sha256": "emb", "preset": "v3-streaming"},
        "settings": {"seeds": 0},
        "audio": {"t0_sec": 0, "sample_rate": 16_000, "accepted_samples": SAMPLES, "sha256": sha256}
    });
    let answer = |start: u32, speaker: u32| {
        serde_json::json!({"start": start, "end": start + 2, "speaker": speaker,
            "speech_sec": 1.9, "breakdown": [{"speaker": speaker, "sec": 1.9}]})
    };
    let attribution = serde_json::json!({
        "event": "attribution", "generation": "g1",
        "results": [answer(0, 1), answer(4, 2), answer(10, 3)]
    });
    let path = folder.join("worker.sh");
    let script = format!(
        r#"#!/bin/sh
dir="$(dirname "$0")"
echo $$ >> "$dir/pids"
echo '{{"event":"ready","protocol":3,"protocol_minor":1,"worker":"fake-live 0.2"}}'
while read line; do
  case "$line" in
    *'"op":"live_audio"'*) ;;
    *) echo "$line" >> "$dir/requests.log";;
  esac
  case "$line" in
    *'"op":"load"'*) echo '{{"event":"loaded","embedder":{{"dim":2,"sha256":"emb"}}}}';;
    *'"op":"live_open"'*) echo '{{"event":"live_opened","track":"system","generation":"g1"}}';;
    *'"op":"live_close"'*) echo '{closed}';;
    *'"op":"attribute"'*) echo '{attribution}';;
    *'"op":"shutdown"'*) echo '{{"event":"bye"}}'; exit 0;;
  esac
done
"#
    );
    std::fs::write(&path, script).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    (folder, path)
}

fn requests(folder: &Path) -> String {
    std::fs::read_to_string(folder.join("requests.log")).unwrap_or_default()
}

/// Every worker process the script started has ended (and was reaped).
fn all_ended(folder: &Path) -> bool {
    let pids = std::fs::read_to_string(folder.join("pids")).unwrap_or_default();
    !pids.trim().is_empty()
        && pids
            .lines()
            .filter_map(|pid| pid.trim().parse::<i32>().ok())
            .all(|pid| unsafe { libc::kill(pid, 0) } != 0)
}

/// The call's system audio as the capture writer saves it (16 kHz mono
/// float), [`SAMPLES`] of `value`.
fn write_call(directory: &Path, value: f32) {
    let mut writer = hound::WavWriter::create(
        directory.join("system.wav"),
        hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        },
    )
    .unwrap();
    for _ in 0..SAMPLES {
        writer.write_sample(value).unwrap();
    }
    writer.finalize().unwrap();
}

/// Second `at` of the call's system audio, as capture hands it over.
fn second(at: u64) -> AudioPacket {
    AudioPacket {
        source: MeetingSource::System,
        pts_us: None,
        arrival_us: 5_000_000 + at * 1_000_000,
        position: at * 16_000,
        sample_rate: 16_000,
        samples: vec![0.25; 16_000],
    }
}

/// Records the call with live labels by `program` until Stop.
fn record_call(directory: &Path, program: PathBuf) {
    let mut live = LiveSpeakers::spawn(
        directory.to_path_buf(),
        Launch {
            program,
            args: Vec::new(),
            load: Some(serde_json::json!({"op": "load", "live": true, "after_call": false})),
            people: Vec::new(),
            busy: None,
        },
    );
    let mut feed = live.feed().unwrap();
    for at in 0..SAMPLES / 16_000 {
        feed.offer(&second(at));
    }
    drop(feed);
    live.join();
}

/// [`FakeEngine`] that notes which tracks it was asked to analyze.
struct Noting {
    inner: FakeEngine,
    asked: Vec<String>,
}

impl SpeakerEngine for Noting {
    fn id(&self) -> String {
        self.inner.id()
    }

    fn analyze(
        &mut self,
        track: &Path,
        lines: &[(u64, u64)],
        gate: &Gate,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<TrackAnalysis> {
        self.asked
            .push(track.file_name().unwrap().to_string_lossy().into());
        self.inner.analyze(track, lines, gate, progress)
    }
}

/// An engine that hears the call's lines as three voices of their own.
fn noting() -> Noting {
    Noting {
        inner: FakeEngine::hearing(vec![
            span(0, 2_000, 1),
            span(4_000, 6_000, 2),
            span(10_000, 12_000, 3),
        ]),
        asked: Vec::new(),
    }
}

fn after_call(meeting: &Meeting, engine: &mut Noting) {
    super::super::job::run(&meeting.directory, engine, &AtomicBool::new(false));
}

fn current_generation(meeting: &Meeting) -> super::super::store::Generation {
    let loaded = super::super::store::load(&meeting.directory);
    let file = loaded.file().unwrap();
    file.generations
        .iter()
        .find(|generation| Some(&generation.id) == file.current.as_ref())
        .unwrap()
        .clone()
}

#[test]
fn a_call_heard_whole_hands_its_closed_track_to_the_after_call_pass() {
    let _turn = one_at_a_time();
    let meeting = Meeting::new(&call());
    write_call(&meeting.directory, 0.25);
    let sha256 = handoff::live_sha256(&meeting.directory.join("system.wav"), SAMPLES).unwrap();
    let (folder, program) = closing_worker(&sha256, true);
    record_call(&meeting.directory, program);
    assert!(
        handoff::parked_for(&meeting.directory),
        "the closed track waits for the after-call pass"
    );
    assert!(!all_ended(&folder), "its worker keeps running meanwhile");

    let mut engine = noting();
    after_call(&meeting, &mut engine);
    let log = requests(&folder);
    let attribute = log
        .lines()
        .find(|line| line.contains(r#""op":"attribute""#))
        .unwrap_or_else(|| panic!("the lines are attributed: {log}"));
    assert!(
        attribute.contains(r#""track":"system""#) && attribute.contains(r#""generation":"g1""#),
        "against the closed live track: {attribute}"
    );
    assert!(!log.contains(r#""op":"analyze""#), "{log}");
    assert_eq!(
        engine.asked,
        ["microphone.wav"],
        "only the microphone is analyzed after the call"
    );
    let generation = current_generation(&meeting);
    let system = generation
        .tracks
        .iter()
        .find(|track| track.source == MeetingSource::System)
        .unwrap();
    assert_eq!(system.worker_generation.as_deref(), Some("g1"));
    assert_eq!(system.audio_sha256.as_deref(), Some(sha256.as_str()));
    assert_eq!(
        generation.settings,
        Some(serde_json::json!({"seeds": 0})),
        "the result says it came from the live settings"
    );
    let mut voices: Vec<u32> = system.spans.iter().map(|span| span.voice).collect();
    voices.dedup();
    assert_eq!(
        voices,
        [1, 2, 1],
        "the voice the merge pass would join is merged and numbers run by first appearance"
    );
    let labels = meeting.labels();
    assert_eq!(labels[0], labels[3], "{labels:?}");
    assert_ne!(labels[0], labels[2], "{labels:?}");
    assert!(log.contains(r#""op":"shutdown""#), "{log}");
    assert!(all_ended(&folder), "the live worker is shut down after");
    assert!(!handoff::parked_for(&meeting.directory));
    let _ = std::fs::remove_dir_all(folder);
}

#[test]
fn audio_the_live_track_did_not_hear_exactly_is_analyzed_after_the_call() {
    let _turn = one_at_a_time();
    let meeting = Meeting::new(&call());
    write_call(&meeting.directory, 0.25);
    let sha256 = handoff::live_sha256(&meeting.directory.join("system.wav"), SAMPLES).unwrap();
    let (folder, program) = closing_worker(&sha256, true);
    record_call(&meeting.directory, program);
    assert!(handoff::parked_for(&meeting.directory));
    // The saved call differs from what the track heard.
    write_call(&meeting.directory, 0.5);

    let mut engine = noting();
    after_call(&meeting, &mut engine);
    assert_eq!(engine.asked, ["system.wav", "microphone.wav"]);
    let log = requests(&folder);
    assert!(!log.contains(r#""op":"attribute""#), "{log}");
    assert!(all_ended(&folder), "the unused worker is shut down");
    assert_eq!(current_generation(&meeting).engine, "fake");

    // With nothing parked (a rerun), the call is analyzed again too.
    let mut engine = noting();
    after_call(&meeting, &mut engine);
    assert_eq!(engine.asked, ["system.wav", "microphone.wav"]);
    let _ = std::fs::remove_dir_all(folder);
}

#[test]
fn a_track_that_closed_incomplete_restarted_or_stopped_is_never_kept() {
    let _turn = one_at_a_time();
    let meeting = Meeting::new(&call());
    write_call(&meeting.directory, 0.25);
    let sha256 = handoff::live_sha256(&meeting.directory.join("system.wav"), SAMPLES).unwrap();
    let (folder, program) = closing_worker(&sha256, false);
    record_call(&meeting.directory, program);
    assert!(!handoff::parked_for(&meeting.directory));
    assert!(all_ended(&folder), "its worker was shut down at Stop");
    let mut engine = noting();
    after_call(&meeting, &mut engine);
    assert_eq!(engine.asked, ["system.wav", "microphone.wav"]);

    // A worker started again mid-call, or live labels stopped for the
    // call, did not hear the whole call.
    let mut session = Session::new();
    assert!(session.heard_whole());
    session.opened(0);
    session.died();
    assert!(!session.heard_whole());
    let mut session = Session::new();
    session.stop(Why::Behind);
    assert!(!session.heard_whole());
    let _ = std::fs::remove_dir_all(folder);
}

/// A started worker and a closed track to park with it.
fn parkable(sha256: &str) -> (PathBuf, Worker, Closed) {
    let (folder, program) = closing_worker(sha256, true);
    let never = AtomicBool::new(false);
    let worker = Worker::spawn(&program, &[], &Gate::new(&never))
        .ok()
        .unwrap();
    let event: Event = serde_json::from_value(serde_json::json!({
        "event": "live_closed", "track": "system", "generation": "g1",
        "complete": true, "retained": true, "spans": [], "voices": [],
        "model": {}, "settings": {},
        "audio": {"t0_sec": 0, "sample_rate": 16_000, "accepted_samples": SAMPLES, "sha256": sha256}
    }))
    .unwrap();
    (folder, worker, Closed::of(event).unwrap())
}

#[test]
fn an_unclaimed_worker_is_let_go_and_a_later_one_takes_its_place() {
    let _turn = one_at_a_time();
    let sha256 = "a".repeat(64);
    let here = std::env::temp_dir().join("hex-handoff-here");
    let there = std::env::temp_dir().join("hex-handoff-there");

    // Nobody claims it within its time: it is shut down.
    let (folder, worker, closed) = parkable(&sha256);
    let watchdog = handoff::park_for(&here, worker, closed, Duration::from_millis(50)).unwrap();
    watchdog.join().unwrap();
    assert!(!handoff::parked_for(&here));
    assert!(requests(&folder).contains(r#""op":"shutdown""#));
    assert!(all_ended(&folder));

    // Another call's worker replaces it at once; letting go of every
    // parked worker (a new recording starts) ends that one too.
    let (first, worker, closed) = parkable(&sha256);
    let waiting = handoff::park(&here, worker, closed).unwrap();
    let (second, worker, closed) = parkable(&sha256);
    let replacing = handoff::park(&there, worker, closed).unwrap();
    waiting.join().unwrap();
    assert!(all_ended(&first), "the replaced worker is shut down");
    assert!(handoff::parked_for(&there) && !handoff::parked_for(&here));
    assert!(
        handoff::take(&here).is_none(),
        "another meeting's is never taken"
    );
    handoff::discard_any();
    replacing.join().unwrap();
    assert!(all_ended(&second));
    assert!(!handoff::parked_for(&there));

    // An incomplete or unhashed close is never kept.
    for audio in [
        serde_json::json!({"t0_sec": 0, "sample_rate": 16_000, "accepted_samples": SAMPLES}),
        serde_json::json!({"t0_sec": 3, "sample_rate": 16_000, "accepted_samples": SAMPLES, "sha256": sha256}),
    ] {
        let event: Event = serde_json::from_value(serde_json::json!({
            "event": "live_closed", "track": "system", "generation": "g1",
            "complete": true, "retained": true, "model": {}, "settings": {}, "audio": audio
        }))
        .unwrap();
        assert!(Closed::of(event).is_none());
    }
    for folder in [folder, first, second] {
        let _ = std::fs::remove_dir_all(folder);
    }
}
