use std::sync::atomic::AtomicBool;

use super::super::assign::{Track, attribute_lines};
use super::super::engine::{Gate, Progress, SpeakerEngine};
use super::super::sortformer::{Segment, diarize_stream, samples, stitch};
use super::super::store::Decision;
use super::super::worker::WorkerEngine;
use super::{entry, span};
use crate::meeting::MeetingSource;

fn segment(start_ms: u64, end_ms: u64, speaker: u32) -> Segment {
    Segment {
        start_ms,
        end_ms,
        speaker,
    }
}

fn verdicts(
    entries: &[crate::meeting::TranscriptEntry],
    tracks: &[Track],
) -> Vec<Option<Decision>> {
    let lines = attribute_lines(entries, tracks).lines;
    entries
        .iter()
        .map(|entry| {
            lines
                .iter()
                .find(|line| {
                    line.line.start_ms == entry.start_ms && line.line.source == entry.source
                })
                .map(|line| line.decision)
                .filter(|decision| *decision != Decision::Silent)
        })
        .collect()
}

#[test]
fn a_line_takes_the_voice_that_clearly_spoke_it_and_otherwise_says_it_is_unclear() {
    let track = Track::new(
        MeetingSource::System,
        0,
        vec![
            span(0, 4_000, 3),
            span(3_000, 9_000, 1),
            span(20_000, 21_000, 2),
            span(30_000, 40_000, 4),
            span(31_000, 40_000, 5),
        ],
    );
    let entries = vec![
        // Mostly voice 3: its line, and voice 3 is Speaker 1.
        entry(MeetingSource::System, 0, 3_500, "a"),
        // The microphone is never judged by the call's spans.
        entry(MeetingSource::Microphone, 4_000, 5_000, "b"),
        // Only voice 1.
        entry(MeetingSource::System, 4_000, 9_000, "c"),
        // Across a change of speaker: 40 % and 60 %, so unclear.
        entry(MeetingSource::System, 2_500, 5_000, "d"),
        // Nobody within reach: no verdict, it stays "Them".
        entry(MeetingSource::System, 12_000, 13_000, "e"),
        // A breath past a voice's end: that voice.
        entry(MeetingSource::System, 21_200, 22_000, "f"),
        // A second past it: unclear about it, so no verdict.
        entry(MeetingSource::System, 22_000, 22_500, "g"),
        // Two voices over each other the whole line.
        entry(MeetingSource::System, 32_000, 38_000, "h"),
    ];
    let speaker = |speaker| Some(Decision::Speaker { speaker });
    assert_eq!(
        verdicts(&entries, &[track]),
        [
            speaker(1),
            None,
            speaker(2),
            Some(Decision::Unclear),
            None,
            speaker(3),
            None,
            Some(Decision::Overlap),
        ]
    );
}

#[test]
fn the_calls_voices_are_numbered_before_the_microphones() {
    let call = Track::new(
        MeetingSource::System,
        0,
        vec![span(5_000, 9_000, 1), span(20_000, 29_000, 2)],
    );
    let microphone = Track::new(
        MeetingSource::Microphone,
        0,
        vec![span(0, 4_000, 1), span(10_000, 19_000, 1)],
    );
    let entries = vec![
        entry(MeetingSource::Microphone, 0, 4_000, "mine"),
        entry(MeetingSource::System, 5_000, 9_000, "theirs"),
        entry(MeetingSource::Microphone, 10_000, 19_000, "mine again"),
        entry(MeetingSource::System, 20_000, 29_000, "another"),
    ];
    let heard = attribute_lines(&entries, &[call, microphone]);
    let (speakers, lines) = (heard.speakers, heard.lines);
    let ids: Vec<(u32, MeetingSource)> = speakers.iter().map(|s| (s.id, s.source)).collect();
    assert_eq!(
        ids,
        [
            (1, MeetingSource::System),
            (2, MeetingSource::System),
            (3, MeetingSource::Microphone)
        ]
    );
    assert_eq!(lines[0].decision, Decision::Speaker { speaker: 3 });
}

#[test]
fn a_brief_extra_voice_at_the_microphone_is_noise_not_a_second_person() {
    let microphone = Track::new(
        MeetingSource::Microphone,
        0,
        vec![
            span(0, 20_000, 1),
            span(30_000, 31_000, 2),
            span(40_000, 60_000, 1),
        ],
    );
    let entries = vec![
        entry(MeetingSource::Microphone, 0, 20_000, "a long thought"),
        entry(MeetingSource::Microphone, 30_000, 31_000, "cough"),
        entry(MeetingSource::Microphone, 40_000, 60_000, "and more"),
    ];
    assert_eq!(
        verdicts(&entries, &[microphone]),
        [
            Some(Decision::Speaker { speaker: 1 }),
            Some(Decision::Unclear),
            Some(Decision::Speaker { speaker: 1 }),
        ]
    );
}

#[test]
fn spans_move_onto_the_transcript_timeline() {
    let entries = vec![entry(MeetingSource::System, 5_000, 6_000, "late")];
    let spans = vec![span(0, 1_200, 1), span(1_200, 3_000, 2)];
    let shifted = Track::new(MeetingSource::System, 4_000, spans.clone());
    let heard = attribute_lines(&entries, &[shifted]);
    let (speakers, lines) = (heard.speakers, heard.lines);
    // 5–6 s on the timeline is 1–2 s of the track: mostly voice 2's.
    assert_eq!(lines[0].decision, Decision::Speaker { speaker: 1 });
    assert_eq!(speakers.len(), 2, "voice 2 took id 1, voice 1 id 2");
    assert_eq!(lines[0].scores[0].speaker, 1);
    assert!((lines[0].scores[0].share - 0.8).abs() < 0.01);
    let unshifted = Track::new(MeetingSource::System, 0, spans);
    assert_eq!(
        attribute_lines(&entries, &[unshifted]).lines[0].decision,
        Decision::Silent,
        "nobody near: kept as looked at, with no verdict"
    );
}

#[test]
fn chunks_share_ids_through_who_talks_in_the_overlap() {
    let chunks = vec![
        (
            0,
            vec![segment(0, 550_000, 1), segment(550_000, 600_000, 2)],
        ),
        // The second chunk numbers the same two voices the other way round
        // and adds a third.
        (
            540_000,
            vec![
                segment(0, 10_000, 2),
                segment(10_000, 60_000, 1),
                segment(60_000, 200_000, 2),
                segment(200_000, 300_000, 3),
            ],
        ),
    ];
    assert_eq!(
        stitch(&chunks, 60_000),
        [
            segment(0, 550_000, 1),
            segment(550_000, 570_000, 2),
            segment(570_000, 600_000, 2),
            segment(600_000, 740_000, 1),
            segment(740_000, 840_000, 3),
        ]
    );
}

#[test]
fn long_audio_runs_in_overlapping_chunks_and_short_audio_once() {
    let mut lengths = Vec::new();
    let minute = vec![0.0_f32; samples(60_000)];
    // 25 minutes: chunks at 0, 9 and 18 minutes; the last holds 7.
    let blocks = (0..25).map(|_| Ok(minute.clone()));
    diarize_stream(blocks, |pcm| {
        lengths.push(pcm.len() / samples(60_000));
        Ok(Vec::new())
    })
    .unwrap();
    assert_eq!(lengths, [10, 10, 7]);

    lengths.clear();
    let blocks = (0..3).map(|_| Ok(minute.clone()));
    diarize_stream(blocks, |pcm| {
        lengths.push(pcm.len() / samples(60_000));
        Ok(Vec::new())
    })
    .unwrap();
    assert_eq!(lengths, [3]);
}

#[test]
fn a_voice_the_engine_itself_doubts_does_not_decide_a_line() {
    let mut doubted = span(0, 9_000, 1);
    doubted.score = Some(0.0);
    let mut sure = span(10_000, 19_000, 2);
    sure.score = Some(0.9);
    let track = Track::new(MeetingSource::System, 0, vec![doubted, sure]);
    let entries = vec![
        entry(MeetingSource::System, 0, 9_000, "doubted"),
        entry(MeetingSource::System, 10_000, 19_000, "sure"),
    ];
    let heard = attribute_lines(&entries, &[track]);
    assert_eq!(heard.lines[0].decision, Decision::Unclear);
    assert_eq!(
        heard.lines[0].scores[0].share, 1.0,
        "coverage stays coverage"
    );
    // The sure voice is the only decided one, so it is numbered first.
    assert_eq!(heard.lines[1].decision, Decision::Speaker { speaker: 1 });
    assert!((heard.lines[1].confidence.unwrap() - 0.9).abs() < 1e-6);
    assert_eq!(heard.spans.len(), 2, "the timed evidence is kept");
    assert_eq!(heard.spans[0].score, Some(0.0));
}

/// A speaker worker: a shell script standing in for another engine,
/// speaking the worker protocol on stdin and stdout.
#[cfg(unix)]
fn worker(body: &str) -> (std::path::PathBuf, std::path::PathBuf) {
    use std::os::unix::fs::PermissionsExt;
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let folder = std::env::temp_dir().join(format!(
        "hex-speaker-worker-{}-{}-{}",
        std::process::id(),
        crate::desktop::events::now_ms(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join("worker.sh");
    std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    (folder, path)
}

#[cfg(unix)]
const READY: &str = r#"echo '{"event":"ready","protocol":1,"worker":"fake-8spk 0.1"}'"#;

#[cfg(unix)]
fn serving(on_analyze: &str) -> String {
    format!(
        r#"{READY}
while read line; do
  case "$line" in
    *'"op":"load"'*) echo '{{"event":"loaded","embedder":{{"dim":2,"sha256":"embedder-sha"}}}}';;
    *'"op":"analyze"'*) {on_analyze};;
    *'"op":"shutdown"'*) echo '{{"event":"bye"}}'; exit 0;;
  esac
done"#
    )
}

#[cfg(unix)]
fn run_worker(
    engine: &mut WorkerEngine,
    cancelled: &AtomicBool,
) -> color_eyre::Result<(super::super::engine::TrackAnalysis, Vec<Progress>)> {
    let mut seen = Vec::new();
    let analysis = engine.analyze(
        std::path::Path::new("system.wav"),
        &[],
        &Gate::new(cancelled),
        &mut |progress| seen.push(progress),
    )?;
    Ok((analysis, seen))
}

#[cfg(unix)]
#[test]
fn a_worker_supplies_scored_spans_voice_embeddings_and_progress() {
    let (folder, path) = worker(&serving(
        r#"echo '{"event":"queued","job":"track-1"}'
      echo '{"event":"started","job":"track-1","total_sec":2.0}'
      echo '{"event":"progress","job":"track-1","done_sec":1.0,"total_sec":2.0}'
      echo '{"event":"something_new","job":"track-1"}'
      echo '{"event":"result","job":"track-1","spans":[{"start":0.0,"end":0.9,"speaker":4,"slot":1,"score":0.7,"overlap":false,"overlap_sec":0.0},{"start":0.9,"end":0.9,"speaker":5}],"speakers":[{"speaker":4,"speech_sec":0.9,"embedding":[1,0],"identity_confident":true}],"warnings":[]}'"#,
    ));
    let mut engine = WorkerEngine::new(path, Vec::new(), Some(serde_json::json!({"op": "load"})));
    let (analysis, progress) = run_worker(&mut engine, &AtomicBool::new(false)).unwrap();
    assert_eq!(analysis.spans.len(), 1, "an empty span is dropped");
    assert_eq!(analysis.spans[0].voice, 4);
    assert_eq!(analysis.spans[0].end_ms, 900);
    assert_eq!(analysis.spans[0].score, Some(0.7));
    assert_eq!(
        analysis.voices[0].embedding.as_deref(),
        Some(&[1.0, 0.0][..])
    );
    assert_eq!(analysis.embedding_model.as_deref(), Some("embedder-sha"));
    assert_eq!(
        progress,
        [
            Progress {
                done_ms: 0,
                total_ms: 2_000
            },
            Progress {
                done_ms: 1_000,
                total_ms: 2_000
            }
        ]
    );
    assert_eq!(engine.id(), "fake-8spk 0.1");
    drop(engine);
    std::fs::remove_dir_all(folder).unwrap();
}

#[cfg(unix)]
#[test]
fn a_worker_that_fails_speaks_another_protocol_or_prints_noise_fails_the_run_with_its_reason() {
    let cancelled = AtomicBool::new(false);
    let (one, failing) = worker("echo 'model file is corrupt' >&2; exit 3");
    let error = run_worker(
        &mut WorkerEngine::new(failing, Vec::new(), None),
        &cancelled,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("model file is corrupt"), "{error}");
    let (two, newer) = worker(r#"echo '{"event":"ready","protocol":2}'"#);
    assert!(run_worker(&mut WorkerEngine::new(newer, Vec::new(), None), &cancelled).is_err());
    let (three, noisy) = worker("echo hello");
    assert!(run_worker(&mut WorkerEngine::new(noisy, Vec::new(), None), &cancelled).is_err());
    let (four, erring) = worker(&serving(
        r#"echo '{"event":"error","code":"bad_audio","message":"not a WAV","fatal":false}'"#,
    ));
    let error = run_worker(&mut WorkerEngine::new(erring, Vec::new(), None), &cancelled)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("bad_audio") && error.contains("not a WAV"),
        "{error}"
    );
    for folder in [one, two, three, four] {
        std::fs::remove_dir_all(folder).unwrap();
    }
}

#[cfg(unix)]
#[test]
fn cancelling_stops_a_working_worker_and_its_whole_group() {
    let (folder, slow) = worker(&serving("sleep 30"));
    let cancelled = AtomicBool::new(false);
    let started = std::time::Instant::now();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            std::thread::sleep(std::time::Duration::from_millis(300));
            cancelled.store(true, std::sync::atomic::Ordering::Relaxed);
        });
        let mut engine = WorkerEngine::new(slow, Vec::new(), None);
        assert!(run_worker(&mut engine, &cancelled).is_err());
    });
    assert!(
        started.elapsed() < std::time::Duration::from_secs(5),
        "took {:?}",
        started.elapsed()
    );
    std::fs::remove_dir_all(folder).unwrap();
}

/// The review's adversaries: a worker that exits while a descendant keeps
/// its stdout open, before and after answering.
#[cfg(unix)]
#[test]
fn a_descendant_holding_the_pipe_never_keeps_a_run_alive() {
    // Answers, then leaves a sleeper holding stdout: the run returns at
    // once and the sleeper dies with the group.
    let (one, answers) = worker(&serving(
        r#"(sleep 30) &
      echo '{"event":"result","spans":[],"speakers":[]}'"#,
    ));
    let started = std::time::Instant::now();
    let mut engine = WorkerEngine::new(answers, Vec::new(), None);
    assert!(run_worker(&mut engine, &AtomicBool::new(false)).is_ok());
    drop(engine);
    assert!(
        started.elapsed() < std::time::Duration::from_secs(5),
        "took {:?}",
        started.elapsed()
    );
    // Exits without answering while a sleeper holds stdout; cancelling at
    // 300 ms ends the run, it does not wait for the sleeper.
    let (two, exits) = worker(&serving("(sleep 30) & exit 0"));
    let cancelled = AtomicBool::new(false);
    let started = std::time::Instant::now();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            std::thread::sleep(std::time::Duration::from_millis(300));
            cancelled.store(true, std::sync::atomic::Ordering::Relaxed);
        });
        let mut engine = WorkerEngine::new(exits, Vec::new(), None);
        assert!(run_worker(&mut engine, &cancelled).is_err());
    });
    assert!(
        started.elapsed() < std::time::Duration::from_secs(5),
        "took {:?}",
        started.elapsed()
    );
    for folder in [one, two] {
        std::fs::remove_dir_all(folder).unwrap();
    }
}

#[cfg(unix)]
#[test]
fn a_silent_or_endless_worker_fails_instead_of_hanging_or_filling_memory() {
    let (one, silent) = worker(&serving("sleep 30"));
    let mut engine = WorkerEngine::new(silent, Vec::new(), None);
    engine.silence = Some(std::time::Duration::from_millis(500));
    let started = std::time::Instant::now();
    let error = run_worker(&mut engine, &AtomicBool::new(false))
        .unwrap_err()
        .to_string();
    assert!(error.contains("said nothing"), "{error}");
    assert!(started.elapsed() < std::time::Duration::from_secs(5));
    drop(engine);
    // 40 MB without a newline: more than one line may hold.
    let (two, endless) = worker(&format!("{READY}\nhead -c 40000000 /dev/zero | tr '\\0' a"));
    let mut engine = WorkerEngine::new(endless, Vec::new(), None);
    let error = run_worker(&mut engine, &AtomicBool::new(false))
        .unwrap_err()
        .to_string();
    assert!(error.contains("longer than"), "{error}");
    drop(engine);
    for folder in [one, two] {
        std::fs::remove_dir_all(folder).unwrap();
    }
}

/// Protocol 3's host algorithm for live updates: spans stored under their
/// ids (a provisional one replaced or removed), voices merged, and a final
/// span never changed again, whatever a later update says.
#[test]
fn live_updates_follow_the_protocol_3_host_algorithm() {
    use super::super::engine::{LiveSpan, LiveTrack, LiveUpdate};
    let live = |sid, start_ms, end_ms, speaker, settled| LiveSpan {
        sid,
        start_ms,
        end_ms,
        speaker,
        score: None,
        overlap_ms: 0,
        settled,
    };
    let mut track = LiveTrack::default();
    track.apply(LiveUpdate {
        track: "system".into(),
        frontier_ms: 2_080,
        settled_until_ms: 1_000,
        spans: vec![live(1, 0, 1_000, 1, true), live(2, 1_200, 2_000, 2, false)],
        ..LiveUpdate::default()
    });
    assert_eq!(track.speaker_between(1_300, 1_900), Some((2, false)));
    track.apply(LiveUpdate {
        track: "system".into(),
        frontier_ms: 4_160,
        settled_until_ms: 2_600,
        spans: vec![
            live(2, 1_200, 2_600, 2, true),
            live(3, 3_000, 4_000, 3, false),
        ],
        merges: vec![(3, 2)],
        ..LiveUpdate::default()
    });
    assert_eq!(
        track.speaker_between(3_100, 3_900),
        Some((2, false)),
        "3 is 2"
    );
    assert_eq!(track.speaker_between(1_300, 2_500), Some((2, true)));
    // A final span is never replaced or removed; a provisional one is.
    track.apply(LiveUpdate {
        track: "system".into(),
        frontier_ms: 5_200,
        settled_until_ms: 2_000,
        spans: vec![live(1, 0, 900, 9, true)],
        remove: vec![1, 3],
        ..LiveUpdate::default()
    });
    let spans = track.spans();
    assert_eq!(
        spans
            .iter()
            .map(|span| (span.sid, span.start_ms, span.end_ms, span.speaker))
            .collect::<Vec<_>>(),
        [(1, 0, 1_000, 1), (2, 1_200, 2_600, 2)]
    );
    assert_eq!(track.settled_until_ms, 2_600, "never goes back");
    assert_eq!(track.frontier_ms, 5_200);
}

#[cfg(unix)]
#[test]
fn a_worker_streams_live_updates_for_a_track() {
    use super::super::worker::Worker;
    let (folder, path) = worker(&format!(
        r#"{READY}
while read line; do
  case "$line" in
    *'"op":"live_open"'*) echo '{{"event":"live_opened","track":"system","sample_rate":16000}}';;
    *'"op":"live_audio"'*) echo '{{"event":"live_update","track":"system","generation":"9f","seq":3,"frontier":1.04,"settled_until":0.5,"received":1.1,"accepted_samples":17600,"spans":[{{"sid":1,"start":0.0,"end":0.5,"speaker":1,"slot":0,"epoch":0,"score":0.8,"overlap":false,"overlap_sec":0.0,"state":"final"}},{{"sid":2,"start":0.6,"end":1.0,"speaker":3,"slot":1,"epoch":0,"score":0.6,"overlap":false,"overlap_sec":0.0,"state":"provisional"}}],"remove":[7],"merges":[{{"from":2,"into":3,"reason":"returning_voice"}}],"voices":[],"compute_ms":3.0}}';;
  esac
done"#
    ));
    let cancelled = AtomicBool::new(false);
    let gate = Gate::new(&cancelled);
    let mut worker = match Worker::spawn(&path, &[], &gate) {
        Ok(worker) => worker,
        Err(_) => panic!("the worker should start"),
    };
    assert!(
        worker
            .open_live(
                "system",
                0.0,
                None,
                std::time::Instant::now() + std::time::Duration::from_secs(5)
            )
            .is_ok()
    );
    worker.live_audio("system", &[0_i16; 1_600]).unwrap();
    let update = match worker.live_update(&gate, std::time::Duration::from_secs(5)) {
        Ok(Some(update)) => update,
        _ => panic!("an update should arrive"),
    };
    assert_eq!(update.frontier_ms, 1_040);
    assert_eq!(update.settled_until_ms, 500);
    assert!(update.spans[0].settled && update.spans[0].sid == 1);
    assert!(!update.spans[1].settled && update.spans[1].end_ms == 1_000);
    assert_eq!(update.remove, [7]);
    assert_eq!(update.merges, [(2, 3)]);
    drop(worker);
    std::fs::remove_dir_all(folder).unwrap();
}

/// A run as `WorkerEngine::analyze` makes it, on its own thread, so a test
/// can tell a hang from an answer: `None` when it didn't answer in `limit`.
#[cfg(unix)]
fn answered_within(
    path: std::path::PathBuf,
    cancel_after: Option<std::time::Duration>,
    limit: std::time::Duration,
) -> Option<(Result<(), String>, std::time::Duration)> {
    use std::sync::Arc;
    let cancelled = Arc::new(AtomicBool::new(false));
    if let Some(after) = cancel_after {
        let cancelled = cancelled.clone();
        std::thread::spawn(move || {
            std::thread::sleep(after);
            cancelled.store(true, std::sync::atomic::Ordering::Relaxed);
        });
    }
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let started = std::time::Instant::now();
        let mut engine = WorkerEngine::new(path, Vec::new(), None);
        let result = run_worker(&mut engine, &cancelled)
            .map(|_| ())
            .map_err(|error| error.to_string());
        drop(engine);
        let _ = sender.send((result, started.elapsed()));
    });
    receiver.recv_timeout(limit).ok()
}

/// The second review's N4: a worker that closes its output but stays
/// alive. Cancel reaches it at once; without a cancel the run fails within
/// seconds and the worker is killed, instead of Hex waiting for it to exit.
#[cfg(unix)]
#[test]
fn a_worker_that_closes_its_output_and_lives_on_is_neither_waited_for_nor_left() {
    use std::time::Duration;
    let (folder, path) = worker(&format!("{READY}\nread request\nexec 1>&-\nexec sleep 60"));
    let (result, took) = answered_within(
        path.clone(),
        Some(Duration::from_millis(300)),
        Duration::from_secs(10),
    )
    .expect("a cancelled run answers");
    assert!(result.is_err());
    assert!(took < Duration::from_secs(3), "cancel took {took:?}");
    let (result, took) =
        answered_within(path, None, Duration::from_secs(10)).expect("the run answers");
    let error = result.unwrap_err();
    assert!(error.contains("closed its output"), "{error}");
    assert!(took < Duration::from_secs(6), "took {took:?}");
    std::fs::remove_dir_all(folder).unwrap();
}

/// N4: a storm of events Hex doesn't know is a broken worker, not a busy
/// one: the run fails instead of looking alive forever.
#[cfg(unix)]
#[test]
fn a_storm_of_unknown_events_fails_the_run() {
    use std::time::Duration;
    let (folder, path) = worker(&format!(
        "{READY}\nread request\ni=0\nwhile [ $i -lt 20000 ]; do echo '{{\"event\":\"weird\"}}'; i=$((i+1)); done\nexec sleep 60"
    ));
    let (result, _) =
        answered_within(path, None, Duration::from_secs(20)).expect("the run answers");
    let error = result.unwrap_err();
    assert!(error.contains("doesn't know"), "{error}");
    std::fs::remove_dir_all(folder).unwrap();
}

/// N4: 512 valid 256 KiB events (128 MiB) that Hex does not take yet stay
/// within a small byte budget: the reader stops and the worker waits on its
/// pipe. Measured as the bytes the worker's reader holds, not this
/// process's memory, so it holds however the tests are run (one process per
/// test, or all in one as `cargo test` does).
#[cfg(unix)]
#[test]
fn a_worker_flooding_valid_events_cannot_fill_hex_memory() {
    use super::super::worker::Worker;
    let (folder, path) = worker(&format!(
        "{READY}\npad=$(head -c 262144 /dev/zero | tr '\\0' a)\ni=0\nwhile [ $i -lt 512 ]; do echo \"{{\\\"event\\\":\\\"ready\\\",\\\"protocol\\\":1,\\\"worker\\\":\\\"$pad\\\"}}\"; i=$((i+1)); done\nexec sleep 60"
    ));
    let cancelled = AtomicBool::new(false);
    let gate = Gate::new(&cancelled);
    let worker = match Worker::spawn(&path, &[], &gate) {
        Ok(worker) => worker,
        Err(_) => panic!("the worker should start"),
    };
    let mut most = 0;
    for _ in 0..30 {
        std::thread::sleep(std::time::Duration::from_millis(100));
        most = most.max(worker.queued());
    }
    drop(worker);
    std::fs::remove_dir_all(folder).unwrap();
    // The 1 MiB budget plus the one line that may cross it.
    assert!(most > 0, "the worker's events were read");
    assert!(
        most <= 1024 * 1024 + 300 * 1024,
        "{most} bytes of unread events held"
    );
}

/// N4: a worker that never reads its input can't trap Hex in a write: the
/// request gives up after its wait, and dropping the worker returns
/// promptly with the worker killed.
#[cfg(unix)]
#[test]
fn a_worker_that_never_reads_cannot_trap_a_write() {
    use super::super::worker::Worker;
    use std::time::{Duration, Instant};
    let (folder, path) = worker(&format!("{READY}\nexec sleep 60"));
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let cancelled = AtomicBool::new(false);
        let gate = Gate::new(&cancelled);
        let mut worker = match Worker::spawn(&path, &[], &gate) {
            Ok(worker) => worker,
            Err(_) => panic!("the worker should start"),
        };
        worker.send_wait = Duration::from_millis(500);
        let started = Instant::now();
        let mut failed = false;
        for _ in 0..8 {
            if worker.live_audio("system", &vec![0_i16; 300_000]).is_err() {
                failed = true;
                break;
            }
        }
        drop(worker);
        let _ = sender.send((failed, started.elapsed()));
    });
    let (failed, took) = receiver
        .recv_timeout(Duration::from_secs(15))
        .expect("writing to a worker that doesn't read never hangs");
    assert!(failed, "the write gave up");
    assert!(took < Duration::from_secs(8), "took {took:?}");
    std::fs::remove_dir_all(folder).unwrap();
}

/// The third review's F4: a worker flooding valid events fills the byte
/// budget; dropping it ends every pipe thread (their waits see the worker
/// close), three times over, so failed runs never accumulate threads.
#[cfg(unix)]
#[test]
fn dropping_a_flooding_worker_ends_every_pipe_thread_every_time() {
    use super::super::worker::Worker;
    use std::time::{Duration, Instant};
    let (folder, path) = worker(&format!(
        "{READY}\npad=$(head -c 262144 /dev/zero | tr '\\0' a)\ni=0\nwhile [ $i -lt 512 ]; do echo \"{{\\\"event\\\":\\\"ready\\\",\\\"protocol\\\":1,\\\"worker\\\":\\\"$pad\\\"}}\"; i=$((i+1)); done\nexec sleep 60"
    ));
    let cancelled = AtomicBool::new(false);
    let gate = Gate::new(&cancelled);
    for round in 0..3 {
        let worker = match Worker::spawn(&path, &[], &gate) {
            Ok(worker) => worker,
            Err(_) => panic!("the worker should start"),
        };
        let until = Instant::now() + Duration::from_secs(5);
        while worker.queued() < 512 * 1024 && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(worker.queued() > 0, "round {round}: the budget filled");
        let threads = worker.threads();
        drop(worker);
        let until = Instant::now() + Duration::from_secs(3);
        while threads.strong_count() > 0 && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(
            threads.strong_count(),
            0,
            "round {round}: a pipe thread outlived its worker"
        );
    }
    std::fs::remove_dir_all(folder).unwrap();
}

/// A protocol 3 worker as `hexspk-worker` behaves: ready (protocol 3),
/// load (both models by path and SHA-256), analyze with its generation,
/// then "who said each line" (`attribute`); the result keeps the
/// generation, span ids, the audio's SHA-256 and the engine's own verdict
/// on each line with its clean speech. No line is embedded while analyzing
/// (`cosine` stays empty): a line's clean speech is embedded (`embed`) only
/// when it is corrected.
#[cfg(unix)]
#[test]
fn a_protocol_3_worker_answers_who_said_each_line_with_its_evidence() {
    let (folder, path) = worker(
        r#"echo '{"event":"ready","protocol":3,"worker":"hexspk-worker 0.1.0","seq":0}'
while read line; do
  case "$line" in
    *'"op":"load"'*) echo '{"event":"loaded","id":"load","loaded":true,"device":"cpu","embedder":{"sha256":"98daf9bc","dim":2},"seq":1}';;
    *'"op":"analyze"'*) echo '{"event":"queued","id":"track-1","job":"track-1","generation":"g-abc","seq":2}'
       echo '{"event":"started","job":"track-1","generation":"g-abc","total_sec":4.0,"seq":3}'
       echo '{"event":"result","job":"track-1","generation":"g-abc","terminal":true,"complete":true,"retained":true,"spans":[{"sid":1,"start":0.0,"end":2.0,"speaker":1,"slot":0,"epoch":0,"score":0.9,"overlap":false,"overlap_sec":0.0},{"sid":2,"start":2.2,"end":4.0,"speaker":2,"slot":1,"epoch":0,"score":0.8,"overlap":true,"overlap_sec":0.3}],"voices":[{"speaker":1,"embedding":[1.0,0.0],"embedding_sec":12.0,"seeds":[{"key":"generation:g0/1","cosine":0.9}]},{"speaker":2,"embedding":[0.0,1.0],"embedding_sec":9.0,"seeds":[]}],"model":{"protocol":3},"settings":{"seeds":0},"source":{"audio_sha256":"aa11"},"seq":4}';;
    *'"op":"attribute"'*) echo '{"event":"attribution","id":"x","job":"track-1","generation":"g-abc","results":[{"start":0.0,"end":2.0,"speaker":1,"activity":0.9,"margin":0.8,"speech_sec":1.9,"breakdown":[{"speaker":1,"sec":1.9}]},{"start":2.2,"end":4.0,"speaker":null,"reason":"ambiguous","speech_sec":1.6,"breakdown":[{"speaker":2,"sec":0.9},{"speaker":1,"sec":0.7}]}],"seq":5}';;
    *'"op":"embed"'*) touch "$(dirname "$0")/embedded"
       echo '{"event":"queued","job":"e","generation":"g-e","seq":6}'
       echo '{"event":"embeddings","job":"e","generation":"g-e","terminal":true,"model_sha256":"98daf9bc","dim":2,"pooled":false,"seconds":[2.0],"vectors":[[0.99388,0.11043]],"seq":7}';;
    *'"op":"release"'*) echo '{"event":"released","seq":8}';;
    *'"op":"shutdown"'*) echo '{"event":"bye","seq":9}'; exit 0;;
  esac
done"#,
    );
    let cancelled = AtomicBool::new(false);
    let mut engine = WorkerEngine::new(
        path.clone(),
        Vec::new(),
        Some(serde_json::json!({"op": "load", "id": "load"})),
    );
    let analysis = engine
        .analyze(
            std::path::Path::new("system.wav"),
            &[(0, 2_000), (2_200, 4_000)],
            &Gate::new(&cancelled),
            &mut |_| {},
        )
        .unwrap();
    drop(engine);
    assert!(
        !folder.join("embedded").exists(),
        "no line is embedded while analyzing"
    );
    // A corrected line's clean speech, embedded on demand.
    use super::super::evidence::{LineEmbedder, WorkerEmbedder, pooled_cosine};
    let mut embedder = WorkerEmbedder::new(
        path.clone(),
        Vec::new(),
        Some(serde_json::json!({"op": "load", "id": "load"})),
    );
    let (model, vectors) = embedder
        .embed(std::path::Path::new("system.wav"), &[(0.0, 2.0)])
        .unwrap();
    drop(embedder);
    std::fs::remove_dir_all(folder).unwrap();
    assert_eq!(model.as_deref(), Some("98daf9bc"));
    let cosine = pooled_cosine(&[(0, 2_000)], &vectors, &[1.0, 0.0]).unwrap();
    assert!((cosine - 0.9939).abs() < 0.001, "{cosine}");
    assert_eq!(analysis.extra.worker_generation.as_deref(), Some("g-abc"));
    assert_eq!(analysis.extra.audio_sha256.as_deref(), Some("aa11"));
    assert_eq!(analysis.extra.sids, [1, 2]);
    assert_eq!(analysis.extra.overlap_ms, [0, 300]);
    assert_eq!(analysis.voices.len(), 2);
    assert_eq!(analysis.extra.voices[0].seeds[0].0, "generation:g0/1");
    let lines = &analysis.extra.lines;
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0].speaker, Some(1));
    assert_eq!(lines[0].clean_ms, Some(2_000));
    assert_eq!(lines[0].cosine, None, "computed only once corrected");
    assert_eq!(lines[1].speaker, None);
    assert_eq!(lines[1].reason.as_deref(), Some("ambiguous"));
    assert_eq!(lines[1].clean_ms, None, "two people speak: no vote");
}

/// A protocol 3 worker whose models fail to load: the run fails with the
/// worker's reason, recorded for the pane, and the meeting keeps its
/// transcript with its plain labels (Hex carries on without speakers).
#[cfg(unix)]
#[test]
fn a_model_that_fails_to_load_leaves_the_meeting_without_speakers() {
    let (folder, path) = worker(
        r#"echo '{"event":"ready","protocol":3,"worker":"hexspk-worker 0.1.0","seq":0}'
while read line; do
  case "$line" in
    *'"op":"load"'*) echo '{"event":"error","id":"load","code":"model_hash_mismatch","message":"the diarizer file does not match its sha256","fatal":false,"loaded":false,"seq":1}';;
    *'"op":"shutdown"'*) exit 0;;
  esac
done"#,
    );
    let meeting = super::Meeting::new(&super::call());
    let mut engine = WorkerEngine::new(
        path,
        Vec::new(),
        Some(serde_json::json!({"op": "load", "id": "load"})),
    );
    super::super::job::run(&meeting.directory, &mut engine, &AtomicBool::new(false));
    drop(engine);
    std::fs::remove_dir_all(folder).unwrap();
    let (entries, voices) = meeting.read();
    assert!(
        voices
            .error
            .as_deref()
            .is_some_and(|error| error.contains("model_hash_mismatch")),
        "{:?}",
        voices.error
    );
    assert!(entries.iter().all(|entry| entry.voice.is_none()));
    assert_eq!(meeting.labels(), ["Them", "You", "Them", "Them"]);
}

/// Protocol 3 pausing: while dictation is busy Hex asks the worker to pause
/// its jobs (`jobs_pause`, which its reader acts on at once) and resumes
/// them when dictation is done, instead of stopping the process.
#[cfg(unix)]
#[test]
fn a_protocol_3_job_is_paused_by_request_while_dictation_is_busy() {
    use std::sync::Arc;
    use std::sync::atomic::Ordering;
    let (folder, path) = worker(
        r#"echo '{"event":"ready","protocol":3,"worker":"hexspk-worker 0.1.0","seq":0}'
log="$(dirname "$0")/requests.log"
while read line; do
  case "$line" in
    *'"op":"analyze"'*) echo analyze >> "$log"; echo '{"event":"queued","job":"track-1","generation":"g1","seq":1}'
       echo '{"event":"started","job":"track-1","generation":"g1","total_sec":1.0,"seq":2}';;
    *'"op":"jobs_pause"'*) echo pause >> "$log"; echo '{"event":"jobs_paused","paused":true,"seq":3}';;
    *'"op":"jobs_resume"'*) echo resume >> "$log"; echo '{"event":"jobs_resumed","paused":false,"seq":4}'
       echo '{"event":"result","job":"track-1","generation":"g1","terminal":true,"spans":[{"sid":1,"start":0.0,"end":1.0,"speaker":1}],"voices":[],"seq":5}';;
    *'"op":"shutdown"'*) exit 0;;
  esac
done"#,
    );
    let busy = Arc::new(AtomicBool::new(false));
    let (sender, receiver) = std::sync::mpsc::channel();
    {
        let (busy, path) = (busy.clone(), path.clone());
        std::thread::spawn(move || {
            let cancelled = AtomicBool::new(false);
            let gate = Gate::with_dictation(&cancelled, &busy);
            let mut engine = WorkerEngine::new(path, Vec::new(), None);
            let result = engine
                .analyze(std::path::Path::new("system.wav"), &[], &gate, &mut |_| {})
                .map(|analysis| analysis.spans.len());
            drop(engine);
            let _ = sender.send(result.map_err(|error| error.to_string()));
        });
    }
    let log = folder.join("requests.log");
    let said = |what: &str| {
        let until = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !std::fs::read_to_string(&log).is_ok_and(|text| text.contains(what))
            && std::time::Instant::now() < until
        {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        std::fs::read_to_string(&log).is_ok_and(|text| text.contains(what))
    };
    assert!(said("analyze"), "the job started");
    // Dictation starts in the middle of the job.
    busy.store(true, Ordering::Relaxed);
    assert!(said("pause"), "the worker was asked to pause");
    assert!(
        receiver
            .recv_timeout(std::time::Duration::from_millis(300))
            .is_err(),
        "no result while paused"
    );
    busy.store(false, Ordering::Relaxed);
    let result = receiver
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("resumed and finished");
    assert_eq!(result, Ok(1));
    assert_eq!(
        std::fs::read_to_string(&log).unwrap(),
        "analyze\npause\nresume\n"
    );
    std::fs::remove_dir_all(folder).unwrap();
}

/// A worker that closed its output behind a full event queue is dropped at
/// once: the reader's last record waits only until the worker is closed
/// (core review 4, F4: it took the whole 2 s grace).
#[cfg(unix)]
#[test]
fn a_worker_that_closed_its_output_behind_a_full_queue_is_dropped_at_once() {
    use super::super::worker::Worker;
    use std::time::{Duration, Instant};
    let (folder, path) = worker(&format!(
        "{READY}\ni=0\nwhile [ $i -lt 8 ]; do echo '{{\"event\":\"ready\",\"protocol\":1}}'; i=$((i+1)); done\nexec 1>&-\ntouch \"$(dirname \"$0\")/closed\"\nexec sleep 60"
    ));
    let cancelled = AtomicBool::new(false);
    let gate = Gate::new(&cancelled);
    let worker = match Worker::spawn(&path, &[], &gate) {
        Ok(worker) => worker,
        Err(_) => panic!("the worker should start"),
    };
    let until = Instant::now() + Duration::from_secs(4);
    while !folder.join("closed").exists() && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(folder.join("closed").exists());
    std::thread::sleep(Duration::from_millis(90));
    let started = Instant::now();
    drop(worker);
    let elapsed = started.elapsed();
    std::fs::remove_dir_all(folder).unwrap();
    assert!(
        elapsed < Duration::from_secs(1),
        "dropping took {elapsed:?}"
    );
}

/// Protocol 3.1 and naming rules 1.1: an answer about another analysis, or
/// embeddings from another embedder than the one loaded, never vote (core
/// review 4, section 5: both still gave a cosine of 1.0).
#[cfg(unix)]
#[test]
fn evidence_about_another_analysis_or_from_another_embedder_never_votes() {
    let reply = |attribution_generation: &str, embedder: &str| {
        format!(
            r#"echo '{{"event":"ready","protocol":3,"protocol_minor":1}}'
while read line; do
  case "$line" in
    *'"op":"load"'*) echo '{{"event":"loaded","loaded":true,"embedder":{{"sha256":"one"}}}}';;
    *'"op":"analyze"'*) echo '{{"event":"queued","generation":"current"}}'
       echo '{{"event":"result","generation":"current","terminal":true,"spans":[{{"sid":1,"start":0.0,"end":2.0,"speaker":1}}],"voices":[{{"speaker":1,"embedding":[1.0,0.0],"embedding_sec":2.0,"identity_confident":false}}],"model":{{"embedder_sha256":"one"}}}}';;
    *'"op":"attribute"'*) echo '{{"event":"attribution","generation":"{attribution_generation}","results":[{{"start":0.0,"end":2.0,"speaker":1,"speech_sec":2.0,"breakdown":[{{"speaker":1,"sec":2.0}}]}}]}}';;
    *'"op":"embed"'*) echo '{{"event":"queued","generation":"embedding"}}'
       echo '{{"event":"embeddings","generation":"embedding","terminal":true,"model_sha256":"{embedder}","vectors":[[1.0,0.0]]}}';;
    *'"op":"shutdown"'*) exit 0;;
  esac
done"#
        )
    };
    // Analysis, then the line's clean speech embedded as a line fix does.
    let run = |body: String| {
        use super::super::evidence::{LineEmbedder, WorkerEmbedder, pooled_cosine};
        let (folder, path) = worker(&body);
        let cancelled = AtomicBool::new(false);
        let load = serde_json::json!({"op": "load"});
        let mut engine = WorkerEngine::new(path.clone(), Vec::new(), Some(load.clone()));
        let result = engine.analyze(
            std::path::Path::new("source.wav"),
            &[(0, 2_000)],
            &Gate::new(&cancelled),
            &mut |_| {},
        );
        drop(engine);
        let result = result.map(|analysis| {
            let mut embedder = WorkerEmbedder::new(path, Vec::new(), Some(load));
            let embedded = embedder.embed(std::path::Path::new("source.wav"), &[(0.0, 2.0)]);
            let voice = analysis.voices[0].embedding.clone().unwrap();
            embedded
                .ok()
                .filter(|(model, _)| model.as_deref() == Some("one"))
                .and_then(|(_, vectors)| pooled_cosine(&[(0, 2_000)], &vectors, &voice))
        });
        std::fs::remove_dir_all(folder).unwrap();
        result
    };
    assert_eq!(
        run(reply("current", "one")).unwrap(),
        Some(1.0),
        "matching evidence votes"
    );
    assert!(
        run(reply("old", "one")).is_err(),
        "an answer about another analysis"
    );
    assert_eq!(
        run(reply("current", "other")).unwrap(),
        None,
        "another embedder's vector"
    );
}

/// Protocol 3.1: a refused control has no effect, so a refused pause is
/// asked again and the job still finishes (core review 4, section 5: it
/// failed the run).
#[cfg(unix)]
#[test]
fn a_refused_pause_is_asked_again_and_the_job_finishes() {
    use std::time::Duration;
    let (folder, path) = worker(
        r#"echo '{"event":"ready","protocol":3,"protocol_minor":1}'
while read line; do
  case "$line" in
    *'"op":"analyze"'*) echo '{"event":"queued","generation":"current"}'; touch "$(dirname "$0")/analyzing";;
    *'"op":"jobs_pause"'*)
      if [ -e "$(dirname "$0")/refused" ]; then
        touch "$(dirname "$0")/retried"
        echo '{"event":"jobs_paused"}'
        echo '{"event":"result","generation":"current","terminal":true,"spans":[]}'
      else
        touch "$(dirname "$0")/refused"
        echo '{"event":"error","code":"bad_request","rejected":true,"message":"control refused"}'
      fi;;
  esac
done"#,
    );
    let cancelled = AtomicBool::new(false);
    let busy = AtomicBool::new(false);
    let result = std::thread::scope(|scope| {
        let mut worker =
            match super::super::worker::Worker::spawn(&path, &[], &Gate::new(&cancelled)) {
                Ok(worker) => worker,
                Err(_) => panic!("the worker should start"),
            };
        worker.silence = Duration::from_secs(2);
        let marker = folder.join("analyzing");
        let busy = &busy;
        scope.spawn(move || {
            for _ in 0..100 {
                if marker.exists() {
                    busy.store(true, std::sync::atomic::Ordering::Relaxed);
                    std::thread::sleep(Duration::from_millis(500));
                    busy.store(false, std::sync::atomic::Ordering::Relaxed);
                    return;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        });
        worker
            .analyze(
                "example",
                std::path::Path::new("source.wav"),
                &Gate::with_dictation(&cancelled, busy),
                &mut |_| {},
            )
            .is_ok()
    });
    let (refused, retried) = (
        folder.join("refused").exists(),
        folder.join("retried").exists(),
    );
    std::fs::remove_dir_all(folder).unwrap();
    assert!(
        refused && retried && result,
        "refused={refused} retried={retried} finished={result}"
    );
}
