//! Live labels during a call (Labs › Speakers in meetings): the session's
//! numbering, the 30 s bound, a worker dying mid-call, dictation pausing
//! the work, the projection readers see, and the after-call pass keeping
//! live numbers.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use super::super::super::{AudioPacket, MeetingSource, TranscriptEntry};
use super::super::engine::{LiveSpan, LiveUpdate};
use super::super::live::{
    self, FINISH_AFTER, Launch, LiveFile, LiveSpanOut, LiveSpeakers, LiveState, MOST_WAITING,
    Session, Why,
};
use super::super::projection::State;
use super::super::worker::{WireSeed, WireVoice};
use super::{Meeting, call, entry, two_voices};

fn span(sid: u64, start_ms: u64, end_ms: u64, speaker: u32, settled: bool) -> LiveSpan {
    LiveSpan {
        sid,
        start_ms,
        end_ms,
        speaker,
        score: None,
        overlap_ms: 0,
        settled,
    }
}

fn update(frontier_ms: u64, settled_until_ms: u64, spans: Vec<LiveSpan>) -> LiveUpdate {
    LiveUpdate {
        track: "system".into(),
        frontier_ms,
        settled_until_ms,
        spans,
        ..LiveUpdate::default()
    }
}

fn voice(speaker: u32, embedding: Option<Vec<f32>>, seeds: &[(&str, f32)]) -> WireVoice {
    WireVoice {
        speaker,
        embedding,
        embedding_sec: Some(10.0),
        identity_confident: true,
        seeds: seeds
            .iter()
            .map(|(key, cosine)| WireSeed {
                key: (*key).into(),
                cosine: *cosine,
            })
            .collect(),
    }
}

fn numbers(file: &LiveFile) -> Vec<Option<u32>> {
    file.spans.iter().map(|span| span.speaker).collect()
}

fn labels(entries: &[TranscriptEntry], voices: &super::super::Voices) -> Vec<String> {
    entries
        .iter()
        .map(|entry| voices.label_of(entry).english())
        .collect()
}

#[test]
fn voices_are_numbered_by_first_appearance_and_never_renumbered() {
    let mut session = Session::new();
    session.opened(0);
    session.update(
        update(
            2_080,
            0,
            vec![span(1, 0, 1_000, 3, false), span(2, 1_000, 2_000, 1, false)],
        ),
        33_280,
        &[],
    );
    assert_eq!(numbers(&session.file(None, None)), [Some(1), Some(2)]);
    // The engine finds its voice 3 is its voice 1 coming back: the merged
    // voice's number is retired, the other keeps its own, a new voice
    // takes the next number, never a retired one.
    let mut merged = update(
        3_120,
        1_000,
        vec![span(1, 0, 1_000, 1, true), span(3, 2_000, 3_000, 5, false)],
    );
    merged.merges = vec![(3, 1)];
    session.update(merged, 49_920, &[]);
    let file = session.file(None, None);
    assert_eq!(numbers(&file), [Some(2), Some(2), Some(3)]);
    assert_eq!(file.next_number, 4);
    assert_eq!(file.state, LiveState::Running);
    assert!(file.spans[0].settled && !file.spans[2].settled);
}

#[test]
fn readers_see_live_numbers_unclear_and_the_source_label_before_any_evidence() {
    let live = LiveFile {
        version: 1,
        frontier_ms: 7_000,
        next_number: 3,
        spans: vec![
            LiveSpanOut {
                start_ms: 0,
                end_ms: 2_000,
                speaker: Some(2),
                settled: true,
            },
            // A restarted worker's voice not known yet.
            LiveSpanOut {
                start_ms: 4_000,
                end_ms: 6_000,
                speaker: None,
                settled: false,
            },
        ],
        ..LiveFile::default()
    };
    let mut entries = call();
    let voices = live::project_live(&live, &mut entries);
    assert_eq!(
        labels(&entries, &voices),
        ["Speaker 2", "You", "Speaker unclear", "Them"],
        "the microphone stays You; a line past what the engine heard keeps Them"
    );
    assert_eq!(voices.state, State::Live { stopped: None });
    assert!(
        !voices.writable,
        "nothing is named or fixed during the call"
    );
    assert_eq!(voices.questions(), 0);
}

#[test]
fn the_live_file_starts_the_system_track_where_the_transcript_timeline_says() {
    // The microphone's first audio arrived 1.5 s before the system's: the
    // transcript's timeline starts there, so live times move by 1.5 s.
    let live = LiveFile {
        system_first_arrival_us: Some(10_500_000),
        microphone_first_arrival_us: Some(9_000_000),
        frontier_ms: 20_000,
        spans: vec![LiveSpanOut {
            start_ms: 0,
            end_ms: 2_000,
            speaker: Some(1),
            settled: true,
        }],
        ..LiveFile::default()
    };
    assert_eq!(live.shift_ms(), 1_500);
    let mut entries = vec![
        entry(MeetingSource::System, 0, 1_000, "early"),
        entry(MeetingSource::System, 1_600, 3_400, "on time"),
    ];
    let voices = live::project_live(&live, &mut entries);
    assert_eq!(
        labels(&entries, &voices),
        ["Them", "Speaker 1"],
        "a line before the shifted voice is not given it"
    );
}

#[test]
fn more_than_thirty_seconds_waiting_stops_live_labels_for_the_call_once() {
    let mut session = Session::new();
    session.opened(0);
    session.captured(&vec![0; MOST_WAITING as usize]);
    session.check_bound();
    assert_eq!(session.stopped, None, "exactly 30 s may wait");
    session.captured(&[0; 16]);
    session.check_bound();
    assert_eq!(session.stopped, Some(Why::Behind));
    let file = session.file(None, None);
    assert_eq!(file.state, LiveState::Stopped);
    assert_eq!(file.message.as_deref(), Some(FINISH_AFTER));
    let mut entries = call();
    let voices = live::project_live(&file, &mut entries);
    assert_eq!(
        voices.state,
        State::Live {
            stopped: Some(FINISH_AFTER.into())
        }
    );
    // Said once: a second reason does not replace the first.
    session.stop(Why::Dropped);
    assert_eq!(session.stopped, Some(Why::Behind));
}

#[test]
fn a_restarted_worker_keeps_numbers_by_its_seeds_and_drops_provisional_evidence() {
    let mut session = Session::new();
    session.opened(0);
    session.captured(&vec![0; 3 * 16_000]);
    session.piece_sent(3 * 16_000);
    session.update(
        update(
            3_000,
            1_500,
            vec![
                span(1, 0, 1_000, 1, true),
                span(2, 1_000, 1_400, 2, true),
                span(3, 1_500, 2_500, 1, false),
            ],
        ),
        48_000,
        &[
            voice(1, Some(vec![1.0, 0.0]), &[]),
            voice(2, Some(vec![0.0, 1.0]), &[]),
        ],
    );
    let t0 = session.died();
    assert_eq!(
        t0, 24_000,
        "the next generation starts at the last settled point"
    );
    let seeds = session.seeds();
    assert_eq!(seeds.len(), 2, "the voices heard so far");
    assert_eq!(seeds[0]["key"], "speaker-1");
    assert_eq!(seeds[1]["key"], "speaker-2");
    assert_eq!(
        session.waiting(),
        0,
        "sending audio again is catching up, not falling behind"
    );
    session.opened(t0);
    session.update(
        update(
            3_000,
            1_500,
            vec![
                span(1, 1_500, 2_000, 7, false),
                span(2, 2_000, 2_400, 8, false),
                span(3, 2_400, 2_900, 9, false),
            ],
        ),
        24_000,
        &[
            // Clearly speaker 1 again.
            voice(
                7,
                Some(vec![1.0, 0.0]),
                &[("speaker-1", 0.95), ("speaker-2", 0.3)],
            ),
            // No embedding yet: neither old nor new.
            voice(8, None, &[]),
            // Too close between two earlier voices: a new voice.
            voice(
                9,
                Some(vec![0.7, 0.7]),
                &[("speaker-1", 0.62), ("speaker-2", 0.6)],
            ),
        ],
    );
    let file = session.file(None, None);
    assert_eq!(file.restarts, 1);
    assert_eq!(
        file.spans
            .iter()
            .map(|span| (span.start_ms, span.speaker))
            .collect::<Vec<_>>(),
        [
            (0, Some(1)),
            (1_000, Some(2)),
            (1_500, Some(1)),
            (2_000, None),
            (2_400, Some(3)),
        ],
        "the dead worker's provisional span after its settled point is gone"
    );
}

// ------------------------------------------------- the live thread, for real

/// A stand-in `hexspk-worker` for live tracks: one update per audio piece
/// (one span per second, voice 1), a death after `die_after` pieces in each
/// of its first `die_lives` lives, and, when opened with seeds, a voice
/// that sounds like speaker 1. Every request is logged.
#[cfg(unix)]
fn live_worker(die_after: u32, die_lives: u32) -> (PathBuf, PathBuf) {
    use std::os::unix::fs::PermissionsExt;
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let folder = std::env::temp_dir().join(format!(
        "hex-live-worker-{}-{}-{}",
        std::process::id(),
        crate::desktop::events::now_ms(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join("worker.sh");
    let script = format!(
        r#"#!/bin/sh
dir="$(dirname "$0")"
echo x >> "$dir/lives"; life=$(wc -l < "$dir/lives" | tr -d ' ')
echo '{{"event":"ready","protocol":3,"protocol_minor":1,"worker":"fake-live 0.1"}}'
n=0; t0=0; voice=1; seeds=''
while read line; do
  case "$line" in
    *'"op":"live_audio"'*) echo '"op":"live_audio"' >> "$dir/requests.log";;
    *) echo "$line" >> "$dir/requests.log";;
  esac
  case "$line" in
    *'"op":"load"'*) echo '{{"event":"loaded","embedder":{{"dim":2,"sha256":"emb"}}}}';;
    *'"op":"live_open"'*)
      t0=$(echo "$line" | sed 's/.*"t0_sec":\([0-9.e-]*\).*/\1/')
      case "$line" in *'"seeds"'*) voice=4; seeds='{{"key":"speaker-1","cosine":0.97}}';; esac
      echo '{{"event":"live_opened","track":"system","generation":"g'$life'"}}';;
    *'"op":"live_audio"'*)
      n=$((n+1))
      if [ "$life" -le {die_lives} ] && [ "$n" -ge {die_after} ]; then exit 1; fi
      s=$(awk "BEGIN{{print $t0+$n-1}}"); e=$(awk "BEGIN{{print $t0+$n-0.1}}"); f=$(awk "BEGIN{{print $t0+$n}}"); u=$(awk "BEGIN{{print $t0+$n-1}}")
      echo '{{"event":"live_update","track":"system","generation":"g'$life'","frontier":'$f',"settled_until":'$u',"accepted_samples":'$((n*16000))',"spans":[{{"sid":'$n',"start":'$s',"end":'$e',"speaker":'$voice',"state":"final"}}],"remove":[],"merges":[],"voices":[{{"speaker":'$voice',"embedding":[1,0],"embedding_sec":9.0,"identity_confident":true,"seeds":['$seeds']}}]}}';;
    *'"op":"live_close"'*) echo '{{"event":"live_closed","track":"system","terminal":true}}';;
    *'"op":"shutdown"'*) echo '{{"event":"bye"}}'; exit 0;;
  esac
done
"#
    );
    std::fs::write(&path, script).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    (folder, path)
}

/// A recording meeting's folder (the live thread stops when its manifest
/// goes).
fn recording_folder() -> PathBuf {
    let meeting = Meeting::new(&call());
    let directory = meeting.directory.clone();
    std::mem::forget(meeting);
    directory
}

fn launch(program: PathBuf, busy: Option<Arc<AtomicBool>>) -> Launch {
    Launch {
        program,
        args: Vec::new(),
        load: Some(serde_json::json!({"op": "load", "live": true, "after_call": false})),
        busy,
    }
}

/// One second of system audio at 16 kHz, at second `at` of the WAV.
fn second(at: u64) -> AudioPacket {
    AudioPacket {
        source: MeetingSource::System,
        pts_us: None,
        arrival_us: 5_000_000 + at * 1_000_000,
        position: at * 16_000,
        sample_rate: 16_000,
        samples: vec![0.01; 16_000],
    }
}

fn microphone() -> AudioPacket {
    AudioPacket {
        source: MeetingSource::Microphone,
        pts_us: None,
        arrival_us: 4_000_000,
        position: 0,
        sample_rate: 16_000,
        samples: vec![0.0; 1_600],
    }
}

fn requests(folder: &std::path::Path) -> String {
    std::fs::read_to_string(folder.join("requests.log")).unwrap_or_default()
}

fn wait_for(what: impl Fn() -> bool, limit: Duration) -> bool {
    let until = Instant::now() + limit;
    while !what() && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(20));
    }
    what()
}

#[cfg(unix)]
#[test]
fn a_recording_streams_the_call_to_the_worker_and_writes_its_labels() {
    let (folder, program) = live_worker(u32::MAX, 0);
    let directory = recording_folder();
    let mut live = LiveSpeakers::spawn(directory.clone(), launch(program, None));
    let mut feed = live.feed().unwrap();
    feed.offer(&microphone());
    for at in 0..5 {
        feed.offer(&second(at));
    }
    drop(feed);
    live.join();
    let file = live::read(&directory).expect("the live labels were written");
    assert_eq!(file.state, LiveState::Closed);
    assert_eq!(file.frontier_ms, 5_000);
    assert_eq!(file.spans.len(), 5);
    assert!(
        file.spans
            .iter()
            .all(|span| span.speaker == Some(1) && span.settled)
    );
    assert_eq!(file.shift_ms(), 1_000, "the microphone's audio came first");
    assert_eq!(file.worker.as_deref(), Some("fake-live 0.1"));
    assert!(
        file.worker_sha256.is_some(),
        "the program's hash is recorded"
    );
    let log = requests(&folder);
    assert!(log.contains(r#""live":true"#), "{log}");
    assert_eq!(log.matches(r#""op":"live_audio""#).count(), 5, "{log}");
    assert!(log.contains(r#""op":"live_close""#), "{log}");
    let _ = std::fs::remove_dir_all(folder);
    let _ = std::fs::remove_dir_all(directory.parent().unwrap());
}

#[cfg(unix)]
#[test]
fn a_worker_that_dies_mid_call_is_started_again_at_the_settled_point_and_numbers_hold() {
    // Dies at its 4th piece in its first life only.
    let (folder, program) = live_worker(4, 1);
    let directory = recording_folder();
    let mut live = LiveSpeakers::spawn(directory.clone(), launch(program, None));
    let mut feed = live.feed().unwrap();
    for at in 0..4 {
        feed.offer(&second(at));
    }
    // The call goes on while the worker dies and comes back.
    assert!(
        wait_for(
            || live::read(&directory).is_some_and(|file| file.restarts == 1),
            Duration::from_secs(20)
        ),
        "the worker was started again"
    );
    for at in 4..8 {
        feed.offer(&second(at));
    }
    drop(feed);
    live.join();
    let file = live::read(&directory).unwrap();
    assert_eq!(file.state, LiveState::Closed, "{file:?}");
    assert_eq!(file.restarts, 1);
    let log = requests(&folder);
    let opens: Vec<&str> = log
        .lines()
        .filter(|line| line.contains(r#""op":"live_open""#))
        .collect();
    assert_eq!(opens.len(), 2, "{log}");
    assert!(opens[1].contains(r#""t0_sec":2.0"#), "{}", opens[1]);
    assert!(
        opens[1].contains(r#""key":"speaker-1""#),
        "seeds: {}",
        opens[1]
    );
    // The restarted worker calls the voice 4; its seed says speaker 1.
    assert!(
        file.spans.iter().all(|span| span.speaker == Some(1)),
        "{file:?}"
    );
    assert_eq!(file.frontier_ms, 8_000);
    assert_eq!(file.next_number, 2, "no new number for the same voice");
    let _ = std::fs::remove_dir_all(folder);
    let _ = std::fs::remove_dir_all(directory.parent().unwrap());
}

#[cfg(unix)]
#[test]
fn a_second_death_ends_live_labels_for_the_call_and_capture_never_waits() {
    let (folder, program) = live_worker(2, u32::MAX);
    let directory = recording_folder();
    let mut live = LiveSpeakers::spawn(directory.clone(), launch(program, None));
    let mut feed = live.feed().unwrap();
    let mut slowest = Duration::ZERO;
    // Under 30 s of audio, so only the deaths can stop live labels.
    for at in 0..25 {
        let started = Instant::now();
        feed.offer(&second(at));
        slowest = slowest.max(started.elapsed());
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(
        wait_for(
            || live::read(&directory).is_some_and(|file| file.state == LiveState::Stopped),
            Duration::from_secs(20)
        ),
        "live labels stopped after the second death"
    );
    drop(feed);
    live.join();
    let file = live::read(&directory).unwrap();
    assert_eq!(file.state, LiveState::Stopped);
    assert_eq!(file.message.as_deref(), Some(FINISH_AFTER));
    assert_eq!(file.restarts, 1);
    assert!(
        slowest < Duration::from_millis(50),
        "capture waited {slowest:?} to hand over audio"
    );
    let _ = std::fs::remove_dir_all(folder);
    let _ = std::fs::remove_dir_all(directory.parent().unwrap());
}

#[cfg(unix)]
#[test]
fn dictation_pauses_live_work_and_it_catches_up_after() {
    let (folder, program) = live_worker(u32::MAX, 0);
    let directory = recording_folder();
    let busy = Arc::new(AtomicBool::new(true));
    let mut live = LiveSpeakers::spawn(directory.clone(), launch(program, Some(busy.clone())));
    let mut feed = live.feed().unwrap();
    for at in 0..5 {
        feed.offer(&second(at));
    }
    assert!(
        wait_for(
            || requests(&folder).contains("live_open"),
            Duration::from_secs(10)
        ),
        "the track opened"
    );
    std::thread::sleep(Duration::from_millis(400));
    assert_eq!(
        requests(&folder).matches(r#""op":"live_audio""#).count(),
        0,
        "no audio goes to the engine while dictation is busy"
    );
    busy.store(false, Ordering::Relaxed);
    assert!(
        wait_for(
            || requests(&folder).matches(r#""op":"live_audio""#).count() == 5,
            Duration::from_secs(10)
        ),
        "it catches up when dictation is done"
    );
    drop(feed);
    live.join();
    let file = live::read(&directory).unwrap();
    assert_eq!(file.state, LiveState::Closed);
    assert_eq!(file.frontier_ms, 5_000);
    let _ = std::fs::remove_dir_all(folder);
    let _ = std::fs::remove_dir_all(directory.parent().unwrap());
}

#[cfg(unix)]
#[test]
fn dictation_longer_than_the_bound_stops_live_labels_and_says_so() {
    let (folder, program) = live_worker(u32::MAX, 0);
    let directory = recording_folder();
    let busy = Arc::new(AtomicBool::new(true));
    let mut live = LiveSpeakers::spawn(directory.clone(), launch(program, Some(busy)));
    let mut feed = live.feed().unwrap();
    for at in 0..31 {
        feed.offer(&second(at));
    }
    assert!(
        wait_for(
            || live::read(&directory).is_some_and(|file| file.state == LiveState::Stopped),
            Duration::from_secs(10)
        ),
        "31 s waited for the engine"
    );
    drop(feed);
    live.join();
    let file = live::read(&directory).unwrap();
    assert_eq!(file.message.as_deref(), Some(FINISH_AFTER));
    assert_eq!(requests(&folder).matches(r#""op":"live_audio""#).count(), 0);
    let _ = std::fs::remove_dir_all(folder);
    let _ = std::fs::remove_dir_all(directory.parent().unwrap());
}

#[test]
fn nothing_starts_with_the_lab_off_without_the_worker_or_without_its_models() {
    let directory = std::env::temp_dir();
    let program = Some(PathBuf::from("/bin/true"));
    let models = Some((PathBuf::from("diarizer"), PathBuf::from("embedder")));
    assert!(
        LiveSpeakers::start_when(directory.clone(), false, program.clone(), models.clone())
            .is_none()
    );
    assert!(LiveSpeakers::start_when(directory.clone(), true, None, models).is_none());
    assert!(LiveSpeakers::start_when(directory, true, program, None).is_none());
}

#[test]
fn without_live_labels_every_reader_reads_exactly_as_before() {
    let meeting = Meeting::new(&call());
    for lab in [false, true] {
        let mut before = meeting.entries();
        let expected = super::super::attribute(&meeting.directory, false, &mut before);
        let mut read = meeting.entries();
        let voices = super::super::read_with(&meeting.directory, false, &mut read, true, lab);
        assert_eq!(voices, expected);
        assert_eq!(read, before);
        // While recording, without live labels: You and Them.
        let mut rolling = meeting.entries();
        let voices = super::super::read_with(&meeting.directory, false, &mut rolling, false, lab);
        assert_eq!(voices, super::super::Voices::none(false));
    }
    meeting.analyze(&mut two_voices());
    let mut before = meeting.entries();
    let expected = super::super::attribute(&meeting.directory, false, &mut before);
    let mut read = meeting.entries();
    assert_eq!(
        super::super::read_with(&meeting.directory, false, &mut read, true, true),
        expected
    );
}

fn write_live(meeting: &Meeting, spans: &[(u64, u64, u32)], next_number: u32) {
    let file = LiveFile {
        version: 1,
        state: LiveState::Closed,
        frontier_ms: 12_000,
        settled_until_ms: 12_000,
        heard_ms: None,
        next_number,
        spans: spans
            .iter()
            .map(|(start_ms, end_ms, speaker)| LiveSpanOut {
                start_ms: *start_ms,
                end_ms: *end_ms,
                speaker: Some(*speaker),
                settled: true,
            })
            .collect(),
        ..LiveFile::default()
    };
    std::fs::write(
        meeting.directory.join(live::FILE),
        serde_json::to_vec(&file).unwrap(),
    )
    .unwrap();
}

#[test]
fn after_stop_live_labels_stay_until_the_after_call_pass_replaces_them_keeping_numbers() {
    let meeting = Meeting::new(&call());
    // Live, the call's first voice was heard second: it is Speaker 2.
    write_live(
        &meeting,
        &[(0, 2_000, 2), (4_000, 6_000, 1), (10_000, 12_000, 2)],
        3,
    );
    let mut entries = meeting.entries();
    let voices = super::super::read_with(&meeting.directory, false, &mut entries, true, true);
    assert_eq!(voices.state, State::Live { stopped: None });
    assert_eq!(
        labels(&entries, &voices),
        ["Speaker 2", "You", "Speaker 1", "Speaker 2"]
    );
    // The after-call pass hears the same two voices: each keeps its live
    // number, and the whole result replaces the live one at once.
    meeting.analyze(&mut two_voices());
    let mut entries = meeting.entries();
    let voices = super::super::read_with(&meeting.directory, false, &mut entries, true, true);
    assert_eq!(voices.state, State::Ready);
    assert_eq!(
        labels(&entries, &voices),
        ["Speaker 2", "You", "Speaker 1", "Speaker 2"]
    );
    // Nothing live was taken as the person's word.
    let file = match super::super::store::load(&meeting.directory) {
        super::super::store::Loaded::Ready(file) => file,
        _ => panic!("the speakers file"),
    };
    assert!(file.corrections.is_empty());
    assert!(file.questions.is_empty());
    assert!(
        file.next_speaker >= 3,
        "a new voice never takes a live number"
    );
}

#[test]
fn a_voice_only_the_after_call_pass_heard_takes_the_number_after_those_shown_live() {
    let meeting = Meeting::new(&call());
    // Live showed one voice over the whole call; it also gave number 2 to a
    // voice that never decided a line, which reserves nothing after it.
    write_live(
        &meeting,
        &[(0, 2_000, 1), (4_000, 6_000, 1), (10_000, 12_000, 1)],
        3,
    );
    meeting.analyze(&mut two_voices());
    assert_eq!(
        meeting.labels(),
        ["Speaker 1", "You", "Speaker 2", "Speaker 1"]
    );
}

#[test]
fn a_retired_live_number_never_shifts_the_others_during_or_after_the_call() {
    let meeting = Meeting::new(&call());
    // Live numbers 1 and 3; 2 went to a voice the engine later merged.
    write_live(
        &meeting,
        &[(0, 2_000, 3), (4_000, 6_000, 1), (10_000, 12_000, 3)],
        4,
    );
    let mut entries = meeting.entries();
    let voices = super::super::read_with(&meeting.directory, false, &mut entries, true, true);
    assert_eq!(
        labels(&entries, &voices),
        ["Speaker 3", "You", "Speaker 1", "Speaker 3"]
    );
    meeting.analyze(&mut two_voices());
    assert_eq!(
        meeting.labels(),
        ["Speaker 3", "You", "Speaker 1", "Speaker 3"]
    );
}

/// Found by the simulated call: live labels that stopped early (the 30 s
/// bound) heard a voice for a fraction of the call; matched against that
/// voice's whole after-call speech, half of the longer was never shared,
/// and the live number was lost. Matching within what live heard keeps it.
#[test]
fn a_voice_keeps_its_live_number_when_live_labels_stopped_early() {
    let meeting = Meeting::new(&call());
    let file = LiveFile {
        version: 1,
        state: LiveState::Stopped,
        frontier_ms: 7_000,
        next_number: 3,
        spans: [(0, 2_000, 2), (4_000, 6_000, 1)]
            .iter()
            .map(|(start_ms, end_ms, speaker)| LiveSpanOut {
                start_ms: *start_ms,
                end_ms: *end_ms,
                speaker: Some(*speaker),
                settled: true,
            })
            .collect(),
        ..LiveFile::default()
    };
    std::fs::write(
        meeting.directory.join(live::FILE),
        serde_json::to_vec(&file).unwrap(),
    )
    .unwrap();
    // After the call, the first voice also speaks long after live stopped.
    let mut engine = super::FakeEngine::hearing(vec![
        super::span(0, 2_000, 7),
        super::span(4_000, 6_000, 3),
        super::span(10_000, 12_000, 7),
        super::span(13_000, 30_000, 7),
    ]);
    meeting.analyze(&mut engine);
    assert_eq!(
        meeting.labels(),
        ["Speaker 2", "You", "Speaker 1", "Speaker 2"]
    );
}

/// Found by the simulated call: a restart's resend began at the oldest
/// audio still kept, and the kept audio went on being trimmed while the new
/// worker loaded, so its start was gone and nothing was ever sent. Audio
/// not yet sent is never trimmed.
#[test]
fn audio_a_restarted_worker_still_needs_is_kept_while_it_starts() {
    let mut session = Session::new();
    session.opened(0);
    // Four minutes of call; the worker settled nothing it heard.
    session.captured(&vec![0; 240 * 16_000]);
    let t0 = session.died();
    // The new worker takes ten seconds to load while the call goes on.
    session.captured(&vec![0; 10 * 16_000]);
    session.opened(t0);
    let piece = session
        .next_piece()
        .expect("the resend starts where the generation starts");
    assert_eq!(piece.len(), 16_000);
}

/// Found by the simulated call: one long speaker settles nothing for
/// minutes, and the restart must begin at the oldest audio still kept. The
/// dead worker's provisional evidence before that start is all there is
/// for those lines; it is kept, so they keep their labels.
#[test]
fn a_death_keeps_evidence_for_audio_the_new_worker_will_not_hear_again() {
    let mut session = Session::new();
    session.opened(0);
    // Four minutes, sent as it came.
    for _ in 0..240 {
        session.captured(&[0; 16_000]);
        session.piece_sent(16_000);
    }
    session.update(
        update(
            200_000,
            20_000,
            vec![
                span(1, 0, 20_000, 1, true),
                span(2, 20_500, 199_000, 1, false),
            ],
        ),
        200 * 16_000,
        &[voice(1, Some(vec![1.0, 0.0]), &[])],
    );
    let t0 = session.died();
    assert_eq!(t0, 90 * 16_000, "the oldest audio kept (150 s)");
    let file = session.file(None, None);
    assert_eq!(
        file.spans
            .iter()
            .map(|span| (span.start_ms, span.end_ms, span.speaker))
            .collect::<Vec<_>>(),
        [
            (0, 20_000, Some(1)),
            (20_500, 90_000, Some(1)),
            (90_000, 199_000, Some(1))
        ],
        "before 90 s the evidence stays; from 90 s it bridges until the new worker gets there"
    );
    // The new worker hears up to 150 s: past that, the dead one's evidence
    // still shows; before it, only the new worker's.
    session.opened(t0);
    session.update(
        update(150_000, 90_000, vec![span(1, 90_500, 149_000, 4, false)]),
        60 * 16_000,
        &[],
    );
    let file = session.file(None, None);
    assert_eq!(
        file.spans
            .iter()
            .map(|span| (span.start_ms, span.end_ms))
            .collect::<Vec<_>>(),
        [
            (0, 20_000),
            (20_500, 90_000),
            (90_500, 149_000),
            (150_000, 199_000)
        ]
    );
    assert_eq!(file.frontier_ms, 199_000);
}

/// Live labels that lost a stretch (a worker death) still lend their
/// number: a voice is matched within the stretches live labels had any
/// evidence for.
#[test]
fn a_voice_keeps_its_live_number_across_a_stretch_live_labels_lost() {
    let meeting = Meeting::new(&call());
    let file = LiveFile {
        version: 1,
        state: LiveState::Stopped,
        frontier_ms: 12_000,
        next_number: 3,
        spans: [(0, 500, 1), (4_000, 6_000, 2), (11_500, 12_000, 1)]
            .iter()
            .map(|(start_ms, end_ms, speaker)| LiveSpanOut {
                start_ms: *start_ms,
                end_ms: *end_ms,
                speaker: Some(*speaker),
                settled: true,
            })
            .collect(),
        ..LiveFile::default()
    };
    std::fs::write(
        meeting.directory.join(live::FILE),
        serde_json::to_vec(&file).unwrap(),
    )
    .unwrap();
    meeting.analyze(&mut two_voices());
    assert_eq!(
        meeting.labels(),
        ["Speaker 1", "You", "Speaker 2", "Speaker 1"]
    );
}

/// CE #1: a worker that dies before anything settled restarts at 0, and
/// the restart must still be seeded with the call's `speaker-N` voices
/// (not remembered people), or every voice is renumbered.
#[test]
fn a_restart_at_zero_keeps_the_calls_speaker_seeds() {
    let mut session = Session::new();
    session.opened(0);
    session.captured(&vec![0; 3 * 16_000]);
    session.piece_sent(3 * 16_000);
    session.update(
        update(3_000, 0, vec![span(1, 0, 2_500, 1, false)]),
        48_000,
        &[voice(1, Some(vec![1.0, 0.0]), &[])],
    );
    assert!(session.open_seeds().is_empty(), "first open: none");
    let t0 = session.died();
    assert_eq!(t0, 0, "nothing settled: the restart begins at 0");
    let seeds = session.open_seeds();
    assert_eq!(seeds.len(), 1);
    assert_eq!(seeds[0]["key"], "speaker-1");
}

/// CE #1: a dead generation's bridge spans show, but they do not count as
/// heard by the current generation for the after-call reconciliation.
#[test]
fn bridge_spans_do_not_inflate_what_the_current_generation_heard() {
    let mut session = Session::new();
    session.opened(0);
    for _ in 0..20 {
        session.captured(&[0; 16_000]);
        session.piece_sent(16_000);
    }
    session.update(
        update(
            20_000,
            5_000,
            vec![span(1, 0, 5_000, 1, true), span(2, 5_500, 19_000, 1, false)],
        ),
        20 * 16_000,
        &[voice(1, Some(vec![1.0, 0.0]), &[])],
    );
    let t0 = session.died();
    assert_eq!(t0, 5 * 16_000);
    session.opened(t0);
    session.update(update(8_000, 5_000, vec![]), 3 * 16_000, &[]);
    let file = session.file(None, None);
    assert_eq!(file.frontier_ms, 19_000, "display still bridges");
    assert_eq!(file.heard_ms, Some(8_000), "but only 8 s were heard again");
}
