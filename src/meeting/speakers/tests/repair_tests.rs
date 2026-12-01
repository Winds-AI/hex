//! Repairs that must always be possible (B2), the readers and writers
//! around the speakers (B3, S6, S7, S8), and the labels' edge cases (S4,
//! S5, S10), each as the review reproduced it.

use std::sync::{Arc, Mutex};

use super::super::corrections::{Fix, Target};
use super::super::export;
use super::super::projection::Label;
use super::super::store::{self, Loaded};
use super::{FakeEngine, Meeting, call, entry, key, span, two_voices};
use crate::meeting::{MeetingSource, read_manifest, text_sha256, write_manifest};

const SYSTEM: MeetingSource = MeetingSource::System;
const MICROPHONE: MeetingSource = MeetingSource::Microphone;

#[test]
fn a_meeting_whose_every_line_is_unclear_can_still_get_its_speakers_by_hand() {
    let lines = vec![entry(SYSTEM, 0, 10_000, "Both at once.")];
    let meeting = Meeting::new(&lines);
    // 5.5 s of one voice, 4.5 s of another: unclear.
    meeting.analyze(&mut FakeEngine::hearing(vec![
        span(0, 5_500, 1),
        span(5_500, 10_000, 2),
    ]));
    let (_, voices) = meeting.read();
    assert!(voices.speakers().is_empty());
    assert_eq!(voices.to_check(), 1);
    let entries = meeting.entries();
    meeting
        .fix(Fix::Assign {
            lines: vec![key(&entries[0])],
            to: Target::Speaker(1),
        })
        .expect("a candidate with no lines of its own can still be chosen");
    assert_eq!(meeting.labels(), ["Speaker 1"]);
    meeting.fix(Fix::Undo).unwrap();
    meeting
        .fix(Fix::Assign {
            lines: vec![key(&entries[0])],
            to: Target::New,
        })
        .unwrap();
    let (_, voices) = meeting.read();
    assert_eq!(voices.speakers().len(), 1, "the first speaker row exists");
    assert_eq!(voices.undo, Some(super::super::UndoKind::NewSpeaker));
}

#[test]
fn a_meeting_never_told_apart_or_without_audio_takes_a_first_speaker_by_hand() {
    let meeting = Meeting::new(&call());
    let directory = meeting.directory.clone();
    // Its audio is gone: no model can help.
    std::fs::remove_file(directory.join("system.wav")).unwrap();
    std::fs::remove_file(directory.join("microphone.wav")).unwrap();
    let mut manifest = read_manifest(&directory).unwrap();
    manifest.audio_removed_at_ms = Some(1);
    write_manifest(&directory, &manifest).unwrap();
    meeting.analyze(&mut two_voices());
    assert_eq!(meeting.labels(), ["Them", "You", "Them", "Them"]);
    let entries = meeting.entries();
    meeting
        .fix(Fix::Assign {
            lines: vec![key(&entries[0]), key(&entries[3])],
            to: Target::New,
        })
        .unwrap();
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Dana".into(),
            remember: false,
        })
        .unwrap();
    assert_eq!(meeting.labels(), ["Dana", "You", "Them", "Dana"]);
    meeting.fix(Fix::Undo).unwrap();
    meeting.fix(Fix::Undo).unwrap();
    assert_eq!(meeting.labels(), ["Them", "You", "Them", "Them"]);
}

#[test]
fn clearing_a_name_clears_one_that_came_with_a_merge() {
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Alice".into(),
            remember: false,
        })
        .unwrap();
    meeting.fix(Fix::Merge { from: 1, into: 2 }).unwrap();
    assert_eq!(meeting.labels(), ["Alice", "You", "Alice", "Alice"]);
    meeting.fix(Fix::ClearName { speaker: 2 }).unwrap();
    assert!(
        !meeting.labels().contains(&"Alice".to_string()),
        "{:?}",
        meeting.labels()
    );
    meeting.fix(Fix::Undo).unwrap();
    assert_eq!(meeting.labels(), ["Alice", "You", "Alice", "Alice"]);
}

#[test]
fn a_name_follows_chained_merges_until_it_is_cleared() {
    let lines = (0..3)
        .map(|index| entry(SYSTEM, index * 10_000, index * 10_000 + 9_000, "x"))
        .collect::<Vec<_>>();
    let meeting = Meeting::new(&lines);
    meeting.analyze(&mut FakeEngine::hearing(vec![
        span(0, 9_000, 1),
        span(10_000, 19_000, 2),
        span(20_000, 29_000, 3),
    ]));
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Ana".into(),
            remember: false,
        })
        .unwrap();
    meeting.fix(Fix::Merge { from: 1, into: 2 }).unwrap();
    meeting.fix(Fix::Merge { from: 2, into: 3 }).unwrap();
    assert_eq!(meeting.labels(), ["Ana", "Ana", "Ana"]);
    meeting.fix(Fix::ClearName { speaker: 3 }).unwrap();
    assert_eq!(meeting.labels(), ["Speaker 3", "Speaker 3", "Speaker 3"]);
}

fn mic_meeting(
    microphone: Vec<super::super::engine::VoiceSpan>,
    lines: &[crate::meeting::TranscriptEntry],
) -> Meeting {
    let meeting = Meeting::new(lines);
    let mut engine = FakeEngine::hearing(vec![span(100_000, 109_000, 1)]);
    engine.microphone = microphone;
    meeting.analyze(&mut engine);
    meeting
}

#[test]
fn a_microphone_line_given_to_a_guest_reads_as_the_guest() {
    let lines = vec![
        entry(MICROPHONE, 0, 9_000, "Hello."),
        entry(MICROPHONE, 10_000, 19_000, "I'm the guest."),
        entry(SYSTEM, 100_000, 109_000, "Hi."),
    ];
    let meeting = mic_meeting(vec![span(0, 19_000, 1)], &lines);
    assert_eq!(meeting.labels(), ["You", "You", "Speaker 1"]);
    let entries = meeting.entries();
    let made = meeting
        .fix(Fix::Assign {
            lines: vec![key(&entries[1])],
            to: Target::New,
        })
        .unwrap();
    meeting
        .fix(Fix::Rename {
            speaker: made.created.unwrap(),
            name: "Guest".into(),
            remember: false,
        })
        .unwrap();
    assert_eq!(meeting.labels(), ["You", "Guest", "Speaker 1"]);
    let (_, voices) = meeting.read();
    assert!(
        voices
            .speakers()
            .iter()
            .any(|row| row.label == Label::Named("Guest".into()))
    );
}

#[test]
fn not_me_is_remembered_and_this_is_me_follows_a_merge() {
    let lines = vec![
        entry(MICROPHONE, 0, 9_000, "Hello."),
        entry(SYSTEM, 100_000, 109_000, "Hi."),
    ];
    let meeting = mic_meeting(vec![span(0, 9_000, 1)], &lines);
    assert_eq!(meeting.labels(), ["You", "Speaker 1"]);
    meeting.fix(Fix::Me { speaker: None }).unwrap();
    assert_eq!(
        meeting.labels(),
        ["Speaker 2", "Speaker 1"],
        "nobody is you: the lone voice is numbered, not aliased"
    );
    meeting.fix(Fix::Undo).unwrap();
    // Two voices at the microphone, the second marked as me, then merged
    // into the first: the merged speaker is me, label and row alike.
    let lines = vec![
        entry(MICROPHONE, 0, 9_000, "a"),
        entry(MICROPHONE, 10_000, 19_000, "b"),
        entry(MICROPHONE, 20_000, 29_000, "c"),
        entry(MICROPHONE, 30_000, 39_000, "d"),
        entry(SYSTEM, 100_000, 109_000, "Hi."),
    ];
    let meeting = mic_meeting(vec![span(0, 19_000, 1), span(20_000, 39_000, 2)], &lines);
    let (_, voices) = meeting.read();
    let mine: Vec<u32> = voices
        .speakers()
        .iter()
        .filter(|row| row.source == MICROPHONE)
        .map(|row| row.id)
        .collect();
    meeting
        .fix(Fix::Me {
            speaker: Some(mine[1]),
        })
        .unwrap();
    meeting
        .fix(Fix::Merge {
            from: mine[1],
            into: mine[0],
        })
        .unwrap();
    let (_, voices) = meeting.read();
    let row = voices.speaker(mine[0]).unwrap();
    assert!(row.me);
    assert_eq!(row.label, Label::You);
    assert_eq!(meeting.labels()[..4], ["You", "You", "You", "You"]);
}

#[test]
fn a_short_second_voice_at_the_microphone_stays_worth_checking() {
    let lines = vec![
        entry(MICROPHONE, 0, 20_000, "A long thought."),
        entry(MICROPHONE, 30_000, 31_000, "Me too."),
        entry(SYSTEM, 100_000, 109_000, "Hi."),
    ];
    let meeting = mic_meeting(vec![span(0, 20_000, 1), span(30_000, 31_000, 2)], &lines);
    assert_eq!(meeting.labels(), ["You", "Speaker unclear", "Speaker 1"]);
    let (entries, voices) = meeting.read();
    assert_eq!(voices.to_check(), 1, "listed, not hidden under You");
    assert_eq!(voices.attribution(&entries[1]).unwrap().candidates.len(), 1);
}

#[test]
fn corrections_and_their_controls_are_refused_while_the_lab_is_off() {
    if crate::labs::meeting_speakers() {
        return;
    }
    let error = super::super::correct("no-such-meeting", Fix::Undo).unwrap_err();
    assert!(error.to_string().contains("Labs"), "{error}");
}

#[test]
fn notes_the_previous_build_bound_beside_the_speakers_still_read_their_revision() {
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    let (_, voices) = meeting.read();
    store::update_quietly(&meeting.directory, |file| {
        file.notes = Some(store::NotesBinding {
            notes_at_ms: 42,
            revision: voices.revision,
        });
        Ok(())
    })
    .unwrap();
    assert_eq!(meeting.read().1.notes_current(42, None), Some(true));
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Bob".into(),
            remember: false,
        })
        .unwrap();
    let (_, voices) = meeting.read();
    assert_eq!(
        voices.notes_current(42, None),
        Some(false),
        "a correction after the notes"
    );
    assert_eq!(
        voices.notes_current(7, None),
        None,
        "other notes are never vouched for"
    );
}

#[test]
fn the_export_and_a_rename_never_lose_each_others_changes() {
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    export::refresh(&meeting.directory);
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Alice".into(),
            remember: false,
        })
        .unwrap();
    let directory = meeting.directory.clone();
    let renamer: Arc<Mutex<Option<std::thread::JoinHandle<()>>>> = Arc::default();
    let handle = renamer.clone();
    // Just before the export replaces the file (holding the manifest
    // writer lock), a rename starts on another thread and gets every
    // chance to run.
    export::BEFORE_REPLACE.with(|hook| {
        *hook.borrow_mut() = Some(Box::new(move || {
            let directory = directory.clone();
            *handle.lock().unwrap() = Some(std::thread::spawn(move || {
                super::super::super::rename_meeting_with(&directory, "My new title", false)
                    .unwrap();
            }));
            std::thread::sleep(std::time::Duration::from_millis(300));
        }));
    });
    export::refresh(&meeting.directory);
    export::BEFORE_REPLACE.with(|hook| *hook.borrow_mut() = None);
    renamer.lock().unwrap().take().unwrap().join().unwrap();
    let manifest = read_manifest(&meeting.directory).unwrap();
    assert_eq!(manifest.title, "My new title", "the rename was not lost");
    let markdown = meeting.export();
    assert!(markdown.starts_with("# My new title"), "{markdown}");
    assert!(markdown.contains("Alice"), "nor the speakers' rewrite");
    assert_eq!(
        manifest.export_sha256.as_deref(),
        Some(text_sha256(markdown.as_bytes()).as_str()),
        "the checksum is the file's, so both stay Hex's copy"
    );
}

fn speakers_file(meeting: &Meeting) -> store::SpeakerFile {
    match store::load(&meeting.directory) {
        Loaded::Ready(file) => file,
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_failed_export_is_retried_and_never_marked_done() {
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Alice".into(),
            remember: false,
        })
        .unwrap();
    let path = meeting.directory.join("export.md");
    let original = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    std::fs::create_dir(&path).unwrap();
    export::refresh(&meeting.directory);
    let file = speakers_file(&meeting);
    assert_ne!(file.exported_revision, file.revision, "not acknowledged");
    assert!(file.export_error.is_some(), "and the reason is kept");
    std::fs::remove_dir(&path).unwrap();
    std::fs::write(&path, original).unwrap();
    export::refresh(&meeting.directory);
    let file = speakers_file(&meeting);
    assert_eq!(file.exported_revision, file.revision);
    assert_eq!(file.export_error, None);
    assert!(meeting.export().contains("Alice"));
}

#[test]
fn a_crash_between_the_export_and_its_checksum_is_recovered() {
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Alice".into(),
            remember: false,
        })
        .unwrap();
    export::CRASH_AFTER_REPLACE.with(|crash| crash.set(true));
    export::refresh(&meeting.directory);
    export::CRASH_AFTER_REPLACE.with(|crash| crash.set(false));
    let manifest = read_manifest(&meeting.directory).unwrap();
    assert!(meeting.export().contains("Alice"), "the file was replaced");
    assert_ne!(
        manifest.export_sha256.as_deref(),
        Some(text_sha256(meeting.export().as_bytes()).as_str()),
        "but its checksum was not recorded"
    );
    // Next time (a launch, or the next change): recognised as Hex's copy.
    export::refresh(&meeting.directory);
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Alicia".into(),
            remember: false,
        })
        .unwrap();
    export::refresh(&meeting.directory);
    assert!(meeting.export().contains("Alicia"), "{}", meeting.export());
    let file = speakers_file(&meeting);
    assert_eq!(file.exported_revision, file.revision);
    assert_eq!(file.export_pending, None);
}

#[test]
fn copying_a_finished_meeting_shows_the_current_speakers_whatever_the_export_says() {
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Alice".into(),
            remember: false,
        })
        .unwrap();
    let manifest = read_manifest(&meeting.directory).unwrap();
    let copy = |manifest: &crate::meeting::MeetingManifest| {
        super::super::super::delta::speakers_copy(&meeting.directory, manifest).unwrap()
    };
    // The export's rewrite was put off (notes held the meeting): behind.
    assert!(copy(&manifest).contains("Alice"));
    // The export was edited by the user.
    export::refresh(&meeting.directory);
    std::fs::write(
        meeting.directory.join("export.md"),
        "# Mine\n\nThem: words\n",
    )
    .unwrap();
    let manifest = read_manifest(&meeting.directory).unwrap();
    assert!(copy(&manifest).contains("Alice"));
    // The export is gone.
    std::fs::remove_file(meeting.directory.join("export.md")).unwrap();
    assert!(copy(&manifest).contains("Alice"));
}

#[test]
fn a_line_the_engine_heard_nobody_near_is_not_a_changed_transcript() {
    let lines = vec![
        entry(SYSTEM, 0, 9_000, "Heard."),
        entry(SYSTEM, 20_000, 29_000, "Nobody near."),
    ];
    let meeting = Meeting::new(&lines);
    meeting.analyze(&mut FakeEngine::hearing(vec![span(0, 9_000, 1)]));
    let (_, voices) = meeting.read();
    assert_eq!(
        voices.state,
        super::super::State::Ready,
        "first analysis, same transcript"
    );
    assert_eq!(meeting.labels(), ["Speaker 1", "Them"]);
}

#[test]
fn an_inconsistent_speakers_file_is_ignored_and_never_overwritten() {
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    let path = meeting.directory.join(store::FILE);
    let mut value: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    // A line names a speaker the file doesn't have.
    value["analysis"]["lines"][0]["decision"]["speaker"] = serde_json::json!(99);
    let damaged = serde_json::to_vec(&value).unwrap();
    std::fs::write(&path, &damaged).unwrap();
    assert!(matches!(
        store::load(&meeting.directory),
        Loaded::Unreadable(_)
    ));
    assert!(meeting.fix(Fix::Me { speaker: None }).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), damaged);
    // A next id below an id in use is raised, never trusted.
    let mut value: serde_json::Value = serde_json::from_slice(&damaged).unwrap();
    value["analysis"]["lines"][0]["decision"]["speaker"] = serde_json::json!(1);
    value["next_speaker"] = serde_json::json!(1);
    std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    match store::load(&meeting.directory) {
        Loaded::Ready(file) => assert_eq!(file.next_speaker, 3),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_version_one_file_reads_as_version_four() {
    let meeting = Meeting::new(&call());
    let entries = meeting.entries();
    let line = super::super::store::LineRef::of(&entries[0]);
    let v1 = serde_json::json!({
        "schema_version": 1, "revision": 3, "next_speaker": 3, "exported_revision": 3,
        "analysis": {"engine": "sortformer", "transcript_sha256": "", "finished_at_ms": 0,
            "speakers": [{"id": 1, "source": "system"}, {"id": 2, "source": "system"}],
            "lines": [{"source": "system", "start_ms": line.start_ms, "end_ms": line.end_ms,
                "text": line.text, "decision": {"state": "speaker", "speaker": 2}}]},
        "corrections": [{"at_ms": 0, "op": "name", "speaker": 2, "name": "Priya"}]
    });
    std::fs::write(
        meeting.directory.join(store::FILE),
        serde_json::to_vec(&v1).unwrap(),
    )
    .unwrap();
    assert_eq!(meeting.labels()[0], "Priya");
    // The name vouches for what it was given over: the stored line.
    let file = speakers_file(&meeting);
    assert_eq!(file.corrections[0].heard[0].speaker, 2);
    assert!(!file.corrections[0].heard[0].stretches.is_empty());
    assert!(
        file.corrections[0].legacy,
        "its provenance is marked legacy"
    );
    meeting.analyze(&mut two_voices());
    let file = speakers_file(&meeting);
    assert_eq!(file.schema_version, 4);
    assert!(file.corrections[0].legacy);
    assert!(!file.analysis.unwrap().spans.is_empty());
}

#[test]
fn a_lone_microphone_line_given_to_a_guest_reads_guest_without_any_analysis() {
    let meeting = Meeting::new(&[entry(MICROPHONE, 0, 9_000, "I'm the guest.")]);
    let entries = meeting.entries();
    let made = meeting
        .fix(Fix::Assign {
            lines: vec![key(&entries[0])],
            to: Target::New,
        })
        .unwrap();
    meeting
        .fix(Fix::Rename {
            speaker: made.created.unwrap(),
            name: "Guest".into(),
            remember: false,
        })
        .unwrap();
    assert_eq!(meeting.labels(), ["Guest"]);
    let (_, voices) = meeting.read();
    assert_eq!(voices.speakers().len(), 1, "listed as a speaker");
}

/// A crash right after the export was replaced, so its checksum is only in
/// the speakers file's journal.
fn crashed_export(meeting: &Meeting) {
    meeting.analyze(&mut two_voices());
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Alice".into(),
            remember: false,
        })
        .unwrap();
    export::CRASH_AFTER_REPLACE.with(|crash| crash.set(true));
    export::refresh(&meeting.directory);
    export::CRASH_AFTER_REPLACE.with(|crash| crash.set(false));
    assert!(speakers_file(meeting).export_pending.is_some());
}

/// The second review's N5: at launch the export's folder is away (an
/// unmounted drive). That is not ownership settled: the journal stays, the
/// revision is not marked exported, and once the file is back it is
/// recognised as Hex's copy and follows the next change.
#[test]
fn an_export_that_is_away_at_recovery_keeps_its_journal_until_it_is_back() {
    let meeting = Meeting::new(&call());
    crashed_export(&meeting);
    let path = meeting.directory.join("export.md");
    let away = meeting.directory.join("unmounted.md");
    std::fs::rename(&path, &away).unwrap();
    export::refresh(&meeting.directory);
    let file = speakers_file(&meeting);
    assert!(file.export_pending.is_some(), "the journal is kept");
    assert_ne!(file.exported_revision, file.revision);
    assert!(file.export_error.is_some(), "and the pane says why");
    std::fs::rename(&away, &path).unwrap();
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Alicia".into(),
            remember: false,
        })
        .unwrap();
    export::refresh(&meeting.directory);
    assert!(meeting.export().contains("Alicia"), "{}", meeting.export());
    let file = speakers_file(&meeting);
    assert_eq!(file.exported_revision, file.revision);
    assert_eq!(file.export_pending, None);
    assert_eq!(file.export_error, None);
}

/// N5: another Hex writer (a rename retitles the export) reaches the
/// crashed copy first. It recognises the journalled copy as Hex's, so the
/// copy keeps following the speakers instead of freezing as the user's.
#[test]
fn a_rename_after_a_crashed_export_keeps_the_copy_hexs() {
    let meeting = Meeting::new(&call());
    crashed_export(&meeting);
    crate::meeting::rename_meeting_with(&meeting.directory, "New title", false).unwrap();
    assert!(meeting.export().contains("New title"));
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Alicia".into(),
            remember: false,
        })
        .unwrap();
    export::refresh(&meeting.directory);
    let export = meeting.export();
    assert!(
        export.contains("Alicia") && export.contains("New title"),
        "{export}"
    );
    let file = speakers_file(&meeting);
    assert_eq!(file.exported_revision, file.revision);
}

/// N5: a correction whose export rewrite was refused while a transcript
/// edit (or notes) held the meeting is caught up the moment that holder
/// lets go, not at some later change or launch.
#[test]
fn an_export_put_off_by_a_holder_is_caught_up_when_it_lets_go() {
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    let claim = crate::meeting::notes::InProgress::claim(&meeting.id).unwrap();
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Alice".into(),
            remember: false,
        })
        .unwrap();
    export::refresh(&meeting.directory);
    assert!(!meeting.export().contains("Alice"), "put off while held");
    drop(claim);
    assert!(meeting.export().contains("Alice"), "{}", meeting.export());
    let file = speakers_file(&meeting);
    assert_eq!(file.exported_revision, file.revision);
}

/// Notes as `summarize_with` publishes them: in the manifest, with the
/// speakers revision they saw in the same write.
fn with_notes(meeting: &Meeting, summary: &str) {
    let mut manifest = read_manifest(&meeting.directory).unwrap();
    let (_, voices) = meeting.read();
    manifest.notes = Some(crate::meeting::notes::MeetingNotes {
        title: "Planning".into(),
        summary: summary.into(),
        generated_at_ms: 1_760_000_200_000,
        speakers_revision: Some(voices.revision),
        ..Default::default()
    });
    write_manifest(&meeting.directory, &manifest).unwrap();
}

/// The second review's N6: notes written before a correction are out of
/// date for every reader, not only the pane: `hex meetings` / MCP notes
/// say so, the Markdown reader marks them, and search stops offering them
/// as current evidence. Written with a revision, they never lose it.
#[test]
fn notes_written_before_a_correction_are_out_of_date_for_every_reader() {
    use crate::meeting::query::{Library, NotesFreshness, SearchQuery};
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    with_notes(&meeting, "Zephyrine will send the numbers.");
    let library = || Library::new(meeting.directory.parent().unwrap());
    let read = library().meeting(&meeting.id).unwrap();
    assert_eq!(read.notes_freshness(), Some(NotesFreshness::Current));
    let search = |library: &Library| {
        library
            .search(
                &SearchQuery {
                    query: "zephyrine".into(),
                    since: None,
                    until: None,
                    meeting_id: None,
                    limit: 10,
                    fuzzy: false,
                    include_in_progress: true,
                    vocabulary: Vec::new(),
                },
                0,
            )
            .unwrap()
    };
    assert!(
        search(&library()).contains("stored notes"),
        "{}",
        search(&library())
    );
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Bob".into(),
            remember: false,
        })
        .unwrap();
    let library = library();
    let read = library.meeting(&meeting.id).unwrap();
    assert_eq!(read.notes_freshness(), Some(NotesFreshness::Stale));
    let notes = library.notes(&meeting.id).unwrap();
    assert!(notes.contains("out of date"), "{notes}");
    let markdown = library
        .markdown(&meeting.id, Default::default(), 0)
        .unwrap();
    assert!(markdown.contains("out of date"), "{markdown}");
    assert!(
        !search(&library).contains("stored notes"),
        "stale notes are not offered as current evidence"
    );
}

/// N6: notes from before Hex recorded which speakers they saw, in a
/// meeting whose speakers changed, are not vouched for as current.
#[test]
fn notes_without_a_recorded_revision_are_not_called_current() {
    use crate::meeting::query::{Library, NotesFreshness};
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    with_notes(&meeting, "Someone will send it.");
    let mut manifest = read_manifest(&meeting.directory).unwrap();
    manifest.notes.as_mut().unwrap().speakers_revision = None;
    write_manifest(&meeting.directory, &manifest).unwrap();
    let read = Library::new(meeting.directory.parent().unwrap())
        .meeting(&meeting.id)
        .unwrap();
    assert_eq!(read.notes_freshness(), Some(NotesFreshness::Unknown));
}

/// The third review's F5: an ordinary export (no crash journal) that is
/// away while the speakers change is not acknowledged as current. It stays
/// out of date with a visible error, and is caught up once it is back,
/// without another correction.
#[test]
fn an_export_away_without_a_journal_stays_out_of_date_until_it_is_back() {
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    export::refresh(&meeting.directory);
    let path = meeting.directory.join("export.md");
    let aside = meeting.directory.join("export.md.aside");
    std::fs::rename(&path, &aside).unwrap();
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Alice".into(),
            remember: false,
        })
        .unwrap();
    export::refresh(&meeting.directory);
    let file = speakers_file(&meeting);
    assert!(file.exported_revision < file.revision, "not marked current");
    assert!(file.export_error.is_some(), "the reason is shown");
    let (_, voices) = meeting.read();
    assert!(voices.export_error.is_some());
    std::fs::rename(&aside, &path).unwrap();
    // Back, with no new correction: the next refresh (the launch sweep, or
    // the next change) catches it up.
    export::refresh(&meeting.directory);
    assert!(meeting.export().contains("Alice"), "{}", meeting.export());
    let file = speakers_file(&meeting);
    assert_eq!(file.exported_revision, file.revision);
    assert!(file.export_error.is_none());
}

/// The third review's F7: refined chapter summaries record the speakers
/// they were written from, so a single chapter copied after a change of
/// who said what carries the warning, even when no notes were written (a
/// refinement that succeeded beside notes that failed).
#[test]
fn a_single_chapter_copied_after_a_correction_says_it_may_be_out_of_date() {
    use crate::meeting::query::Library;
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    let (_, voices) = meeting.read();
    let mut manifest = read_manifest(&meeting.directory).unwrap();
    manifest.chapters = serde_json::from_value(serde_json::json!([
        {"title": "Plans", "summary": "Alice plans the launch.", "start_ms": 0},
        {"title": "Numbers", "summary": "The numbers are sent.", "start_ms": 5_000}
    ]))
    .unwrap();
    manifest.chapters_refined = true;
    manifest.chapters_speakers_revision = Some(voices.revision);
    manifest.notes = None;
    write_manifest(&meeting.directory, &manifest).unwrap();
    let library = || Library::new(meeting.directory.parent().unwrap());
    let copied = library().chapter_markdown(&meeting.id, 1, 0).unwrap();
    assert!(!copied.contains("don't rely on them"), "{copied}");
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Bob".into(),
            remember: false,
        })
        .unwrap();
    let copied = library().chapter_markdown(&meeting.id, 1, 0).unwrap();
    assert!(copied.contains("don't rely on them"), "{copied}");
    let library = library();
    let read = library.meeting(&meeting.id).unwrap();
    for view in read.chapter_views(0) {
        assert!(view.markdown().contains("don't rely on them"));
    }
}

/// The third review's F7: the notes block inside the exported Markdown is
/// marked out of date once who said what changes after the notes were
/// written (their words stay as written), and unmarked once the notes are
/// current again.
#[test]
fn exported_notes_say_they_are_out_of_date_after_a_correction() {
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    export::refresh(&meeting.directory);
    with_notes(&meeting, "Zephyrine will send the numbers.");
    // The export with Hex's notes block, as notes publish it.
    let mut manifest = read_manifest(&meeting.directory).unwrap();
    let block = crate::meeting::notes::render_notes_block(manifest.notes.as_ref().unwrap());
    let path = manifest.export_path.clone().unwrap();
    let original = std::fs::read_to_string(&path).unwrap();
    let with_block = crate::meeting::notes::apply_notes(&original, "Planning", "Planning", &block);
    std::fs::write(&path, &with_block).unwrap();
    manifest.export_sha256 = Some(crate::meeting::text_sha256(with_block.as_bytes()));
    write_manifest(&meeting.directory, &manifest).unwrap();
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Bob".into(),
            remember: false,
        })
        .unwrap();
    export::refresh(&meeting.directory);
    let export = meeting.export();
    assert!(export.contains("Bob"), "{export}");
    assert!(export.contains("Zephyrine will send the numbers."));
    assert!(export.contains("out of date"), "{export}");
    // Notes written again replace Hex's whole block, warning and all.
    let fresh = crate::meeting::notes::apply_notes(&export, "Planning", "Planning", &block);
    assert!(fresh.contains("Zephyrine will send the numbers."));
    assert!(!fresh.contains("out of date"), "{fresh}");
}

/// F7, the separate notes file (Separate notes file): it says the notes
/// are out of date once who said what changes after they were written,
/// like every other reader, while it is still Hex's copy.
#[test]
fn the_separate_notes_file_says_it_is_out_of_date_after_a_correction() {
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    export::refresh(&meeting.directory);
    with_notes(&meeting, "Zephyrine will send the numbers.");
    let mut manifest = read_manifest(&meeting.directory).unwrap();
    crate::meeting::notes_file::write_after_notes(&mut manifest, true);
    write_manifest(&meeting.directory, &manifest).unwrap();
    let notes = manifest.notes_export_path.clone().expect("a notes file");
    assert!(
        !std::fs::read_to_string(&notes)
            .unwrap()
            .contains("out of date")
    );
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Bob".into(),
            remember: false,
        })
        .unwrap();
    export::refresh(&meeting.directory);
    let text = std::fs::read_to_string(&notes).unwrap();
    assert!(text.contains("out of date"), "{text}");
    assert!(text.contains("Zephyrine will send the numbers."));
    let manifest = read_manifest(&meeting.directory).unwrap();
    assert_eq!(
        manifest.notes_export_sha256.as_deref(),
        Some(text_sha256(text.as_bytes()).as_str()),
        "still Hex's own copy"
    );
}

/// Review 4, finding 4: the main Markdown was annotated in another editor
/// (so it is the user's now and stays as it is), but the separate notes
/// file is untouched, still Hex's copy: it gets its warning on its own
/// ownership check.
#[test]
fn the_separate_notes_file_warns_even_when_the_markdown_was_edited_elsewhere() {
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    export::refresh(&meeting.directory);
    with_notes(&meeting, "P1 will send the numbers.");
    let mut manifest = read_manifest(&meeting.directory).unwrap();
    crate::meeting::notes_file::write_after_notes(&mut manifest, true);
    write_manifest(&meeting.directory, &manifest).unwrap();
    let path = manifest.export_path.clone().unwrap();
    let notes = manifest.notes_export_path.clone().unwrap();
    let edited = format!("{}\nAn external annotation.\n", meeting.export());
    std::fs::write(&path, &edited).unwrap();
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "P2".into(),
            remember: false,
        })
        .unwrap();
    export::refresh(&meeting.directory);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), edited);
    let text = std::fs::read_to_string(&notes).unwrap();
    assert!(text.contains("out of date"), "{text}");
    assert!(text.contains("P1 will send the numbers."));
    let saved = speakers_file(&meeting);
    assert_eq!(saved.exported_revision, saved.revision);
}

/// A notes file that can't be written leaves the export out of date, with
/// the error shown, and is caught up once it can be.
#[cfg(unix)]
#[test]
fn a_notes_file_that_cannot_be_written_keeps_the_export_out_of_date() {
    use std::os::unix::fs::PermissionsExt;
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    export::refresh(&meeting.directory);
    // The export and its notes file in a folder of their own.
    let folder = meeting.directory.join("exports");
    std::fs::create_dir(&folder).unwrap();
    let mut manifest = read_manifest(&meeting.directory).unwrap();
    let path = folder.join("export.md");
    std::fs::rename(manifest.export_path.as_ref().unwrap(), &path).unwrap();
    manifest.export_path = Some(path.clone());
    write_manifest(&meeting.directory, &manifest).unwrap();
    with_notes(&meeting, "P1 will send the numbers.");
    let mut manifest = read_manifest(&meeting.directory).unwrap();
    crate::meeting::notes_file::write_after_notes(&mut manifest, true);
    write_manifest(&meeting.directory, &manifest).unwrap();
    let notes = manifest.notes_export_path.clone().unwrap();
    assert!(notes.starts_with(&folder));
    let exported = std::fs::read_to_string(&path).unwrap();
    std::fs::write(&path, format!("{exported}\nMine.\n")).unwrap();
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "P2".into(),
            remember: false,
        })
        .unwrap();
    std::fs::set_permissions(&folder, std::fs::Permissions::from_mode(0o555)).unwrap();
    export::refresh(&meeting.directory);
    let pending = speakers_file(&meeting);
    std::fs::set_permissions(&folder, std::fs::Permissions::from_mode(0o755)).unwrap();
    assert!(pending.exported_revision < pending.revision);
    assert!(pending.export_error.is_some());
    assert!(
        !std::fs::read_to_string(&notes)
            .unwrap()
            .contains("out of date")
    );
    export::refresh(&meeting.directory);
    let done = speakers_file(&meeting);
    assert_eq!(done.exported_revision, done.revision);
    assert!(done.export_error.is_none());
    assert!(
        std::fs::read_to_string(&notes)
            .unwrap()
            .contains("out of date")
    );
}
