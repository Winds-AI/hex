use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use color_eyre::eyre::Result;

use super::super::{MeetingManifest, MeetingSource, TranscriptEntry, TranscriptEntryKey};
use super::corrections::{Fix, Target, correct_in};
use super::engine::{Gate, Progress, SpeakerEngine, TrackAnalysis, VoiceSpan};
use super::projection::{Label, Provenance, State, Voice};
use super::store::{self, Boundary, Loaded};

mod algebra_worker_prop_tests;
mod async_enrich_prop_tests;
mod engine_tests;
mod evidence_tests;
mod export_crash_prop_tests;
mod handoff_tests;
mod history_tests;
mod identity_tests;
mod live_session_prop_tests;
mod live_tests;
mod people_parity_prop_tests;
mod people_tests;
mod projection_tests;
mod real_call;
mod repair_tests;
mod schema_tests;

pub(super) fn entry(
    source: MeetingSource,
    start_ms: u64,
    end_ms: u64,
    text: &str,
) -> TranscriptEntry {
    TranscriptEntry {
        source,
        start_ms,
        end_ms,
        text: text.into(),
        voice: None,
    }
}

pub(super) fn span(start_ms: u64, end_ms: u64, voice: u32) -> VoiceSpan {
    VoiceSpan {
        start_ms,
        end_ms,
        voice,
        score: None,
        embedding: None,
    }
}

/// An engine that hears what it is told, per track, and can act while it
/// "runs", as the user or Hex would meanwhile.
pub(super) struct FakeEngine {
    pub system: Vec<VoiceSpan>,
    pub microphone: Vec<VoiceSpan>,
    pub meanwhile: Option<Box<dyn FnMut()>>,
    /// Voice embeddings for the call track, and their model.
    pub voices: Vec<super::engine::EngineVoice>,
    pub embedding_model: Option<String>,
    /// What a protocol 3 engine adds for the call track (seed scores).
    pub extra: super::engine::TrackExtra,
}

impl FakeEngine {
    pub fn hearing(system: Vec<VoiceSpan>) -> Self {
        Self {
            system,
            microphone: Vec::new(),
            meanwhile: None,
            voices: Vec::new(),
            embedding_model: None,
            extra: super::engine::TrackExtra::default(),
        }
    }
}

impl SpeakerEngine for FakeEngine {
    fn id(&self) -> String {
        "fake".into()
    }

    fn analyze(
        &mut self,
        track: &Path,
        _lines: &[(u64, u64)],
        gate: &Gate,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<TrackAnalysis> {
        gate.check()?;
        progress(Progress {
            done_ms: 0,
            total_ms: 1_000,
        });
        if let Some(meanwhile) = self.meanwhile.as_mut() {
            meanwhile();
        }
        gate.check()?;
        let microphone = track.file_name().and_then(|name| name.to_str()) == Some("microphone.wav");
        let spans = if microphone {
            self.microphone.clone()
        } else {
            self.system.clone()
        };
        Ok(TrackAnalysis {
            spans,
            voices: if microphone {
                Vec::new()
            } else {
                self.voices.clone()
            },
            embedding_model: self.embedding_model.clone(),
            extra: if microphone {
                super::engine::TrackExtra::default()
            } else {
                self.extra.clone()
            },
        })
    }
}

/// A finished meeting in a temporary folder, as Hex publishes one: manifest,
/// both tracks, `transcript.ndjson`, `transcript.md`, and an exported
/// Markdown file in the meetings folder.
pub(super) struct Meeting {
    pub directory: PathBuf,
    /// Its own id: meetings share nothing keyed by id (the notes claim
    /// is), so tests running at once never see each other's.
    pub id: String,
}

impl Meeting {
    pub fn new(entries: &[TranscriptEntry]) -> Self {
        Self::with(entries, false)
    }

    pub fn with(entries: &[TranscriptEntry], imported: bool) -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let next = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let id = format!("speakers-test-{}-{next}", std::process::id());
        let directory = std::env::temp_dir()
            .join(format!(
                "hex-speakers-{}-{}-{next}",
                std::process::id(),
                crate::desktop::events::now_ms(),
            ))
            .join(&id);
        std::fs::create_dir_all(&directory).unwrap();
        let mut manifest: MeetingManifest = serde_json::from_value(serde_json::json!({
            "schema_version": 1,
            "id": id,
            "title": "Planning",
            "status": "complete",
            "created_at_ms": 1_760_000_000_000_u64,
            "ended_at_ms": 1_760_000_100_000_u64,
            "duration_ms": 100_000,
            "system": {"file": "system.wav", "samples": 16_000, "dropped_packets": 0},
            "microphone": {"file": "microphone.wav", "samples": 16_000, "dropped_packets": 0},
            "error": null,
            "imported": imported
        }))
        .unwrap();
        std::fs::write(directory.join("system.wav"), b"").unwrap();
        std::fs::write(directory.join("microphone.wav"), b"").unwrap();
        super::super::publish_transcript_files(&directory, &manifest, entries).unwrap();
        let export = directory.join("export.md");
        let mut plain = entries.to_vec();
        let voices = super::attribute(&directory, imported, &mut plain);
        let markdown = super::super::markdown::render_named_document(&manifest, &plain, &voices);
        std::fs::write(&export, &markdown).unwrap();
        manifest.export_sha256 = Some(super::super::text_sha256(markdown.as_bytes()));
        manifest.export_path = Some(export);
        super::super::write_manifest(&directory, &manifest).unwrap();
        Self { directory, id }
    }

    /// Replaces the published transcript, as an edit or a new final pass
    /// would.
    pub fn rewrite_transcript(&self, entries: &[TranscriptEntry]) {
        let manifest = super::super::read_manifest(&self.directory).unwrap();
        super::super::publish_transcript_files(&self.directory, &manifest, entries).unwrap();
    }

    pub fn entries(&self) -> Vec<TranscriptEntry> {
        super::super::read_ndjson(&self.directory.join("transcript.ndjson")).unwrap()
    }

    /// The transcript as every reader sees it.
    pub fn read(&self) -> (Vec<TranscriptEntry>, super::Voices) {
        let mut entries = self.entries();
        let voices = super::attribute(&self.directory, false, &mut entries);
        (entries, voices)
    }

    pub fn labels(&self) -> Vec<String> {
        let (entries, voices) = self.read();
        entries
            .iter()
            .map(|entry| voices.label_of(entry).english())
            .collect()
    }

    pub fn analyze(&self, engine: &mut FakeEngine) {
        super::job::run(&self.directory, engine, &AtomicBool::new(false));
    }

    pub fn fix(&self, fix: Fix) -> Result<super::Applied> {
        correct_in(&self.directory, fix)
    }

    pub fn file_bytes(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.directory.join(name)).unwrap()
    }

    pub fn export(&self) -> String {
        std::fs::read_to_string(self.directory.join("export.md")).unwrap()
    }
}

impl Drop for Meeting {
    fn drop(&mut self) {
        if let Some(parent) = self.directory.parent() {
            let _ = std::fs::remove_dir_all(parent);
        }
    }
}

/// Three lines from the call and one from the microphone; the call's first
/// and last lines are one voice, its middle line another.
pub(super) fn call() -> Vec<TranscriptEntry> {
    vec![
        entry(MeetingSource::System, 0, 2_000, "Shall we start?"),
        entry(MeetingSource::Microphone, 2_500, 3_000, "Yes."),
        entry(MeetingSource::System, 4_000, 6_000, "I have the numbers."),
        entry(MeetingSource::System, 10_000, 12_000, "Thanks, both."),
    ]
}

pub(super) fn two_voices() -> FakeEngine {
    FakeEngine::hearing(vec![
        span(0, 2_000, 7),
        span(4_000, 6_000, 3),
        span(10_000, 12_000, 7),
    ])
}

pub(super) fn key(entry: &TranscriptEntry) -> TranscriptEntryKey {
    TranscriptEntryKey::of(entry)
}

#[test]
fn a_meeting_never_told_apart_reads_you_and_them() {
    let meeting = Meeting::new(&call());
    let (_, voices) = meeting.read();
    assert_eq!(voices.state, State::None);
    assert!(voices.speakers().is_empty());
    assert_eq!(meeting.labels(), ["Them", "You", "Them", "Them"]);
    assert!(!meeting.directory.join(store::FILE).exists());
}

#[test]
fn telling_speakers_apart_never_rewrites_the_transcript_manifest_or_markdown_source() {
    let meeting = Meeting::new(&call());
    let ndjson = meeting.file_bytes("transcript.ndjson");
    let markdown = meeting.file_bytes("transcript.md");
    let manifest = meeting.file_bytes("manifest.json");
    meeting.analyze(&mut two_voices());
    assert_eq!(meeting.file_bytes("transcript.ndjson"), ndjson);
    assert_eq!(meeting.file_bytes("transcript.md"), markdown);
    assert_eq!(meeting.file_bytes("manifest.json"), manifest);
    assert_eq!(
        meeting.labels(),
        ["Speaker 1", "You", "Speaker 2", "Speaker 1"],
        "voices are numbered by their first line"
    );
    let Loaded::Ready(file) = store::load(&meeting.directory) else {
        panic!("no speakers file");
    };
    assert_eq!(file.schema_version, store::SCHEMA_VERSION);
    assert_eq!(file.next_speaker, 3);
    assert_eq!(file.analysis.unwrap().engine, "fake");
}

#[test]
fn a_line_never_stores_its_voice_in_the_transcript() {
    let mut line = entry(MeetingSource::System, 0, 1_000, "Hi.");
    line.voice = Some(Voice::Speaker(4));
    let json = serde_json::to_string(&line).unwrap();
    assert!(!json.contains("voice"), "{json}");
    let back: TranscriptEntry = serde_json::from_str(&json).unwrap();
    assert_eq!(back.voice, None);
}

#[test]
fn a_line_deleted_while_the_engine_ran_does_not_come_back() {
    let meeting = Meeting::new(&call());
    let directory = meeting.directory.clone();
    let mut engine = two_voices();
    engine.meanwhile = Some(Box::new(move || {
        // The user deletes the second call line while the model runs.
        let mut entries: Vec<TranscriptEntry> =
            super::super::read_ndjson(&directory.join("transcript.ndjson")).unwrap();
        entries.retain(|entry| entry.text != "I have the numbers.");
        let manifest = super::super::read_manifest(&directory).unwrap();
        super::super::publish_transcript_files(&directory, &manifest, &entries).unwrap();
    }));
    meeting.analyze(&mut engine);
    assert_eq!(meeting.entries().len(), 3);
    assert_eq!(meeting.labels(), ["Speaker 1", "You", "Speaker 1"]);
    let file = store::load(&meeting.directory).file().cloned().unwrap();
    assert!(
        file.analysis
            .unwrap()
            .lines
            .iter()
            .all(|line| line.line.start_ms != 4_000),
        "the deleted line is not in the speakers file either"
    );
    let (_, voices) = meeting.read();
    assert_eq!(voices.state, State::Ready);
}

#[test]
fn a_late_result_keeps_a_correction_made_while_the_engine_ran() {
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    let directory = meeting.directory.clone();
    let mut engine = two_voices();
    engine.meanwhile = Some(Box::new(move || {
        correct_in(
            &directory,
            Fix::Rename {
                speaker: 2,
                name: "Priya".into(),
                remember: false,
            },
        )
        .unwrap();
    }));
    meeting.analyze(&mut engine);
    assert_eq!(meeting.labels(), ["Speaker 1", "You", "Priya", "Speaker 1"]);
}

#[test]
fn a_correction_beats_the_model_after_a_rerun_that_hears_otherwise() {
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    let entries = meeting.entries();
    meeting
        .fix(Fix::Assign {
            lines: vec![key(&entries[0])],
            to: Target::Speaker(2),
        })
        .unwrap();
    meeting
        .fix(Fix::Rename {
            speaker: 2,
            name: "Priya".into(),
            remember: false,
        })
        .unwrap();
    assert_eq!(meeting.labels(), ["Priya", "You", "Priya", "Speaker 1"]);
    // Another run numbers the voices by first line, the other way round:
    // its first voice is the one already called Priya.
    meeting.analyze(&mut FakeEngine::hearing(vec![
        span(0, 2_000, 1),
        span(4_000, 6_000, 1),
        span(10_000, 12_000, 2),
    ]));
    assert_eq!(
        meeting.labels(),
        ["Priya", "You", "Priya", "Speaker 1"],
        "names and assignments stay with the same voices"
    );
}

#[test]
fn labels_are_never_moved_onto_rewritten_words_by_their_timing() {
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    let mut entries = meeting.entries();
    entries[2].text = "I have other numbers.".into();
    let manifest = super::super::read_manifest(&meeting.directory).unwrap();
    super::super::publish_transcript_files(&meeting.directory, &manifest, &entries).unwrap();
    assert_eq!(meeting.labels(), ["Speaker 1", "You", "Them", "Speaker 1"]);
    let (_, voices) = meeting.read();
    assert_eq!(voices.state, State::NeedsRefresh { unmatched: 1 });
}

#[test]
fn an_unknown_speakers_file_version_is_ignored_and_never_overwritten() {
    let meeting = Meeting::new(&call());
    let future = br#"{"schema_version": 99, "people": ["kept as is"]}"#;
    std::fs::write(meeting.directory.join(store::FILE), future).unwrap();
    assert_eq!(meeting.labels(), ["Them", "You", "Them", "Them"]);
    let (_, voices) = meeting.read();
    assert!(
        matches!(voices.state, State::Ignored(_)),
        "{:?}",
        voices.state
    );
    assert!(
        meeting
            .fix(Fix::Rename {
                speaker: 1,
                name: "Ana".into(),
                remember: false,
            })
            .is_err()
    );
    meeting.analyze(&mut two_voices());
    assert_eq!(meeting.file_bytes(store::FILE), future);
}

#[test]
fn a_damaged_speakers_file_is_left_as_it_is() {
    let meeting = Meeting::new(&call());
    std::fs::write(
        meeting.directory.join(store::FILE),
        b"{\"schema_version\": 1, ",
    )
    .unwrap();
    assert_eq!(meeting.labels(), ["Them", "You", "Them", "Them"]);
    meeting.analyze(&mut two_voices());
    assert_eq!(meeting.file_bytes(store::FILE), b"{\"schema_version\": 1, ");
}

#[test]
fn a_crash_before_the_rename_leaves_the_speakers_as_they_were() {
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    let before = meeting.file_bytes(store::FILE);
    store::CRASH_AT.with(|crash| crash.set(Some(Boundary::BeforeRename)));
    let crashed = meeting.fix(Fix::Rename {
        speaker: 1,
        name: "Ana".into(),
        remember: false,
    });
    store::CRASH_AT.with(|crash| crash.set(None));
    assert!(crashed.is_err());
    assert_eq!(meeting.file_bytes(store::FILE), before);
    assert!(
        meeting
            .directory
            .join(format!("{}.tmp", store::FILE))
            .exists()
    );
    assert_eq!(meeting.labels()[0], "Speaker 1");
    // The leftover temporary file is simply replaced next time.
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Ana".into(),
            remember: false,
        })
        .unwrap();
    assert_eq!(meeting.labels()[0], "Ana");
}

#[test]
fn a_crash_after_the_rename_keeps_the_new_speakers() {
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    store::CRASH_AT.with(|crash| crash.set(Some(Boundary::AfterRename)));
    let crashed = meeting.fix(Fix::Rename {
        speaker: 1,
        name: "Ana".into(),
        remember: false,
    });
    store::CRASH_AT.with(|crash| crash.set(None));
    assert!(crashed.is_err());
    assert_eq!(meeting.labels()[0], "Ana");
}

#[test]
fn a_crash_while_saving_an_analysis_leaves_the_meeting_readable() {
    let meeting = Meeting::new(&call());
    store::CRASH_AT.with(|crash| crash.set(Some(Boundary::BeforeRename)));
    meeting.analyze(&mut two_voices());
    store::CRASH_AT.with(|crash| crash.set(None));
    assert!(!meeting.directory.join(store::FILE).exists());
    assert_eq!(meeting.labels(), ["Them", "You", "Them", "Them"]);
}

#[test]
fn a_result_for_a_deleted_meeting_does_not_recreate_its_folder() {
    let meeting = Meeting::new(&call());
    let directory = meeting.directory.clone();
    let trash = directory.with_file_name("trashed");
    let moved = trash.clone();
    let mut engine = two_voices();
    engine.meanwhile = Some(Box::new(move || {
        super::super::delete::delete_meeting(&directory, |path| {
            if path == directory {
                std::fs::rename(path, &moved)?;
            }
            Ok(())
        })
        .unwrap();
    }));
    meeting.analyze(&mut engine);
    assert!(!meeting.directory.exists());
    assert!(!trash.join(store::FILE).exists());
}

#[test]
fn the_speakers_file_goes_to_the_trash_with_its_meeting() {
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    let trash = meeting.directory.with_file_name("trashed");
    let directory = meeting.directory.clone();
    super::super::delete::delete_meeting(&directory, |path| {
        if path == directory {
            std::fs::rename(path, &trash)?;
        }
        Ok(())
    })
    .unwrap();
    assert!(trash.join(store::FILE).exists());
}

#[test]
fn a_cancelled_run_writes_nothing() {
    let meeting = Meeting::new(&call());
    super::job::run(
        &meeting.directory,
        &mut two_voices(),
        &AtomicBool::new(true),
    );
    assert!(!meeting.directory.join(store::FILE).exists());
}

#[test]
fn a_meeting_whose_audio_was_removed_is_not_told_apart() {
    let meeting = Meeting::new(&call());
    let mut manifest = super::super::read_manifest(&meeting.directory).unwrap();
    manifest.audio_removed_at_ms = Some(1);
    super::super::write_manifest(&meeting.directory, &manifest).unwrap();
    meeting.analyze(&mut two_voices());
    let (_, voices) = meeting.read();
    assert_eq!(voices.state, State::None);
    assert!(voices.error.unwrap().contains("audio"));
}

#[test]
fn the_exported_markdown_follows_the_speakers_while_it_is_hexs_copy() {
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    super::export::refresh(&meeting.directory);
    assert!(
        meeting.export().contains("**Speaker 2** · 00:04"),
        "{}",
        meeting.export()
    );
    meeting
        .fix(Fix::Rename {
            speaker: 2,
            name: "*Priya* [x](y) <b>".into(),
            remember: false,
        })
        .unwrap();
    super::export::refresh(&meeting.directory);
    assert!(
        meeting
            .export()
            .contains("**\\*Priya\\* \\[x\\](y) \\<b\\>** · 00:04"),
        "a name can't open Markdown: {}",
        meeting.export()
    );
    // Edited by hand: left alone.
    std::fs::write(meeting.directory.join("export.md"), "# Mine\n").unwrap();
    meeting.fix(Fix::ClearName { speaker: 2 }).unwrap();
    super::export::refresh(&meeting.directory);
    assert_eq!(meeting.export(), "# Mine\n");
}

#[test]
fn an_export_put_off_while_notes_held_the_meeting_catches_up_later() {
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    {
        let _notes = super::super::notes::InProgress::claim(&meeting.id).unwrap();
        super::export::refresh(&meeting.directory);
        assert!(meeting.export().contains("**Them** · 00:04"));
    }
    super::export::refresh(&meeting.directory);
    assert!(meeting.export().contains("**Speaker 2** · 00:04"));
    let file = store::load(&meeting.directory).file().cloned().unwrap();
    assert_eq!(file.exported_revision, file.revision);
}

#[test]
fn undo_takes_back_the_latest_correction_even_after_reopening() {
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    meeting
        .fix(Fix::Rename {
            speaker: 1,
            name: "Ana".into(),
            remember: false,
        })
        .unwrap();
    meeting.fix(Fix::Merge { from: 2, into: 1 }).unwrap();
    assert_eq!(meeting.labels(), ["Ana", "You", "Ana", "Ana"]);
    // Reading again is reopening: everything comes from the file.
    let (_, voices) = meeting.read();
    assert_eq!(voices.undo, Some(super::projection::UndoKind::Merge));
    meeting.fix(Fix::Undo).unwrap();
    assert_eq!(meeting.labels(), ["Ana", "You", "Speaker 2", "Ana"]);
    meeting.fix(Fix::Undo).unwrap();
    assert_eq!(
        meeting.labels(),
        ["Speaker 1", "You", "Speaker 2", "Speaker 1"]
    );
    assert!(meeting.fix(Fix::Undo).is_err());
}

#[test]
fn a_new_speaker_takes_a_fresh_id_that_undo_never_hands_out_again() {
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    let entries = meeting.entries();
    let made = meeting
        .fix(Fix::Assign {
            lines: vec![key(&entries[3])],
            to: Target::New,
        })
        .unwrap();
    assert_eq!(made.created, Some(3));
    assert_eq!(
        meeting.labels(),
        ["Speaker 1", "You", "Speaker 2", "Speaker 3"]
    );
    meeting.fix(Fix::Undo).unwrap();
    let again = meeting
        .fix(Fix::Split {
            speaker: 1,
            lines: vec![key(&entries[3])],
        })
        .unwrap();
    assert_eq!(again.created, Some(4), "id 3 is never handed out again");
    assert_eq!(
        meeting.labels(),
        ["Speaker 1", "You", "Speaker 2", "Speaker 3"],
        "but the label a person reads doesn't skip a number"
    );
}

#[test]
fn corrections_are_checked_against_what_the_meeting_shows() {
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    let entries = meeting.entries();
    let rename = |speaker, name: &str| Fix::Rename {
        speaker,
        name: name.into(),
        remember: false,
    };
    assert!(meeting.fix(rename(9, "Nobody")).is_err(), "no such speaker");
    assert!(
        meeting.fix(rename(1, "   ")).is_err(),
        "an empty name is Clear"
    );
    assert!(meeting.fix(rename(1, &"x".repeat(81))).is_err());
    assert!(
        meeting.fix(Fix::ClearName { speaker: 1 }).is_err(),
        "nothing to clear"
    );
    assert!(meeting.fix(Fix::Merge { from: 1, into: 1 }).is_err());
    assert!(
        meeting
            .fix(Fix::Split {
                speaker: 1,
                lines: vec![key(&entries[2])],
            })
            .is_err(),
        "speaker 1 didn't say that line"
    );
    assert!(
        meeting
            .fix(Fix::Split {
                speaker: 2,
                lines: vec![key(&entries[2])],
            })
            .is_err(),
        "splitting every line off is a rename"
    );
    let gone = TranscriptEntryKey {
        source: MeetingSource::System,
        start_ms: 99,
        end_ms: 100,
    };
    assert!(
        meeting
            .fix(Fix::Assign {
                lines: vec![gone],
                to: Target::New
            })
            .is_err()
    );
    let named = meeting.fix(rename(1, "  Sam \n Lee\t")).unwrap();
    assert!(named.message.contains("Sam Lee"));
    assert_eq!(meeting.labels()[0], "Sam Lee");
}

#[test]
fn a_reassigned_line_reads_as_the_users_choice() {
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    let entries = meeting.entries();
    meeting
        .fix(Fix::Assign {
            lines: vec![key(&entries[0])],
            to: Target::Speaker(2),
        })
        .unwrap();
    let (entries, voices) = meeting.read();
    let attribution = voices.attribution(&entries[0]).unwrap();
    assert_eq!(attribution.voice, Voice::Speaker(2));
    assert_eq!(attribution.provenance, Provenance::User);
    assert_eq!(voices.label_of(&entries[0]), Label::Numbered(2));
}

#[test]
fn an_old_meeting_written_before_speakers_still_reads() {
    // A transcript line as older Hex (and the official app) writes it.
    let line: TranscriptEntry =
        serde_json::from_str(r#"{"source":"system","start_ms":0,"end_ms":1000,"text":"Hi."}"#)
            .unwrap();
    let meeting = Meeting::new(&[line]);
    assert_eq!(meeting.labels(), ["Them"]);
    // An imported file's one track still reads Speaker.
    let imported = Meeting::with(&call(), true);
    let mut entries = imported.entries();
    let voices = super::attribute(&imported.directory, true, &mut entries);
    assert_eq!(voices.label_of(&entries[0]).english(), "Speaker");
}

#[test]
fn a_speaker_whose_lines_were_all_deleted_is_no_longer_listed() {
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut two_voices());
    let mut entries = meeting.entries();
    entries.retain(|entry| entry.text != "I have the numbers.");
    let manifest = super::super::read_manifest(&meeting.directory).unwrap();
    super::super::publish_transcript_files(&meeting.directory, &manifest, &entries).unwrap();
    let (_, voices) = meeting.read();
    let ids: Vec<u32> = voices.speakers().iter().map(|speaker| speaker.id).collect();
    assert_eq!(ids, [1]);
    assert_eq!(
        voices.state,
        State::Ready,
        "a deletion leaves every other line matched"
    );
}

#[test]
fn a_line_the_engine_is_unsure_of_reads_unclear_in_every_output() {
    let meeting = Meeting::new(&call());
    // The last call line is half one voice, half another.
    meeting.analyze(&mut FakeEngine::hearing(vec![
        span(0, 2_000, 7),
        span(4_000, 6_000, 3),
        span(10_000, 11_000, 7),
        span(11_000, 12_000, 3),
    ]));
    assert_eq!(
        meeting.labels(),
        ["Speaker 1", "You", "Speaker 2", "Speaker unclear"]
    );
    let (entries, voices) = meeting.read();
    assert_eq!(voices.to_check(), 1);
    assert_eq!(
        voices.attribution(&entries[3]).unwrap().candidates,
        [2, 1],
        "a tie, both kept"
    );
    super::export::refresh(&meeting.directory);
    assert!(
        meeting.export().contains("**Speaker unclear** · 00:10"),
        "{}",
        meeting.export()
    );
    // Saying it is speaker 2's settles it, and the export follows.
    meeting
        .fix(Fix::Assign {
            lines: vec![key(&entries[3])],
            to: Target::Speaker(2),
        })
        .unwrap();
    super::export::refresh(&meeting.directory);
    assert!(meeting.export().contains("**Speaker 2** · 00:10"));
}

#[test]
fn two_people_at_the_microphone_are_two_speakers_until_one_is_me() {
    let lines = vec![
        entry(MeetingSource::Microphone, 0, 9_000, "I'll start."),
        entry(MeetingSource::System, 10_000, 12_000, "Go ahead."),
        entry(
            MeetingSource::Microphone,
            13_000,
            22_000,
            "And I sit next to her.",
        ),
    ];
    let meeting = Meeting::new(&lines);
    let mut engine = FakeEngine::hearing(vec![span(10_000, 12_000, 1)]);
    engine.microphone = vec![span(0, 9_000, 1), span(13_000, 22_000, 2)];
    meeting.analyze(&mut engine);
    assert_eq!(
        meeting.labels(),
        ["Speaker 2", "Speaker 1", "Speaker 3"],
        "the call's voice is numbered first; nobody is guessed to be you"
    );
    meeting.fix(Fix::Me { speaker: Some(2) }).unwrap();
    assert_eq!(meeting.labels(), ["You", "Speaker 1", "Speaker 3"]);
    meeting.fix(Fix::Undo).unwrap();
    assert_eq!(meeting.labels()[0], "Speaker 2");
}

#[test]
fn one_voice_at_the_microphone_stays_you() {
    let lines = vec![
        entry(MeetingSource::Microphone, 0, 9_000, "Hello."),
        entry(MeetingSource::System, 10_000, 12_000, "Hi."),
    ];
    let meeting = Meeting::new(&lines);
    let mut engine = FakeEngine::hearing(vec![span(10_000, 12_000, 1)]);
    engine.microphone = vec![span(0, 9_000, 1)];
    meeting.analyze(&mut engine);
    assert_eq!(meeting.labels(), ["You", "Speaker 1"]);
    let (_, voices) = meeting.read();
    let you = voices
        .speakers()
        .iter()
        .find(|row| row.label == Label::You)
        .unwrap();
    assert!(you.me, "listed as You, so Not me and Rename can reach it");
    assert_eq!(you.source, MeetingSource::Microphone);
}

/// A track without a transcript line is never diarized (a silent
/// microphone over a long call cost seconds for nothing); a microphone
/// with even one line is analyzed as before.
#[test]
fn a_track_without_transcript_lines_is_never_analyzed() {
    let heard = |entries: &[TranscriptEntry]| {
        let meeting = Meeting::new(entries);
        let calls = std::rc::Rc::new(std::cell::Cell::new(0));
        let mut engine = two_voices();
        engine.microphone = vec![span(2_500, 3_000, 1)];
        let counted = calls.clone();
        engine.meanwhile = Some(Box::new(move || counted.set(counted.get() + 1)));
        meeting.analyze(&mut engine);
        (calls.get(), meeting.labels(), meeting.read().1.state)
    };
    let mut call_only = call();
    call_only.retain(|entry| entry.source == MeetingSource::System);
    let (calls, labels, state) = heard(&call_only);
    assert_eq!(calls, 1, "only the call track ran");
    assert_eq!(labels, ["Speaker 1", "Speaker 2", "Speaker 1"]);
    assert_eq!(state, State::Ready);
    let (calls, labels, _) = heard(&call());
    assert_eq!(calls, 2, "the microphone has a line");
    // Its one short voice is heard (too little to count as a second person
    // at the Mac, so the line is unclear rather than plain "You").
    assert_eq!(
        labels,
        ["Speaker 1", "Speaker unclear", "Speaker 2", "Speaker 1"]
    );
}

/// A fragment the engine heard no speech in (`no_speech`) takes the one
/// voice right beside it (within 300 ms), as the spans would decide it;
/// far from every voice, or between two, it keeps its source label.
#[test]
fn a_short_line_with_no_speech_takes_the_one_voice_beside_it() {
    use super::assign::{Track, attribute_lines};
    use super::engine::LineEvidence;
    use super::store::Decision;
    let entries = vec![
        entry(MeetingSource::System, 3_000, 3_150, "Mm."),
        entry(MeetingSource::System, 10_000, 10_150, "Uh."),
        entry(MeetingSource::System, 20_100, 20_200, "So."),
    ];
    let mut track = Track::new(
        MeetingSource::System,
        0,
        vec![
            span(0, 2_900, 1),
            span(18_000, 20_000, 1),
            span(20_300, 22_000, 2),
        ],
    );
    track.extra.lines = entries
        .iter()
        .map(|entry| LineEvidence {
            start_ms: entry.start_ms,
            end_ms: entry.end_ms,
            reason: Some("no_speech".into()),
            ..LineEvidence::default()
        })
        .collect();
    let heard = attribute_lines(&entries, &[track]);
    let decision = |start: u64| {
        heard
            .lines
            .iter()
            .find(|line| line.line.start_ms == start)
            .map(|line| line.decision)
            .unwrap()
    };
    let one = heard.speakers[0].id;
    assert_eq!(decision(3_000), Decision::Speaker { speaker: one });
    assert_eq!(decision(10_000), Decision::Silent, "far from every voice");
    assert_eq!(decision(20_100), Decision::Silent, "between two voices");
}
