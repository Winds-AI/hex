//! People remembered across meetings: seeds for the engine, recognition
//! when a meeting is read (named, offered, or nothing), learning only from
//! what the user confirmed, and one embedding model never mixed with another.

use std::collections::BTreeMap;
use std::path::PathBuf;

use super::super::corrections::Fix;
use super::super::engine::{EngineVoice, TrackExtra, VoiceExtra};
use super::super::live::{LiveFile, LiveVoice, project_live, remember_live, same_voice};
use super::super::people::{
    self, Learned, People, PersonProfile, Recognition, VoiceEvidence, Who, recognize,
};
use super::super::store::{self, Loaded, Verdict};
use super::{Meeting, call};

pub(super) const EMB: &str = "emb-sha";

/// A people file of its own for this test's thread, removed after.
pub(super) struct PeopleFile {
    path: PathBuf,
}

impl PeopleFile {
    pub(super) fn new(people: &[PersonProfile]) -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let next = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "hex-people-{}-{}-{next}",
            std::process::id(),
            crate::desktop::events::now_ms()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join(people::FILE);
        std::fs::write(
            &path,
            serde_json::to_vec(&serde_json::json!({"version": 1, "people": people})).unwrap(),
        )
        .unwrap();
        people::use_in_tests(Some(path.clone()));
        Self { path }
    }

    pub(super) fn store_path(&self) -> PathBuf {
        self.path.clone()
    }

    pub(super) fn store(&self) -> People {
        People::at(self.path.clone())
    }

    fn person(&self, id: &str) -> PersonProfile {
        self.store()
            .list()
            .into_iter()
            .find(|person| person.id == id)
            .unwrap_or_else(|| panic!("no person {id}"))
    }
}

impl Drop for PeopleFile {
    fn drop(&mut self) {
        people::use_in_tests(None);
        if let Some(parent) = self.path.parent() {
            let _ = std::fs::remove_dir_all(parent);
        }
    }
}

fn person(id: &str, name: &str, embedding: &[f32], total_sec: f32) -> PersonProfile {
    PersonProfile {
        id: id.into(),
        name: name.into(),
        color_index: 0,
        embedder_sha256: EMB.into(),
        embedding: embedding.to_vec(),
        total_sec,
        meetings_count: 1,
        last_seen_ms: 1,
    }
}

pub(super) fn alice() -> PersonProfile {
    person("a", "Alice", &[1.0, 0.0, 0.0, 0.0], 40.0)
}

pub(super) fn bo() -> PersonProfile {
    person("b", "Bo", &[0.0, 1.0, 0.0, 0.0], 40.0)
}

/// A unit voice embedding with these cosines to Alice ("a", the first
/// axis) and Bo ("b", the second).
fn toward(cosines: &[(&str, f32)]) -> Vec<f32> {
    let mut vector = vec![0.0_f32; 4];
    for (key, cosine) in cosines {
        let axis = match *key {
            "a" => 0,
            "b" => 1,
            other => panic!("no axis for {other}"),
        };
        vector[axis] = *cosine;
    }
    vector[2] = (1.0 - vector[0].powi(2) - vector[1].powi(2))
        .max(0.0)
        .sqrt();
    vector
}

fn heard(cosines: &[(&str, f32)], embedding_sec: f32) -> VoiceEvidence {
    VoiceEvidence {
        embedding_sec: Some(embedding_sec),
        embedding: Some(toward(cosines)),
    }
}

/// The call's two voices (7: lines 1 and 4; 3: line 3) with embeddings of
/// model [`EMB`] that score `seven` and `three` against Alice and Bo (each
/// a fixed embedding when given none). The engine scores nobody itself:
/// people are recognized from the stored embeddings alone.
pub(super) fn engine(seven: &[(&str, f32)], three: &[(&str, f32)]) -> super::FakeEngine {
    let mut engine = super::two_voices();
    engine.embedding_model = Some(EMB.into());
    let embedding = |cosines: &[(&str, f32)], otherwise: [f32; 4]| {
        if cosines.is_empty() {
            otherwise.to_vec()
        } else {
            toward(cosines)
        }
    };
    engine.voices = vec![
        EngineVoice {
            voice: 7,
            embedding: Some(embedding(seven, [0.8, 0.6, 0.0, 0.0])),
        },
        EngineVoice {
            voice: 3,
            embedding: Some(embedding(three, [0.0, 0.6, 0.8, 0.0])),
        },
    ];
    engine.extra = TrackExtra {
        voices: vec![
            VoiceExtra {
                voice: 7,
                embedding_sec: Some(30.0),
                seeds: Vec::new(),
            },
            VoiceExtra {
                voice: 3,
                embedding_sec: Some(30.0),
                seeds: Vec::new(),
            },
        ],
        ..TrackExtra::default()
    };
    engine
}

/// The speaker id lines 1 and 3 of the call read as.
pub(super) fn speakers_of(meeting: &Meeting) -> (u32, u32) {
    let (entries, _) = meeting.read();
    let id = |index: usize| match entries[index].voice {
        Some(super::super::projection::Voice::Speaker(id)) => id,
        other => panic!("line {index} reads {other:?}"),
    };
    (id(0), id(2))
}

pub(super) fn links(meeting: &Meeting) -> Vec<store::PersonLink> {
    match store::load(&meeting.directory) {
        Loaded::Ready(file) => file.people,
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_clear_match_is_remembered_and_a_likely_one_only_suggested() {
    let people = [alice(), bo()];
    assert!(matches!(
        recognize(&heard(&[("a", 0.80), ("b", 0.55)], 30.0), &people, Some(EMB), &[]),
        Some(Recognition::Remembered { person, .. }) if person == "a"
    ));
    assert_eq!(
        recognize(
            &heard(&[("a", 0.66), ("b", 0.50)], 30.0),
            &people,
            Some(EMB),
            &[]
        ),
        Some(Recognition::Suggested { person: "a".into() })
    );
    // Clears the bar but not the runner-up: high, then medium margin.
    assert_eq!(
        recognize(
            &heard(&[("a", 0.75), ("b", 0.66)], 30.0),
            &people,
            Some(EMB),
            &[]
        ),
        Some(Recognition::Suggested { person: "a".into() })
    );
    assert_eq!(
        recognize(
            &heard(&[("a", 0.70), ("b", 0.65)], 30.0),
            &people,
            Some(EMB),
            &[]
        ),
        None
    );
    assert_eq!(
        recognize(&heard(&[("a", 0.60)], 30.0), &people, Some(EMB), &[]),
        None
    );
}

#[test]
fn too_little_speech_or_a_turned_down_person_recognizes_nobody() {
    let people = [alice(), bo()];
    let clear = heard(&[("a", 0.85)], 30.0);
    assert_eq!(
        recognize(&heard(&[("a", 0.85)], 9.0), &people, Some(EMB), &[]),
        None
    );
    let mut thin = alice();
    thin.total_sec = 19.0;
    assert_eq!(recognize(&clear, &[thin], Some(EMB), &[]), None);
    assert_eq!(recognize(&clear, &people, Some(EMB), &["a"]), None);
    // A voice without an embedding is nobody.
    let unheard = VoiceEvidence {
        embedding_sec: Some(30.0),
        embedding: None,
    };
    assert_eq!(recognize(&unheard, &people, Some(EMB), &[]), None);
}

#[test]
fn profiles_of_another_embedding_model_are_never_compared() {
    let mut other = alice();
    other.embedder_sha256 = "another-model".into();
    let clear = heard(&[("a", 0.95)], 30.0);
    assert_eq!(recognize(&clear, &[other.clone()], Some(EMB), &[]), None);
    assert_eq!(
        recognize(&clear, &[alice()], Some("another-model"), &[]),
        None
    );
    assert_eq!(recognize(&clear, &[alice()], None, &[]), None);
    // Learning keeps them apart too.
    let file = PeopleFile::new(&[other]);
    let voice = Learned {
        embedding: vec![1.0, 0.0, 0.0, 0.0],
        sec: 30.0,
        model: EMB.into(),
    };
    assert!(file.store().learn(Who::Person("a"), &voice, 5).is_err());
    let id = file.store().learn(Who::Named("Alice"), &voice, 5).unwrap();
    assert_ne!(id, "a", "a new Alice of this model, apart from the other");
    assert_eq!(file.store().list().len(), 2);
    assert_eq!(
        file.person("a").total_sec,
        40.0,
        "the other model's profile is untouched"
    );
}

#[test]
fn learning_moves_the_profile_by_the_speech_it_rests_on() {
    let file = PeopleFile::new(&[person("a", "Alice", &[1.0, 0.0], 30.0)]);
    let voice = Learned {
        embedding: vec![0.0, 2.0],
        sec: 10.0,
        model: EMB.into(),
    };
    file.store().learn(Who::Person("a"), &voice, 99).unwrap();
    let alice = file.person("a");
    let norm = (30.0_f32 * 30.0 + 10.0 * 10.0).sqrt();
    assert!((alice.embedding[0] - 30.0 / norm).abs() < 1e-5);
    assert!((alice.embedding[1] - 10.0 / norm).abs() < 1e-5);
    assert_eq!(alice.total_sec, 40.0);
    assert_eq!(alice.meetings_count, 2);
    assert_eq!(alice.last_seen_ms, 99);
    // One long call moves it by at most two minutes of speech.
    let long = Learned {
        sec: 3_600.0,
        ..voice
    };
    file.store().learn(Who::Person("a"), &long, 100).unwrap();
    assert_eq!(file.person("a").total_sec, 160.0);
}

#[test]
fn a_remembered_person_can_be_renamed_and_forgotten() {
    let file = PeopleFile::new(&[alice(), bo()]);
    file.store().rename("a", "  Alicia ").unwrap();
    assert_eq!(file.person("a").name, "Alicia");
    assert!(
        file.store().rename("a", " ").is_err(),
        "a person needs a name"
    );
    file.store().forget("b").unwrap();
    assert_eq!(file.store().list().len(), 1);
    assert!(file.store().forget("b").is_err());
    assert!(file.store().rename("b", "Bo").is_err());
}

#[test]
fn an_unreadable_people_file_is_never_replaced() {
    let file = PeopleFile::new(&[]);
    std::fs::write(&file.path, b"{not json").unwrap();
    assert!(file.store().list().is_empty());
    assert!(file.store().forget("a").is_err());
    assert_eq!(std::fs::read(&file.path).unwrap(), b"{not json");
}

#[test]
fn a_meeting_reads_the_remembered_person_and_offers_the_likely_one() {
    let _people = PeopleFile::new(&[alice(), bo()]);
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut engine(
        &[("a", 0.81), ("b", 0.40)],
        &[("b", 0.66), ("a", 0.45)],
    ));
    let (seven, three) = speakers_of(&meeting);
    let (_, voices) = meeting.read();
    let row = voices.speaker(seven).unwrap();
    assert_eq!(row.name.as_deref(), Some("Alice"));
    assert!(row.remembered);
    let offered = voices.speaker(three).unwrap();
    assert_eq!(offered.name, None);
    assert!(!offered.remembered);
    assert_eq!(
        offered.suggested_person.as_ref().map(|p| p.name.as_str()),
        Some("Bo")
    );
    assert_eq!(meeting.labels()[0], "Alice");
    assert_eq!(meeting.labels()[3], "Alice");
    assert!(meeting.labels()[2].starts_with("Speaker "));
    assert!(links(&meeting).is_empty(), "a guess is never stored");
}

/// A person remembered after a meeting was analyzed is recognized there at
/// once, with no new analysis: recognition scores the stored voice
/// embeddings against the profiles as they are now.
#[test]
fn a_person_remembered_later_is_recognized_in_an_older_meeting() {
    let meeting = {
        let _nobody = PeopleFile::new(&[]);
        let meeting = Meeting::new(&call());
        meeting.analyze(&mut engine(
            &[("a", 0.81), ("b", 0.40)],
            &[("b", 0.66), ("a", 0.45)],
        ));
        let (seven, _) = speakers_of(&meeting);
        assert_eq!(meeting.read().1.speaker(seven).unwrap().name, None);
        meeting
    };
    let analyzed = meeting.file_bytes(store::FILE);
    let _people = PeopleFile::new(&[alice(), bo()]);
    let (seven, three) = speakers_of(&meeting);
    let (_, voices) = meeting.read();
    let row = voices.speaker(seven).unwrap();
    assert_eq!(row.name.as_deref(), Some("Alice"));
    assert!(row.remembered);
    assert_eq!(
        voices
            .speaker(three)
            .unwrap()
            .suggested_person
            .as_ref()
            .map(|p| p.name.as_str()),
        Some("Bo")
    );
    assert_eq!(
        meeting.file_bytes(store::FILE),
        analyzed,
        "nothing was analyzed or written again"
    );
}

#[test]
fn a_person_reads_on_one_speaker_at_most_and_never_beside_their_own_name() {
    let _people = PeopleFile::new(&[alice(), bo()]);
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut engine(
        &[("a", 0.90), ("b", 0.40)],
        &[("a", 0.80), ("b", 0.30)],
    ));
    let (seven, three) = speakers_of(&meeting);
    let (_, voices) = meeting.read();
    assert!(
        voices.speaker(seven).unwrap().remembered,
        "the closest keeps Alice"
    );
    let other = voices.speaker(three).unwrap();
    assert!(!other.remembered);
    assert_eq!(
        other
            .suggested_person
            .as_ref()
            .map(|p| p.person_id.as_str()),
        Some("a")
    );
    // The user names the other speaker Alice: the guess gives way.
    meeting
        .fix(Fix::Rename {
            speaker: three,
            name: "alice".into(),
            remember: false,
        })
        .unwrap();
    let (_, voices) = meeting.read();
    let guessed = voices.speaker(seven).unwrap();
    assert!(!guessed.remembered && guessed.suggested_person.is_none());
    assert_eq!(guessed.name, None);
}

#[test]
fn a_name_the_user_gives_wins_over_a_remembered_one() {
    let file = PeopleFile::new(&[alice(), bo()]);
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut engine(&[("a", 0.81)], &[]));
    let (seven, _) = speakers_of(&meeting);
    meeting
        .fix(Fix::Rename {
            speaker: seven,
            name: "Zed".into(),
            remember: false,
        })
        .unwrap();
    let (_, voices) = meeting.read();
    let row = voices.speaker(seven).unwrap();
    assert_eq!(row.name.as_deref(), Some("Zed"));
    assert!(!row.remembered && row.suggested_person.is_none());
    assert_eq!(
        file.store().list(),
        [alice(), bo()],
        "nothing learned without remember"
    );
}

#[test]
fn accepting_a_suggestion_names_the_speaker_and_teaches_only_that_person() {
    let file = PeopleFile::new(&[alice(), bo()]);
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut engine(&[("a", 0.81)], &[("b", 0.66), ("a", 0.45)]));
    let (_, three) = speakers_of(&meeting);
    super::super::confirm_in(&meeting.directory, three).unwrap();
    let (_, voices) = meeting.read();
    let row = voices.speaker(three).unwrap();
    assert_eq!(row.name.as_deref(), Some("Bo"));
    assert!(!row.remembered, "the user's name now");
    let bo = file.person("b");
    assert_eq!(bo.total_sec, 70.0);
    assert_eq!(bo.meetings_count, 2);
    assert!(bo.embedding[2] > 0.0, "moved toward the confirmed voice");
    assert_eq!(
        file.person("a"),
        alice(),
        "the guessed Alice learned nothing"
    );
    assert_eq!(
        links(&meeting),
        [store::PersonLink {
            speaker: three,
            person: "b".into(),
            verdict: Verdict::Confirmed
        }]
    );
    assert!(
        super::super::confirm_in(&meeting.directory, three).is_err(),
        "nothing is offered once named"
    );
    // Undo takes the name back here; what Bo's profile learned stays.
    meeting.fix(Fix::Undo).unwrap();
    assert_eq!(file.person("b").total_sec, 70.0);
}

#[test]
fn turning_down_a_remembered_person_takes_their_name_off_this_meeting_only() {
    let file = PeopleFile::new(&[alice(), bo()]);
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut engine(&[("a", 0.81)], &[]));
    let (seven, _) = speakers_of(&meeting);
    let before = meeting.read().1.revision;
    super::super::reject_in(&meeting.directory, seven).unwrap();
    let (_, voices) = meeting.read();
    let row = voices.speaker(seven).unwrap();
    assert_eq!(row.name, None);
    assert!(!row.remembered && row.suggested_person.is_none());
    assert!(voices.revision > before, "exports follow");
    assert_eq!(links(&meeting)[0].verdict, Verdict::Rejected);
    assert_eq!(file.store().list(), [alice(), bo()]);
    // Another meeting still recognizes her.
    let other = Meeting::new(&call());
    other.analyze(&mut engine(&[("a", 0.81)], &[]));
    let (seven, _) = speakers_of(&other);
    assert!(other.read().1.speaker(seven).unwrap().remembered);
}

#[test]
fn naming_with_remember_creates_a_person_once_per_meeting() {
    let file = PeopleFile::new(&[]);
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut engine(&[], &[]));
    let (seven, three) = speakers_of(&meeting);
    meeting
        .fix(Fix::Rename {
            speaker: seven,
            name: "Cara".into(),
            remember: true,
        })
        .unwrap();
    let people = file.store().list();
    assert_eq!(people.len(), 1);
    let cara = &people[0];
    assert_eq!(cara.name, "Cara");
    assert_eq!(cara.embedder_sha256, EMB);
    assert_eq!(cara.meetings_count, 1);
    assert_eq!(cara.total_sec, 30.0);
    assert!(cara.color_index < 8);
    let norm: f32 = cara.embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-5, "unit length");
    // Naming them again here teaches nothing twice.
    meeting
        .fix(Fix::Rename {
            speaker: seven,
            name: "Cara".into(),
            remember: true,
        })
        .unwrap();
    assert_eq!(file.store().list(), people);
    // Without remember nothing is learned.
    meeting
        .fix(Fix::Rename {
            speaker: three,
            name: "Dev".into(),
            remember: false,
        })
        .unwrap();
    assert_eq!(file.store().list().len(), 1);
}

#[test]
fn forgetting_a_person_takes_their_name_off_every_meeting_it_was_guessed_in() {
    let file = PeopleFile::new(&[alice(), bo()]);
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut engine(&[("a", 0.81)], &[]));
    let (seven, _) = speakers_of(&meeting);
    file.store().rename("a", "Alicia").unwrap();
    assert_eq!(
        meeting.read().1.speaker(seven).unwrap().name.as_deref(),
        Some("Alicia")
    );
    file.store().forget("a").unwrap();
    let (_, voices) = meeting.read();
    assert_eq!(voices.speaker(seven).unwrap().name, None);
    assert!(meeting.labels()[0].starts_with("Speaker "));
}

#[test]
fn live_labels_read_remembered_people_too() {
    let mut entries = call();
    let live = LiveFile {
        version: 1,
        frontier_ms: 20_000,
        settled_until_ms: 20_000,
        heard_ms: None,
        next_number: 3,
        spans: vec![
            super::super::live::LiveSpanOut {
                start_ms: 0,
                end_ms: 2_000,
                speaker: Some(1),
                settled: true,
            },
            super::super::live::LiveSpanOut {
                start_ms: 4_000,
                end_ms: 6_000,
                speaker: Some(2),
                settled: true,
            },
        ],
        embedder_sha256: Some(EMB.into()),
        voices: vec![LiveVoice {
            speaker: 1,
            embedding_sec: Some(12.0),
            embedding: Some(toward(&[("a", 0.8)])),
        }],
        ..LiveFile::default()
    };
    let mut voices = project_live(&live, &mut entries);
    remember_live(&mut voices, &live, &[alice(), bo()]);
    assert_eq!(voices.label_of(&entries[0]).english(), "Alice");
    assert_eq!(voices.label_of(&entries[2]).english(), "Speaker 2");
}

#[test]
fn a_restarted_live_voice_keeps_its_number_whatever_people_score() {
    let seeds = vec![
        ("person:a".to_string(), 0.97),
        ("speaker-2".to_string(), 0.95),
        ("speaker-1".to_string(), 0.40),
    ];
    assert_eq!(same_voice(&seeds), Some(2));
}

#[test]
fn evidence_pools_a_merged_speakers_voices_by_their_speech() {
    let _people = PeopleFile::new(&[]);
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut engine(&[], &[]));
    let (seven, three) = speakers_of(&meeting);
    meeting
        .fix(Fix::Merge {
            from: three,
            into: seven,
        })
        .unwrap();
    let file = match store::load(&meeting.directory) {
        Loaded::Ready(file) => file,
        other => panic!("{other:?}"),
    };
    let evidence: BTreeMap<u32, VoiceEvidence> = people::evidence_of(&file);
    let merged = &evidence[&seven];
    assert_eq!(merged.embedding_sec, Some(60.0));
    let pooled = merged.embedding.as_ref().unwrap();
    let norm = (0.8_f32.powi(2) + 1.2_f32.powi(2) + 0.8_f32.powi(2)).sqrt();
    assert!((pooled[1] - 1.2 / norm).abs() < 1e-5);
}

/// A 48 kHz stereo track of `seconds`, a tone in both channels.
fn write_track(path: &std::path::Path, seconds: u32) {
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: 48_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec).unwrap();
    for frame in 0..48_000 * seconds {
        let value = ((frame as f32 * 0.05).sin() * 8_000.0) as i16;
        writer.write_sample(value).unwrap();
        writer.write_sample(value).unwrap();
    }
    writer.finalize().unwrap();
}

#[test]
fn a_remembered_person_keeps_a_four_second_clip_until_forgotten() {
    let file = PeopleFile::new(&[]);
    let meeting = Meeting::new(&call());
    write_track(&meeting.directory.join("system.wav"), 13);
    meeting.analyze(&mut engine(&[], &[]));
    let (seven, _) = speakers_of(&meeting);
    meeting
        .fix(Fix::Rename {
            speaker: seven,
            name: "Cara".into(),
            remember: true,
        })
        .unwrap();
    let cara = file.store().list().remove(0);
    let clip = super::super::person_sample_clip(&cara.id).expect("a saved clip");
    assert_eq!(
        clip,
        file.path
            .parent()
            .unwrap()
            .join("people")
            .join(format!("{}.wav", cara.id))
    );
    let reader = hound::WavReader::open(&clip).unwrap();
    let spec = reader.spec();
    assert_eq!(
        (spec.channels, spec.sample_rate, spec.bits_per_sample),
        (1, 16_000, 16)
    );
    assert!(reader.duration() > 0 && reader.duration() <= 4 * 16_000);
    // The meeting's audio going later doesn't take the clip with it, and a
    // second confirmation never replaces it.
    let before = std::fs::read(&clip).unwrap();
    std::fs::write(meeting.directory.join("system.wav"), b"").unwrap();
    file.store()
        .keep_clip(
            &cara.id,
            &meeting.directory,
            &store::load(&meeting.directory).file().unwrap().clone(),
            seven,
        )
        .unwrap();
    assert_eq!(std::fs::read(&clip).unwrap(), before);
    file.store().forget(&cara.id).unwrap();
    assert!(!clip.exists());
    assert_eq!(
        super::super::person_sample_clip(&cara.id),
        Err(super::super::NO_CLIP)
    );
    // An id that isn't Hex's never names a path outside the folder.
    assert_eq!(file.store().clip("../people"), None);
}

/// CE #4: a non-finite speech length never reaches `people.json` (NaN
/// survives `clamp` and would save `total_sec: null`, unreadable after).
#[test]
fn learning_a_non_finite_length_keeps_people_readable() {
    let file = PeopleFile::new(&[person("a", "Alice", &[1.0, 0.0], 30.0)]);
    for sec in [f32::NAN, f32::INFINITY] {
        let voice = Learned {
            embedding: vec![0.0, 1.0],
            sec,
            model: EMB.into(),
        };
        file.store().learn(Who::Person("a"), &voice, 5).unwrap();
        assert!(file.person("a").total_sec.is_finite());
    }
    let bad = Learned {
        embedding: vec![f32::NAN, 1.0],
        sec: 5.0,
        model: EMB.into(),
    };
    assert!(file.store().learn(Who::Person("a"), &bad, 6).is_err());
    assert_eq!(file.store().list().len(), 1, "people.json still parses");
}

/// CE #4: two remembered people never share a name.
#[test]
fn renaming_to_another_persons_name_is_refused() {
    let file = PeopleFile::new(&[alice(), bo()]);
    assert!(file.store().rename("a", " BO ").is_err());
    file.store().rename("a", "alice").unwrap();
}

/// Notes read the speakers with the people remembered then: renaming,
/// forgetting or learning a person afterwards makes them out of date for
/// every reader, and notes from before Hex recorded it stay current where
/// nobody is recognized.
#[test]
fn notes_go_stale_when_the_people_they_read_with_change() {
    use crate::meeting::query::NotesFreshness;
    use crate::meeting::{read_manifest, write_manifest};
    let people = PeopleFile::new(&[alice(), bo()]);
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut engine(
        &[("a", 0.81), ("b", 0.40)],
        &[("b", 0.66), ("a", 0.45)],
    ));
    let write_notes = || {
        let mut manifest = read_manifest(&meeting.directory).unwrap();
        let (_, voices) = meeting.read();
        manifest.notes = Some(crate::meeting::notes::MeetingNotes {
            title: "Planning".into(),
            summary: "Alice will send the numbers.".into(),
            generated_at_ms: 1_760_000_200_000,
            speakers_revision: Some(voices.revision),
            people_sha256: voices.people_sha256.clone(),
            ..Default::default()
        });
        write_manifest(&meeting.directory, &manifest).unwrap();
    };
    let freshness = || {
        let (_, voices) = meeting.read();
        let manifest = read_manifest(&meeting.directory).unwrap();
        crate::meeting::freshness::notes_freshness(&voices, manifest.notes.as_ref().unwrap())
    };
    write_notes();
    assert!(
        meeting.read().1.people_sha256.is_some(),
        "Alice is recognized"
    );
    assert_eq!(freshness(), NotesFreshness::Current);

    people.store().rename("a", "Alicia").unwrap();
    assert_eq!(freshness(), NotesFreshness::Stale, "renamed");
    write_notes();
    assert_eq!(freshness(), NotesFreshness::Current, "regenerated");

    let voice = Learned {
        embedding: vec![0.0, 1.0, 0.0, 0.0],
        sec: 10.0,
        model: EMB.into(),
    };
    people.store().learn(Who::Person("a"), &voice, 99).unwrap();
    assert_eq!(freshness(), NotesFreshness::Stale, "learned");
    write_notes();
    assert_eq!(freshness(), NotesFreshness::Current);

    people.store().forget("b").unwrap();
    assert_eq!(freshness(), NotesFreshness::Stale, "forgotten");
    write_notes();
    assert_eq!(freshness(), NotesFreshness::Current);
    // Everybody forgotten: the notes named someone who is gone.
    people.store().forget("a").unwrap();
    assert_eq!(freshness(), NotesFreshness::Stale, "nobody left");

    // Notes from before it was recorded, where nobody is recognized: current.
    let mut manifest = read_manifest(&meeting.directory).unwrap();
    manifest.notes.as_mut().unwrap().people_sha256 = None;
    write_manifest(&meeting.directory, &manifest).unwrap();
    assert_eq!(freshness(), NotesFreshness::Current, "both unrecorded");
}

/// "Not them" is about a voice: a rerun that numbers the voices otherwise
/// (too little shared speech to be called the same voice) carries it to the
/// voice that holds most of that speech, so Hex never offers the person
/// again; a voice that shares nothing takes its verdict with it.
#[test]
fn a_turned_down_person_stays_turned_down_after_a_rerun_renumbers_the_voices() {
    use crate::meeting::speakers::tests::span;
    let _people = PeopleFile::new(&[alice(), bo()]);
    let meeting = Meeting::new(&call());
    meeting.analyze(&mut engine(&[("a", 0.81), ("b", 0.40)], &[("b", 0.20)]));
    let (seven, _) = speakers_of(&meeting);
    super::super::reject_in(&meeting.directory, seven).unwrap();
    assert_eq!(links(&meeting)[0].speaker, seven);
    assert_eq!(links(&meeting)[0].verdict, Verdict::Rejected);
    let (_, before) = meeting.read();
    assert!(before.speaker(seven).unwrap().name.is_none());

    // The rerun hears the voice that spoke lines 1 and 4 in only 0.8 s of
    // each (0.4 of its old speech): not the same voice by shared time, so
    // it gets a number of its own.
    let mut again = engine(&[("a", 0.81), ("b", 0.40)], &[("b", 0.20)]);
    again.system = vec![
        span(0, 800, 5),
        span(4_000, 6_000, 3),
        span(10_000, 10_800, 5),
    ];
    again.voices[0].voice = 5;
    again.extra.voices[0].voice = 5;
    meeting.analyze(&mut again);

    let (renumbered, _) = speakers_of(&meeting);
    assert_ne!(renumbered, seven, "the rerun numbers the voice otherwise");
    let kept = links(&meeting);
    assert_eq!(kept.len(), 1, "{kept:?}");
    assert_eq!(kept[0].speaker, renumbered);
    assert_eq!(kept[0].person, "a");
    assert_eq!(kept[0].verdict, Verdict::Rejected);
    let (_, voices) = meeting.read();
    let row = voices.speaker(renumbered).unwrap();
    assert_eq!(row.name, None, "she is not read as Alice again");
    assert!(
        row.suggested_person.is_none(),
        "nor offered: {:?}",
        row.suggested_person
    );

    // A voice the rerun shares no speech with takes its verdict with it.
    let mut elsewhere = engine(&[("a", 0.81), ("b", 0.40)], &[("b", 0.20)]);
    elsewhere.system = vec![span(7_000, 9_000, 8), span(14_000, 15_000, 9)];
    elsewhere.voices[0].voice = 8;
    elsewhere.extra.voices[0].voice = 8;
    meeting.analyze(&mut elsewhere);
    assert!(links(&meeting).is_empty(), "{:?}", links(&meeting));
}
