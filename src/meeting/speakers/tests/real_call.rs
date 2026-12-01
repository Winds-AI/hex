//! The whole path after a call on a real recording, as the controller runs
//! it, on a machine with no microphone or call to record.

use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use super::super::corrections::{Fix, correct_in};
use super::super::store::{self, Loaded};
use crate::meeting::{MeetingManifest, MeetingSource, TranscriptEntry};
use crate::transcription::models as transcription_models;

const RATE: usize = 16_000;

/// A reader for the 16 kHz mono WAVs these tests read, as floats.
fn read_wav(path: &Path) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path).unwrap();
    let spec = reader.spec();
    assert_eq!(spec.sample_rate, 16_000, "{}", path.display());
    assert_eq!(spec.channels, 1, "{}", path.display());
    match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().map(Result::unwrap).collect(),
        hound::SampleFormat::Int => {
            let scale = (1_i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|sample| sample.unwrap() as f32 / scale)
                .collect()
        }
    }
}

fn write_track(path: &Path, samples: &[f32]) {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(path, spec).unwrap();
    for sample in samples {
        writer.write_sample(*sample).unwrap();
    }
    writer.finalize().unwrap();
}

/// The models of the engine this Hex runs, through Hex's own model handling
/// (pinned revision, size and SHA-256; downloaded here, never by a worker):
/// `hexspk-worker`'s two when it has one (`HEX_SPEAKER_WORKER`), else the
/// Sortformer model.
fn ensure_speaker_models() {
    if super::super::engine::speaker_worker().is_some() {
        if transcription_models::speaker_engine_models().is_none() {
            transcription_models::download_speaker_engine_models(&AtomicBool::new(false)).unwrap();
        }
        assert!(transcription_models::speaker_engine_models().is_some());
    } else if !transcription_models::speaker_model_installed() {
        transcription_models::download_speaker_model(&AtomicBool::new(false)).unwrap();
    }
}

/// Labels as `labels.tsv` writes them, one transcript line per row.
fn labels_tsv(directory: &Path) -> String {
    let mut entries: Vec<TranscriptEntry> =
        crate::meeting::read_ndjson(&directory.join("transcript.ndjson")).unwrap();
    let voices = super::super::attribute(directory, false, &mut entries);
    let mut tsv = String::from("start_ms\tend_ms\tsource\tlabel\ttext\n");
    for entry in &entries {
        let source = match entry.source {
            MeetingSource::System => "system",
            MeetingSource::Microphone => "microphone",
        };
        tsv.push_str(&format!(
            "{}\t{}\t{source}\t{}\t{}\n",
            entry.start_ms,
            entry.end_ms,
            voices.label_of(entry),
            entry.text.replace('\t', " ")
        ));
    }
    tsv
}

/// ```sh
/// HEX_APPLICATION_SUPPORT_DIR=<scratch> HEX_SPEAKERS_MEETING=<a meeting folder of it> \
///   HEX_SPEAKERS_REPORT=<dir> [HEX_SPEAKER_WORKER=…|HEX_SPEAKER_ENGINE=…] \
///   cargo test a_published_call -- --ignored --nocapture
/// ```
///
/// Tells an already published meeting's voices apart again with the
/// engine this Hex chooses, from scratch (its speakers file set aside), so
/// two engines are compared on the same transcript and audio. The report
/// folder gets `labels.tsv`, `speakers.json` and how long it took.
#[test]
#[ignore = "needs a published meeting, its audio, and HEX_APPLICATION_SUPPORT_DIR"]
fn a_published_call_is_told_apart_by_the_chosen_engine() {
    let var = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("{name} is required"));
    crate::app_settings::AppSettings::load().unwrap();
    ensure_speaker_models();
    let source = std::path::PathBuf::from(var("HEX_SPEAKERS_MEETING"));
    let id = format!("speakers-again-{}", std::process::id());
    let directory = crate::meeting::root().unwrap().join(&id);
    std::fs::create_dir_all(&directory).unwrap();
    for file in [
        "manifest.json",
        "transcript.ndjson",
        "transcript.md",
        "system.wav",
        "microphone.wav",
    ] {
        std::fs::copy(source.join(file), directory.join(file)).unwrap();
    }
    // Its live labels, when the call had them: the after-call pass keeps
    // their numbers.
    if source.join(super::super::live::FILE).is_file() {
        std::fs::copy(
            source.join(super::super::live::FILE),
            directory.join(super::super::live::FILE),
        )
        .unwrap();
    }
    let mut manifest = crate::meeting::read_manifest(&directory).unwrap();
    manifest.id = id.clone();
    manifest.export_path = None;
    manifest.export_sha256 = None;
    crate::meeting::write_manifest(&directory, &manifest).unwrap();
    let started = Instant::now();
    let mut engine = super::super::engine::chosen().unwrap();
    super::super::job::run(&directory, engine.as_mut(), &AtomicBool::new(false));
    drop(engine);
    let took = started.elapsed();
    let Loaded::Ready(file) = store::load(&directory) else {
        panic!("no speakers.json");
    };
    let analysis = file.analysis.clone().unwrap_or_else(|| {
        panic!("the voices were not told apart: {:?}", file.job);
    });
    eprintln!(
        "{} voices from {}, {} lines in {took:?}",
        analysis.speakers.len(),
        analysis.engine,
        analysis.lines.len()
    );
    let report = std::path::PathBuf::from(var("HEX_SPEAKERS_REPORT"));
    std::fs::create_dir_all(&report).unwrap();
    std::fs::write(report.join("labels.tsv"), labels_tsv(&directory)).unwrap();
    std::fs::copy(directory.join(store::FILE), report.join(store::FILE)).unwrap();
    if std::env::var_os("HEX_SPEAKERS_NAMED").is_some() {
        named_labels(&directory, &report);
    }
    if std::env::var_os("HEX_SPEAKERS_B1").is_some() {
        corrections_survive_a_rerun(&directory, &report);
    }
    std::fs::write(
        report.join("timing.txt"),
        format!(
            "engine {}\nspeaker pass {:.1} s\n",
            analysis.engine,
            took.as_secs_f64()
        ),
    )
    .unwrap();
}

/// ```sh
/// HEX_APPLICATION_SUPPORT_DIR=<scratch> HEX_SPEAKERS_CALL=<remote side, 16 kHz mono WAV> \
///   [HEX_SPEAKERS_MIC=<your side, same format> HEX_SPEAKERS_MIC_AT_MS=<where it starts>] \
///   HEX_SPEAKERS_REPORT=<dir> cargo test a_real_call -- --ignored --nocapture
/// ```
///
/// `<scratch>` holds a `settings.json` with `labs.meeting_speakers` on and
/// the selected speech model (`hex model install`). The call becomes
/// `system.wav` and the microphone track `microphone.wav` of a meeting
/// folder; the final pass publishes its transcript, then
/// `after_publication` tells the voices apart, exactly as a recording's
/// end does. The speakers land in `speakers.json` only: the transcript,
/// `transcript.md`, and the manifest are byte for byte what the final pass
/// wrote. A rename and its Undo then go through the same store. The report
/// folder gets those files, the exported Markdown, and `labels.tsv` (one
/// line per transcript line: start, end, source, label, words) for scoring.
#[test]
#[ignore = "needs a recorded call, the speech model, and HEX_APPLICATION_SUPPORT_DIR"]
fn a_real_call_is_transcribed_and_its_voices_told_apart() {
    let var = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("{name} is required"));
    crate::app_settings::AppSettings::load().unwrap();
    assert!(
        crate::labs::meeting_speakers(),
        "turn labs.meeting_speakers on in the scratch settings.json"
    );
    // What the controller's tick does once the lab is on, here in the
    // foreground so the run does not race the download.
    let started = Instant::now();
    ensure_speaker_models();
    eprintln!("speaker models ready after {:?}", started.elapsed());

    let call = read_wav(Path::new(&var("HEX_SPEAKERS_CALL")));
    let mut microphone = vec![0.0_f32; call.len()];
    if let Ok(path) = std::env::var("HEX_SPEAKERS_MIC") {
        let at =
            std::env::var("HEX_SPEAKERS_MIC_AT_MS").map_or(0, |ms| ms.parse::<usize>().unwrap());
        for (index, sample) in read_wav(Path::new(&path)).into_iter().enumerate() {
            if let Some(slot) = microphone.get_mut(at * RATE / 1_000 + index) {
                *slot = sample;
            }
        }
    }

    let id = format!("speakers-real-{}", std::process::id());
    let directory = crate::meeting::root().unwrap().join(&id);
    std::fs::create_dir_all(&directory).unwrap();
    write_track(&directory.join("system.wav"), &call);
    write_track(&directory.join("microphone.wav"), &microphone);
    let track = |file: &str| {
        serde_json::json!({
            "file": file, "sample_rate": 16_000, "first_arrival_us": 0,
            "samples": call.len(), "dropped_packets": 0
        })
    };
    let manifest: MeetingManifest = serde_json::from_value(serde_json::json!({
        "schema_version": 1,
        "id": id,
        "title": "Real call",
        "status": "transcribing",
        "created_at_ms": crate::desktop::events::now_ms(),
        "ended_at_ms": crate::desktop::events::now_ms(),
        "duration_ms": (call.len() / RATE * 1_000) as u64,
        "system": track("system.wav"),
        "microphone": track("microphone.wav"),
        "error": null
    }))
    .unwrap();
    crate::meeting::write_manifest(&directory, &manifest).unwrap();

    let (_, selection) = crate::app_settings::transcription_selection();
    let started = Instant::now();
    let manifest =
        crate::meeting::finish::finish_transcription(&directory, manifest, &selection).unwrap();
    eprintln!("final pass: {:?}", started.elapsed());
    assert_eq!(manifest.status, crate::meeting::MeetingStatus::Complete);
    let published = |file: &str| std::fs::read(directory.join(file)).unwrap();
    let (ndjson, markdown, manifest_bytes) = (
        published("transcript.ndjson"),
        published("transcript.md"),
        published("manifest.json"),
    );

    let (events, finished) = std::sync::mpsc::sync_channel(16);
    let started = Instant::now();
    crate::meeting::watcher::after_publication(id.clone(), &events);
    loop {
        match finished.recv_timeout(Duration::from_secs(3_600)).unwrap() {
            crate::meeting::watcher::ControllerEvent::SpeakersFinished(_) => break,
            _ => continue,
        }
    }
    eprintln!("speakers: {:?}", started.elapsed());
    assert_eq!(
        published("transcript.ndjson"),
        ndjson,
        "the transcript is untouched"
    );
    assert_eq!(published("transcript.md"), markdown);
    let manifest_now = crate::meeting::read_manifest(&directory).unwrap();
    let before: MeetingManifest = serde_json::from_slice(&manifest_bytes).unwrap();
    assert_eq!(
        manifest_now.export_sha256.is_some(),
        before.export_sha256.is_some(),
        "only the export's own checksum may follow its rewrite"
    );
    let Loaded::Ready(file) = store::load(&directory) else {
        panic!("no speakers.json");
    };
    let analysis = file.analysis.clone().expect("the voices were told apart");
    eprintln!(
        "{} voices from {}, {} lines",
        analysis.speakers.len(),
        analysis.engine,
        analysis.lines.len()
    );

    let mut entries: Vec<TranscriptEntry> =
        crate::meeting::read_ndjson(&directory.join("transcript.ndjson")).unwrap();
    let voices = super::super::attribute(&directory, false, &mut entries);
    let report = std::path::PathBuf::from(var("HEX_SPEAKERS_REPORT"));
    std::fs::create_dir_all(&report).unwrap();
    let mut tsv = String::from("start_ms\tend_ms\tsource\tlabel\ttext\n");
    for entry in &entries {
        let source = match entry.source {
            MeetingSource::System => "system",
            MeetingSource::Microphone => "microphone",
        };
        tsv.push_str(&format!(
            "{}\t{}\t{source}\t{}\t{}\n",
            entry.start_ms,
            entry.end_ms,
            voices.label_of(entry),
            entry.text.replace('\t', " ")
        ));
    }
    std::fs::write(report.join("labels.tsv"), tsv).unwrap();
    for file in [
        "transcript.ndjson",
        "transcript.md",
        "manifest.json",
        store::FILE,
    ] {
        std::fs::copy(directory.join(file), report.join(file)).unwrap();
    }
    let export = manifest_now
        .export_path
        .clone()
        .expect("an exported Markdown");
    std::fs::copy(&export, report.join("export.md")).unwrap();
    let exported = std::fs::read_to_string(&export).unwrap();
    assert!(
        exported.contains("**Speaker 1** · "),
        "the export names the voices"
    );
    assert!(
        voices.speakers().len() >= 2,
        "a call of three or more people"
    );

    // A correction through the same store, then its Undo.
    correct_in(
        &directory,
        Fix::Rename {
            speaker: voices.speakers()[0].id,
            name: "First voice".into(),
            remember: false,
        },
    )
    .unwrap();
    super::super::export::refresh(&directory);
    assert!(
        std::fs::read_to_string(&export)
            .unwrap()
            .contains("**First voice** · ")
    );
    correct_in(&directory, Fix::Undo).unwrap();
    super::super::export::refresh(&directory);
    assert_eq!(std::fs::read_to_string(&export).unwrap(), exported);
    assert_eq!(published("transcript.ndjson"), ndjson);

    named_labels(&directory, &report);
    corrections_survive_a_rerun(&directory, &report);
}

/// Every voice named, as a person who confirmed each speaker would: writes
/// `labels-named.tsv` (what a confirmed meeting shows, such as a voice
/// talking over a confirmed line), then Undo of each name.
fn named_labels(directory: &Path, report: &Path) {
    let mut entries: Vec<TranscriptEntry> =
        crate::meeting::read_ndjson(&directory.join("transcript.ndjson")).unwrap();
    let voices = super::super::attribute(directory, false, &mut entries);
    let ids: Vec<u32> = voices.speakers().iter().map(|row| row.id).collect();
    for (index, id) in ids.iter().enumerate() {
        correct_in(
            directory,
            Fix::Rename {
                speaker: *id,
                name: format!("Voice {}", index + 1),
                remember: false,
            },
        )
        .unwrap();
    }
    std::fs::write(report.join("labels-named.tsv"), labels_tsv(directory)).unwrap();
    for _ in &ids {
        correct_in(directory, Fix::Undo).unwrap();
    }
}

/// The review's B1 on real audio: rename, same person, a line to a new
/// speaker, then Tell speakers apart again with the chosen engine, then
/// Undo of each step back to the start. Writes `rerun.txt` (labels that
/// changed, questions the rerun raised).
fn corrections_survive_a_rerun(directory: &Path, report: &Path) {
    let directory = directory.to_path_buf();
    let mut entries: Vec<TranscriptEntry> =
        crate::meeting::read_ndjson(&directory.join("transcript.ndjson")).unwrap();
    let voices = super::super::attribute(&directory, false, &mut entries);
    let labels = || {
        let mut entries: Vec<TranscriptEntry> =
            crate::meeting::read_ndjson(&directory.join("transcript.ndjson")).unwrap();
        let voices = super::super::attribute(&directory, false, &mut entries);
        entries
            .iter()
            .map(|entry| voices.label_of(entry).english())
            .collect::<Vec<_>>()
    };
    let start = labels();
    let rows: Vec<_> = voices
        .speakers()
        .iter()
        .filter(|row| row.source == MeetingSource::System)
        .cloned()
        .collect();
    let (first, second) = (rows[0].id, rows[1].id);
    let moved = entries
        .iter()
        .find(|entry| entry.voice == Some(super::super::Voice::Speaker(first)))
        .map(crate::meeting::TranscriptEntryKey::of)
        .unwrap();
    for fix in [
        Fix::Rename {
            speaker: first,
            name: "Sarah".into(),
            remember: false,
        },
        Fix::Merge {
            from: second,
            into: first,
        },
        Fix::Assign {
            lines: vec![moved],
            to: super::super::corrections::Target::New,
        },
    ] {
        correct_in(&directory, fix).unwrap();
    }
    let corrected = labels();
    let rerun = Instant::now();
    let mut engine = super::super::engine::chosen().unwrap();
    super::super::job::run(&directory, engine.as_mut(), &AtomicBool::new(false));
    drop(engine);
    eprintln!("rerun: {:?}", rerun.elapsed());
    let after = labels();
    let changed = corrected
        .iter()
        .zip(&after)
        .filter(|(before, after)| before != after)
        .count();
    let asked = {
        let mut entries: Vec<TranscriptEntry> =
            crate::meeting::read_ndjson(&directory.join("transcript.ndjson")).unwrap();
        super::super::attribute(&directory, false, &mut entries)
            .review
            .len()
    };
    eprintln!(
        "rerun changed {changed} of {} labels, asked {asked} questions",
        after.len()
    );
    std::fs::write(
        report.join("rerun.txt"),
        format!(
            "corrected vs after rerun: {changed} of {} labels differ; questions after the rerun: {asked}\n",
            after.len()
        ),
    )
    .unwrap();
    assert_eq!(after, corrected, "a rerun keeps every correction's effect");
    for _ in 0..3 {
        correct_in(&directory, Fix::Undo).unwrap();
    }
    assert_eq!(labels(), start, "and Undo takes each one back");
}
