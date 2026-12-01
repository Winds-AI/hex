//! Labs › Speakers in meetings: who said what in a finished meeting.
//!
//! After a meeting's final transcript is published, a speaker engine
//! listens to its tracks and each line gets the voice that said it
//! ("Speaker 1", "Speaker 2", …), or is marked unclear or overlapping when
//! the engine can't be sure. The user names speakers and fixes mistakes;
//! those corrections are stored beside the analysis and always win.
//!
//! - [`store`]: `speakers.json`, the versioned file beside the transcript
//!   (the transcript, manifest, and audio are never rewritten).
//! - [`projection`]: the one view every reader uses.
//! - [`corrections`]: naming, reassigning, merging, splitting, Undo.
//! - [`engine`]: the boundary an engine sits behind, and [`worker`], the
//!   child process every engine runs in; [`sortformer`] is the default
//!   (served by `hex speaker-worker`, [`serve`]), and any program speaking
//!   the worker protocol can replace it.
//! - [`assign`]: from voice spans to a verdict per line.
//! - [`identity`]: who the speakers are, as the person confirmed it, and how
//!   a run's voices are matched to them without ever guessing a person.
//! - [`job`]: the one queue that runs engines and publishes what they found.
//! - [`people`]: people remembered across meetings (`people.json`), sent to
//!   the engine as seeds, recognized when a meeting is read, and taught only
//!   by what the user confirmed.

use std::path::Path;

use super::TranscriptEntry;

mod assign;
mod clip;
mod corrections;
mod engine;
mod evidence;
mod export;
mod handoff;
mod identity;
mod job;
mod live;
mod naming;
mod people;
mod pipe;
mod preview;
mod projection;
// Only `hex speaker-worker` (main) runs it.
#[cfg_attr(test, allow(dead_code))]
mod serve;
mod sortformer;
mod store;
#[cfg(test)]
mod tests;
mod worker;

pub use corrections::{Applied, Fix, Target, correct};
pub(crate) use export::{
    recognize as recognize_export, refresh as refresh_export, refresh_all as refresh_exports,
};
pub use job::{cancel, spawn, speakers_in_progress, speakers_progress};

/// Lets go of the live worker a meeting's call left for its after-call
/// pass, so "Tell speakers apart" always analyzes the saved recording.
pub(in crate::meeting) fn forget_live_worker(id: &str) {
    if let Ok(root) = super::root() {
        handoff::discard(&root.join(id));
    }
}
pub(crate) use live::FILE as LIVE_FILE;
pub(in crate::meeting) use live::LiveFeed;

/// Labs › Speakers in meetings: the feed of live labels for a meeting that
/// starts recording into `directory`, or `None` (nothing starts) with the
/// Lab off or without the speaker engine and its models.
pub(in crate::meeting) fn live_feed(directory: &Path) -> Option<LiveFeed> {
    live::LiveSpeakers::start(directory.to_path_buf()).and_then(|mut live| live.feed())
}
pub use people::{PersonProfile, SuggestedPerson};
pub use preview::{Heard, preview, recognize_preview};
pub use projection::{
    Attribution, Label, Orphan, ReviewItem, SpeakerRow, State, UndoKind, Voice, Voices, join_names,
};
#[cfg_attr(test, allow(unused_imports))]
pub use serve::run as serve_worker;
pub(crate) use sortformer::prepare;
#[cfg_attr(not(test), allow(unused_imports))]
pub use store::LineRef;
pub(crate) use store::{FILE, hold_writer};
pub use store::{QuestionKind, Stretch};

/// What a reader of `manifest`'s notes is told about who said what in them
/// (see `freshness`), from the meeting's speakers file alone: for writers
/// that render the notes into a file without projecting the transcript.
pub(crate) fn notes_warning(
    directory: &std::path::Path,
    manifest: &super::MeetingManifest,
) -> Option<&'static str> {
    let notes = manifest.notes.as_ref()?;
    let file = store::load(directory);
    let file = file.file()?;
    let seen = notes.speakers_revision.or(match file.notes {
        Some(binding) if binding.notes_at_ms == notes.generated_at_ms => Some(binding.revision),
        _ => None,
    });
    let freshness = match seen {
        Some(seen) if seen == file.revision => {
            if notes.people_sha256 == people::fingerprint(file, &people::everyone()) {
                super::freshness::NotesFreshness::Current
            } else {
                super::freshness::NotesFreshness::Stale
            }
        }
        Some(_) => super::freshness::NotesFreshness::Stale,
        None if file.revision == 0 => super::freshness::NotesFreshness::Current,
        None => super::freshness::NotesFreshness::Unknown,
    };
    super::freshness::stale_notes_warning(Some(freshness))
}

/// Attributes the published final transcript `entries` of the meeting in
/// `directory` and returns the labels they read with. A meeting never told
/// apart reads exactly as before: You, Them, or Speaker.
pub fn attribute(directory: &Path, imported: bool, entries: &mut [TranscriptEntry]) -> Voices {
    let loaded = store::load(directory);
    let mut voices = projection::project(&loaded, entries, imported);
    remember(&mut voices, &loaded, &people::everyone());
    voices
}

/// Puts the remembered `people` on a meeting's projected `voices`.
pub(super) fn remember(voices: &mut Voices, loaded: &store::Loaded, people: &[PersonProfile]) {
    let Some(file) = loaded.file().filter(|_| !people.is_empty()) else {
        return;
    };
    voices.people_sha256 = people::fingerprint(file, people);
    let embedder = file
        .analysis
        .as_ref()
        .and_then(|analysis| analysis.embedding_model.as_deref());
    people::overlay(
        voices,
        &people::evidence_of(file),
        people,
        embedder,
        &file.people,
    );
}

/// What a reader of a meeting shows (the Meetings pane, `hex meetings
/// show`, MCP): while it records, the live labels on its rolling
/// transcript (`final_ready` false); after Stop, the live labels on the
/// final transcript until the after-call pass publishes or fails; then the
/// speakers file, as [`attribute`]. A meeting without live labels reads
/// exactly as [`attribute`] (or You and Them while recording). Writers
/// (exports, notes, chapters) use [`attribute`] and never see live labels.
pub fn attribute_for_reading(
    directory: &Path,
    imported: bool,
    entries: &mut [TranscriptEntry],
    final_ready: bool,
) -> Voices {
    read_with(
        directory,
        imported,
        entries,
        final_ready,
        crate::labs::meeting_speakers(),
    )
}

/// [`attribute_for_reading`] with the Lab's state given.
fn read_with(
    directory: &Path,
    imported: bool,
    entries: &mut [TranscriptEntry],
    final_ready: bool,
    lab: bool,
) -> Voices {
    if !final_ready {
        return live::attribute_live(directory, entries).unwrap_or_else(|| Voices::none(imported));
    }
    let loaded = store::load(directory);
    let published = match &loaded {
        store::Loaded::Missing => false,
        store::Loaded::Ready(file) => {
            file.analysis.is_some() || !file.corrections.is_empty() || file.job.is_some()
        }
        store::Loaded::Newer(_) | store::Loaded::Unreadable(_) => true,
    };
    if !published
        && !imported
        && lab
        && let Some(voices) = live::attribute_live(directory, entries)
    {
        return voices;
    }
    let mut voices = projection::project(&loaded, entries, imported);
    remember(&mut voices, &loaded, &people::everyone());
    voices
}

/// Everyone Hex remembers, most recently heard first.
pub fn list_people() -> Vec<PersonProfile> {
    let mut people = people::everyone();
    people.sort_by(|a, b| {
        b.last_seen_ms
            .cmp(&a.last_seen_ms)
            .then(a.name.cmp(&b.name))
    });
    people
}

/// Points `list_people` at a test `people.json` on the calling thread.
#[cfg(test)]
pub(crate) fn use_people_file_in_tests(path: Option<std::path::PathBuf>) {
    people::use_in_tests(path);
}

/// Renames a remembered person: every meeting that recognizes them reads
/// the new name (a name the user typed in a meeting stays as typed), and
/// stale exports are refreshed so Markdown stays in sync.
pub fn rename_person(id: &str, name: &str) -> color_eyre::Result<()> {
    people::People::here()?.rename(id, name)?;
    refresh_people_exports();
    Ok(())
}

/// Forgets a remembered person and their voice: no meeting recognizes
/// them any more (names the user typed in a meeting stay), and stale exports
/// are refreshed so Markdown stays in sync.
pub fn forget_person(id: &str) -> color_eyre::Result<()> {
    people::People::here()?.forget(id)?;
    refresh_people_exports();
    Ok(())
}

/// Refreshes any finished meeting's export whose remembered-people view went
/// stale after a profile rename or forget.
fn refresh_people_exports() {
    let Ok(root) = super::root() else {
        return;
    };
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let directory = entry.path();
        if !directory.join(store::FILE).is_file() {
            continue;
        }
        if !exported(&directory) {
            export::refresh(&directory);
        }
    }
}

/// Accepts the remembered person `speaker` of the meeting in `directory`
/// is offered (or recognized as): names them so in this meeting, as a
/// rename the user can Undo, and teaches their profile this voice.
pub fn confirm_suggestion(directory: &Path, speaker: u32) -> color_eyre::Result<Applied> {
    lab_on()?;
    let applied = confirm_in(directory, speaker)?;
    export::refresh(directory);
    Ok(applied)
}

/// [`confirm_suggestion`] for the meeting `id` in Hex's meetings folder.
pub fn confirm_in_meeting(id: &str, speaker: u32) -> color_eyre::Result<()> {
    confirm_suggestion(&meeting_folder(id)?, speaker).map(|_| ())
}

/// [`reject_suggestion`] for the meeting `id` in Hex's meetings folder.
pub fn reject_in_meeting(id: &str, speaker: u32) -> color_eyre::Result<()> {
    reject_suggestion(&meeting_folder(id)?, speaker).map(|_| ())
}

/// The folder of meeting `id`, when it is one.
fn meeting_folder(id: &str) -> color_eyre::Result<std::path::PathBuf> {
    let directory = super::root()?.join(id);
    if !super::delete::plausible_id(id) || !directory.join("manifest.json").is_file() {
        return Err(color_eyre::eyre::eyre!("There is no meeting {id}"));
    }
    Ok(directory)
}

/// [`confirm_suggestion`] without the Lab check or the export refresh.
fn confirm_in(directory: &Path, speaker: u32) -> color_eyre::Result<Applied> {
    let (row, person) = offered(directory, speaker)?;
    let applied = corrections::correct_in(
        directory,
        Fix::Rename {
            speaker: row,
            name: person.name.clone(),
            remember: false,
        },
    )?;
    if let Err(error) =
        corrections::remember_speaker(directory, row, people::Who::Person(&person.person_id))
    {
        tracing::warn!(%error, "could not remember a confirmed speaker's voice");
    }
    Ok(applied)
}

/// Turns down the remembered person `speaker` of the meeting in
/// `directory` is offered (or recognized as): this meeting never reads it
/// as or offers it them again. Their profile is unchanged.
pub fn reject_suggestion(directory: &Path, speaker: u32) -> color_eyre::Result<Applied> {
    lab_on()?;
    let applied = reject_in(directory, speaker)?;
    export::refresh(directory);
    Ok(applied)
}

/// [`reject_suggestion`] without the Lab check or the export refresh.
fn reject_in(directory: &Path, speaker: u32) -> color_eyre::Result<Applied> {
    let (row, person) = offered(directory, speaker)?;
    let applied = store::update(directory, |file| {
        people::link(file, row, &person.person_id, store::Verdict::Rejected);
        Ok(Applied {
            message: format!("Not {}", person.name),
            created: None,
            revision: file.revision + 1,
        })
    })?;
    Ok(applied)
}

fn lab_on() -> color_eyre::Result<()> {
    if crate::labs::meeting_speakers() {
        Ok(())
    } else {
        Err(color_eyre::eyre::eyre!(
            "Turn on Labs › Speakers in meetings to change who said what"
        ))
    }
}

/// The speaker row `speaker` reads as in `directory`'s meeting and the
/// remembered person it is offered.
fn offered(directory: &Path, speaker: u32) -> color_eyre::Result<(u32, SuggestedPerson)> {
    let manifest = super::read_manifest(directory)?;
    let mut entries: Vec<TranscriptEntry> =
        super::read_ndjson(&directory.join("transcript.ndjson"))?;
    let voices = attribute(directory, manifest.imported, &mut entries);
    let row = voices.root_of(speaker);
    let person = voices
        .speaker(row)
        .and_then(|found| found.suggested_person.clone())
        .ok_or_else(|| {
            color_eyre::eyre::eyre!("No remembered person is offered for that speaker")
        })?;
    Ok((row, person))
}

/// What the People list says when a person has no saved voice clip (they
/// were remembered from a meeting whose audio was already gone).
pub const NO_CLIP: &str = "No voice sample saved";

/// Person `id`'s saved voice clip (up to 4 s, 16 kHz mono), which plays
/// even after the meetings they spoke in let their audio go.
pub fn person_sample_clip(id: &str) -> Result<std::path::PathBuf, &'static str> {
    people::People::here()
        .ok()
        .and_then(|people| people.clip(id))
        .ok_or(NO_CLIP)
}

/// What the pane says when a sample can't play because the meeting's audio
/// is gone.
pub const AUDIO_GONE: &str = "Audio no longer kept";

/// A sample's track file and its stretches, in milliseconds into the file.
pub type SampleClip = (std::path::PathBuf, Vec<(u64, u64)>);

/// Where a voice's sample is: the meeting's saved track for `stretches`'
/// source and the stretches as milliseconds into that file. Fails with
/// [`AUDIO_GONE`] once the audio has expired or the track is missing.
pub fn sample_clip(directory: &Path, stretches: &[Stretch]) -> Result<SampleClip, &'static str> {
    let manifest = super::read_manifest(directory).map_err(|_| AUDIO_GONE)?;
    let source = stretches.first().ok_or(AUDIO_GONE)?.source;
    if manifest.audio_removed_at_ms.is_some() {
        return Err(AUDIO_GONE);
    }
    let (_, file, shift_ms) = job::tracks_of(&manifest)
        .into_iter()
        .find(|(track, _, _)| *track == source)
        .ok_or(AUDIO_GONE)?;
    let path = directory.join(file);
    if !path.is_file() {
        return Err(AUDIO_GONE);
    }
    let ranges = stretches
        .iter()
        .filter(|stretch| stretch.source == source)
        .map(|stretch| {
            (
                stretch.start_ms.saturating_sub(shift_ms),
                stretch.end_ms.saturating_sub(shift_ms),
            )
        })
        .collect();
    Ok((path, ranges))
}

/// Whether the exported Markdown shows the speakers as they are now.
pub(crate) fn exported(directory: &Path) -> bool {
    store::load(directory)
        .file()
        .is_some_and(|file| export::current(file, &people::everyone()))
}
