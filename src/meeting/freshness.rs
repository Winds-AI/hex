//! Whether a meeting's notes (and the chapter summaries written with them)
//! still match who said what (Labs › Speakers in meetings), for every
//! reader: the pane, `hex meetings`, MCP, search, and Markdown.

use super::Voices;
use super::query::Meeting;
use super::section_markdown;

/// Whether a meeting's notes still match who said what.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NotesFreshness {
    Current,
    /// Who said what changed after they were written.
    Stale,
    /// Written before Hex recorded which speakers they saw, and the
    /// speakers have changed since: not vouched for.
    Unknown,
}

impl NotesFreshness {
    pub fn label(self) -> &'static str {
        match self {
            Self::Current => "current",
            Self::Stale => "stale",
            Self::Unknown => "unknown",
        }
    }
}

/// Notes `notes` against `voices`.
pub fn notes_freshness(voices: &Voices, notes: &super::notes::MeetingNotes) -> NotesFreshness {
    match voices.notes_current(notes.generated_at_ms, notes.speakers_revision) {
        Some(true) if people_changed(voices, notes) => NotesFreshness::Stale,
        Some(true) => NotesFreshness::Current,
        Some(false) => NotesFreshness::Stale,
        None => NotesFreshness::Unknown,
    }
}

/// Whether the remembered people changed (renamed, forgotten, learned or
/// newly remembered) since `notes` read the speakers: the fingerprint is
/// `None` for a meeting nobody is recognized in, so notes written before it
/// was recorded stay current there.
fn people_changed(voices: &Voices, notes: &super::notes::MeetingNotes) -> bool {
    notes.people_sha256 != voices.people_sha256
}

impl Meeting {
    /// Refined chapter summaries were written from the speakers of their
    /// refinement (recorded with it; older ones went with the notes): when
    /// those no longer match who said what, neither do they.
    pub fn chapters_stale_warning(&self) -> Option<&'static str> {
        if !self.manifest.chapters_refined {
            return None;
        }
        let freshness = match self.manifest.chapters_speakers_revision {
            Some(revision) => Some(if revision == self.voices.revision {
                NotesFreshness::Current
            } else {
                NotesFreshness::Stale
            }),
            None => self
                .notes_freshness()
                .or((self.voices.revision > 0).then_some(NotesFreshness::Unknown)),
        };
        freshness
            .is_some_and(|freshness| freshness != NotesFreshness::Current)
            .then_some(
                "These chapter summaries were written with the notes, before who said what last \
changed; don't rely on them for who said what.",
            )
    }

    /// Whether its notes (if any) still match who said what.
    pub fn notes_freshness(&self) -> Option<NotesFreshness> {
        self.manifest
            .notes
            .as_ref()
            .map(|notes| notes_freshness(&self.voices, notes))
    }
}

/// What readers say about notes that may no longer match who said what.
pub fn stale_notes_warning(freshness: Option<NotesFreshness>) -> Option<&'static str> {
    match freshness? {
        NotesFreshness::Current => None,
        NotesFreshness::Stale => Some(
            "These notes are out of date: who said what changed after they were written. \
Don't rely on them for who said what; regenerate them in Hex.",
        ),
        NotesFreshness::Unknown => Some(
            "These notes may be out of date: they were written before Hex recorded which \
speakers they saw, and who said what has changed. Don't rely on them for who said what.",
        ),
    }
}

impl super::query::ChapterView<'_> {
    /// `## title`, its one line, and its turns, for copying one section,
    /// marked when its summary may no longer match who said what.
    pub fn markdown(&self) -> String {
        let section = section_markdown(self.chapter, &self.entries, self.voices);
        match self.warning {
            Some(warning) => match section.split_once('\n') {
                Some((heading, rest)) => format!("{heading}\n\n> {warning}\n{rest}"),
                None => format!("{section}\n\n> {warning}\n"),
            },
            None => section,
        }
    }
}
