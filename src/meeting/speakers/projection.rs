//! The one view of who said what: a meeting's transcript lines plus its
//! speakers file become attributed lines and speaker labels. Every reader
//! (the Meetings pane, copies, the exported Markdown, subtitles,
//! `hex meetings`, MCP, search, chapters, and the notes' input) goes through
//! [`project`], so they all agree.
//!
//! The analysis is the starting point; the user's corrections are replayed
//! over it in order and always win. A line counts as the same line only by
//! its exact span and the digest of its words, so a stale analysis never
//! labels a line by timing alone.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

use serde::Serialize;

use super::super::{MeetingSource, TranscriptEntry, TranscriptEntryKey};
use super::identity;
use super::people::SuggestedPerson;
use super::store::{
    AnalyzedLine, Decision, JobState, LineRef, Loaded, Op, Question, QuestionKind, SpeakerFile,
    Stretch,
};

/// A voice must hold at least this share of an unclear line's voiced time
/// to stay one of its candidates.
const CANDIDATE_SHARE: f32 = 0.2;
/// A voice talking over another one for at least this long in a line is a
/// second person speaking there. Longer than the naming rules' 0.2 s for
/// meaningful secondary activity on purpose: the engine pads every span by
/// about 0.2 s at each end, so two people speaking in turn already overlap
/// that much. Measured on two public calls with every voice named: at 0.2 s
/// 13 of 27 flagged lines in one held a single person; at 0.4 s none did in
/// either, and 46 of 57 lines with real talk-over were still flagged.
const CONCURRENT_MS: u64 = 400;

/// Who said one line, as it travels with the line through turns.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Voice {
    Speaker(u32),
    /// The engine could not tell whose line it is.
    Unclear,
    /// Several voices spoke at once.
    Overlap,
    /// The line holds several speakers' speech by what the person confirmed
    /// (a joined or extended line, confirmed speech beside speech nobody
    /// confirmed, or another voice talking over confirmed speech): it shows
    /// them all, in [`Attribution::candidates`], until the person gives it to
    /// one. No word timing is invented to split it.
    Multiple,
}

/// Why a line has its speaker.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Provenance {
    /// The engine decided.
    Model,
    /// Speech the person confirmed as that speaker's (a name, "same
    /// person", "this is me", a yes) covers the line.
    Confirmed,
    /// The user assigned it.
    User,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Attribution {
    pub voice: Voice,
    pub provenance: Provenance,
    /// The voices an unclear or overlapping line could be, most likely first;
    /// for a line of several speakers, the speakers it shows.
    pub candidates: Vec<u32>,
    /// A line of several speakers also holds speech of a confirmed speaker
    /// that nothing they confirmed covers: shown as unclear, never as them.
    pub unclear_part: bool,
}

/// What a line's or speaker's label says, before translation.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum Label {
    You,
    Them,
    /// An imported file's one track, where no voice was found.
    Imported,
    Named(String),
    Numbered(u32),
    Unclear,
    Overlap,
    /// A line of several speakers, by their labels (and "unclear" for
    /// speech nobody confirmed that may be a confirmed speaker's).
    Multiple {
        members: Vec<Label>,
        unclear: bool,
    },
}

impl Label {
    /// The label in exported files, untranslated like the rest of them.
    pub fn english(&self) -> String {
        match self {
            Self::You => "You".into(),
            Self::Them => "Them".into(),
            Self::Imported => "Speaker".into(),
            Self::Named(name) => name.clone(),
            Self::Numbered(number) => format!("Speaker {number}"),
            Self::Unclear => "Speaker unclear".into(),
            Self::Overlap => "Overlapping speech".into(),
            Self::Multiple { members, unclear } => {
                let mut names: Vec<String> = members.iter().map(Label::english).collect();
                if *unclear {
                    names.push("unclear speech".into());
                }
                join_names(&names, "Several speakers")
            }
        }
    }

    /// Unclear, overlapping and several-speaker lines are the ones worth
    /// checking.
    pub fn needs_check(&self) -> bool {
        matches!(self, Self::Unclear | Self::Overlap | Self::Multiple { .. })
    }
}

/// "A", "A and B", "A, B and C"; `empty` when there are none.
pub fn join_names(names: &[String], empty: &str) -> String {
    match names {
        [] => empty.into(),
        [one] => one.clone(),
        [rest @ .., last] => format!("{} and {last}", rest.join(", ")),
    }
}

impl fmt::Display for Label {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.english())
    }
}

/// One speaker of a meeting, as the Speakers section lists it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SpeakerRow {
    pub id: u32,
    pub source: MeetingSource,
    pub name: Option<String>,
    /// The user marked this voice as themselves.
    pub me: bool,
    /// Transcript lines attributed to it.
    pub lines: usize,
    pub label: Label,
    /// `name` is a remembered person its voice clearly is (people.json),
    /// not a name the user gave here: it goes when they forget the person
    /// or say it isn't them, and any name the user gives wins.
    pub remembered: bool,
    /// A remembered person its voice may be, offered for the user to
    /// accept or turn down (`confirm_suggestion`, `reject_suggestion`). Also
    /// set on a remembered speaker, so the guess can be confirmed.
    pub suggested_person: Option<SuggestedPerson>,
    /// The user cleared its name: it reads numbered, never as a remembered
    /// person, until they name it again or undo the clear.
    pub cleared: bool,
}

/// Where a meeting's speakers stand.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum State {
    /// Never told apart.
    #[default]
    None,
    Ready,
    /// The transcript changed in a way the analysis can't follow: these
    /// lines carry no speaker until the meeting is told apart again.
    NeedsRefresh {
        unmatched: usize,
    },
    /// The file is from a newer Hex or damaged; it is left alone.
    Ignored(String),
    /// Live labels of a call being recorded (or just stopped, until the
    /// after-call pass publishes): provisional, read-only. `stopped` says
    /// why live labels stopped for the call, once.
    Live {
        stopped: Option<String>,
    },
}

/// What Undo would take back.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum UndoKind {
    Rename,
    ClearName,
    Assign,
    NewSpeaker,
    Merge,
    Me,
    /// An answer to "is this voice …?".
    Answer,
    /// A line given to someone that the transcript later split, settled.
    Settle,
    /// "Keep what I confirmed": a set of questions closed together.
    Resolve,
}

/// A meeting's speakers as every reader sees them.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Voices {
    pub imported: bool,
    pub state: State,
    /// Why the last run failed or could not run.
    pub error: Option<String>,
    pub revision: u64,
    pub engine: Option<String>,
    pub undo: Option<UndoKind>,
    /// The speakers file can take corrections: it is missing (a first
    /// correction creates it) or this Hex's own. False for one from a
    /// newer Hex or a damaged one, which stays read-only.
    pub writable: bool,
    /// Why the exported Markdown could not follow the speakers.
    pub export_error: Option<String>,
    /// The notes' `generated_at_ms` and the speakers revision they were
    /// written from, when Hex recorded it.
    pub notes_revision: Option<(u64, u64)>,
    /// Fingerprint of the remembered people that can change how this
    /// meeting's voices read now (`people::fingerprint`): `None` when nobody
    /// is remembered or the meeting has no voice to recognize.
    pub people_sha256: Option<String>,
    /// Open identity questions: speech the person vouched for as one
    /// speaker's that a run heard in a voice it could not give them without
    /// guessing. They stay until answered, whatever later runs find.
    pub review: Vec<ReviewItem>,
    /// Lines the person gave someone that the transcript has since split or
    /// rewritten: never applied by timing alone, never dropped silently.
    pub orphans: Vec<Orphan>,
    /// Up to a few seconds of each speaker talking alone, for a sample.
    samples: BTreeMap<u32, Vec<Stretch>>,
    roots: BTreeMap<u32, u32>,
    speakers: Vec<SpeakerRow>,
    labels: BTreeMap<u32, Label>,
    attributions: HashMap<TranscriptEntryKey, Attribution>,
}

/// "Is this voice <a confirmed speaker>?", after a run could not tell.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReviewItem {
    pub question: u64,
    /// About a voice the run proposed, or about confirmed speech the run
    /// heard no voice in (or could not decide).
    pub kind: QuestionKind,
    pub speaker: u32,
    pub label: Label,
    /// The voice asked about, as the latest analysis has it, or `None`
    /// when the latest analysis did not hear it (the sample still plays).
    pub candidate: Option<(u32, Label)>,
    /// A few seconds of that voice talking alone.
    pub sample: Vec<Stretch>,
    /// The transcript lines where it speaks, first first.
    pub lines: Vec<TranscriptEntryKey>,
}

/// A line given to someone that the transcript no longer has word for word.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Orphan {
    pub line: LineRef,
    /// Its words when it was given, when Hex kept them.
    pub words: Option<String>,
    pub speaker: u32,
    pub label: Label,
    /// The lines there now, over the same time.
    pub now: Vec<TranscriptEntryKey>,
}

impl Voices {
    /// No speakers: lines are labelled by their source, as Hex always did.
    pub fn none(imported: bool) -> Self {
        Self {
            imported,
            writable: true,
            ..Self::default()
        }
    }

    /// The label of speaker `id`, whether or not it has lines now.
    pub fn label_for(&self, id: u32) -> Label {
        self.labels.get(&id).cloned().unwrap_or(Label::Numbered(id))
    }

    /// The speaker `id` reads as after every "same person" (itself if none).
    pub fn root_of(&self, id: u32) -> u32 {
        self.roots.get(&id).copied().unwrap_or(id)
    }

    /// Whether the meeting knows speaker `id` (heard, made, or named), so
    /// a correction may name it even when it has no lines now.
    pub fn knows(&self, id: u32) -> bool {
        self.labels.contains_key(&id)
    }

    /// Whether notes written at `notes_at_ms` from speakers revision
    /// `revision` (when recorded) still match these speakers: `Some(true)`
    /// current, `Some(false)` out of date, `None` unknown (notes from
    /// before Hex recorded it, in a meeting whose speakers have changed).
    pub fn notes_current(&self, notes_at_ms: u64, revision: Option<u64>) -> Option<bool> {
        let seen = revision.or(match self.notes_revision {
            // Recorded beside the speakers by the previous build.
            Some((at, revision)) if at == notes_at_ms => Some(revision),
            _ => None,
        });
        match seen {
            Some(seen) => Some(seen == self.revision),
            None if self.revision == 0 => Some(true),
            None => None,
        }
    }

    /// The label of a line from `source` said by `voice`.
    pub fn label(&self, source: MeetingSource, voice: Option<Voice>) -> Label {
        match voice {
            Some(Voice::Speaker(id)) => self.label_for(id),
            Some(Voice::Unclear) => Label::Unclear,
            Some(Voice::Overlap) => Label::Overlap,
            Some(Voice::Multiple) => Label::Multiple {
                members: Vec::new(),
                unclear: false,
            },
            None if self.imported => Label::Imported,
            None => match source {
                MeetingSource::Microphone => Label::You,
                MeetingSource::System => Label::Them,
            },
        }
    }

    pub fn label_of(&self, entry: &TranscriptEntry) -> Label {
        if entry.voice == Some(Voice::Multiple)
            && let Some(found) = self.attribution(entry)
        {
            return Label::Multiple {
                members: found
                    .candidates
                    .iter()
                    .map(|id| self.label_for(*id))
                    .collect(),
                unclear: found.unclear_part,
            };
        }
        self.label(entry.source, entry.voice)
    }

    pub fn attribution(&self, entry: &TranscriptEntry) -> Option<&Attribution> {
        self.attribution_at(TranscriptEntryKey::of(entry))
    }

    pub fn attribution_at(&self, key: TranscriptEntryKey) -> Option<&Attribution> {
        self.attributions.get(&key)
    }

    /// Shows `remembered` speakers as those people (name and label) and
    /// offers `suggested` ones theirs (`people::overlay` decides which).
    pub(super) fn recognize(
        &mut self,
        remembered: BTreeMap<u32, SuggestedPerson>,
        suggested: BTreeMap<u32, SuggestedPerson>,
    ) {
        for row in &mut self.speakers {
            if let Some(person) = remembered.get(&row.id) {
                row.name = Some(person.name.clone());
                row.label = Label::Named(person.name.clone());
                row.remembered = true;
                row.suggested_person = Some(person.clone());
            } else if let Some(person) = suggested.get(&row.id) {
                row.suggested_person = Some(person.clone());
            }
        }
        for (id, label) in &mut self.labels {
            let root = self.roots.get(id).copied().unwrap_or(*id);
            if let Some(person) = remembered.get(&root) {
                *label = Label::Named(person.name.clone());
            }
        }
    }

    /// The meeting's speakers that have lines, by id.
    pub fn speakers(&self) -> &[SpeakerRow] {
        &self.speakers
    }

    pub fn speaker(&self, id: u32) -> Option<&SpeakerRow> {
        self.speakers.iter().find(|speaker| speaker.id == id)
    }

    /// A few seconds of speaker `id` talking alone, from the latest
    /// analysis; empty when it has none.
    pub fn sample(&self, id: u32) -> &[Stretch] {
        self.samples.get(&id).map_or(&[], Vec::as_slice)
    }

    /// Questions and orphaned lines still to answer.
    pub fn questions(&self) -> usize {
        self.review.len() + self.orphans.len()
    }

    /// Lines whose speaker is unclear or overlapping.
    pub fn to_check(&self) -> usize {
        self.attributions
            .values()
            .filter(|attribution| {
                matches!(
                    attribution.voice,
                    Voice::Unclear | Voice::Overlap | Voice::Multiple
                )
            })
            .count()
    }

    /// Whether there is anything to show beyond You and Them.
    pub fn told_apart(&self) -> bool {
        !self.attributions.is_empty()
    }
}

/// Attributes `entries` (the published final transcript) from `loaded`,
/// setting each entry's voice, and returns the labels they read with.
pub fn project(loaded: &Loaded, entries: &mut [TranscriptEntry], imported: bool) -> Voices {
    for entry in entries.iter_mut() {
        entry.voice = None;
    }
    let mut voices = Voices::none(imported);
    let file = match loaded {
        Loaded::Missing => return voices,
        Loaded::Newer(version) => {
            voices.writable = false;
            voices.state = State::Ignored(format!(
                "These speakers were saved by a newer Hex (format {version})"
            ));
            return voices;
        }
        Loaded::Unreadable(error) => {
            voices.writable = false;
            voices.state = State::Ignored(format!("The speakers file can't be read: {error}"));
            return voices;
        }
        Loaded::Ready(file) => file,
    };
    voices.revision = file.revision;
    voices.writable = true;
    voices.engine = file
        .analysis
        .as_ref()
        .map(|analysis| analysis.engine.clone());
    voices.error = file
        .job
        .as_ref()
        .filter(|job| job.state != JobState::Complete)
        .and_then(|job| job.error.clone());
    voices.export_error = file.export_error.clone();
    voices.notes_revision = file
        .notes
        .map(|binding| (binding.notes_at_ms, binding.revision));
    voices.undo = file
        .corrections
        .last()
        .map(|correction| undo_kind(&correction.op));
    let replay = Replay::of(file);
    let analyzed: HashMap<&LineRef, &AnalyzedLine> = file
        .analysis
        .iter()
        .flat_map(|analysis| &analysis.lines)
        .map(|line| (&line.line, line))
        .collect();
    let analyzed_sources: std::collections::HashSet<MeetingSource> =
        analyzed.keys().map(|line| line.source).collect();
    let mut unmatched = 0;
    let mut attributions = Vec::with_capacity(entries.len());
    // What the person confirmed, on the timeline, and what the latest run
    // heard there: a line shows a confirmed speaker exactly where their
    // confirmed speech is, whatever any run says.
    let timeline = Timeline::of(file, &replay);
    for entry in entries.iter() {
        let line = LineRef::of(entry);
        let attribution = match replay.assigned.get(&line) {
            Some(speaker) => Some(Attribution {
                voice: Voice::Speaker(replay.root(*speaker)),
                provenance: Provenance::User,
                candidates: Vec::new(),
                unclear_part: false,
            }),
            None => match timeline.confirmed(entry, &replay) {
                Some(confirmed) => Some(confirmed),
                None => match analyzed.get(&line) {
                    Some(line) => replay.decide(line).map(|mut found| {
                        // No confirmed speech in this line: a confirmed
                        // speaker's id here has no authority. Unclear, with
                        // them as the candidate, until the person says.
                        if let Voice::Speaker(root) = found.voice
                            && replay.confirmed(root)
                        {
                            found.voice = Voice::Unclear;
                            found.provenance = Provenance::Model;
                            if !found.candidates.contains(&root) {
                                found.candidates.insert(0, root);
                            }
                        }
                        found
                    }),
                    None => {
                        // The engine never saw this line: the transcript
                        // changed after it ran.
                        if analyzed_sources.contains(&entry.source) {
                            unmatched += 1;
                        }
                        None
                    }
                },
            },
        };
        attributions.push(attribution);
    }
    let you = replay.you(entries, &attributions);
    for (entry, attribution) in entries.iter_mut().zip(attributions) {
        let Some(attribution) = attribution else {
            continue;
        };
        entry.voice = Some(attribution.voice);
        voices
            .attributions
            .insert(TranscriptEntryKey::of(entry), attribution);
    }
    voices.state =
        if file.analysis.is_none() && file.corrections.is_empty() && file.questions.is_empty() {
            State::None
        } else if unmatched > 0 {
            State::NeedsRefresh { unmatched }
        } else {
            State::Ready
        };
    voices.labels = replay.labels(you);
    voices.roots = replay
        .known
        .iter()
        .map(|id| (*id, replay.root(*id)))
        .collect();
    voices.speakers = rows(&replay, &voices, entries, you);
    voices.samples = samples(file, &replay);
    voices.review = review(file, &replay, &voices, entries);
    voices.orphans = orphans(&replay, &voices, entries);
    voices
}

fn rows(
    replay: &Replay,
    voices: &Voices,
    entries: &[TranscriptEntry],
    you: You,
) -> Vec<SpeakerRow> {
    let mut lines: BTreeMap<u32, usize> = BTreeMap::new();
    for entry in entries {
        if let Some(Voice::Speaker(id)) = entry.voice {
            *lines.entry(id).or_default() += 1;
        }
    }
    // A speaker the person confirmed stays listed (so lines can be given
    // to them) even when the latest analysis gave them none.
    for id in &replay.known {
        let root = replay.root(*id);
        if replay.confirmed(root) && root == *id {
            lines.entry(root).or_default();
        }
    }
    lines
        .into_iter()
        .map(|(id, lines)| SpeakerRow {
            id,
            source: replay.source(id),
            name: replay.names.get(&id).cloned(),
            me: you.is(id),
            lines,
            label: voices
                .labels
                .get(&id)
                .cloned()
                .unwrap_or(Label::Numbered(id)),
            remembered: false,
            suggested_person: None,
            cleared: replay.cleared.contains(&id),
        })
        .collect()
}

/// The longest a sample plays, and the pieces it is made of.
const SAMPLE_MS: u64 = 8_000;
const SAMPLE_PIECE_MS: u64 = 4_000;
const SAMPLE_MIN_MS: u64 = 700;

/// Up to [`SAMPLE_MS`] of `stretches` where no voice in `others` speaks:
/// the longest pieces, each at most [`SAMPLE_PIECE_MS`], in time order.
pub(super) fn sample(stretches: &[Stretch], others: &[Stretch]) -> Vec<Stretch> {
    let mut pieces = identity::subtract(stretches, others);
    pieces.retain(|piece| piece.ms() >= SAMPLE_MIN_MS);
    pieces.sort_by(|a, b| b.ms().cmp(&a.ms()).then(a.start_ms.cmp(&b.start_ms)));
    let mut chosen = Vec::new();
    let mut total = 0;
    for piece in pieces {
        if total >= SAMPLE_MS {
            break;
        }
        let length = piece.ms().min(SAMPLE_PIECE_MS).min(SAMPLE_MS - total);
        // The middle of a long stretch, away from where turns change.
        let start = piece.start_ms + (piece.ms() - length) / 2;
        chosen.push(Stretch {
            source: piece.source,
            start_ms: start,
            end_ms: start + length,
        });
        total += length;
    }
    chosen.sort_by_key(|piece| (piece.start_ms, piece.end_ms));
    chosen
}

/// Each speaker's sample from the latest analysis.
pub(super) fn samples(file: &SpeakerFile, replay: &Replay) -> BTreeMap<u32, Vec<Stretch>> {
    let Some(analysis) = &file.analysis else {
        return BTreeMap::new();
    };
    let mut by_root: BTreeMap<u32, Vec<Stretch>> = BTreeMap::new();
    for span in &analysis.spans {
        by_root
            .entry(replay.root(span.speaker))
            .or_default()
            .push(span.stretch());
    }
    by_root
        .iter()
        .map(|(id, own)| {
            let others: Vec<Stretch> = by_root
                .iter()
                .filter(|(other, _)| *other != id)
                .flat_map(|(_, spans)| spans.iter().copied())
                .collect();
            (*id, sample(&identity::coalesce(own.clone()), &others))
        })
        .collect()
}

/// The open questions, each with the voice the latest analysis has for it.
fn review(
    file: &SpeakerFile,
    replay: &Replay,
    voices: &Voices,
    entries: &[TranscriptEntry],
) -> Vec<ReviewItem> {
    let spans = file
        .analysis
        .as_ref()
        .map_or(&[][..], |analysis| analysis.spans.as_slice());
    let mut items = Vec::new();
    for question in file.questions.iter().filter(|q| replay.open(q)) {
        let speaker = replay.root(question.speaker);
        let candidate = match question.kind {
            QuestionKind::Voice => {
                identity::holder(&question.stretches, spans).map(|id| replay.root(id))
            }
            QuestionKind::Unheard => None,
        };
        // An unheard question's sample is the confirmed audio itself (the
        // run heard nobody, or nobody clearly, there).
        let others: Vec<Stretch> = match question.kind {
            QuestionKind::Voice => spans
                .iter()
                .filter(|span| Some(replay.root(span.speaker)) != candidate)
                .map(|span| span.stretch())
                .collect(),
            QuestionKind::Unheard => Vec::new(),
        };
        let sample = sample(&question.stretches, &others);
        let heard = if sample.is_empty() {
            &question.stretches
        } else {
            &sample
        };
        let lines = entries
            .iter()
            .filter(|entry| {
                heard.iter().any(|piece| {
                    piece.source == entry.source
                        && piece.start_ms < entry.end_ms.max(entry.start_ms + 1)
                        && entry.start_ms < piece.end_ms
                })
            })
            .map(TranscriptEntryKey::of)
            .collect();
        items.push(ReviewItem {
            question: question.id,
            kind: question.kind,
            speaker,
            label: voices.label_for(speaker),
            candidate: candidate.map(|id| (id, voices.label_for(id))),
            sample,
            lines,
        });
    }
    items
}

/// Lines given to someone that the transcript no longer has.
fn orphans(replay: &Replay, voices: &Voices, entries: &[TranscriptEntry]) -> Vec<Orphan> {
    let current: HashSet<LineRef> = entries.iter().map(LineRef::of).collect();
    let mut orphans: Vec<Orphan> = replay
        .orphans(&current)
        .map(|(line, speaker, words)| Orphan {
            line: line.clone(),
            words: words.clone(),
            speaker: replay.root(*speaker),
            label: voices.label_for(replay.root(*speaker)),
            now: entries
                .iter()
                .filter(|entry| {
                    entry.source == line.source
                        && entry.start_ms < line.end_ms.max(line.start_ms + 1)
                        && line.start_ms < entry.end_ms.max(entry.start_ms + 1)
                })
                .map(TranscriptEntryKey::of)
                .collect(),
        })
        .collect();
    orphans.sort_by_key(|orphan| (orphan.line.start_ms, orphan.line.end_ms));
    orphans
}

/// How the microphone's voices are labelled.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum You {
    /// The user said nothing about who they are and the engine heard at
    /// most one voice at the microphone: that voice (if any) and every
    /// microphone line without a verdict read "You". A default label over
    /// the attribution, never a change of it: an unclear line stays
    /// unclear, a line the user gave someone stays theirs.
    Alias(Option<u32>),
    /// Several voices, or the user chose: only the one marked (if any) is
    /// "You".
    Marked(Option<u32>),
}

impl You {
    fn is(self, id: u32) -> bool {
        matches!(self, Self::Alias(Some(you)) | Self::Marked(Some(you)) if you == id)
    }
}

/// What the user said about who they are.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Me {
    /// Nothing yet.
    Default,
    Speaker(u32),
    /// "Not me" on every voice: nobody is the user.
    Nobody,
}

/// The corrections replayed in order: where each speaker went and what it
/// is called, which speech the person vouched for as whose, and which
/// questions they answered. Names are settled as each correction happens,
/// so clearing a name clears it, whatever was merged in before.
pub(super) struct Replay {
    sources: BTreeMap<u32, MeetingSource>,
    /// Every speaker the meeting knows: the analysis's and every one a
    /// correction names or made.
    known: BTreeSet<u32>,
    pub(super) names: HashMap<u32, String>,
    /// Who each merged speaker joined; ordered, so every reader resolves
    /// a merged speaker's track the same way.
    merged: BTreeMap<u32, u32>,
    /// Lines the person gave a speaker, by exact line.
    pub(super) assigned: HashMap<LineRef, u32>,
    /// The same, from `Assign` only, with the words when given: a line the
    /// transcript no longer has is an orphan until settled.
    given: Vec<(LineRef, u32, Option<String>)>,
    settled: HashSet<LineRef>,
    me: Me,
    /// Speakers the user acted on: named, merged, given lines, marked.
    touched: BTreeSet<u32>,
    /// Speakers whose name the user cleared last: no remembered person is
    /// put back on them (an Undo of the clear brings the person back).
    cleared: BTreeSet<u32>,
    /// Speech vouched for as each speaker's (per id, not per person).
    pub(super) vouched: BTreeMap<u32, Vec<Stretch>>,
    /// Of that, what the person said yes to in a question: it picks out a
    /// voice when a later run divides the speaker.
    pub(super) yes: BTreeMap<u32, Vec<Stretch>>,
    pub(super) answered: BTreeSet<u64>,
    /// Questions answered no.
    pub(super) rejected: BTreeSet<u64>,
    /// Questions closed together by "keep what I confirmed" (no evidence
    /// changes; their voices stay new voices).
    pub(super) resolved: BTreeSet<u64>,
    /// Each speaker's voice embedding when they were last vouched for.
    pub(super) voiceprints: BTreeMap<u32, super::store::Voiceprint>,
    /// The voice each given line voted for when it was given, with the
    /// generation it was given against (lines that voted for none left out).
    votes: HashMap<LineRef, (Option<String>, u32)>,
}

impl Replay {
    /// The log replayed, each promotion counted only while it is in force
    /// ([`Replay::in_force`]).
    pub(super) fn of(file: &SpeakerFile) -> Self {
        if !promotes(file) {
            return Self::build(file, &BTreeSet::new());
        }
        let in_force = Self::build(file, &BTreeSet::new())
            .in_force(file)
            .into_keys()
            .collect();
        Self::build(file, &in_force)
    }

    /// The log replayed, counting the promotions of the corrections at
    /// `promoted` (their vouch is the last of `heard`) and no others.
    fn build(file: &SpeakerFile, promoted: &BTreeSet<usize>) -> Self {
        let mut replay = Self {
            sources: file
                .analysis
                .iter()
                .flat_map(|analysis| &analysis.speakers)
                .map(|speaker| (speaker.id, speaker.source))
                .collect(),
            known: BTreeSet::new(),
            names: HashMap::new(),
            merged: BTreeMap::new(),
            assigned: HashMap::new(),
            given: Vec::new(),
            settled: HashSet::new(),
            me: Me::Default,
            touched: BTreeSet::new(),
            cleared: BTreeSet::new(),
            vouched: BTreeMap::new(),
            yes: BTreeMap::new(),
            answered: BTreeSet::new(),
            rejected: BTreeSet::new(),
            resolved: BTreeSet::new(),
            voiceprints: BTreeMap::new(),
            votes: HashMap::new(),
        };
        replay.known.extend(replay.sources.keys().copied());
        for (index, correction) in file.corrections.iter().enumerate() {
            let promotion = matches!(
                correction.op,
                Op::Assign {
                    promote: Some(_),
                    ..
                }
            );
            for (at, vouch) in correction.heard.iter().enumerate() {
                if promotion && at + 1 == correction.heard.len() && !promoted.contains(&index) {
                    continue;
                }
                let held = replay.vouched.entry(vouch.speaker).or_default();
                *held = identity::union(held, &vouch.stretches);
                if let Some(voiceprint) = &vouch.voiceprint {
                    replay.voiceprints.insert(vouch.speaker, voiceprint.clone());
                }
            }
            match &correction.op {
                Op::Name { speaker, name } => {
                    let root = replay.root(*speaker);
                    replay.known.insert(*speaker);
                    replay.touched.insert(root);
                    if name.is_empty() {
                        replay.names.remove(&root);
                        replay.cleared.insert(root);
                    } else {
                        replay.names.insert(root, name.clone());
                        replay.cleared.remove(&root);
                    }
                }
                Op::Assign {
                    lines,
                    speaker,
                    words,
                    votes,
                    ..
                } => {
                    replay.known.insert(*speaker);
                    replay.touched.insert(*speaker);
                    if let Some(first) = lines.first() {
                        replay.sources.entry(*speaker).or_insert(first.source);
                    }
                    for (index, line) in lines.iter().enumerate() {
                        replay.votes.remove(line);
                        if let Some(Some(voice)) = votes.get(index) {
                            replay
                                .votes
                                .insert(line.clone(), (correction.against.clone(), *voice));
                        }
                        replay.assigned.insert(line.clone(), *speaker);
                        replay.settled.remove(line);
                        replay
                            .given
                            .push((line.clone(), *speaker, words.get(index).cloned()));
                    }
                }
                Op::Settle {
                    line,
                    lines,
                    speaker,
                    words,
                } => {
                    replay.known.insert(*speaker);
                    replay.settled.insert(line.clone());
                    // The old line no longer counts as given to anyone: it
                    // is gone, and settling it says so.
                    replay.assigned.remove(line);
                    replay.votes.remove(line);
                    for line in lines {
                        replay.votes.remove(line);
                    }
                    // The new lines are given lines like any other: if the
                    // transcript changes them again, they are asked about.
                    for (index, line) in lines.iter().enumerate() {
                        replay.assigned.insert(line.clone(), *speaker);
                        replay.settled.remove(line);
                        replay
                            .given
                            .push((line.clone(), *speaker, words.get(index).cloned()));
                    }
                }
                Op::Merge {
                    from,
                    into,
                    answers,
                } => {
                    replay.answered.extend(answers.iter().copied());
                    replay.merge(*from, *into);
                }
                Op::Me { speaker: Some(id) } => {
                    replay.known.insert(*id);
                    replay.touched.insert(replay.root(*id));
                    replay.me = Me::Speaker(*id);
                }
                Op::Me { speaker: None } => replay.me = Me::Nobody,
                Op::Resolve { questions } => {
                    replay.resolved.extend(questions.iter().copied());
                }
                Op::Answer {
                    question,
                    yes,
                    candidate,
                } => {
                    replay.answered.insert(*question);
                    let Some(asked) = file.questions.iter().find(|q| q.id == *question) else {
                        continue;
                    };
                    let root = replay.root(asked.speaker);
                    if *yes {
                        // Yes about what the question presented: its own
                        // stretches inside the transcript's lines, stored as
                        // the answer's vouch for the person. A
                        // speakers-core-4 answer with a voice stored that
                        // voice as shown instead (it keeps meaning that);
                        // one without a voice stored nothing and means the
                        // question's stretches.
                        let own = correction.heard.iter().find(|vouch| {
                            vouch.speaker == asked.speaker || Some(vouch.speaker) == *candidate
                        });
                        let heard: Vec<Stretch> = match own {
                            Some(vouch) => vouch.stretches.clone(),
                            None => {
                                let held = replay.vouched.entry(asked.speaker).or_default();
                                *held = identity::union(held, &asked.stretches);
                                asked.stretches.clone()
                            }
                        };
                        let held = replay.yes.entry(asked.speaker).or_default();
                        *held = identity::union(held, &heard);
                        if let Some(candidate) = candidate {
                            replay.merge(*candidate, asked.speaker);
                        }
                    } else {
                        replay.rejected.insert(*question);
                        // Not them: that voice's speech stops counting as
                        // any of this person's.
                        let group: Vec<u32> = replay
                            .vouched
                            .keys()
                            .copied()
                            .filter(|id| replay.root(*id) == root)
                            .collect();
                        for id in group {
                            let held = replay.vouched.entry(id).or_default();
                            *held = identity::subtract(held, &asked.stretches);
                        }
                    }
                }
            }
        }
        replay
    }

    /// The promotions in force, by correction index, with their speaker and
    /// the voice they named (an id of the generation they were made
    /// against). A promotion rests only on line fixes (two agreeing ones, the
    /// naming rules' N1), so it holds only while each of its lines is still
    /// given to that person and no line given to someone else voted for that
    /// voice when it was given (N2: a voice with votes for two people names
    /// nobody). Votes are the ones recorded with each fix, so later runs never
    /// bring a withdrawn promotion back or take one away. Exact lines and
    /// speaker-level confirmations are never withdrawn this way.
    pub(super) fn in_force(&self, file: &SpeakerFile) -> BTreeMap<usize, (u32, u32)> {
        let mut out = BTreeMap::new();
        for (index, correction) in file.corrections.iter().enumerate() {
            let Op::Assign {
                speaker,
                promote: Some(promotion),
                ..
            } = &correction.op
            else {
                continue;
            };
            let person = self.root(*speaker);
            let given_to = |line: &LineRef| self.assigned.get(line).map(|to| self.root(*to));
            let supported = promotion
                .lines
                .iter()
                .all(|line| given_to(line) == Some(person));
            let opposed = self.votes.iter().any(|(line, (generation, voice))| {
                *generation == promotion.generation
                    && *voice == promotion.voice
                    && given_to(line).is_some_and(|to| to != person)
            });
            if supported && !opposed {
                out.insert(index, (*speaker, promotion.voice));
            }
        }
        out
    }

    /// Everything vouched for each person (speakers joined by "same
    /// person" together), for those with any.
    pub(super) fn evidence_by_root(&self) -> BTreeMap<u32, Vec<Stretch>> {
        let mut by: BTreeMap<u32, Vec<Stretch>> = BTreeMap::new();
        for (id, held) in &self.vouched {
            if held.is_empty() {
                continue;
            }
            let joined = by.entry(self.root(*id)).or_default();
            *joined = identity::union(joined, held);
        }
        by
    }

    /// "Same person as": `from`'s person joins `into`'s.
    fn merge(&mut self, from: u32, into: u32) {
        let (from, into) = (self.root(from), self.root(into));
        self.known.extend([from, into]);
        if from == into {
            return;
        }
        self.merged.insert(from, into);
        self.touched.extend([from, into]);
        // The merged voice's name passes on unless the other one already
        // has its own.
        if let Some(name) = self.names.remove(&from) {
            self.names.entry(into).or_insert(name);
        }
    }

    /// Lines the person gave someone that the transcript no longer has
    /// word for word, and hasn't settled.
    pub(super) fn orphans<'a>(
        &'a self,
        current: &'a HashSet<LineRef>,
    ) -> impl Iterator<Item = &'a (LineRef, u32, Option<String>)> + 'a {
        let mut seen = HashSet::new();
        self.given.iter().rev().filter(move |(line, _, _)| {
            seen.insert(line.clone()) && !current.contains(line) && !self.settled.contains(line)
        })
    }

    /// The question is still waiting for an answer: nobody answered it and
    /// its speaker is still one the person confirmed (Undo of everything
    /// they did about that speaker takes the question with it).
    pub(super) fn open(&self, question: &Question) -> bool {
        !self.answered.contains(&question.id)
            && !self.resolved.contains(&question.id)
            && self.confirmed(self.root(question.speaker))
    }

    /// The speaker `id` became after every merge.
    pub(super) fn root(&self, mut id: u32) -> u32 {
        // Merges join roots only, so they never loop; the bound is a guard.
        for _ in 0..=self.merged.len() {
            match self.merged.get(&id) {
                Some(&into) if into != id => id = into,
                _ => break,
            }
        }
        id
    }

    fn source(&self, id: u32) -> MeetingSource {
        self.sources
            .get(&id)
            .copied()
            .or_else(|| {
                self.merged
                    .iter()
                    .filter(|(_, into)| self.root(**into) == id)
                    .find_map(|(from, _)| self.sources.get(from).copied())
            })
            .unwrap_or(MeetingSource::System)
    }

    /// Whether the user confirmed something about this speaker, so a later
    /// analysis must not guess who it is.
    pub(super) fn confirmed(&self, id: u32) -> bool {
        self.touched.iter().any(|touched| self.root(*touched) == id)
    }

    /// The engine's verdict on a line, with merges applied to its voices.
    fn decide(&self, line: &AnalyzedLine) -> Option<Attribution> {
        let mut candidates = Vec::new();
        for score in &line.scores {
            let root = self.root(score.speaker);
            if score.share >= CANDIDATE_SHARE && !candidates.contains(&root) {
                candidates.push(root);
            }
        }
        Some(match line.decision {
            Decision::Silent => return None,
            Decision::Speaker { speaker } => Attribution {
                voice: Voice::Speaker(self.root(speaker)),
                provenance: Provenance::Model,
                candidates,
                unclear_part: false,
            },
            // Never decided by merges or similarity: a line of several
            // voices stays unclear or overlapping, with its candidates.
            Decision::Unclear => Attribution {
                voice: Voice::Unclear,
                provenance: Provenance::Model,
                candidates,
                unclear_part: false,
            },
            Decision::Overlap => Attribution {
                voice: Voice::Overlap,
                provenance: Provenance::Model,
                candidates,
                unclear_part: false,
            },
        })
    }

    fn you(&self, entries: &[TranscriptEntry], attributions: &[Option<Attribution>]) -> You {
        match self.me {
            Me::Speaker(id) => return You::Marked(Some(self.root(id))),
            Me::Nobody => return You::Marked(None),
            Me::Default => {}
        }
        // Only the engine's voices count: a line the user gave someone is
        // that person's, not a sign of a second voice at the Mac.
        let mut heard = BTreeSet::new();
        for (entry, attribution) in entries.iter().zip(attributions) {
            if entry.source == MeetingSource::Microphone
                && let Some(Attribution {
                    voice: Voice::Speaker(id),
                    provenance: Provenance::Model | Provenance::Confirmed,
                    ..
                }) = attribution
            {
                heard.insert(*id);
            }
        }
        match heard.len() {
            0 => You::Alias(None),
            1 => You::Alias(
                heard
                    .first()
                    .copied()
                    .filter(|id| !self.names.contains_key(id)),
            ),
            _ => You::Marked(None),
        }
    }

    /// Every known speaker's label. Numbers follow the ids (the order
    /// speakers were first heard or made), counted without the microphone
    /// voice that reads "You" by default, so the labels a person reads run
    /// 1, 2, 3 where ids skip (ids are never reused, so they do). A voice
    /// merged into another keeps its number reserved, so nobody is
    /// renumbered by a merge; it reads as the speaker it joined.
    fn labels(&self, you: You) -> BTreeMap<u32, Label> {
        let alias = match you {
            You::Alias(id) => id,
            You::Marked(_) => None,
        };
        let numbers: BTreeMap<u32, u32> = self
            .known
            .iter()
            .copied()
            .filter(|id| Some(*id) != alias)
            .zip(1..)
            .collect();
        self.known
            .iter()
            .map(|&id| {
                let root = self.root(id);
                let label = if you.is(root) {
                    Label::You
                } else if let Some(name) = self.names.get(&root) {
                    Label::Named(name.clone())
                } else {
                    Label::Numbered(numbers.get(&root).copied().unwrap_or(root))
                };
                (id, label)
            })
            .collect()
    }
}

/// Whether any correction promoted a voice.
fn promotes(file: &SpeakerFile) -> bool {
    file.corrections.iter().any(|correction| {
        matches!(
            correction.op,
            Op::Assign {
                promote: Some(_),
                ..
            }
        )
    })
}

/// The promotions in force ([`Replay::in_force`]).
pub(super) fn promotions(file: &SpeakerFile) -> BTreeMap<usize, (u32, u32)> {
    if !promotes(file) {
        return BTreeMap::new();
    }
    Replay::build(file, &BTreeSet::new()).in_force(file)
}

/// Each person's confirmed speech that only promotions in force vouch for:
/// a line fix re-vouching what is shown under a speaker never makes it
/// durable (it rests on line fixes too).
pub(super) fn promoted_only(file: &SpeakerFile) -> BTreeMap<u32, Vec<Stretch>> {
    if !promotes(file) {
        return BTreeMap::new();
    }
    let base = Replay::build(file, &BTreeSet::new()).evidence_by_root();
    Replay::of(file)
        .evidence_by_root()
        .into_iter()
        .map(|(id, held)| {
            let rest = identity::subtract(&held, base.get(&id).map_or(&[][..], Vec::as_slice));
            (id, rest)
        })
        .filter(|(_, rest)| !rest.is_empty())
        .collect()
}

/// What the person confirmed on the timeline (each confirmed person's
/// evidence), against the speech the latest run heard: the projection's
/// authority for every line nobody gave someone.
struct Timeline {
    /// Confirmed people's evidence, coalesced and sorted.
    evidence: BTreeMap<u32, Vec<Stretch>>,
    /// All of it together.
    covered: Vec<Stretch>,
    /// The latest run's spans, by the person they read as, sorted by start.
    spans: Vec<(Stretch, u32)>,
    longest_span: u64,
    confirmed: BTreeSet<u32>,
}

impl Timeline {
    fn of(file: &SpeakerFile, replay: &Replay) -> Self {
        let confirmed: BTreeSet<u32> = replay
            .known
            .iter()
            .map(|id| replay.root(*id))
            .filter(|root| replay.confirmed(*root))
            .collect();
        let evidence: BTreeMap<u32, Vec<Stretch>> = replay
            .evidence_by_root()
            .into_iter()
            .filter(|(id, _)| confirmed.contains(id))
            .collect();
        let covered = identity::coalesce(evidence.values().flatten().copied().collect());
        let mut spans: Vec<(Stretch, u32)> = file
            .analysis
            .iter()
            .flat_map(|analysis| &analysis.spans)
            .map(|span| (span.stretch(), replay.root(span.speaker)))
            .filter(|(stretch, _)| stretch.end_ms > stretch.start_ms)
            .collect();
        spans.sort_by_key(|(stretch, id)| (source_rank(stretch.source), stretch.start_ms, *id));
        let longest_span = spans
            .iter()
            .map(|(stretch, _)| stretch.ms())
            .max()
            .unwrap_or(0);
        Self {
            evidence,
            covered,
            spans,
            longest_span,
            confirmed,
        }
    }

    /// The line's attribution by confirmed speech, when any lies in it: the
    /// one person whose confirmed speech covers all the speech the run heard
    /// there while no other voice talks over it, or every speaker it holds.
    fn confirmed(&self, entry: &TranscriptEntry, _replay: &Replay) -> Option<Attribution> {
        let line = identity::entry_stretch(entry);
        let mut people: Vec<(u64, u32)> = self
            .evidence
            .iter()
            .map(|(id, held)| (overlap_ms(held, &line), *id))
            .filter(|(ms, _)| *ms > 0)
            .collect();
        if people.is_empty() {
            return None;
        }
        people.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        // Speech the run heard in the line that nothing confirmed covers.
        let mut others: BTreeMap<u32, u64> = BTreeMap::new();
        let mut unclear = false;
        // Each voice's speech in the line, by the person it reads as.
        let mut heard: BTreeMap<u32, Vec<Stretch>> = BTreeMap::new();
        let rank = source_rank(line.source);
        let from = self.spans.partition_point(|(stretch, _)| {
            (source_rank(stretch.source), stretch.start_ms)
                < (rank, line.start_ms.saturating_sub(self.longest_span))
        });
        for (stretch, id) in &self.spans[from..] {
            if source_rank(stretch.source) != rank || stretch.start_ms >= line.end_ms {
                if source_rank(stretch.source) > rank || stretch.start_ms >= line.end_ms {
                    break;
                }
                continue;
            }
            let piece = Stretch {
                source: line.source,
                start_ms: stretch.start_ms.max(line.start_ms),
                end_ms: stretch.end_ms.min(line.end_ms),
            };
            if piece.end_ms <= piece.start_ms {
                continue;
            }
            heard.entry(*id).or_default().push(piece);
            let uncovered = piece.ms() - overlap_ms(&self.covered, &piece);
            if uncovered == 0 {
                continue;
            }
            if self.confirmed.contains(id) {
                unclear = true;
            } else {
                *others.entry(*id).or_default() += uncovered;
            }
        }
        // A voice talking over another one inside the line is a second
        // person there, even inside confirmed speech: the confirmed person
        // stays, beside it (or beside unclear speech when it reads as a
        // confirmed person whose evidence is not here).
        for (id, own) in &heard {
            if people.iter().any(|(_, person)| person == id) {
                continue;
            }
            let rest: Vec<Stretch> = heard
                .iter()
                .filter(|(other, _)| *other != id)
                .flat_map(|(_, pieces)| pieces.iter().copied())
                .collect();
            let over = identity::shared(own, &rest);
            if over < CONCURRENT_MS {
                continue;
            }
            if self.confirmed.contains(id) {
                unclear = true;
            } else {
                let held = others.entry(*id).or_default();
                *held = (*held).max(over);
            }
        }
        if people.len() == 1 && others.is_empty() && !unclear {
            return Some(Attribution {
                voice: Voice::Speaker(people[0].1),
                provenance: Provenance::Confirmed,
                candidates: Vec::new(),
                unclear_part: false,
            });
        }
        let mut others: Vec<(u64, u32)> = others.into_iter().map(|(id, ms)| (ms, id)).collect();
        others.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        Some(Attribution {
            voice: Voice::Multiple,
            provenance: Provenance::Confirmed,
            candidates: people.into_iter().chain(others).map(|(_, id)| id).collect(),
            unclear_part: unclear,
        })
    }
}

fn source_rank(source: MeetingSource) -> u8 {
    match source {
        MeetingSource::System => 0,
        MeetingSource::Microphone => 1,
    }
}

/// Milliseconds of `piece` that `sorted` (coalesced: sorted, disjoint)
/// covers.
fn overlap_ms(sorted: &[Stretch], piece: &Stretch) -> u64 {
    let rank = source_rank(piece.source);
    let from = sorted.partition_point(|stretch| {
        (source_rank(stretch.source), stretch.end_ms) <= (rank, piece.start_ms)
    });
    let mut total = 0;
    for stretch in &sorted[from..] {
        if stretch.source != piece.source || stretch.start_ms >= piece.end_ms {
            break;
        }
        total += stretch
            .end_ms
            .min(piece.end_ms)
            .saturating_sub(stretch.start_ms.max(piece.start_ms));
    }
    total
}

fn undo_kind(op: &Op) -> UndoKind {
    match op {
        Op::Name { name, .. } if name.is_empty() => UndoKind::ClearName,
        Op::Name { .. } => UndoKind::Rename,
        Op::Assign { created: true, .. } => UndoKind::NewSpeaker,
        Op::Assign { .. } => UndoKind::Assign,
        Op::Merge { .. } => UndoKind::Merge,
        Op::Me { .. } => UndoKind::Me,
        Op::Answer { .. } => UndoKind::Answer,
        Op::Settle { .. } => UndoKind::Settle,
        Op::Resolve { .. } => UndoKind::Resolve,
    }
}
