//! The user's corrections: naming a speaker, giving lines to another or a
//! new speaker, "same person as", splitting a speaker's lines off, marking
//! who is the user, and Undo. Each is checked against what the meeting shows
//! now and stored in its speakers file, so it outlasts closing the meeting
//! and any later analysis.

use std::path::Path;

use color_eyre::eyre::{Result, eyre};
use serde::{Deserialize, Serialize};

use super::super::{
    TranscriptEntry, TranscriptEntryKey, final_transcript_exists, now_ms, read_manifest,
    read_ndjson,
};
use super::identity;
use super::people;
use super::projection::{Label, Voice, Voices, project};
use super::store::{self, Correction, LineRef, Loaded, Op, SpeakerFile, Vouch};

/// Longest speaker name kept, in characters.
const NAME_CHARS: usize = 80;

/// A correction as the pane, `hex meetings speakers`, and tests ask for it.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "fix", rename_all = "kebab-case")]
pub enum Fix {
    /// Names a speaker for this meeting; with `remember`, their voice is
    /// also remembered as that person for later meetings (people.json).
    Rename {
        speaker: u32,
        name: String,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        remember: bool,
    },
    ClearName {
        speaker: u32,
    },
    /// Gives lines to a speaker, or to a new one.
    Assign {
        lines: Vec<TranscriptEntryKey>,
        to: Target,
    },
    /// "Same person as": every line of `from` becomes `into`'s.
    Merge {
        from: u32,
        into: u32,
    },
    /// Moves some of a speaker's lines to a new speaker.
    Split {
        speaker: u32,
        lines: Vec<TranscriptEntryKey>,
    },
    /// "This is me", or nobody.
    Me {
        speaker: Option<u32>,
    },
    /// Takes back the latest correction.
    Undo,
    /// Answers "is this voice <speaker>?": yes (the voice the latest
    /// analysis has for it joins them) or no (its speech stops counting as
    /// theirs; nothing is reattributed).
    Answer {
        question: u64,
        yes: bool,
    },
    /// A line given to someone that the transcript has since split or
    /// rewritten: `lines`, the lines there now, go to that speaker instead,
    /// or none (the assignment is let go).
    Settle {
        line: LineRef,
        lines: Vec<TranscriptEntryKey>,
    },
    /// "Keep what I confirmed, treat the rest as new voices": closes these
    /// open questions (the set the person saw) without changing who said
    /// anything; Undo reopens them all.
    Resolve {
        questions: Vec<u64>,
    },
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Target {
    Speaker(u32),
    New,
}

/// What a correction did, for the pane and the CLI to report.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct Applied {
    pub message: String,
    /// The speaker a new-speaker correction made.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub created: Option<u32>,
    pub revision: u64,
}

/// Applies `fix` to meeting `id`. Corrections are part of Labs › Speakers
/// in meetings: with the Lab off they are refused (speakers already saved
/// stay readable). It never waits for a speaker worker (the pane calls it
/// on its own thread): the fix is saved at once, and the cosine a line fix
/// needs is computed after, on a thread of its own ([`correct_later`]).
pub fn correct(id: &str, fix: Fix) -> Result<Applied> {
    if !crate::labs::meeting_speakers() {
        return Err(eyre!(
            "Turn on Labs › Speakers in meetings to change who said what"
        ));
    }
    let directory = super::super::root()?.join(id);
    if !super::super::delete::plausible_id(id) || !directory.join("manifest.json").is_file() {
        return Err(eyre!("There is no meeting {id}"));
    }
    let (applied, _) = correct_later(
        &directory,
        fix,
        Box::new(super::evidence::installed_embedder),
    )?;
    super::export::refresh(&directory);
    Ok(applied)
}

/// `correct` in an explicit meeting folder, without the export refresh,
/// computing the cosine a line fix needs on this thread before returning.
pub(super) fn correct_in(directory: &Path, fix: Fix) -> Result<Applied> {
    let (applied, pending) = record_fix(directory, fix)?;
    if let Some(pending) = pending {
        enrich(
            directory,
            &pending,
            &mut super::evidence::installed_embedder,
        );
    }
    Ok(applied)
}

/// What embeds a corrected line's clean speech, made on the thread that
/// embeds (`evidence::installed_embedder`).
pub(super) type MakeEmbedder =
    Box<dyn FnMut() -> Option<Box<dyn super::evidence::LineEmbedder>> + Send>;

/// [`correct_in`] that saves the fix and returns at once, leaving the
/// cosine its lines lack to a thread of its own (returned), which stores it
/// and weighs the fix again with it ([`enrich`]).
pub(super) fn correct_later(
    directory: &Path,
    fix: Fix,
    mut embedder: MakeEmbedder,
) -> Result<(Applied, Option<std::thread::JoinHandle<()>>)> {
    let (applied, pending) = record_fix(directory, fix)?;
    let Some(pending) = pending else {
        return Ok((applied, None));
    };
    let directory = directory.to_path_buf();
    let enriching = std::thread::Builder::new()
        .name("meeting-speakers-line".into())
        .spawn(move || {
            crate::transcription::background_priority::deprioritize_background_thread();
            // One line embed at a time, however fast the person clicks: a
            // second fix waits for the first's embedder instead of loading
            // its own worker beside it (CE #3).
            let _slot = LINE_SLOT
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if enrich(&directory, &pending, &mut *embedder) {
                super::export::refresh(&directory);
            }
        })
        .map_err(|error| tracing::warn!(%error, "could not weigh a corrected line's voice"))
        .ok();
    Ok((applied, enriching))
}

/// Serializes [`correct_later`]'s line embeds.
static LINE_SLOT: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A line fix whose lines lack the cosine a vote needs: its lines, and
/// which correction it is (when it was made, and how many corrections
/// there were with it).
struct Pending {
    lines: Vec<LineRef>,
    id: u64,
    at_ms: u64,
}

impl Pending {
    fn matches(&self, correction: &Correction) -> bool {
        if self.id != 0 {
            correction.id == self.id
        } else {
            correction.at_ms == self.at_ms
        }
    }
}

/// Saves `fix`; for a line fix, also says which of its lines still need
/// their cosine (`evidence::wants_cosine`).
fn record_fix(directory: &Path, fix: Fix) -> Result<(Applied, Option<Pending>)> {
    let manifest = read_manifest(directory)?;
    if !final_transcript_exists(directory) {
        return Err(eyre!("Only a finished transcript has speakers to correct"));
    }
    let remember = match &fix {
        Fix::Rename {
            speaker,
            name,
            remember: true,
        } => Some((*speaker, name.clone())),
        _ => None,
    };
    let lines = fix_lines(directory, &fix);
    let at_ms = now_ms();
    let (applied, wanted, id) = store::update(directory, |file| {
        let entries: Vec<TranscriptEntry> = read_ndjson(&directory.join("transcript.ndjson"))?;
        let applied = apply(file, &entries, manifest.imported, fix, at_ms)?;
        let wanted =
            manifest.audio_removed_at_ms.is_none() && super::evidence::wants_cosine(file, &lines);
        let id = file.corrections.last().map_or(0, |c| c.id);
        Ok((applied, wanted, id))
    })?;
    if let Some((speaker, name)) = remember
        && let Err(error) = remember_speaker(directory, speaker, people::Who::Named(&name))
    {
        // The name stands for this meeting either way.
        tracing::warn!(%error, "could not remember a speaker's voice");
    }
    let pending = wanted.then_some(Pending { lines, id, at_ms });
    Ok((applied, pending))
}

/// The lines a line fix gives, as the transcript has them now.
fn fix_lines(directory: &Path, fix: &Fix) -> Vec<LineRef> {
    let (Fix::Assign { lines: keys, .. } | Fix::Split { lines: keys, .. }) = fix else {
        return Vec::new();
    };
    let Ok(entries) = read_ndjson::<TranscriptEntry>(&directory.join("transcript.ndjson")) else {
        return Vec::new();
    };
    entries
        .iter()
        .filter(|entry| keys.iter().any(|key| key.matches(entry)))
        .map(LineRef::of)
        .collect()
}

/// Computes the cosines `pending`'s lines lack (`evidence::lazy_cosines`,
/// from the meeting's audio while it is kept) and stores them while the
/// analysis they were computed against is current; when the fix is still
/// the latest correction and they change its vote, it is weighed again as
/// if they had been there when it was made (it may promote a voice now).
/// True when the speakers file changed.
fn enrich(
    directory: &Path,
    pending: &Pending,
    embedder: &mut dyn FnMut() -> Option<Box<dyn super::evidence::LineEmbedder>>,
) -> bool {
    let loaded = store::load(directory);
    let Some(file) = loaded.file() else {
        return false;
    };
    // Lines whose cosine another fix's thread stored first (a fix since
    // taken back, or a second fix of the same line) need no embedding, but
    // this fix still has to be weighed with it: nothing else will.
    let computed = if super::evidence::wants_cosine(file, &pending.lines) {
        super::evidence::lazy_cosines(directory, file, &pending.lines, embedder)
    } else {
        file.current
            .clone()
            .map(|against| (against, Vec::new()))
            .filter(|_| file.corrections.iter().any(|c| pending.matches(c)))
    };
    let Some((against, cosines)) = computed else {
        return false;
    };
    let Ok(manifest) = read_manifest(directory) else {
        return false;
    };
    if cosines.is_empty() && super::evidence::wants_cosine(file, &pending.lines) {
        return false;
    }
    let saved = store::update(directory, |file| {
        if file.current.as_deref() != Some(against.as_str()) {
            return Err(eyre!("the meeting was analysed again meanwhile"));
        }
        let entries: Vec<TranscriptEntry> = read_ndjson(&directory.join("transcript.ndjson"))?;
        super::evidence::store_cosines(file, &against, &cosines);
        weigh_again(file, &entries, manifest.imported, pending);
        Ok(())
    });
    if let Err(error) = &saved {
        tracing::debug!(%error, "left a corrected line's voice unweighed");
    }
    saved.is_ok()
}

/// Records `pending`'s correction again when its lines now vote otherwise
/// (found by when it was made, against the current analysis): it and every
/// correction made after it are worked out anew, in order, exactly as
/// [`apply`] would have with these cosines, so a later fix that contradicts
/// a promotion this one now makes still withdraws it (CE #3: a second
/// click while the cosine was being computed no longer drops the vote).
/// Left as it is when a later correction answers a question the replay
/// would ask again under a new id.
fn weigh_again(
    file: &mut SpeakerFile,
    entries: &[TranscriptEntry],
    imported: bool,
    pending: &Pending,
) {
    let Some(index) = file.corrections.iter().rposition(|correction| {
        pending.matches(correction)
            && correction.against == file.current
            && matches!(correction.op, Op::Assign { .. })
    }) else {
        return;
    };
    let Op::Assign { lines, votes, .. } = &file.corrections[index].op else {
        return;
    };
    if line_votes(file, lines) == *votes {
        return;
    }
    let tail = &file.corrections[index..];
    if tail
        .iter()
        .any(|correction| correction.against != file.current)
    {
        return;
    }
    let raised: Vec<u64> = tail
        .iter()
        .flat_map(|correction| correction.raised.iter().copied())
        .collect();
    let answers_raised = tail[1..].iter().any(|correction| match &correction.op {
        Op::Answer { question, .. } => raised.contains(question),
        Op::Resolve { questions } => questions.iter().any(|q| raised.contains(q)),
        Op::Settle { .. } => true,
        _ => false,
    });
    if answers_raised {
        return;
    }
    let replay: Vec<Correction> = file.corrections.drain(index..).collect();
    file.questions.retain(|q| !raised.contains(&q.id));
    for mut correction in replay {
        if let Op::Assign { votes, promote, .. } = &mut correction.op {
            votes.clear();
            *promote = None;
        }
        let mut shown = entries.to_vec();
        let voices = project(&Loaded::Ready(file.clone()), &mut shown, imported);
        if let Op::Merge {
            from,
            into,
            answers,
        } = &mut correction.op
        {
            // The questions it settled may be new ones now.
            *answers = merge_answers(&voices, *from, *into);
        }
        record_with_id(
            file,
            entries,
            &shown,
            &voices,
            imported,
            correction.op,
            correction.at_ms,
            Some(correction.id),
        );
    }
}

/// The open questions a merge of `from` into `into` settles: one asking
/// whether one of them is the other. Worked out against `voices` as they
/// are when the merge is made, and again when a replay remakes it
/// ([`weigh_again`]), whose questions may have new ids.
fn merge_answers(voices: &Voices, from: u32, into: u32) -> Vec<u64> {
    let (from_root, into_root) = (voices.root_of(from), voices.root_of(into));
    voices
        .review
        .iter()
        .filter(|item| {
            item.candidate.as_ref().is_some_and(|(candidate, _)| {
                let pair = (voices.root_of(*candidate), item.speaker);
                pair == (from_root, into_root) || pair == (into_root, from_root)
            })
        })
        .map(|item| item.question)
        .collect()
}

/// Teaches the voice of `speaker`, which the user just confirmed as
/// `who`, to that remembered person (once per meeting), and records it in
/// the meeting. Returns the person's id.
pub(super) fn remember_speaker(
    directory: &Path,
    speaker: u32,
    who: people::Who<'_>,
) -> Result<String> {
    let loaded = store::load(directory);
    let file = loaded
        .file()
        .ok_or_else(|| eyre!("This meeting's speakers can't be read"))?;
    let learned = people::learned_of(file, speaker)
        .ok_or_else(|| eyre!("This speaker has no voice embedding to remember"))?;
    let store = people::People::here()?;
    let known = match who {
        people::Who::Person(id) => Some(id.to_string()),
        people::Who::Named(name) => store.find_named(name, &learned.model),
    };
    if let Some(id) = &known
        && people::already_learned(file, speaker, id)
    {
        keep_clip(&store, id, directory, file, speaker);
        return Ok(id.clone());
    }
    let id = store.learn(who, &learned, now_ms())?;
    keep_clip(&store, &id, directory, file, speaker);
    let root = super::projection::Replay::of(file).root(speaker);
    store::update_quietly(directory, |file| {
        people::link(file, root, &id, store::Verdict::Confirmed);
        Ok(())
    })?;
    Ok(id)
}

/// Saves the confirmed person's voice clip from this meeting when they have
/// none yet; a meeting whose audio is gone simply keeps none.
fn keep_clip(
    store: &people::People,
    id: &str,
    directory: &Path,
    file: &store::SpeakerFile,
    speaker: u32,
) {
    if let Err(error) = store.keep_clip(id, directory, file, speaker) {
        tracing::debug!(%error, "no voice clip kept for a remembered person");
    }
}

/// Applies `fix` to `file`, as the meeting shows it over `entries`: checks
/// it against what the meeting shows now, records what the person vouched
/// for, and appends it to the corrections (Undo pops the latest).
pub(super) fn apply(
    file: &mut SpeakerFile,
    entries: &[TranscriptEntry],
    imported: bool,
    fix: Fix,
    at_ms: u64,
) -> Result<Applied> {
    let mut shown = entries.to_vec();
    let voices = project(&Loaded::Ready(file.clone()), &mut shown, imported);
    let (message, created) = match fix {
        Fix::Undo => {
            let undone = file
                .corrections
                .pop()
                .ok_or_else(|| eyre!("There is nothing to undo"))?;
            // What it asked goes with it (ids are never handed out again).
            file.questions.retain(|q| !undone.raised.contains(&q.id));
            (format!("Undid {}", describe(&undone.op, &voices)), None)
        }
        fix => {
            let (op, created) = op_for(fix, file.next_speaker, &voices, &shown)?;
            if let Some(created) = created {
                file.next_speaker = file.next_speaker.max(created + 1);
            }
            let message = record(file, entries, &shown, &voices, imported, op, at_ms);
            (message, created)
        }
    };
    Ok(Applied {
        message,
        created,
        revision: file.revision + 1,
    })
}

/// Records `op` as the latest correction of `file` (as the meeting shows it
/// now: `shown`, `voices`): what the person vouched for, its lines' votes
/// and promotion, and the questions it raises. Returns what it did.
fn record(
    file: &mut SpeakerFile,
    entries: &[TranscriptEntry],
    shown: &[TranscriptEntry],
    voices: &Voices,
    imported: bool,
    op: Op,
    at_ms: u64,
) -> String {
    record_with_id(file, entries, shown, voices, imported, op, at_ms, None)
}

#[allow(clippy::too_many_arguments)]
fn record_with_id(
    file: &mut SpeakerFile,
    entries: &[TranscriptEntry],
    shown: &[TranscriptEntry],
    voices: &Voices,
    imported: bool,
    mut op: Op,
    at_ms: u64,
    preserve_id: Option<u64>,
) -> String {
    if let Op::Assign { lines, votes, .. } = &mut op {
        *votes = line_votes(file, lines);
    }
    let mut asks = Vec::new();
    if let Some(rest) = scope_answer(file, &mut op) {
        asks.push(rest);
    }
    let mut heard = vouches(file, shown, &op, voices);
    if let Some(vouch) = presented(file, entries, &op) {
        heard.push(vouch);
    }
    if let Some((promotion, vouch)) = promotion(file, shown, &op, voices) {
        if let Op::Assign { promote, .. } = &mut op {
            *promote = Some(promotion);
        }
        heard.push(vouch);
    }
    let id = preserve_id.filter(|&id| id != 0).unwrap_or_else(|| {
        file.corrections
            .iter()
            .map(|c| c.id)
            .max()
            .unwrap_or(0)
            .max(file.revision)
            + 1
    });
    let mut correction = Correction {
        id,
        at_ms,
        op,
        heard,
        against: file.current.clone(),
        raised: Vec::new(),
    };
    let mut preview = file.clone();
    preview.corrections.push(correction.clone());
    // A promotion it contradicts names nobody now: that voice is
    // asked about.
    let after = super::projection::promotions(&preview);
    for (index, (speaker, voice)) in super::projection::promotions(file) {
        if !after.contains_key(&index) {
            let (voice, speech) = promoted_voice(&preview, index, voice);
            asks.push((speaker, speech, Some(voice)));
        }
    }
    // What it leaves unconfirmed is asked about, as part of it.
    for (speaker, stretches, voice) in asks {
        let Some(mut question) = identity::ask_about(&preview, speaker, stretches, voice) else {
            continue;
        };
        question.id = preview.next_question.max(1);
        preview.next_question = question.id + 1;
        correction.raised.push(question.id);
        preview.questions.push(question);
    }
    if let Some(last) = preview.corrections.last_mut() {
        last.raised = correction.raised.clone();
    }
    file.questions = preview.questions.clone();
    file.next_question = preview.next_question;
    let mut after = entries.to_vec();
    let named = project(&Loaded::Ready(preview), &mut after, imported);
    let message = describe(&correction.op, &named);
    file.corrections.push(correction);
    message
}

/// A yes covers what the question presented: its stretches, as the
/// generation that raised it heard them ([`presented`]; never the voice's
/// other lines as shown now). The voice the latest analysis has for it also
/// joins the person ("same person") only when all it holds (its speech, and
/// what was confirmed as it or given it) lies in those stretches or in what
/// the person already confirmed as theirs or was given. Otherwise no
/// candidate joins them, and the rest of that voice's speech is returned, as
/// (speaker, speech, voice), to be asked about again.
fn scope_answer(
    file: &SpeakerFile,
    op: &mut Op,
) -> Option<(u32, Vec<store::Stretch>, Option<u32>)> {
    let Op::Answer {
        question,
        yes: true,
        candidate,
    } = op
    else {
        return None;
    };
    let voice = (*candidate)?;
    let asked = file.questions.iter().find(|q| q.id == *question)?;
    let analysis = file.analysis.as_ref()?;
    let replay = super::projection::Replay::of(file);
    let mut evidence = replay.evidence_by_root();
    let held_by = |evidence: &mut std::collections::BTreeMap<u32, Vec<store::Stretch>>, id: u32| {
        let mut held = evidence.remove(&id).unwrap_or_default();
        held.extend(
            replay
                .assigned
                .iter()
                .filter(|(_, to)| replay.root(**to) == id)
                .map(|(line, _)| identity::line_stretch(line)),
        );
        held
    };
    let person = replay.root(asked.speaker);
    let mut presented = asked.stretches.clone();
    presented.extend(held_by(&mut evidence, person));
    let speech: Vec<store::Stretch> = analysis
        .spans
        .iter()
        .filter(|span| replay.root(span.speaker) == voice)
        .map(store::StoredSpan::stretch)
        .collect();
    let mut holds = speech.clone();
    holds.extend(held_by(&mut evidence, voice));
    if identity::subtract(&holds, &presented).is_empty() {
        return None;
    }
    *candidate = None;
    Some((
        asked.speaker,
        identity::subtract(&speech, &presented),
        Some(voice),
    ))
}

/// What a yes vouches for the person: the question's own stretches inside
/// the transcript's lines, line by line where they hold at least
/// [`identity::TOUCH_MS`] of it (less is a span edge reaching over silence
/// into a line, not speech the person heard there; never span edges between
/// lines). Kept even when empty, so the answer says it was bound to them.
fn presented(file: &SpeakerFile, entries: &[TranscriptEntry], op: &Op) -> Option<Vouch> {
    let Op::Answer {
        question,
        yes: true,
        ..
    } = op
    else {
        return None;
    };
    let asked = file.questions.iter().find(|q| q.id == *question)?;
    let mut stretches = Vec::new();
    for entry in entries {
        let here = identity::intersect(&asked.stretches, &[identity::entry_stretch(entry)]);
        if identity::total(&here) >= identity::TOUCH_MS {
            stretches.extend(here);
        }
    }
    Some(Vouch {
        speaker: asked.speaker,
        stretches: identity::coalesce(stretches),
        voiceprint: None,
    })
}

/// The speech `op` vouches for: naming, merging, marking, or giving lines to
/// a speaker vouches for the voice shown as that speaker now. (A yes to a
/// question vouches for what the question presented: [`presented`].)
fn vouches(file: &SpeakerFile, shown: &[TranscriptEntry], op: &Op, voices: &Voices) -> Vec<Vouch> {
    let speakers: Vec<u32> = match op {
        Op::Name { speaker, name } if !name.is_empty() => vec![*speaker],
        Op::Merge { from, into, .. } => vec![*from, *into],
        Op::Me {
            speaker: Some(speaker),
        } => vec![*speaker],
        Op::Assign {
            speaker,
            created: false,
            ..
        } if voices.knows(*speaker) => vec![*speaker],
        _ => Vec::new(),
    };
    // A line fix re-vouches what is shown under its speaker, except what
    // only a promotion shows there: that holds only while the promotion does.
    let promoted = match op {
        Op::Assign { .. } => super::projection::promoted_only(file),
        _ => Default::default(),
    };
    speakers
        .into_iter()
        .map(|speaker| {
            let mut vouch = identity::vouch(file, Some((shown, voices)), speaker);
            if let Some(only) = promoted.get(&voices.root_of(speaker)) {
                vouch.stretches = identity::subtract(&vouch.stretches, only);
            }
            vouch
        })
        .filter(|vouch| !vouch.stretches.is_empty())
        .collect()
}

/// The voice each of `lines` votes for now (the naming rules' V1-V3 on the
/// current analysis), or nothing when none votes.
fn line_votes(file: &SpeakerFile, lines: &[LineRef]) -> Vec<Option<u32>> {
    let votes: Vec<Option<u32>> = lines
        .iter()
        .map(|line| {
            let analysis = file.analysis.as_ref()?;
            let found = analysis
                .lines
                .iter()
                .find(|analyzed| analyzed.line == *line)?;
            super::naming::line_vote(found)
        })
        .collect();
    if votes.iter().all(Option::is_none) {
        Vec::new()
    } else {
        votes
    }
}

/// The voice correction `index` promoted, as the current analysis has it
/// (the same id in the generation it was made against, else the voice that
/// holds what it vouched for), and that voice's speech (else what it
/// vouched for).
fn promoted_voice(file: &SpeakerFile, index: usize, voice: u32) -> (u32, Vec<store::Stretch>) {
    let correction = &file.corrections[index];
    let vouched = correction
        .heard
        .last()
        .map(|vouch| vouch.stretches.clone())
        .unwrap_or_default();
    let same = matches!(&correction.op, Op::Assign { promote: Some(promotion), .. }
        if promotion.generation == file.current);
    let now = if same {
        Some(voice)
    } else {
        file.analysis
            .as_ref()
            .and_then(|analysis| identity::holder(&vouched, &analysis.spans))
    };
    let speech: Vec<store::Stretch> = now
        .map(|now| {
            file.analysis
                .iter()
                .flat_map(|analysis| &analysis.spans)
                .filter(|span| span.speaker == now)
                .map(store::StoredSpan::stretch)
                .collect()
        })
        .unwrap_or_default();
    if speech.is_empty() {
        (now.unwrap_or(voice), vouched)
    } else {
        (now.unwrap_or(voice), speech)
    }
}

/// The naming rules' two agreeing line fixes (`naming`): when this line fix
/// and earlier ones of the same person each vote for one voice of the
/// current analysis (one person speaking, at least a second of clean
/// speech, sounding like that voice), and nobody else's fixes vote for it,
/// that voice, as shown now, is vouched for as theirs, recorded with the
/// fixes that agreed. Undoing this fix takes back only that.
fn promotion(
    file: &SpeakerFile,
    shown: &[TranscriptEntry],
    op: &Op,
    voices: &Voices,
) -> Option<(super::store::Promotion, Vouch)> {
    use super::naming::{Evidence, Fact, FactKind, name_voices};
    let Op::Assign { lines, speaker, .. } = op else {
        return None;
    };
    let analysis = file.analysis.as_ref()?;
    let person = voices.root_of(*speaker);
    let evidence_of = |line: &LineRef| -> Option<Evidence> {
        super::naming::line_evidence(
            analysis
                .lines
                .iter()
                .find(|analyzed| analyzed.line == *line)?,
        )
    };
    // Every line fact in effect (the person's earlier ones and everyone
    // else's, for conflicts), and this one's lines.
    let mut facts: Vec<(Fact<u32>, LineRef)> = Vec::new();
    let replay = super::projection::Replay::of(file);
    let given = replay
        .assigned
        .iter()
        .map(|(line, to)| (line.clone(), replay.root(*to)))
        .chain(lines.iter().map(|line| (line.clone(), person)));
    for (line, to) in given {
        facts.retain(|(_, other)| *other != line);
        facts.push((
            Fact {
                kind: FactKind::Line,
                start: line.start_ms as f32 / 1000.0,
                end: line.end_ms as f32 / 1000.0,
                person: to,
            },
            line,
        ));
    }
    let mut kept = Vec::new();
    let mut evidence = Vec::new();
    for (fact, line) in &facts {
        if let Some(found) = evidence_of(line) {
            kept.push((fact.clone(), line.clone()));
            evidence.push(found);
        }
    }
    let only: Vec<Fact<u32>> = kept.iter().map(|(fact, _)| fact.clone()).collect();
    let named = name_voices(&only, &evidence);
    let (&voice, _) = named
        .names
        .iter()
        .find(|(voice, named)| **named == person && voices.root_of(**voice) != person)?;
    let agreeing: Vec<LineRef> = kept
        .iter()
        .zip(&named.votes)
        .filter(|((fact, _), (vote, _))| fact.person == person && *vote == Some(voice))
        .map(|((_, line), _)| line.clone())
        .collect();
    let stretches = identity::vouch(file, Some((shown, voices)), voice).stretches;
    if stretches.is_empty() {
        return None;
    }
    Some((
        super::store::Promotion {
            generation: file.current.clone(),
            voice,
            lines: agreeing,
        },
        Vouch {
            speaker: *speaker,
            stretches,
            voiceprint: None,
        },
    ))
}

fn op_for(
    fix: Fix,
    next: u32,
    voices: &Voices,
    entries: &[TranscriptEntry],
) -> Result<(Op, Option<u32>)> {
    // A speaker the meeting knows, with or without lines now (one a rerun
    // asks about may have none).
    let known = |id: u32| {
        if voices.knows(id) {
            Ok(())
        } else {
            Err(eyre!("This meeting has no speaker {id}"))
        }
    };
    let speaker = |id: u32| {
        voices
            .speaker(id)
            .filter(|row| row.lines > 0)
            .ok_or_else(|| eyre!("This meeting has no speaker {id} with lines"))
    };
    Ok(match fix {
        Fix::Rename {
            speaker: id, name, ..
        } => {
            known(id)?;
            let name = clean_name(&name)?;
            if name.is_empty() {
                return Err(eyre!("Type a name, or clear it instead"));
            }
            (Op::Name { speaker: id, name }, None)
        }
        Fix::ClearName { speaker: id } => {
            known(id)?;
            // A speaker may read as a remembered person (put on after this
            // projection); clearing it keeps that person off it.
            if !matches!(voices.label_for(id), Label::Named(_))
                && super::people::everyone().is_empty()
            {
                return Err(eyre!("Speaker {id} has no name to clear"));
            }
            (
                Op::Name {
                    speaker: id,
                    name: String::new(),
                },
                None,
            )
        }
        Fix::Assign { lines, to } => {
            let (lines, words) = lines_of(&lines, entries)?;
            match to {
                Target::Speaker(id) => {
                    known(id)?;
                    (
                        Op::Assign {
                            lines,
                            speaker: id,
                            created: false,
                            words,
                            promote: None,
                            votes: Vec::new(),
                        },
                        None,
                    )
                }
                Target::New => (
                    Op::Assign {
                        lines,
                        speaker: next,
                        created: true,
                        words,
                        promote: None,
                        votes: Vec::new(),
                    },
                    Some(next),
                ),
            }
        }
        Fix::Merge { from, into } => {
            known(from)?;
            known(into)?;
            if from == into {
                return Err(eyre!("A speaker is already the same person as itself"));
            }
            let (from_root, into_root) = (voices.root_of(from), voices.root_of(into));
            if from_root == into_root {
                return Err(eyre!(
                    "{} is already the same person as {}",
                    voices.label_for(from),
                    voices.label_for(into)
                ));
            }
            let answers = merge_answers(voices, from, into);
            (
                Op::Merge {
                    from,
                    into,
                    answers,
                },
                None,
            )
        }
        Fix::Split { speaker: id, lines } => {
            speaker(id)?;
            let chosen: Vec<&TranscriptEntry> = entries
                .iter()
                .filter(|entry| lines.iter().any(|key| key.matches(entry)))
                .collect();
            if chosen.len() != lines.len() || chosen.is_empty() {
                return Err(eyre!("Choose lines that are in the transcript"));
            }
            if chosen
                .iter()
                .any(|entry| entry.voice != Some(Voice::Speaker(id)))
            {
                return Err(eyre!("Split only lines that speaker {id} said"));
            }
            let all = entries
                .iter()
                .filter(|entry| entry.voice == Some(Voice::Speaker(id)))
                .count();
            if all == chosen.len() {
                return Err(eyre!(
                    "Keep at least one line with speaker {id}, or rename it"
                ));
            }
            (
                Op::Assign {
                    lines: chosen.iter().map(|entry| LineRef::of(entry)).collect(),
                    words: chosen.iter().map(|entry| entry.text.clone()).collect(),
                    speaker: next,
                    created: true,
                    promote: None,
                    votes: Vec::new(),
                },
                Some(next),
            )
        }
        Fix::Me { speaker: Some(id) } => {
            known(id)?;
            (Op::Me { speaker: Some(id) }, None)
        }
        Fix::Me { speaker: None } => (Op::Me { speaker: None }, None),
        Fix::Answer { question, yes } => {
            let item = voices
                .review
                .iter()
                .find(|item| item.question == question)
                .ok_or_else(|| eyre!("Nothing is asking question {question} now"))?;
            (
                Op::Answer {
                    question,
                    yes,
                    candidate: item
                        .candidate
                        .as_ref()
                        .filter(|_| yes)
                        .map(|(candidate, _)| *candidate),
                },
                None,
            )
        }
        Fix::Settle { line, lines } => {
            let orphan = voices
                .orphans
                .iter()
                .find(|orphan| orphan.line == line)
                .ok_or_else(|| eyre!("That line is not waiting to be settled"))?;
            let (lines, words) = if lines.is_empty() {
                (Vec::new(), Vec::new())
            } else {
                lines_of(&lines, entries)?
            };
            (
                Op::Settle {
                    line,
                    lines,
                    speaker: orphan.speaker,
                    words,
                },
                None,
            )
        }
        Fix::Resolve { questions } => {
            if questions.is_empty() {
                return Err(eyre!("There are no questions to close"));
            }
            let open: std::collections::BTreeSet<u64> =
                voices.review.iter().map(|item| item.question).collect();
            if let Some(gone) = questions.iter().find(|id| !open.contains(id)) {
                return Err(eyre!(
                    "Question {gone} is no longer open; look at the questions again"
                ));
            }
            let mut questions = questions;
            questions.sort_unstable();
            questions.dedup();
            (Op::Resolve { questions }, None)
        }
        Fix::Undo => unreachable!("handled by the caller"),
    })
}

/// The chosen lines, by exact line, with their words.
fn lines_of(
    keys: &[TranscriptEntryKey],
    entries: &[TranscriptEntry],
) -> Result<(Vec<LineRef>, Vec<String>)> {
    if keys.is_empty() {
        return Err(eyre!("Choose at least one line"));
    }
    let mut lines = Vec::new();
    let mut words = Vec::new();
    for key in keys {
        let entry = entries
            .iter()
            .find(|entry| key.matches(entry))
            .ok_or_else(|| eyre!("That line is no longer in the transcript"))?;
        if lines.contains(&LineRef::of(entry)) {
            continue;
        }
        lines.push(LineRef::of(entry));
        words.push(entry.text.clone());
    }
    Ok((lines, words))
}

/// A name on one line, with runs of whitespace (newlines included) folded
/// to single spaces and control characters dropped.
fn clean_name(name: &str) -> Result<String> {
    let name = name
        .chars()
        .map(|character| {
            if character.is_control() {
                ' '
            } else {
                character
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if name.chars().count() > NAME_CHARS {
        return Err(eyre!("Keep names to {NAME_CHARS} characters"));
    }
    Ok(name)
}

/// What a correction did, in the labels the user reads (ids skip; labels
/// don't), with the id for `hex meetings speakers` in brackets.
fn describe(op: &Op, voices: &Voices) -> String {
    let who = |id: &u32| format!("{} [{id}]", voices.label_for(*id));
    match op {
        Op::Name { speaker, name } if name.is_empty() => {
            format!("cleared the name of {}", who(speaker))
        }
        Op::Name { speaker, name } => format!("named [{speaker}] {name}"),
        Op::Assign {
            lines,
            speaker,
            created: true,
            ..
        } => format!(
            "moved {} to a new speaker, {}",
            count(lines.len()),
            who(speaker)
        ),
        Op::Assign { lines, speaker, .. } => {
            format!("gave {} to {}", count(lines.len()), who(speaker))
        }
        Op::Merge { from, into, .. } => {
            format!("made [{from}] the same person as {}", who(into))
        }
        Op::Me { speaker: Some(id) } => format!("marked {} as you", who(id)),
        Op::Me { speaker: None } => "said nobody here is you".into(),
        Op::Answer { yes: true, .. } => "answered: that voice is them".into(),
        Op::Answer { yes: false, .. } => "kept them apart".into(),
        Op::Settle { lines, speaker, .. } if lines.is_empty() => {
            format!("let go of a line given to {}", who(speaker))
        }
        Op::Settle { lines, speaker, .. } => {
            format!("gave {} to {} again", count(lines.len()), who(speaker))
        }
        Op::Resolve { questions } => format!(
            "kept what you confirmed and closed {}",
            if questions.len() == 1 {
                "1 question".to_string()
            } else {
                format!("{} questions", questions.len())
            }
        ),
    }
}

fn count(lines: usize) -> String {
    if lines == 1 {
        "1 line".into()
    } else {
        format!("{lines} lines")
    }
}
