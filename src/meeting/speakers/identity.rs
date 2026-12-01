//! Who a meeting's speakers are, as the person confirmed it, and how a new
//! run's voices are matched to them ([`reconcile`]), on the audio timeline,
//! whatever the transcript's lines are.
//!
//! A run only proposes voices. What the person did is the authority:
//!
//! - Naming a speaker, saying two are the same person, marking one as
//!   themselves, giving a speaker they see a line, or a "yes" to a question
//!   *vouches* for the speech they saw under it then: stretches of a
//!   track's audio, stored in the correction itself
//!   ([`super::store::Vouch`]), so they outlive every later run, including
//!   one that hears nothing. A "no" takes that voice's stretches away again.
//! - A line the person gave a speaker is a fact about exactly that line.
//!
//! Every reader shows a confirmed person exactly where their confirmed
//! speech is (`projection`), so no run, line split, join or move ever
//! changes what was confirmed. A line that holds several people's confirmed
//! speech, or confirmed speech beside speech nobody confirmed, shows all of
//! them until the person gives it to one. A run's voices are intersected
//! with the confirmed speech: what they disagree on becomes a question about
//! exactly that audio, kept until answered; nothing is decided by majority,
//! by a line's share, by similarity, or by a voice's number in another run.
//!
//! The embedding of a voice, when an engine gives one, is stored with the
//! analysis; when a confirmed speaker's vouched voice and a new voice carry
//! embeddings from the same model, a clear dissimilarity only adds a
//! question ([`DIFFERENT_VOICE`]). It never names or binds anyone.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::super::{MeetingSource, TranscriptEntry};
use super::projection::Replay;
use super::store::{
    Analysis, Decision, LineRef, PersonLink, Question, QuestionKind, SpeakerFile, StoredSpan,
    Stretch, VoiceRef, Voiceprint, Vouch,
};

/// A new voice is an unconfirmed old one's when they share at least this
/// share of the longer one's speech.
const SAME_VOICE: f32 = 0.5;
/// Gaps shorter than this are closed when a question's voice is stored.
const COMPACT_GAP_MS: u64 = 250;
/// At most this many stretches are stored per question.
const QUESTION_STRETCHES: usize = 200;
/// Two questions about one speaker are about the same voice when each
/// holds at least this share of the other's speech.
const SAME_QUESTION: f32 = 0.5;
/// A voice is about a confirmed person when at least this much of its
/// speech lies in their confirmed speech: less is where one voice's span
/// edge reaches into the neighbouring line (boundary jitter, ~0.1-0.5 s),
/// not a sign the voice is them. What is shown never depends on it: a
/// person's confirmed speech is shown as theirs however little of it a
/// voice holds; this only decides whether a voice is asked about.
pub(super) const TOUCH_MS: u64 = 1_000;
/// Cosine similarity below which two voices' embeddings (same model) are
/// taken as different people: the run is asked about, never bound.
pub(super) const DIFFERENT_VOICE: f32 = 0.3;

fn source_key(source: MeetingSource) -> u8 {
    match source {
        MeetingSource::System => 0,
        MeetingSource::Microphone => 1,
    }
}

fn sort(stretches: &mut [Stretch]) {
    stretches.sort_by_key(|stretch| (source_key(stretch.source), stretch.start_ms, stretch.end_ms));
}

/// Stretches merged where they touch or overlap, per track, sorted.
pub(super) fn coalesce(stretches: Vec<Stretch>) -> Vec<Stretch> {
    join(stretches, 0)
}

fn join(mut stretches: Vec<Stretch>, gap: u64) -> Vec<Stretch> {
    stretches.retain(|stretch| stretch.end_ms > stretch.start_ms);
    sort(&mut stretches);
    let mut joined: Vec<Stretch> = Vec::with_capacity(stretches.len());
    for stretch in stretches {
        match joined.last_mut() {
            Some(last)
                if last.source == stretch.source && stretch.start_ms <= last.end_ms + gap =>
            {
                last.end_ms = last.end_ms.max(stretch.end_ms);
            }
            _ => joined.push(stretch),
        }
    }
    joined
}

pub(super) fn union(a: &[Stretch], b: &[Stretch]) -> Vec<Stretch> {
    coalesce(a.iter().chain(b).copied().collect())
}

/// `a` without any time `b` covers.
pub(super) fn subtract(a: &[Stretch], b: &[Stretch]) -> Vec<Stretch> {
    let b = coalesce(b.to_vec());
    let mut left = Vec::new();
    for piece in coalesce(a.to_vec()) {
        let mut start = piece.start_ms;
        for cut in b.iter().filter(|cut| cut.source == piece.source) {
            if cut.end_ms <= start || cut.start_ms >= piece.end_ms {
                continue;
            }
            if cut.start_ms > start {
                left.push(Stretch {
                    source: piece.source,
                    start_ms: start,
                    end_ms: cut.start_ms,
                });
            }
            start = start.max(cut.end_ms);
        }
        if start < piece.end_ms {
            left.push(Stretch {
                source: piece.source,
                start_ms: start,
                end_ms: piece.end_ms,
            });
        }
    }
    left
}

/// Milliseconds `a` and `b` share (each coalesced first).
pub(super) fn shared(a: &[Stretch], b: &[Stretch]) -> u64 {
    let (a, b) = (coalesce(a.to_vec()), coalesce(b.to_vec()));
    let mut total = 0;
    for x in &a {
        for y in b.iter().filter(|y| y.source == x.source) {
            total += x
                .end_ms
                .min(y.end_ms)
                .saturating_sub(x.start_ms.max(y.start_ms));
        }
    }
    total
}

pub(super) fn total(stretches: &[Stretch]) -> u64 {
    coalesce(stretches.to_vec()).iter().map(Stretch::ms).sum()
}

/// The speaker of `spans` that holds at least half of `stretches`.
pub(super) fn holder(stretches: &[Stretch], spans: &[StoredSpan]) -> Option<u32> {
    let mut by: BTreeMap<u32, Vec<Stretch>> = BTreeMap::new();
    for span in spans {
        by.entry(span.speaker).or_default().push(span.stretch());
    }
    let whole = total(stretches);
    by.into_iter()
        .map(|(id, held)| (shared(stretches, &held), id))
        .filter(|(held, _)| whole > 0 && *held * 2 >= whole)
        .max_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)))
        .map(|(_, id)| id)
}

/// What the person vouches for when they act on `speaker` now: the speech
/// of the voices shown as that person in the current analysis, without the
/// lines they gave someone else, and (with `shown`, the transcript as the
/// person sees it) without any line shown as someone or something else:
/// only what they saw under that speaker.
pub(super) fn vouch(
    file: &SpeakerFile,
    shown: Option<(&[super::super::TranscriptEntry], &super::projection::Voices)>,
    speaker: u32,
) -> Vouch {
    let replay = Replay::of(file);
    let root = replay.root(speaker);
    let Some(analysis) = &file.analysis else {
        return Vouch {
            speaker,
            stretches: Vec::new(),
            voiceprint: None,
        };
    };
    // What the person saw under that speaker: the lines shown as them (with
    // `shown`), or, for a file from before Hex recorded that, the lines the
    // run gave their voices. Never the run's spans between lines: speech
    // nobody saw is not vouched for (and span edges are only as good as the
    // engine's boundaries).
    // In a line of several speakers that names this one, what the person
    // saw as theirs is their own voice's speech there (never the other
    // speakers' part of the line).
    let own: Vec<Stretch> = match shown {
        Some((shown, voices)) => {
            let mine: Vec<Stretch> = analysis
                .spans
                .iter()
                .filter(|span| replay.root(span.speaker) == root)
                .map(StoredSpan::stretch)
                .collect();
            let mut own = Vec::new();
            for entry in shown {
                let line = line_stretch(&LineRef::of(entry));
                match entry.voice {
                    Some(super::projection::Voice::Speaker(id)) if id == root => own.push(line),
                    Some(super::projection::Voice::Multiple)
                        if voices
                            .attribution(entry)
                            .is_some_and(|found| found.candidates.contains(&root)) =>
                    {
                        own.extend(intersect(&mine, &[line]));
                    }
                    _ => {}
                }
            }
            own
        }
        None => analysis
            .lines
            .iter()
            .filter_map(|line| match line.decision {
                Decision::Speaker { speaker } if replay.root(speaker) == root => {
                    Some(line_stretch(&line.line))
                }
                _ => None,
            })
            .collect(),
    };
    let mut elsewhere: Vec<Stretch> = replay
        .assigned
        .iter()
        .filter(|(_, given)| replay.root(**given) != root)
        .map(|(line, _)| line_stretch(line))
        .collect();
    // Speech already confirmed as someone else's stays theirs: a new vouch
    // never claims it.
    elsewhere.extend(
        replay
            .evidence_by_root()
            .into_iter()
            .filter(|(other, _)| *other != root && replay.confirmed(*other))
            .flat_map(|(_, held)| held),
    );
    if let Some((shown, _)) = shown {
        // Lines shown as someone or something else, except where they
        // overlap a line shown as this speaker: transcript lines of one
        // track can overlap (found on real audio: IS1009c, two Parakeet lines
        // sharing 80 ms), and the shared time is theirs too.
        let others: Vec<Stretch> = shown
            .iter()
            .filter(|entry| entry.voice != Some(super::projection::Voice::Speaker(root)))
            .map(|entry| line_stretch(&LineRef::of(entry)))
            .collect();
        elsewhere.extend(subtract(&others, &own));
    }
    // The voice's embedding, when it is one voice with one.
    let voices: Vec<&super::store::ModelSpeaker> = analysis
        .speakers
        .iter()
        .filter(|voice| replay.root(voice.id) == root)
        .collect();
    let voiceprint = match (voices.as_slice(), &analysis.embedding_model) {
        ([voice], Some(model)) => voice.embedding.clone().map(|embedding| Voiceprint {
            model: model.clone(),
            embedding,
        }),
        _ => None,
    };
    Vouch {
        speaker,
        stretches: subtract(&own, &elsewhere),
        voiceprint,
    }
}

pub(super) fn line_stretch(line: &LineRef) -> Stretch {
    Stretch {
        source: line.source,
        start_ms: line.start_ms,
        end_ms: line.end_ms.max(line.start_ms + 1),
    }
}

/// A run reconciled with the meeting: its analysis in meeting ids, the next
/// free id (never lower than before), and the questions it raised.
pub(super) struct Reconciled {
    pub analysis: Analysis,
    pub next_speaker: u32,
    pub questions: Vec<Question>,
    pub next_question: u64,
}

/// Reconciles a new run's voices (numbered from 1, see
/// [`super::assign::attribute_lines`]) with the meeting on the audio
/// timeline, whatever the transcript's lines are.
///
/// What the person confirmed is stretches of audio vouched for a person
/// (plus exact lines they gave someone). The run proposes voices over
/// stretches. The two are intersected:
///
/// - A voice whose speech lies only in one person's confirmed speech (and
///   lines given them) takes that person's id; nothing is asked.
/// - A voice that holds speech of a confirmed person and also speech of
///   another confirmed person, or speech inside transcript lines nobody
///   confirmed, raises a question about that person for exactly that voice
///   ("is this voice Alice?"). What was confirmed keeps showing meanwhile
///   (the projection reads the evidence, not the run).
/// - Confirmed speech inside a line the run heard no voice in, or could not
///   decide (unclear, overlapping, silent), raises one question per person
///   about exactly those stretches; it keeps showing the person meanwhile.
/// - Unconfirmed voices follow the previous analysis by shared time.
///
/// A voice embedding never binds anyone: a confirmed voiceprint that
/// clearly differs from the run's voice (same model) only adds a question.
pub(super) fn reconcile(
    file: &SpeakerFile,
    mut analysis: Analysis,
    entries: &[TranscriptEntry],
    generation: Option<&str>,
) -> Reconciled {
    // The run's voices by the engine's own numbers, for each question's
    // provenance.
    let engine_voice: BTreeMap<u32, VoiceRef> = analysis
        .speakers
        .iter()
        .filter_map(|speaker| {
            Some((
                speaker.id,
                VoiceRef {
                    source: speaker.source,
                    voice: speaker.engine_voice?,
                },
            ))
        })
        .collect();
    let replay = Replay::of(file);
    let root = |id: u32| replay.root(id);
    let next = file.next_speaker.max(1);
    let old = file.analysis.as_ref();

    // Each confirmed person's evidence on the timeline: what they vouched
    // for (minus every no). Lines given someone are facts about those lines
    // (they count as covered speech, never as evidence about a voice: one
    // line names only itself).
    let current: HashSet<LineRef> = entries.iter().map(LineRef::of).collect();
    let authority: BTreeMap<u32, Vec<Stretch>> = replay
        .evidence_by_root()
        .into_iter()
        .filter(|(id, _)| replay.confirmed(*id))
        .collect();
    let given: Vec<Stretch> = replay
        .assigned
        .keys()
        .filter(|line| current.contains(*line))
        .map(line_stretch)
        .collect();
    let covered: Vec<Stretch> =
        coalesce(authority.values().flatten().copied().chain(given).collect());

    let new_spans = spans_by_speaker(&analysis);
    let embeddings = Embeddings::of(&replay, &analysis);
    // The lines the run gives each voice: what it would be shown as. A
    // voice is judged by these, not by every edge and backchannel of its
    // spans inside lines it does not decide (those lines show their own
    // verdict, and a person's confirmed speech in them stays theirs).
    let mut decided_by: BTreeMap<u32, Vec<Stretch>> = BTreeMap::new();
    for line in &analysis.lines {
        if let Decision::Speaker { speaker } = line.decision {
            decided_by
                .entry(speaker)
                .or_default()
                .push(line_stretch(&line.line));
        }
    }
    // Per voice: the people whose confirmed speech its lines hold, and how
    // much of its lines nothing confirmed covers.
    struct Seen {
        people: BTreeMap<u32, u64>,
        uncovered_ms: u64,
    }
    let seen: BTreeMap<u32, Seen> = new_spans
        .keys()
        .map(|voice| {
            let lines = coalesce(decided_by.get(voice).cloned().unwrap_or_default());
            let people = authority
                .iter()
                .map(|(id, held)| (*id, shared(&lines, held)))
                .filter(|(_, ms)| *ms >= TOUCH_MS)
                .collect();
            let uncovered_ms = total(&subtract(&lines, &covered));
            (
                *voice,
                Seen {
                    people,
                    uncovered_ms,
                },
            )
        })
        .collect();
    let refused = |id: u32, stretches: &[Stretch]| {
        file.questions.iter().any(|q| {
            q.kind == QuestionKind::Voice
                && root(q.speaker) == root(id)
                && (replay.rejected.contains(&q.id) || replay.resolved.contains(&q.id))
                && same_voice(&q.stretches, stretches)
        })
    };

    // A voice takes a person's id only when all of its speech that matters
    // is theirs: one person touched, nothing uncovered, no clear voiceprint
    // mismatch, not refused before. When several voices qualify for one
    // person (the run divided what they confirmed), the one holding most of
    // what picks a voice out (lines given them, yes answers), then most of
    // their speech, takes the id; the others still show the person (their
    // speech is confirmed) and are asked about, so a better engine's
    // division is never silently accepted or silently hidden.
    let anchors: BTreeMap<u32, Vec<Stretch>> = {
        let mut by: BTreeMap<u32, Vec<Stretch>> = BTreeMap::new();
        for (line, speaker) in &replay.assigned {
            if current.contains(line) {
                by.entry(root(*speaker))
                    .or_default()
                    .push(line_stretch(line));
            }
        }
        for (id, held) in &replay.yes {
            by.entry(root(*id))
                .or_default()
                .extend(held.iter().copied());
        }
        by
    };
    // Each speaker id's own share of that authority, so speakers the person
    // joined ("same person") keep their own voices and ids across reruns.
    let mut own: BTreeMap<u32, Vec<Stretch>> = BTreeMap::new();
    for (id, held) in replay.vouched.iter().chain(&replay.yes) {
        let mine = own.entry(*id).or_default();
        *mine = union(mine, held);
    }
    for (line, speaker) in &replay.assigned {
        if current.contains(line) {
            let mine = own.entry(*speaker).or_default();
            *mine = union(mine, &[line_stretch(line)]);
        }
    }
    let mut candidates: BTreeMap<u32, Vec<(u64, u64, u32)>> = BTreeMap::new();
    for (voice, look) in &seen {
        if look.people.len() != 1 || look.uncovered_ms > 0 {
            continue;
        }
        let (&person, &held) = look.people.iter().next().unwrap();
        let stretches = decided_by.get(voice).cloned().unwrap_or_default();
        let spoken = new_spans.get(voice).cloned().unwrap_or_default();
        if embeddings.differ(person, *voice) || refused(person, &spoken) {
            continue;
        }
        let anchored = anchors
            .get(&person)
            .map_or(0, |anchor| shared(&stretches, anchor));
        let target = own
            .iter()
            .filter(|(id, _)| root(**id) == person)
            .map(|(id, mine)| (shared(&stretches, mine), std::cmp::Reverse(*id)))
            .filter(|(ms, _)| *ms > 0)
            .max()
            .map_or(person, |(_, std::cmp::Reverse(id))| id);
        candidates
            .entry(target)
            .or_default()
            .push((anchored, held, *voice));
    }
    let mut bound: BTreeMap<u32, u32> = BTreeMap::new();
    for (target, mut voices) in candidates {
        voices.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)));
        if let Some((_, _, main)) = voices.first() {
            bound.insert(*main, target);
        }
    }

    // Questions about voices: every voice holding a confirmed person's
    // speech that did not go to them.
    let mut raised: Vec<Question> = Vec::new();
    let mut next_question = file.next_question.max(1);
    let asked_before = |raised: &[Question], id: u32, kind: QuestionKind, stretches: &[Stretch]| {
        file.questions
            .iter()
            .filter(|q| {
                replay.open(q)
                    || replay.rejected.contains(&q.id)
                    || replay.resolved.contains(&q.id)
                    || (kind == QuestionKind::Unheard && replay.answered.contains(&q.id))
            })
            .chain(raised)
            .any(|q| {
                q.kind == kind
                    && root(q.speaker) == root(id)
                    && match kind {
                        QuestionKind::Voice => same_voice(&q.stretches, stretches),
                        QuestionKind::Unheard => subtract(stretches, &q.stretches).is_empty(),
                    }
            })
    };
    for (voice, look) in &seen {
        let stretches = compact(new_spans.get(voice).cloned().unwrap_or_default());
        if stretches.is_empty() {
            continue;
        }
        for &person in look.people.keys() {
            if bound.get(voice).is_some_and(|id| root(*id) == person) {
                continue;
            }
            if asked_before(&raised, person, QuestionKind::Voice, &stretches) {
                continue;
            }
            raised.push(Question {
                id: next_question,
                speaker: person,
                kind: QuestionKind::Voice,
                generation: generation.map(str::to_string),
                voice: engine_voice.get(voice).copied(),
                stretches: stretches.clone(),
            });
            next_question += 1;
        }
    }
    // Questions about confirmed speech the run did not hear or could not
    // decide, line by line.
    let decided: HashMap<&LineRef, &Decision> = analysis
        .lines
        .iter()
        .map(|line| (&line.line, &line.decision))
        .collect();
    let evidence = replay.evidence_by_root();
    for (person, held) in &evidence {
        if !replay.confirmed(*person) {
            continue;
        }
        let mut unheard = Vec::new();
        for entry in entries {
            let line = LineRef::of(entry);
            if replay.assigned.contains_key(&line) {
                continue;
            }
            let here = intersect(held, &[entry_stretch(entry)]);
            if here.is_empty() {
                continue;
            }
            // The run gave the line no voice (silent, unclear, overlapping).
            // A line it gave a voice was heard, even where a short line has
            // no span inside it (found on real audio: ES2004a, a 0.3 s line
            // decided by frame activity).
            if !matches!(decided.get(&line), Some(Decision::Speaker { .. })) {
                unheard.extend(here);
            }
        }
        let unheard = compact(unheard);
        if unheard.is_empty() || asked_before(&raised, *person, QuestionKind::Unheard, &unheard) {
            continue;
        }
        raised.push(Question {
            id: next_question,
            speaker: *person,
            kind: QuestionKind::Unheard,
            generation: generation.map(str::to_string),
            voice: None,
            stretches: unheard,
        });
        next_question += 1;
    }

    // Unconfirmed voices follow the previous analysis by shared time.
    let mut ids: BTreeMap<u32, u32> = bound.iter().map(|(voice, id)| (*voice, *id)).collect();
    let old_spans = old.map(spans_by_speaker).unwrap_or_default();
    let unconfirmed: Vec<(u32, Vec<Stretch>)> = old_spans
        .iter()
        .filter(|(id, _)| !replay.confirmed(root(**id)))
        .map(|(id, spans)| (*id, coalesce(spans.clone())))
        .collect();
    let mut pairs = Vec::new();
    for (voice, spans) in &new_spans {
        if ids.contains_key(voice) {
            continue;
        }
        for (old_id, old) in &unconfirmed {
            let held = shared(spans, old);
            let longer = total(spans).max(total(old));
            if held > 0 && held as f32 >= SAME_VOICE * longer as f32 {
                pairs.push((held, *voice, *old_id));
            }
        }
    }
    pairs.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut taken = BTreeSet::new();
    for (_, voice, old_id) in pairs {
        if ids.contains_key(&voice) || taken.contains(&old_id) {
            continue;
        }
        ids.insert(voice, old_id);
        taken.insert(old_id);
    }
    // Fresh ids, in the order the run heard its voices.
    let mut fresh = next;
    for speaker in &analysis.speakers {
        ids.entry(speaker.id).or_insert_with(|| {
            let id = fresh;
            fresh += 1;
            id
        });
    }
    let id = |local: u32| ids.get(&local).copied().unwrap_or(local);
    for speaker in &mut analysis.speakers {
        speaker.id = id(speaker.id);
    }
    for line in &mut analysis.lines {
        if let Decision::Speaker { speaker } = &mut line.decision {
            *speaker = id(*speaker);
        }
        for score in &mut line.scores {
            score.speaker = id(score.speaker);
        }
    }
    for span in &mut analysis.spans {
        span.speaker = id(span.speaker);
    }
    let highest = analysis
        .speakers
        .iter()
        .map(|speaker| speaker.id)
        .max()
        .unwrap_or(0);
    Reconciled {
        analysis,
        next_speaker: next.max(fresh).max(highest + 1),
        questions: raised,
        next_question,
    }
}

/// `file.people` after a rerun's `analysis` replaced the file's: a verdict
/// stays with the voice it was about. A voice the rerun did not give the
/// same number (too little shared speech for `reconcile` to call it the
/// same voice) is followed by shared time to the new voice that holds most
/// of its speech; a verdict whose voice shares no speech with any new voice
/// is dropped. A speaker the user confirmed something about keeps its number
/// whatever the run hears, so its verdicts stay as they are.
pub(super) fn carry_people(file: &SpeakerFile, analysis: &Analysis) -> Vec<PersonLink> {
    let Some(old) = file.analysis.as_ref() else {
        return file.people.clone();
    };
    let replay = Replay::of(file);
    let heard: BTreeSet<u32> = analysis.speakers.iter().map(|speaker| speaker.id).collect();
    let old_spans = spans_by_speaker(old);
    let new_spans: Vec<(u32, Vec<Stretch>)> = spans_by_speaker(analysis)
        .into_iter()
        .map(|(id, spans)| (id, coalesce(spans)))
        .collect();
    let mut carried: Vec<PersonLink> = Vec::new();
    for link in &file.people {
        let mut link = link.clone();
        let moved = !heard.contains(&link.speaker)
            && !replay.confirmed(replay.root(link.speaker))
            && old_spans.contains_key(&link.speaker);
        if moved {
            let was = coalesce(old_spans[&link.speaker].clone());
            let was_total = total(&was);
            let mut overlaps: Vec<(u64, u64, u32)> = new_spans
                .iter()
                .map(|(id, spans)| (shared(spans, &was), total(spans), *id))
                .filter(|(ms, _, _)| *ms > 0)
                .collect();
            overlaps.sort_by(|a, b| b.0.cmp(&a.0).then(a.2.cmp(&b.2)));
            let Some(&(best_ms, new_total, now)) = overlaps.first() else {
                continue;
            };
            let second_ms = overlaps.get(1).map_or(0, |&(ms, _, _)| ms);
            // Require meaningful, unambiguous overlap (>=0.5 s, >=25% of the
            // old voice's speech, >=50% of the new voice's speech, and at least
            // 2x any runner-up) so a split, tie, or stray millisecond of
            // crosstalk never transfers a verdict to a different voice.
            if best_ms < 500
                || best_ms * 4 < was_total
                || best_ms * 2 < new_total
                || best_ms < second_ms.saturating_mul(2)
            {
                continue;
            }
            // That voice already has a verdict on this person: it stands.
            if file
                .people
                .iter()
                .any(|other| other.speaker == now && other.person == link.person)
            {
                continue;
            }
            link.speaker = now;
        }
        carried.retain(|kept| !(kept.speaker == link.speaker && kept.person == link.person));
        carried.push(link);
    }
    carried
}

/// "Is this voice <speaker>?" about `stretches` of the current analysis,
/// asked because a correction left that speech unconfirmed: none when it is
/// shorter than [`TOUCH_MS`] or the same voice was already asked about
/// (open, refused, or resolved) in `file`. The caller gives it its id.
pub(super) fn ask_about(
    file: &SpeakerFile,
    speaker: u32,
    stretches: Vec<Stretch>,
    voice: Option<u32>,
) -> Option<Question> {
    let stretches = compact(stretches);
    if total(&stretches) < TOUCH_MS {
        return None;
    }
    let replay = Replay::of(file);
    let asked = file.questions.iter().any(|q| {
        q.kind == QuestionKind::Voice
            && replay.root(q.speaker) == replay.root(speaker)
            && (replay.open(q)
                || replay.rejected.contains(&q.id)
                || replay.resolved.contains(&q.id))
            && same_voice(&q.stretches, &stretches)
    });
    if asked {
        return None;
    }
    let voice = voice.and_then(|id| {
        let found = file
            .analysis
            .as_ref()?
            .speakers
            .iter()
            .find(|speaker| speaker.id == id)?;
        Some(VoiceRef {
            source: found.source,
            voice: found.engine_voice?,
        })
    });
    Some(Question {
        id: 0,
        speaker,
        kind: QuestionKind::Voice,
        generation: file.current.clone(),
        voice,
        stretches,
    })
}

pub(super) fn entry_stretch(entry: &TranscriptEntry) -> Stretch {
    Stretch {
        source: entry.source,
        start_ms: entry.start_ms,
        end_ms: entry.end_ms.max(entry.start_ms + 1),
    }
}

/// The time `a` and `b` share, per track.
pub(super) fn intersect(a: &[Stretch], b: &[Stretch]) -> Vec<Stretch> {
    let (a, b) = (coalesce(a.to_vec()), coalesce(b.to_vec()));
    let mut out = Vec::new();
    for x in &a {
        for y in b.iter().filter(|y| y.source == x.source) {
            let (start, end) = (x.start_ms.max(y.start_ms), x.end_ms.min(y.end_ms));
            if end > start {
                out.push(Stretch {
                    source: x.source,
                    start_ms: start,
                    end_ms: end,
                });
            }
        }
    }
    coalesce(out)
}

fn spans_by_speaker(analysis: &Analysis) -> BTreeMap<u32, Vec<Stretch>> {
    let mut by: BTreeMap<u32, Vec<Stretch>> = BTreeMap::new();
    if analysis.spans.is_empty() {
        // An analysis that kept no spans (a preview): its decided lines stand in.
        for line in &analysis.lines {
            if let Decision::Speaker { speaker } = line.decision {
                by.entry(speaker)
                    .or_default()
                    .push(line_stretch(&line.line));
            }
        }
    } else {
        for span in &analysis.spans {
            by.entry(span.speaker).or_default().push(span.stretch());
        }
    }
    by
}

/// A question's voice, small enough to store.
fn compact(stretches: Vec<Stretch>) -> Vec<Stretch> {
    let mut joined = join(stretches, COMPACT_GAP_MS);
    if joined.len() > QUESTION_STRETCHES {
        joined.sort_by_key(|stretch| std::cmp::Reverse(stretch.ms()));
        joined.truncate(QUESTION_STRETCHES);
        sort(&mut joined);
    }
    joined
}

fn same_voice(a: &[Stretch], b: &[Stretch]) -> bool {
    let held = shared(a, b) as f32;
    held >= SAME_QUESTION * total(a) as f32 && held >= SAME_QUESTION * total(b) as f32
}

/// Voice embeddings, when a confirmed speaker's vouched voice and the run's
/// voice both have one from the same model.
struct Embeddings<'a> {
    /// Each person's confirmed voiceprints: one per speaker id joined into
    /// them (a person the user said is two voices has two).
    confirmed: BTreeMap<u32, Vec<&'a Voiceprint>>,
    model: Option<&'a str>,
    run: HashMap<u32, &'a [f32]>,
}

impl<'a> Embeddings<'a> {
    fn of(replay: &'a Replay, analysis: &'a Analysis) -> Self {
        let mut confirmed: BTreeMap<u32, Vec<&'a Voiceprint>> = BTreeMap::new();
        for (id, print) in &replay.voiceprints {
            confirmed.entry(replay.root(*id)).or_default().push(print);
        }
        Self {
            confirmed,
            model: analysis.embedding_model.as_deref(),
            run: analysis
                .speakers
                .iter()
                .filter_map(|voice| Some((voice.id, voice.embedding.as_deref()?)))
                .filter(|(_, embedding)| !embedding.is_empty())
                .collect(),
        }
    }

    /// Whether the run's `voice` clearly differs from every confirmed voice
    /// of `person` (same model): found on real audio, where a person the
    /// user said is two voices keeps both, so one voiceprint alone must not
    /// veto the other voice.
    fn differ(&self, person: u32, voice: u32) -> bool {
        let (Some(prints), Some(model), Some(run)) = (
            self.confirmed.get(&person),
            self.model,
            self.run.get(&voice),
        ) else {
            return false;
        };
        let comparable: Vec<&&Voiceprint> = prints
            .iter()
            .filter(|print| print.model == model && print.embedding.len() == run.len())
            .collect();
        !comparable.is_empty()
            && comparable
                .iter()
                .all(|print| cosine(&print.embedding, run) < DIFFERENT_VOICE)
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let scale = norm(a) * norm(b);
    if scale > 0.0 { dot / scale } else { 0.0 }
}
