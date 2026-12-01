//! People remembered across meetings: a voice profile per person the user
//! named and chose to remember, kept on this computer in [`FILE`].
//!
//! - Profiles never go to the speaker engine: a voice that clearly sounds like one remembered person reads as them
//!   (`remembered`); a likely one is offered as a suggestion. Both are
//!   computed when a meeting is read, from the voice's stored embedding
//!   against the profiles as they are now (never the scores the engine gave
//!   at analysis time), and never stored as a name: a person remembered
//!   later is recognized in older meetings too, forgetting a person takes
//!   their name off every meeting it was only guessed in, and any name the
//!   user gives wins.
//! - A profile learns only from what the user confirmed: naming a speaker
//!   with "remember", or accepting a suggestion. Never from a guess.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;

use color_eyre::eyre::{Result, WrapErr, eyre};
use serde::{Deserialize, Serialize};

use super::projection::{Replay, Voices};
use super::store::{PersonLink, SpeakerFile, Verdict};

/// The file in Hex's application support folder.
pub(crate) const FILE: &str = "people.json";
/// The layout this Hex writes; a newer one is read-only.
const VERSION: u32 = 1;
/// A profile is compared with a voice once it rests on this much speech.
const SEED_MIN_SEC: f32 = 15.0;
/// Recognition needs this much embedded speech on each side
/// (`NAMING-RULES.md` section 4).
const VOICE_MIN_SEC: f32 = 10.0;
const PROFILE_MIN_SEC: f32 = 20.0;
/// Reads as the person: this cosine, this far ahead of the next person.
const REMEMBER_COS: f32 = 0.72;
const REMEMBER_MARGIN: f32 = 0.10;
/// Offered as a suggestion.
const SUGGEST_COS: f32 = 0.62;
const SUGGEST_MARGIN: f32 = 0.08;
/// One meeting moves a profile by at most this much speech, so a long call
/// can't drown out the others.
const LEARN_MAX_SEC: f32 = 120.0;
/// Slots of the muted palette a person's color comes from.
const PALETTE: u8 = 8;
/// Longest person name kept, in characters.
const NAME_CHARS: usize = 80;

static WRITER: Mutex<()> = Mutex::new(());

/// The last file [`People::list`] read, by its path, modification time and
/// length, so readers projecting a meeting every frame don't parse it again.
type Cached = (
    PathBuf,
    Option<std::time::SystemTime>,
    u64,
    Vec<PersonProfile>,
);
static CACHE: Mutex<Option<Cached>> = Mutex::new(None);

fn cache() -> std::sync::MutexGuard<'static, Option<Cached>> {
    CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cfg(test)]
thread_local! {
    static TEST_FILE: std::cell::RefCell<Option<PathBuf>> = const { std::cell::RefCell::new(None) };
}

/// Makes [`People::here`] this file on the calling thread (tests).
#[cfg(test)]
pub(super) fn use_in_tests(path: Option<PathBuf>) {
    TEST_FILE.with(|file| *file.borrow_mut() = path);
}

/// Everyone in Hex's own file; nobody when it can't be read.
pub(super) fn everyone() -> Vec<PersonProfile> {
    People::here()
        .map(|people| people.list())
        .unwrap_or_default()
}

/// What of `people` could change how `file`'s speakers read: `None` when
/// nobody is remembered or the meeting has no voice to recognize, otherwise
/// SHA-256 of each person's id, name, embedder and embedding.
pub(super) fn fingerprint(file: &SpeakerFile, people: &[PersonProfile]) -> Option<String> {
    use sha2::{Digest, Sha256};
    if people.is_empty() || evidence_of(file).is_empty() {
        return None;
    }
    let mut sorted: Vec<&PersonProfile> = people.iter().collect();
    sorted.sort_by(|a, b| a.id.cmp(&b.id));
    let mut hasher = Sha256::new();
    for person in sorted {
        for part in [&person.id, &person.name, &person.embedder_sha256] {
            hasher.update((part.len() as u64).to_le_bytes());
            hasher.update(part.as_bytes());
        }
        hasher.update((person.embedding.len() as u64).to_le_bytes());
        for value in &person.embedding {
            hasher.update(value.to_le_bytes());
        }
        hasher.update([u8::from(person.total_sec >= PROFILE_MIN_SEC)]);
    }
    Some(
        hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect(),
    )
}

/// One remembered person.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct PersonProfile {
    pub id: String,
    pub name: String,
    pub color_index: u8,
    /// The embedding model of `embedding`; it is compared only within one.
    pub embedder_sha256: String,
    /// Unit length.
    pub embedding: Vec<f32>,
    /// Speech the embedding rests on.
    pub total_sec: f32,
    pub meetings_count: u32,
    pub last_seen_ms: u64,
}

/// A remembered person a voice may be.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SuggestedPerson {
    pub person_id: String,
    pub name: String,
}

#[derive(Debug, Default, Deserialize, Serialize)]
struct PeopleFile {
    version: u32,
    #[serde(default)]
    people: Vec<PersonProfile>,
}

/// [`FILE`] at one place.
#[derive(Clone, Debug)]
pub(super) struct People {
    path: PathBuf,
}

impl People {
    /// Hex's own file. Tests never touch it: they name a file with
    /// [`People::at`], or set one for their thread with `use_in_tests`.
    pub fn here() -> Result<Self> {
        #[cfg(test)]
        return TEST_FILE
            .with(|file| file.borrow().clone())
            .map(Self::at)
            .ok_or_else(|| eyre!("no people file in this test"));
        #[cfg(not(test))]
        Ok(Self::at(crate::app_paths::support_dir()?.join(FILE)))
    }

    pub fn at(path: PathBuf) -> Self {
        Self { path }
    }

    /// Everyone remembered; nobody when the file is missing or unreadable.
    /// Read again only when the file changed (its time or length) or Hex
    /// wrote it.
    pub fn list(&self) -> Vec<PersonProfile> {
        let stamp = fs::metadata(&self.path)
            .ok()
            .map(|meta| (meta.modified().ok(), meta.len()));
        if let Some((modified, len)) = stamp
            && let Some((path, at, size, people)) = cache().as_ref()
            && *path == self.path
            && *at == modified
            && *size == len
            && modified.is_some()
        {
            return people.clone();
        }
        // Read and cached under the writer's lock, so a write landing
        // between the stamp and the read can't leave an old list cached
        // under the new file's stamp.
        let _writer = WRITER
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let stamp = fs::metadata(&self.path)
            .ok()
            .map(|meta| (meta.modified().ok(), meta.len()));
        let people = self.read().map(|file| file.people).unwrap_or_default();
        if let Some((modified, len)) = stamp {
            *cache() = Some((self.path.clone(), modified, len, people.clone()));
        }
        people
    }

    fn read(&self) -> Result<PeopleFile> {
        match fs::read(&self.path) {
            Ok(bytes) => {
                let file: PeopleFile =
                    serde_json::from_slice(&bytes).wrap_err("people.json can't be read")?;
                if file.version > VERSION {
                    return Err(eyre!("people.json is from a newer Hex"));
                }
                Ok(file)
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(PeopleFile::default()),
            Err(error) => Err(error.into()),
        }
    }

    /// Rereads the file under one lock, changes it, and replaces it
    /// atomically. A file this Hex can't read is never replaced.
    fn update<T>(&self, change: impl FnOnce(&mut Vec<PersonProfile>) -> Result<T>) -> Result<T> {
        let _writer = WRITER
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut file = self.read()?;
        let answer = change(&mut file.people)?;
        file.version = VERSION;
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)?;
        }
        *cache() = None;
        crate::durable::write_private(&self.path, &serde_json::to_vec_pretty(&file)?)?;
        *cache() = None;
        Ok(answer)
    }

    /// The person of embedding model `model` remembered as `name`.
    pub fn find_named(&self, name: &str, model: &str) -> Option<String> {
        self.list()
            .into_iter()
            .find(|person| person.embedder_sha256 == model && same_name(&person.name, name))
            .map(|person| person.id)
    }

    pub fn rename(&self, id: &str, name: &str) -> Result<()> {
        let name = clean_name(name)?;
        self.update(|people| {
            if people
                .iter()
                .any(|person| person.id != id && same_name(&person.name, &name))
            {
                return Err(eyre!("Hex already remembers someone called {name}"));
            }
            let person = people
                .iter_mut()
                .find(|person| person.id == id)
                .ok_or_else(|| eyre!("Hex doesn't remember that person"))?;
            person.name = name;
            Ok(())
        })
    }

    /// Forgets person `id` and deletes their saved voice clip.
    pub fn forget(&self, id: &str) -> Result<()> {
        self.update(|people| {
            let before = people.len();
            people.retain(|person| person.id != id);
            if people.len() == before {
                return Err(eyre!("Hex doesn't remember that person"));
            }
            Ok(())
        })?;
        if let Some(clip) = super::clip::path_of(&self.path, id) {
            match fs::remove_file(&clip) {
                Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
                    tracing::warn!(%error, "could not delete a forgotten person's voice clip");
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Person `id`'s saved voice clip, while there is one.
    pub fn clip(&self, id: &str) -> Option<PathBuf> {
        super::clip::path_of(&self.path, id).filter(|path| path.is_file())
    }

    /// Saves person `id`'s voice clip from `speaker` of the meeting in
    /// `directory`, unless they already have one.
    pub fn keep_clip(
        &self,
        id: &str,
        directory: &std::path::Path,
        file: &SpeakerFile,
        speaker: u32,
    ) -> Result<()> {
        super::clip::keep(&self.path, id, directory, file, speaker)
    }

    /// Teaches `voice`, which the user confirmed as `who` in one more
    /// meeting, to that person's profile (a new one for a name nobody has),
    /// and returns their id.
    pub fn learn(&self, who: Who<'_>, voice: &Learned, now_ms: u64) -> Result<String> {
        let embedding = unit(&voice.embedding).ok_or_else(|| eyre!("no usable voice embedding"))?;
        // NaN survives `clamp` and would save `total_sec: null`, which no
        // later read could parse (CE #4).
        let sec = if voice.sec.is_finite() {
            voice.sec.clamp(0.0, LEARN_MAX_SEC)
        } else {
            0.0
        };
        self.update(|people| {
            let found = match who {
                Who::Person(id) => Some(
                    people
                        .iter()
                        .position(|person| person.id == id)
                        .ok_or_else(|| eyre!("Hex doesn't remember that person"))?,
                ),
                Who::Named(name) => people.iter().position(|person| {
                    person.embedder_sha256 == voice.model && same_name(&person.name, name)
                }),
            };
            let Some(index) = found else {
                let Who::Named(name) = who else {
                    unreachable!("a person by id was found above")
                };
                let id = new_id(now_ms, people);
                people.push(PersonProfile {
                    color_index: color_of(&id),
                    id: id.clone(),
                    name: clean_name(name)?,
                    embedder_sha256: voice.model.clone(),
                    embedding,
                    total_sec: sec,
                    meetings_count: 1,
                    last_seen_ms: now_ms,
                });
                return Ok(id);
            };
            let person = &mut people[index];
            if person.embedder_sha256 != voice.model || person.embedding.len() != embedding.len() {
                return Err(eyre!(
                    "{}'s voice was remembered with another speaker model",
                    person.name
                ));
            }
            let mixed: Vec<f32> = person
                .embedding
                .iter()
                .zip(&embedding)
                .map(|(old, new)| old * person.total_sec + new * sec)
                .collect();
            if let Some(mixed) = unit(&mixed) {
                person.embedding = mixed;
                person.total_sec += sec;
            }
            person.meetings_count += 1;
            person.last_seen_ms = person.last_seen_ms.max(now_ms);
            Ok(person.id.clone())
        })
    }
}

/// Whose profile a confirmed voice teaches.
#[derive(Clone, Copy, Debug)]
pub(super) enum Who<'a> {
    /// The person a suggestion named.
    Person(&'a str),
    /// The person remembered by this name, or a new one.
    Named(&'a str),
}

/// A confirmed voice's clean embedding, the speech it rests on, and its
/// embedding model.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Learned {
    pub embedding: Vec<f32>,
    pub sec: f32,
    pub model: String,
}

/// What a run says about one of a meeting's voices: its embedding and the
/// speech that rests on.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct VoiceEvidence {
    pub embedding_sec: Option<f32>,
    pub embedding: Option<Vec<f32>>,
}

/// What a voice is to the remembered people.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Recognition {
    Remembered { person: String, cosine: f32 },
    Suggested { person: String },
}

/// The remembered person `voice` is, or may be: its embedding scored
/// against every profile of model `embedder` (those an engine would get as
/// seeds), the best (other than `rejected`) when both sides rest on enough
/// speech and the score clears the bar and the runner-up by the margin.
pub(super) fn recognize(
    voice: &VoiceEvidence,
    people: &[PersonProfile],
    embedder: Option<&str>,
    rejected: &[&str],
) -> Option<Recognition> {
    let embedder = embedder?;
    if voice.embedding_sec.unwrap_or(0.0) < VOICE_MIN_SEC {
        return None;
    }
    let heard = unit(voice.embedding.as_deref()?)?;
    let mut scored: Vec<(&PersonProfile, f32)> = people
        .iter()
        .filter(|person| person.embedder_sha256 == embedder && person.total_sec >= SEED_MIN_SEC)
        .filter_map(|person| {
            let profile = unit(&person.embedding).filter(|e| e.len() == heard.len())?;
            let cosine: f32 = heard.iter().zip(&profile).map(|(a, b)| a * b).sum();
            cosine.is_finite().then_some((person, cosine))
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    let (best, cosine) = *scored.first()?;
    let margin = cosine - scored.get(1).map_or(-1.0, |(_, runner)| *runner);
    if best.total_sec < PROFILE_MIN_SEC || rejected.contains(&best.id.as_str()) {
        return None;
    }
    let person = best.id.clone();
    if cosine >= REMEMBER_COS && margin >= REMEMBER_MARGIN {
        Some(Recognition::Remembered { person, cosine })
    } else if cosine >= SUGGEST_COS && margin >= SUGGEST_MARGIN {
        Some(Recognition::Suggested { person })
    } else {
        None
    }
}

/// Puts the remembered people on `voices`: each speaker the user hasn't
/// named (and isn't them) reads as the person its voice clearly is, or is
/// offered the person it may be. A person reads on one speaker at most (the
/// closest; any other is offered them) and never beside a speaker the user
/// named the same.
pub(super) fn overlay(
    voices: &mut Voices,
    evidence: &BTreeMap<u32, VoiceEvidence>,
    people: &[PersonProfile],
    embedder: Option<&str>,
    links: &[PersonLink],
) {
    if people.is_empty() || evidence.is_empty() {
        return;
    }
    let named: Vec<&str> = voices
        .speakers()
        .iter()
        .filter_map(|row| row.name.as_deref())
        .collect();
    let mut found: Vec<(u32, Recognition)> = Vec::new();
    for row in voices.speakers() {
        if row.name.is_some() || row.me || row.cleared {
            continue;
        }
        let Some(voice) = evidence.get(&row.id) else {
            continue;
        };
        let rejected: Vec<&str> = links
            .iter()
            .filter(|link| {
                link.verdict == Verdict::Rejected && voices.root_of(link.speaker) == row.id
            })
            .map(|link| link.person.as_str())
            .collect();
        if let Some(recognition) = recognize(voice, people, embedder, &rejected) {
            found.push((row.id, recognition));
        }
    }
    // The closest speaker keeps a person; the others are offered them.
    let mut closest: BTreeMap<String, (u32, f32)> = BTreeMap::new();
    for (speaker, recognition) in &found {
        if let Recognition::Remembered { person, cosine } = recognition {
            let entry = closest.entry(person.clone()).or_insert((*speaker, *cosine));
            if *cosine > entry.1 {
                *entry = (*speaker, *cosine);
            }
        }
    }
    let mut remembered = BTreeMap::new();
    let mut suggested = BTreeMap::new();
    for (speaker, recognition) in found {
        let (id, keep) = match recognition {
            Recognition::Remembered { person, .. } => {
                let keep = closest.get(&person).is_some_and(|(at, _)| *at == speaker);
                (person, keep)
            }
            Recognition::Suggested { person } => (person, false),
        };
        let Some(person) = people.iter().find(|person| person.id == id) else {
            continue;
        };
        if named.iter().any(|name| same_name(name, &person.name)) {
            continue;
        }
        let suggestion = SuggestedPerson {
            person_id: person.id.clone(),
            name: person.name.clone(),
        };
        if keep {
            remembered.insert(speaker, suggestion);
        } else {
            suggested.insert(speaker, suggestion);
        }
    }
    voices.recognize(remembered, suggested);
}

/// Each speaker's voice evidence in `file`'s current after-call run, by
/// meeting speaker (after every "same person"): its voices' embedded
/// speech, and their embeddings pooled by that speech.
pub(super) fn evidence_of(file: &SpeakerFile) -> BTreeMap<u32, VoiceEvidence> {
    let Some(analysis) = &file.analysis else {
        return BTreeMap::new();
    };
    let replay = Replay::of(file);
    let generation = file
        .current
        .as_ref()
        .and_then(|current| file.generations.iter().find(|g| &g.id == current));
    // Per meeting speaker: each of its voices' embedded speech and embedding.
    type Held<'a> = Vec<(f32, Option<&'a Vec<f32>>)>;
    let mut voices: BTreeMap<u32, Held<'_>> = BTreeMap::new();
    for speaker in &analysis.speakers {
        let engine = generation.and_then(|generation| {
            let voice = speaker.engine_voice?;
            generation
                .tracks
                .iter()
                .filter(|track| track.source == speaker.source)
                .flat_map(|track| &track.voices)
                .find(|found| found.voice == voice)
        });
        let sec = engine
            .and_then(|engine| engine.embedding_sec)
            .unwrap_or(speaker.speech_ms as f32 / 1000.0);
        let embedding = engine
            .and_then(|engine| engine.embedding.as_ref())
            .or(speaker.embedding.as_ref());
        voices
            .entry(replay.root(speaker.id))
            .or_default()
            .push((sec, embedding));
    }
    voices
        .into_iter()
        .map(|(speaker, held)| {
            let embedding_sec = held.iter().map(|(sec, _)| sec).sum::<f32>();
            let embedding = pool(
                held.iter()
                    .filter_map(|(sec, e)| Some((e.as_ref()?.as_slice(), *sec))),
            );
            (
                speaker,
                VoiceEvidence {
                    embedding_sec: Some(embedding_sec),
                    embedding,
                },
            )
        })
        .collect()
}

/// What a confirmed `speaker` of `file` teaches: its pooled voice embedding
/// and speech, with the analysis's embedding model.
pub(super) fn learned_of(file: &SpeakerFile, speaker: u32) -> Option<Learned> {
    let model = file.analysis.as_ref()?.embedding_model.clone()?;
    let root = Replay::of(file).root(speaker);
    let voice = evidence_of(file).remove(&root)?;
    Some(Learned {
        embedding: voice.embedding?,
        sec: voice.embedding_sec.unwrap_or(0.0),
        model,
    })
}

/// Embeddings weighted by their speech, as one unit vector.
fn pool<'a>(embeddings: impl Iterator<Item = (&'a [f32], f32)>) -> Option<Vec<f32>> {
    let mut sum: Vec<f32> = Vec::new();
    for (embedding, sec) in embeddings {
        let embedding = unit(embedding)?;
        if sum.is_empty() {
            sum = vec![0.0; embedding.len()];
        }
        if sum.len() != embedding.len() {
            return None;
        }
        let weight = sec.max(0.001);
        for (total, value) in sum.iter_mut().zip(embedding) {
            *total += value * weight;
        }
    }
    unit(&sum)
}

/// `vector` scaled to unit length; `None` for an empty, zero, or
/// non-finite one.
fn unit(vector: &[f32]) -> Option<Vec<f32>> {
    let norm = vector
        .iter()
        .map(|x| f64::from(*x).powi(2))
        .sum::<f64>()
        .sqrt();
    (!vector.is_empty() && norm.is_finite() && norm > 1e-12).then(|| {
        vector
            .iter()
            .map(|x| (f64::from(*x) / norm) as f32)
            .collect()
    })
}

fn same_name(a: &str, b: &str) -> bool {
    a.trim().to_lowercase() == b.trim().to_lowercase()
}

fn clean_name(name: &str) -> Result<String> {
    let name: String = name.trim().chars().take(NAME_CHARS).collect();
    if name.is_empty() {
        return Err(eyre!("A person needs a name"));
    }
    Ok(name)
}

/// A new person's id: stable, never reused while the file holds it.
fn new_id(now_ms: u64, people: &[PersonProfile]) -> String {
    (0u32..)
        .map(|n| {
            format!(
                "p{now_ms:x}{}",
                if n == 0 {
                    String::new()
                } else {
                    format!("-{n}")
                }
            )
        })
        .find(|id| people.iter().all(|person| &person.id != id))
        .expect("a free id")
}

/// The palette slot of person `id`, the same on every computer.
fn color_of(id: &str) -> u8 {
    // FNV-1a: stable across builds, unlike the standard hasher.
    let hash = id.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });
    (hash % u64::from(PALETTE)) as u8
}

/// What this meeting's file says about `speaker` and person `person`:
/// whether a confirmation of them already taught the profile.
pub(super) fn already_learned(file: &SpeakerFile, speaker: u32, person: &str) -> bool {
    let replay = Replay::of(file);
    let root = replay.root(speaker);
    file.people.iter().any(|link| {
        link.verdict == Verdict::Confirmed
            && link.person == person
            && replay.root(link.speaker) == root
    })
}

/// Records a verdict on `speaker` being `person`, replacing an earlier one.
pub(super) fn link(file: &mut SpeakerFile, speaker: u32, person: &str, verdict: Verdict) {
    file.people
        .retain(|link| !(link.speaker == speaker && link.person == person));
    file.people.push(PersonLink {
        speaker,
        person: person.to_string(),
        verdict,
    });
}
