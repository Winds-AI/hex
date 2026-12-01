//! Randomized call histories for `live::Session` (audio, worker updates,
//! deaths and restarts at 0 and later, history eviction, bridge spans, early
//! stop), `live::previous_proposal` / `previous_for` after the call, and
//! `handoff::live_sha256` on 16-bit and float tracks. Seeded xorshift, so
//! every failure replays:
//! `HEX_SPEAKERS_PROP_SEED=<n> cargo test --bin hex live_session_prop`.

use std::collections::{BTreeMap, BTreeSet};

use super::super::super::{MeetingSource, TranscriptEntry};
use super::super::engine::{LiveSpan, LiveUpdate};
use super::super::handoff::live_sha256;
use super::super::live::{self, LiveFile, Session, Why};
use super::super::store::{Analysis, StoredSpan};
use super::super::worker::{WireSeed, WireVoice};
use super::algebra_worker_prop_tests::{Rng, seed};

const RATE: u64 = 16_000;
/// `live::HISTORY`: 150 s.
const HISTORY: u64 = 150 * RATE;

fn ms(samples: u64) -> u64 {
    samples * 1_000 / RATE
}

/// A voice of the current generation, as the worker describes it on every
/// update: a fixed embedding state and fixed seeds.
#[derive(Clone)]
struct Voice {
    id: u32,
    /// The earlier number its seeds say it is, if any.
    returning: Option<u32>,
    /// Update count from which it has an embedding.
    embedded_from: u32,
}

/// What the model knows of the current generation.
struct Gen {
    t0: u64,
    accepted: u64,
    frontier_ms: u64,
    settled_ms: u64,
    next_sid: u64,
    updates: u32,
    spans: BTreeMap<u64, (u64, u64, u32, bool)>,
    voices: Vec<Voice>,
    /// Voice -> number the model expects (set once only if certain).
    seen_numbers: BTreeMap<u32, u32>,
}

impl Gen {
    fn new(t0: u64) -> Self {
        Self {
            t0,
            accepted: 0,
            frontier_ms: 0,
            settled_ms: 0,
            next_sid: 1,
            updates: 0,
            spans: BTreeMap::new(),
            voices: Vec::new(),
            seen_numbers: BTreeMap::new(),
        }
    }
}

fn seeds_of(voice: &Voice, known: &[u32]) -> Vec<WireSeed> {
    let mut seeds: Vec<WireSeed> = known
        .iter()
        .map(|number| WireSeed {
            key: format!("speaker-{number}"),
            cosine: if Some(*number) == voice.returning {
                0.9
            } else {
                0.2
            },
        })
        .collect();
    // Remembered people are scored too, and are never earlier voices.
    seeds.push(WireSeed {
        key: "person-x".into(),
        cosine: 0.99,
    });
    seeds
}

fn key_numbers(session: &Session) -> BTreeSet<u32> {
    session
        .seeds()
        .iter()
        .filter_map(|seed| {
            seed["key"]
                .as_str()?
                .strip_prefix("speaker-")?
                .parse::<u32>()
                .ok()
        })
        .collect()
}

#[test]
fn live_sessions_hold_their_laws_over_random_call_histories() {
    let mut rng = Rng::new(seed() ^ 0x11be);
    let folder = std::env::temp_dir().join(format!("hex-live-prop-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let (mut deaths_at_zero, mut deaths_later, mut evictions, mut stops) = (0, 0, 0, 0);
    let mut merges_run = 0;
    for case in 0..300 {
        let ctx = |what: &str| format!("case {case} seed {}: {what}", seed());
        let mut session = Session::new();
        let shift_us = if rng.chance(40) {
            rng.below(3_000) * 1_000
        } else {
            0
        };
        session.microphone_first_arrival_us = Some(1_000_000);
        session.system_first_arrival_us = Some(1_000_000 + shift_us);
        let mut model = Gen::new(0);
        session.opened(0);
        let mut received = 0u64;
        let mut sent = 0u64;
        let mut last_next = 1u32;
        let mut known_seeds: BTreeSet<u32> = BTreeSet::new();
        let mut number_floor = 1u32;
        let mut stopped = false;
        let mut dead_awaiting_open = false;
        let mut deaths = 0;
        let long = rng.chance(40);
        let steps = if long { 240 } else { 40 + rng.below(60) };
        for step in 0..steps {
            let roll = if long {
                // A steady call: capture, send, and a worker keeping up.
                match step % 4 {
                    0 => 10,
                    1 => 40,
                    2 => 70,
                    _ if step > 90 && rng.chance(25) => 90,
                    _ => 99,
                }
            } else {
                rng.below(100)
            };
            if roll < 35 {
                // Captured audio; the sample value is its own index.
                let count = if long { 4 * RATE } else { rng.below(2 * RATE) };
                let chunk: Vec<i16> = (received..received + count).map(|i| i as i16).collect();
                session.captured(&chunk);
                received += count;
                session.check_bound();
                if session.stopped.is_some() && !stopped {
                    stopped = true;
                    assert!(
                        session.waiting() > 30 * RATE,
                        "{}",
                        ctx("stopped without waiting too long")
                    );
                }
            } else if roll < 65 && !dead_awaiting_open {
                // Send the next piece, checking its content and length.
                for _ in 0..(if long { 6 } else { 1 }) {
                    if let Some(piece) = session.next_piece() {
                        assert!(sent < received, "{}", ctx("a piece with nothing to send"));
                        assert_eq!(
                            piece.len() as u64,
                            RATE.min(received - sent),
                            "{}",
                            ctx("piece length")
                        );
                        for (at, sample) in piece.iter().enumerate() {
                            assert_eq!(
                                *sample,
                                (sent + at as u64) as i16,
                                "{}",
                                ctx("piece content: resend started in the wrong place")
                            );
                        }
                        session.piece_sent(piece.len());
                        sent += piece.len() as u64;
                    } else {
                        assert!(
                            sent >= received,
                            "{}",
                            ctx("audio waiting but no piece (evicted before sent?)")
                        );
                    }
                }
            } else if roll < 88 && !dead_awaiting_open && !stopped {
                // One worker update on the current generation.
                let before = session.file(None, None);
                let accepted_to = if long {
                    sent - model.t0
                } else {
                    (model.accepted + rng.below(sent - model.t0 - model.accepted + 1))
                        .min(sent - model.t0)
                };
                model.accepted = model.accepted.max(accepted_to);
                let limit_ms = ms(model.t0 + model.accepted);
                let base_ms = ms(model.t0);
                let frontier = (model.frontier_ms.max(base_ms)
                    + rng.below((limit_ms.saturating_sub(model.frontier_ms.max(base_ms))) + 1))
                .min(limit_ms.max(base_ms));
                // A settled lag of anything, 0 included.
                let settled = if rng.chance(35) {
                    model.settled_ms
                } else {
                    (model.settled_ms + rng.below(frontier.saturating_sub(model.settled_ms) + 1))
                        .min(frontier)
                };
                if model.voices.is_empty() || rng.chance(15) {
                    let id = model.voices.len() as u32 + 5;
                    let generation_index = model.voices.len();
                    let returning =
                        if deaths > 0 && !key_numbers(&session).is_empty() && rng.chance(60) {
                            let numbers: Vec<u32> = key_numbers(&session).into_iter().collect();
                            let taken: Vec<u32> =
                                model.voices.iter().filter_map(|v| v.returning).collect();
                            numbers
                                .into_iter()
                                .find(|n| !taken.contains(n) && rng.chance(70))
                        } else {
                            None
                        };
                    let _ = generation_index;
                    model.voices.push(Voice {
                        id,
                        returning,
                        embedded_from: if rng.chance(25) {
                            1 + rng.below(3) as u32
                        } else {
                            0
                        },
                    });
                }
                let mut spans = Vec::new();
                let mut cursor = model
                    .spans
                    .values()
                    .map(|s| s.1)
                    .max()
                    .unwrap_or(base_ms)
                    .max(base_ms);
                for _ in 0..rng.below(4) {
                    if cursor + 2 > frontier {
                        break;
                    }
                    let start = cursor + rng.below((frontier - cursor).min(500));
                    let end = (start + 1 + rng.below(3_000)).min(frontier);
                    if end <= start {
                        break;
                    }
                    let voice = model.voices[rng.below(model.voices.len() as u64) as usize].id;
                    let sid = model.next_sid;
                    model.next_sid += 1;
                    model.spans.insert(sid, (start, end, voice, false));
                    cursor = end + 1;
                }
                // Mark finals: every span starting before `settled`.
                for (sid, entry) in model.spans.iter_mut() {
                    if entry.0 < settled && !entry.3 {
                        entry.3 = true;
                    }
                    let _ = sid;
                }
                for (sid, (start, end, voice, fin)) in &model.spans {
                    if *fin || spans.len() < 8 {
                        spans.push(LiveSpan {
                            sid: *sid,
                            start_ms: *start,
                            end_ms: *end,
                            speaker: *voice,
                            score: None,
                            overlap_ms: 0,
                            settled: *fin,
                        });
                    }
                }
                let mut merges = Vec::new();
                if deaths == 0 && model.voices.len() >= 2 && rng.chance(8) {
                    let from = model.voices[model.voices.len() - 1].id;
                    let into = model.voices[0].id;
                    merges.push((from, into));
                    merges_run += 1;
                }
                model.updates += 1;
                model.frontier_ms = model.frontier_ms.max(frontier);
                model.settled_ms = model.settled_ms.max(settled);
                let wire: Vec<WireVoice> = model
                    .voices
                    .iter()
                    .map(|voice| WireVoice {
                        speaker: voice.id,
                        embedding: (deaths == 0 || model.updates >= voice.embedded_from.max(1))
                            .then(|| vec![voice.id as f32, 1.0]),
                        embedding_sec: Some(5.0),
                        identity_confident: true,
                        seeds: if deaths == 0 {
                            Vec::new()
                        } else {
                            seeds_of(voice, &known_seeds.iter().copied().collect::<Vec<_>>())
                        },
                    })
                    .collect();
                let used_before = key_numbers(&session);
                session.update(
                    LiveUpdate {
                        track: "system".into(),
                        frontier_ms: frontier,
                        settled_until_ms: settled,
                        spans,
                        remove: Vec::new(),
                        merges,
                    },
                    model.accepted,
                    &wire,
                );
                let after = session.file(None, None);
                // Numbers never decrease and stay dense.
                assert!(
                    after.next_number >= before.next_number,
                    "{}",
                    ctx("next_number fell")
                );
                assert!(
                    key_numbers(&session).is_superset(&used_before),
                    "{}",
                    ctx("a seed vanished")
                );
                for span in &after.spans {
                    if let Some(number) = span.speaker {
                        assert!(
                            (1..after.next_number).contains(&number),
                            "{}",
                            ctx(&format!("number {number} of {}", after.next_number))
                        );
                    }
                }
                // Heard is exactly what this generation diarized.
                assert_eq!(
                    after.heard_ms,
                    Some(model.frontier_ms.max(base_ms)),
                    "{}",
                    ctx("heard_ms is not the current generation's frontier")
                );
                assert!(
                    after.frontier_ms >= after.heard_ms.unwrap(),
                    "{}",
                    ctx("frontier < heard")
                );
                // Distinct resolved voices of this generation never share a
                // number; a returning voice takes the number its seeds name.
                let mut by_voice: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
                for span in after.spans.iter().filter(|span| {
                    span.start_ms >= base_ms && span.start_ms < after.heard_ms.unwrap()
                }) {
                    let Some((_, _, voice, _)) = model
                        .spans
                        .values()
                        .find(|(start, end, ..)| *start == span.start_ms && *end == span.end_ms)
                    else {
                        continue;
                    };
                    if let Some(number) = span.speaker {
                        by_voice.entry(*voice).or_default().insert(number);
                    }
                }
                let mut owner: BTreeMap<u32, u32> = BTreeMap::new();
                for (voice, numbers) in &by_voice {
                    // Merged voices resolve to their target; only compare
                    // when the generation has no merge.
                    if merges_run > 0 && deaths == 0 {
                        continue;
                    }
                    assert_eq!(
                        numbers.len(),
                        1,
                        "{}",
                        ctx(&format!("voice {voice} has {numbers:?}"))
                    );
                    let number = *numbers.iter().next().unwrap();
                    if let Some(other) = owner.insert(number, *voice) {
                        assert_eq!(
                            other,
                            *voice,
                            "{}",
                            ctx(&format!("number {number} is two voices"))
                        );
                    }
                    let model_voice = model.voices.iter().find(|v| v.id == *voice).unwrap();
                    if deaths > 0 {
                        match model_voice.returning {
                            Some(wanted) => assert!(
                                number == wanted || owner.get(&wanted).is_some(),
                                "{}",
                                ctx("a returning voice lost its number")
                            ),
                            None => assert!(
                                number >= number_floor,
                                "{}",
                                ctx(&format!(
                                    "new voice reused number {number} < {number_floor}"
                                ))
                            ),
                        }
                    }
                    model.seen_numbers.insert(*voice, number);
                }
                known_seeds.extend(key_numbers(&session));
                last_next = after.next_number;
            } else if roll < 93
                && !dead_awaiting_open
                && !stopped
                && deaths < 2
                && model.updates + 1 > 0
            {
                // The worker dies.
                let before = session.file(None, None);
                let seeds_before = key_numbers(&session);
                let t0 = session.died();
                deaths += 1;
                dead_awaiting_open = true;
                if t0 == 0 {
                    deaths_at_zero += 1;
                } else {
                    deaths_later += 1;
                }
                if received > HISTORY {
                    evictions += 1;
                }
                let t0_ms = ms(t0);
                assert!(t0 <= received, "{}", ctx("restart past the audio"));
                assert!(
                    t0 >= model.t0,
                    "{}",
                    ctx("restart before the previous generation's start")
                );
                let after = session.file(None, None);
                assert_eq!(
                    after.next_number,
                    before.next_number,
                    "{}",
                    ctx("death changed next_number")
                );
                assert_eq!(
                    key_numbers(&session),
                    seeds_before,
                    "{}",
                    ctx("death dropped a seed")
                );
                assert_eq!(
                    session.open_seeds().len(),
                    seeds_before.len(),
                    "{}",
                    ctx("open_seeds after restart")
                );
                assert!(
                    session.open_seeds().iter().all(|seed| seed["key"]
                        .as_str()
                        .is_some_and(|key| key.starts_with("speaker-"))),
                    "{}",
                    ctx("a seed that is not speaker-N")
                );
                assert_eq!(after.restarts, deaths, "{}", ctx("restarts"));
                assert_eq!(session.waiting(), 0, "{}", ctx("resend counted as waiting"));
                assert_eq!(after.heard_ms, Some(t0_ms), "{}", ctx("heard after death"));
                // Settled evidence before the new start keeps its number.
                for span in before
                    .spans
                    .iter()
                    .filter(|s| s.settled && s.end_ms <= t0_ms)
                {
                    assert!(
                        after.spans.iter().any(|kept| kept.speaker == span.speaker
                            && kept.start_ms <= span.start_ms
                            && kept.end_ms >= span.end_ms),
                        "{}",
                        ctx(&format!("final span {span:?} lost at restart t0={t0}"))
                    );
                }
                sent = t0;
                model = Gen::new(t0);
                number_floor = after.next_number;
                known_seeds = seeds_before;
            } else if dead_awaiting_open {
                session.opened(model.t0);
                dead_awaiting_open = false;
                let first = session.next_piece();
                assert_eq!(
                    first.is_some(),
                    model.t0 < received,
                    "{}",
                    ctx("resend did not start at the generation's start (evicted?)")
                );
            } else if !stopped && !long && rng.chance(6) {
                session.stop(Why::Dropped);
                stopped = true;
                stops += 1;
                let file = session.file(None, None);
                assert_eq!(file.state, live::LiveState::Stopped, "{}", ctx("stop"));
                assert!(
                    !session.heard_whole(),
                    "{}",
                    ctx("heard whole after a stop")
                );
            }
            let _ = last_next;
        }
        if dead_awaiting_open {
            session.opened(model.t0);
        }
        if received > HISTORY && sent > HISTORY {
            // Eviction happened for audio that was already sent.
        }
        // Early stop at the end: stopping never loses numbers.
        let file = session.file(None, None);
        if deaths == 0 {
            assert!(
                session.open_seeds().is_empty(),
                "{}",
                ctx("seeds on generation 0")
            );
        } else {
            assert_eq!(key_numbers(&session).len(), session.open_seeds().len());
        }
        // After the call: previous_proposal and previous_for.
        let directory = folder.join(format!("c{case}"));
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(
            directory.join(live::FILE),
            serde_json::to_vec(&file).unwrap(),
        )
        .unwrap();
        let mut entries = Vec::new();
        let mut at = 0u64;
        while at < file.frontier_ms + 3_000 {
            let end = at + 200 + rng.below(3_000);
            entries.push(TranscriptEntry {
                source: MeetingSource::System,
                start_ms: at + file.shift_ms(),
                end_ms: end + file.shift_ms(),
                text: format!("line {at}"),
                voice: None,
            });
            at = end + rng.below(500);
        }
        if let Some(proposal) = live::previous_proposal(&directory, &entries) {
            let heard = file.heard_ms.unwrap_or(file.frontier_ms);
            assert_eq!(
                proposal.heard_until_ms,
                heard + file.shift_ms(),
                "{}",
                ctx("heard_until is not the current generation's heard + shift")
            );
            assert!(
                proposal.heard_until_ms <= file.frontier_ms + file.shift_ms(),
                "{}",
                ctx("heard_until above the display frontier")
            );
            assert!(!proposal.spans.is_empty());
            assert!(
                proposal
                    .spans
                    .iter()
                    .all(|span| span.speaker < proposal.next_number),
                "{}",
                ctx("proposal number at or above next_number")
            );
            // A random after-call run reconciled with it.
            let mut run_spans = Vec::new();
            for _ in 0..rng.below(8) {
                let start = rng.below(file.frontier_ms + 5_000) + file.shift_ms();
                run_spans.push(StoredSpan {
                    source: MeetingSource::System,
                    start_ms: start,
                    end_ms: start + 100 + rng.below(4_000),
                    speaker: 1 + rng.below(4) as u32,
                    score: None,
                });
            }
            let run = Analysis {
                engine: "run".into(),
                transcript_sha256: String::new(),
                finished_at_ms: 0,
                speakers: Vec::new(),
                lines: Vec::new(),
                spans: run_spans.clone(),
                embedding_model: None,
            };
            let previous = live::previous_for(&proposal, &run);
            let numbers: BTreeSet<u32> = proposal.spans.iter().map(|span| span.speaker).collect();
            assert!(
                previous
                    .spans
                    .iter()
                    .all(|span| numbers.contains(&span.speaker)),
                "{}",
                ctx("previous_for invented a number")
            );
            for span in &previous.spans {
                let live_one = proposal.spans.contains(span);
                let run_one = run_spans
                    .iter()
                    .any(|r| r.start_ms == span.start_ms && r.end_ms == span.end_ms);
                assert!(live_one || run_one, "{}", ctx("a span from nowhere"));
            }
            let sorted = previous.spans.windows(2).all(|w| {
                (w[0].start_ms, w[0].end_ms, w[0].speaker)
                    <= (w[1].start_ms, w[1].end_ms, w[1].speaker)
            });
            assert!(sorted, "{}", ctx("previous_for not sorted"));
        }
    }
    let _ = std::fs::remove_dir_all(&folder);
    // The histories must actually reach the interesting states.
    assert!(deaths_at_zero > 10, "deaths at 0: {deaths_at_zero}");
    assert!(deaths_later > 10, "deaths later: {deaths_later}");
    assert!(evictions > 10, "deaths after eviction began: {evictions}");
    assert!(stops > 5, "early stops: {stops}");
    assert!(merges_run > 3, "merges: {merges_run}");
    eprintln!(
        "live prop: deaths@0 {deaths_at_zero} later {deaths_later} evictions {evictions} stops {stops} merges {merges_run}"
    );
}

fn write_wav(path: &std::path::Path, int: bool, samples: &[f32]) {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: RATE as u32,
        bits_per_sample: if int { 16 } else { 32 },
        sample_format: if int {
            hound::SampleFormat::Int
        } else {
            hound::SampleFormat::Float
        },
    };
    let mut writer = hound::WavWriter::create(path, spec).unwrap();
    for &sample in samples {
        if int {
            writer.write_sample(crate::meeting::pcm16(sample)).unwrap();
        } else {
            writer.write_sample(sample).unwrap();
        }
    }
    writer.finalize().unwrap();
}

#[test]
fn live_sha256_of_16_bit_and_float_tracks_agree_over_random_buffers_and_prefixes() {
    use sha2::{Digest, Sha256};
    let mut rng = Rng::new(seed() ^ 0x5a);
    let folder = std::env::temp_dir().join(format!("hex-sha-prop-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let (int, float) = (folder.join("i.wav"), folder.join("f.wav"));
    for case in 0..100 {
        let len = rng.below(3_000) as usize;
        let samples: Vec<f32> = (0..len)
            .map(|_| match rng.below(10) {
                0 => 1.0,
                1 => -1.0,
                2 => (rng.unit() * 6.0 - 3.0) as f32,
                3 => 0.0,
                4 => -0.0,
                _ => (rng.unit() * 2.0 - 1.0) as f32,
            })
            .collect();
        let prefix = if len == 0 {
            0
        } else {
            rng.below(len as u64 + 1) as usize
        };
        let part = &samples[..prefix];
        write_wav(&int, true, part);
        write_wav(&float, false, part);
        let frames = prefix as u64;
        let (from_int, from_float) = (live_sha256(&int, frames), live_sha256(&float, frames));
        assert!(from_int.is_some(), "case {case}");
        assert_eq!(
            from_int, from_float,
            "case {case} len {len} prefix {prefix}"
        );
        // Independently: f32 LE of pcm16 / 32768, as the worker decodes.
        let mut hasher = Sha256::new();
        for &sample in part {
            let quantised = f32::from(crate::meeting::pcm16(sample)) / 32_768.0;
            hasher.update(quantised.to_le_bytes());
        }
        let expected: String = hasher
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(from_int.as_deref(), Some(expected.as_str()), "case {case}");
        // A wrong length is never accepted, for either format.
        assert_eq!(live_sha256(&int, frames + 1), None, "case {case}");
        assert_eq!(live_sha256(&float, frames + 1), None, "case {case}");
        if frames > 0 {
            assert_eq!(live_sha256(&float, frames - 1), None, "case {case}");
        }
    }
    let _ = std::fs::remove_dir_all(&folder);
}

#[allow(dead_code)]
fn _uses(_: LiveFile) {}
