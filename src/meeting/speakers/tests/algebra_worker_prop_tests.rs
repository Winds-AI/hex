//! Randomized properties of the interval algebra (`identity`), the cosine
//! of pooled evidence (`evidence::pooled_cosine`), and adversarial protocol
//! 3 workers (`worker`). Seeded xorshift, so every failure replays:
//! `HEX_SPEAKERS_PROP_SEED=<n> cargo test --bin hex algebra_worker_prop`.

use super::super::evidence::pooled_cosine;
use super::super::identity::{coalesce, intersect, shared, subtract, total, union};
use super::super::store::Stretch;
use crate::meeting::MeetingSource;

/// xorshift64*: small, seeded, and the same everywhere.
#[derive(Clone)]
pub(super) struct Rng(u64);

impl Rng {
    pub(super) fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    pub(super) fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    pub(super) fn below(&mut self, n: u64) -> u64 {
        if n == 0 { 0 } else { self.next() % n }
    }

    pub(super) fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }

    pub(super) fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

pub(super) fn seed() -> u64 {
    std::env::var("HEX_SPEAKERS_PROP_SEED")
        .ok()
        .and_then(|seed| seed.parse().ok())
        .unwrap_or(0x5eed_352)
}

fn stretches(rng: &mut Rng) -> Vec<Stretch> {
    let count = rng.below(9);
    (0..count)
        .map(|_| {
            let start = rng.below(2_000);
            // Empty and backwards stretches too: they hold no time.
            let length = rng.below(400) as i64 - 40;
            Stretch {
                source: if rng.chance(70) {
                    MeetingSource::System
                } else {
                    MeetingSource::Microphone
                },
                start_ms: start,
                end_ms: (start as i64 + length).max(0) as u64,
            }
        })
        .collect()
}

/// Milliseconds covered, by brute force over a bitmap per track.
fn covered(stretches: &[Stretch]) -> [Vec<bool>; 2] {
    let mut bits = [vec![false; 2_500], vec![false; 2_500]];
    for stretch in stretches {
        let track = usize::from(stretch.source == MeetingSource::Microphone);
        for ms in stretch.start_ms..stretch.end_ms {
            bits[track][ms as usize] = true;
        }
    }
    bits
}

fn count(bits: &[Vec<bool>; 2]) -> u64 {
    bits.iter().flatten().filter(|bit| **bit).count() as u64
}

#[test]
fn interval_algebra_axioms_hold_over_random_sets() {
    let mut rng = Rng::new(seed());
    for case in 0..2_000 {
        let (a, b, c) = (
            stretches(&mut rng),
            stretches(&mut rng),
            stretches(&mut rng),
        );
        let context = format!("case {case}: a={a:?} b={b:?} c={c:?}");
        let ca = coalesce(a.clone());
        // Coalesce: idempotent, sorted per track, disjoint and not touching,
        // no empty stretch, same coverage.
        assert_eq!(coalesce(ca.clone()), ca, "{context}");
        for pair in ca.windows(2) {
            if pair[0].source == pair[1].source {
                assert!(pair[0].end_ms < pair[1].start_ms, "{context}");
            }
        }
        assert!(ca.iter().all(|s| s.end_ms > s.start_ms), "{context}");
        assert_eq!(covered(&ca), covered(&a), "{context}");
        assert_eq!(total(&a), count(&covered(&a)), "{context}");

        // total(a) == shared(a, b) + total(a - b).
        let a_minus_b = subtract(&a, &b);
        assert_eq!(total(&a), shared(&a, &b) + total(&a_minus_b), "{context}");
        assert_eq!(shared(&a_minus_b, &b), 0, "{context}");
        // shared is symmetric, and is the total of the intersection.
        assert_eq!(shared(&a, &b), shared(&b, &a), "{context}");
        let ab = intersect(&a, &b);
        assert_eq!(total(&ab), shared(&a, &b), "{context}");
        assert_eq!(ab, intersect(&b, &a), "{context}");
        // The intersection lies in both; growing b never shrinks it.
        assert_eq!(subtract(&ab, &a), Vec::<Stretch>::new(), "{context}");
        assert_eq!(subtract(&ab, &b), Vec::<Stretch>::new(), "{context}");
        let bc = union(&b, &c);
        assert!(shared(&a, &bc) >= shared(&a, &b), "{context}");
        assert_eq!(subtract(&ab, &intersect(&a, &bc)), Vec::new(), "{context}");
        // Union covers exactly both; inclusion–exclusion.
        let ab_union = union(&a, &b);
        assert_eq!(
            total(&ab_union) + shared(&a, &b),
            total(&a) + total(&b),
            "{context}"
        );
        // Bitmap model of subtract and intersect.
        let (bits_a, bits_b) = (covered(&a), covered(&b));
        let mut minus = bits_a.clone();
        let mut both = bits_a.clone();
        for track in 0..2 {
            for ms in 0..2_500 {
                minus[track][ms] = bits_a[track][ms] && !bits_b[track][ms];
                both[track][ms] = bits_a[track][ms] && bits_b[track][ms];
            }
        }
        assert_eq!(covered(&a_minus_b), minus, "{context}");
        assert_eq!(covered(&ab), both, "{context}");
    }
}

fn adversarial_float(rng: &mut Rng) -> f32 {
    match rng.below(10) {
        0 => f32::NAN,
        1 => {
            if rng.chance(50) {
                f32::INFINITY
            } else {
                f32::NEG_INFINITY
            }
        }
        2 => 0.0,
        3 => -0.0,
        4 => f32::MIN_POSITIVE / (1 + rng.below(1_000)) as f32,
        5 => (rng.unit() as f32 - 0.5) * 2e30,
        6 => f32::MAX * if rng.chance(50) { 1.0 } else { -1.0 },
        _ => rng.unit() as f32 * 2.0 - 1.0,
    }
}

fn vector(rng: &mut Rng, len: usize) -> Vec<f32> {
    let wild = rng.chance(40);
    (0..len)
        .map(|_| {
            if wild && rng.chance(30) {
                adversarial_float(rng)
            } else if rng.chance(15) {
                (rng.unit() as f32 - 0.5) * 2e30
            } else if rng.chance(10) {
                f32::MIN_POSITIVE / 3.0
            } else {
                rng.unit() as f32 * 2.0 - 1.0
            }
        })
        .collect()
}

/// Counterexample found by this suite: `evidence::unit` squared in f32, so
/// an embedding of 1e30-scale values overflowed to an infinite norm and
/// pooled to NaN or to zeros (a cosine of 0 for a voice that was the same
/// direction); a subnormal one underflowed to a zero norm.
#[test]
fn pooled_cosine_is_finite_and_bounded_for_any_floats() {
    let mut rng = Rng::new(seed() ^ 0xc051);
    for case in 0..3_000 {
        let len = 1 + rng.below(6) as usize;
        let pieces: Vec<(u64, u64)> = (0..1 + rng.below(4))
            .map(|_| {
                let start = rng.below(10_000);
                (start, start + rng.below(3_000))
            })
            .collect();
        let vectors: Vec<Option<Vec<f32>>> = pieces
            .iter()
            .map(|_| rng.chance(85).then(|| vector(&mut rng, len)))
            .collect();
        let voice = vector(&mut rng, len);
        if let Some(cosine) = pooled_cosine(&pieces, &vectors, &voice) {
            assert!(
                cosine.is_finite() && (-1.0001..=1.0001).contains(&cosine),
                "case {case}: {cosine} from {pieces:?} {vectors:?} {voice:?}"
            );
        }
    }
    // Scale never changes direction: a huge or a tiny copy of the voice is
    // the same voice.
    for scale in [1e30_f32, 1e-30, 1e-40, 3e38] {
        let voice = [0.6_f32, 0.8];
        let scaled = vec![0.6 * scale, 0.8 * scale];
        let cosine = pooled_cosine(&[(0, 1_000)], &[Some(scaled)], &voice);
        assert!(
            cosine.is_some_and(|c| (c - 1.0).abs() < 1e-4),
            "scale {scale}: {cosine:?}"
        );
    }
}

#[cfg(unix)]
mod protocol_3 {
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    use super::super::super::engine::Gate;
    use super::super::super::worker::Worker;
    use super::Rng;

    fn worker(body: &str) -> (std::path::PathBuf, std::path::PathBuf) {
        use std::os::unix::fs::PermissionsExt;
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let folder = std::env::temp_dir().join(format!(
            "hex-speaker-prop-worker-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("worker.sh");
        std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        (folder, path)
    }

    /// Noise a protocol 3 worker may send before the answer a request waits
    /// on, none of which may end or fail it: progress, unknown events,
    /// non-terminal refusals of other requests, late answers of other
    /// generations.
    fn noise(rng: &mut Rng) -> String {
        let mut lines = Vec::new();
        for _ in 0..rng.below(5) {
            lines.push(match rng.below(4) {
                0 => r#"echo '{"event":"progress","done_sec":0.5,"total_sec":1.0}'"#.to_string(),
                1 => r#"echo '{"event":"something_new","x":1}'"#.to_string(),
                2 => format!(
                    r#"echo '{{"event":"error","code":"bad_request","rejected":true,"terminal":false,"id":"other-{}","message":"no"}}'"#,
                    rng.below(1_000)
                ),
                _ => r#"echo '{"event":"progress","done_sec":0.9,"total_sec":1.0,"generation":"g-old"}'"#.to_string(),
            });
        }
        lines.join("\n       ")
    }

    fn script(attribution: &str, embeddings: &str, rng: &mut Rng) -> String {
        format!(
            r#"echo '{{"event":"ready","protocol":3,"protocol_minor":1}}'
while read line; do
  case "$line" in
    *'"op":"attribute"'*) {}
       echo '{attribution}';;
    *'"op":"embed"'*) echo '{{"event":"queued","generation":"g-embed"}}'
       {}
       echo '{embeddings}';;
    *'"op":"shutdown"'*) exit 0;;
  esac
done"#,
            noise(rng),
            noise(rng)
        )
    }

    const GOOD_ATTRIBUTION: &str = r#"{"event":"attribution","generation":"g-1","results":[{"start":0.0,"end":1.0,"speaker":1}]}"#;
    const GOOD_EMBEDDINGS: &str = r#"{"event":"embeddings","generation":"g-embed","terminal":true,"model_sha256":"m","vectors":[[1.0,0.0]]}"#;

    #[test]
    fn protocol_3_answers_need_their_generation_and_model_and_noise_never_ends_a_run() {
        let mut rng = Rng::new(super::seed() ^ 0x3);
        let cancelled = AtomicBool::new(false);
        let gate = Gate::new(&cancelled);
        let attributions = [
            (GOOD_ATTRIBUTION, true),
            (
                r#"{"event":"attribution","results":[{"start":0.0,"end":1.0,"speaker":1}]}"#,
                false,
            ),
            (
                r#"{"event":"attribution","generation":"g-old","results":[{"start":0.0,"end":1.0,"speaker":1}]}"#,
                false,
            ),
        ];
        let embeddings = [
            (GOOD_EMBEDDINGS, true),
            (
                r#"{"event":"embeddings","terminal":true,"model_sha256":"m","vectors":[[1.0,0.0]]}"#,
                false,
            ),
            (
                r#"{"event":"embeddings","generation":"g-embed","terminal":true,"vectors":[[1.0,0.0]]}"#,
                false,
            ),
            (
                r#"{"event":"embeddings","generation":"g-other","terminal":true,"model_sha256":"m","vectors":[[1.0,0.0]]}"#,
                false,
            ),
        ];
        for case in 0..24 {
            let (attribution, attribution_ok) =
                attributions[rng.below(attributions.len() as u64) as usize];
            let (embedded, embedded_ok) = embeddings[rng.below(embeddings.len() as u64) as usize];
            let (folder, path) = worker(&script(attribution, embedded, &mut rng));
            let mut worker = match Worker::spawn(&path, &[], &gate) {
                Ok(worker) => worker,
                Err(_) => panic!("case {case}: the worker should start"),
            };
            worker.silence = Duration::from_secs(3);
            let answered = worker.attribute("job", Some("g-1"), &[(0.0, 1.0)], &gate);
            assert_eq!(
                answered.is_ok(),
                attribution_ok,
                "case {case}: attribution {attribution}"
            );
            if answered.is_ok() {
                let got = worker.embed(
                    "line",
                    std::path::Path::new("source.wav"),
                    &[(0.0, 1.0)],
                    &gate,
                );
                assert_eq!(
                    got.is_ok(),
                    embedded_ok,
                    "case {case}: embeddings {embedded}"
                );
            }
            drop(worker);
            let _ = std::fs::remove_dir_all(folder);
        }
    }
}
