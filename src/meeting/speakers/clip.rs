//! A remembered person's saved voice: up to [`CLIP_MS`] of clean speech from
//! the first meeting they were confirmed in, kept as `people/<id>.wav` beside
//! [`super::people::FILE`] (16 kHz mono 16-bit PCM, about 128 KB), so the
//! People list can play them after that meeting's audio expired. Forgetting
//! the person deletes it.

use std::io::{BufReader, Cursor};
use std::path::{Path, PathBuf};

use color_eyre::eyre::{Result, eyre};

use super::projection::{Replay, samples};
use super::store::SpeakerFile;

/// The longest saved clip.
pub(super) const CLIP_MS: u64 = 4_000;
/// The rate, channels, and depth a clip is written in.
const RATE: u32 = 16_000;
/// The folder beside the people file that holds the clips.
const FOLDER: &str = "people";

/// Where person `id`'s clip lives beside the people file at `people`.
/// `None` for an id that isn't one Hex hands out (no path ever leaves the
/// folder).
pub(super) fn path_of(people: &Path, id: &str) -> Option<PathBuf> {
    let plain = !id.is_empty()
        && id.len() <= 64
        && id
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || character == '-');
    plain.then(|| {
        people
            .parent()
            .unwrap_or(Path::new("."))
            .join(FOLDER)
            .join(format!("{id}.wav"))
    })
}

/// Saves person `id`'s clip from `speaker` of the meeting in `directory`
/// (whose speakers file is `file`), unless they already have one. Fails
/// when the meeting's audio is gone or holds no clean speech of them.
pub(super) fn keep(
    people: &Path,
    id: &str,
    directory: &Path,
    file: &SpeakerFile,
    speaker: u32,
) -> Result<()> {
    let target = path_of(people, id).ok_or_else(|| eyre!("not a person id"))?;
    if target.is_file() {
        return Ok(());
    }
    let replay = Replay::of(file);
    let stretches = samples(file, &replay)
        .remove(&replay.root(speaker))
        .unwrap_or_default();
    let (track, ranges) =
        super::sample_clip(directory, &stretches).map_err(|reason| eyre!(reason))?;
    write(&target, &track, &ranges)
}

/// Writes the first [`CLIP_MS`] of `ranges` (milliseconds into the WAV file
/// `track`) to `target`, mixed to mono and resampled to 16 kHz.
pub(super) fn write(target: &Path, track: &Path, ranges: &[(u64, u64)]) -> Result<()> {
    let mono = read(track, ranges)?;
    if mono.is_empty() {
        return Err(eyre!("no speech to keep"));
    }
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut bytes = Cursor::new(Vec::new());
    {
        let mut writer = hound::WavWriter::new(&mut bytes, spec)?;
        for sample in &mono {
            writer.write_sample((sample.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16)?;
        }
        writer.finalize()?;
    }
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent)?;
    }
    crate::durable::write_private(target, bytes.get_ref())?;
    Ok(())
}

/// Up to [`CLIP_MS`] of `ranges` of `track` as 16 kHz mono samples.
fn read(track: &Path, ranges: &[(u64, u64)]) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::new(BufReader::new(std::fs::File::open(track)?))?;
    let spec = reader.spec();
    let rate = u64::from(spec.sample_rate.max(1));
    let channels = usize::from(spec.channels.max(1));
    let frames = u64::from(reader.duration());
    let mut left = CLIP_MS;
    let mut mono = Vec::new();
    for (start, end) in ranges {
        if left == 0 {
            break;
        }
        let end = (*end).min(start + left);
        let (from, to) = (
            (start * rate / 1_000).min(frames),
            (end * rate / 1_000).min(frames),
        );
        if to <= from {
            continue;
        }
        left -= end.saturating_sub(*start);
        reader.seek(from as u32)?;
        let count = (to - from) as usize * channels;
        let interleaved: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
            (hound::SampleFormat::Float, _) => reader
                .samples::<f32>()
                .take(count)
                .collect::<Result<_, _>>()?,
            (hound::SampleFormat::Int, bits) => {
                let scale = (1_i64 << (bits.clamp(1, 32) - 1)) as f32;
                reader
                    .samples::<i32>()
                    .take(count)
                    .map(|sample| sample.map(|value| value as f32 / scale))
                    .collect::<Result<_, _>>()?
            }
        };
        let frames: Vec<f32> = interleaved
            .chunks(channels)
            .map(|frame| frame.iter().sum::<f32>() / frame.len() as f32)
            .collect();
        mono.extend(resample(&frames, spec.sample_rate.max(1), RATE));
    }
    Ok(mono)
}

/// `samples` at `from` Hz as `to` Hz, by linear interpolation (speech for a
/// short preview, not a master).
fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || samples.len() < 2 {
        return samples.to_vec();
    }
    let out = (samples.len() as u64 * u64::from(to) / u64::from(from)) as usize;
    let step = f64::from(from) / f64::from(to);
    (0..out)
        .map(|index| {
            let at = index as f64 * step;
            let base = at.floor() as usize;
            let next = (base + 1).min(samples.len() - 1);
            let weight = (at - base as f64) as f32;
            samples[base.min(samples.len() - 1)] * (1.0 - weight) + samples[next] * weight
        })
        .collect()
}
