//! `hex meetings speakers`: who said what in a finished meeting (Labs ›
//! Speakers in meetings). Listing reads the meetings folder here, like
//! `hex meetings show`; every correction is a control command the running
//! Hex carries out through the pane's own code, so it is the one writer.

use std::io::Write;

use clap::Subcommand;
use color_eyre::eyre::{Result, eyre};

use crate::meeting::query::{Library, Meeting};
use crate::meeting::speakers::{Fix, Target};
use crate::meeting::{MeetingSource, TranscriptEntryKey, Voice};

#[derive(Subcommand, Debug, Clone)]
pub enum SpeakersAction {
    /// Name a speaker for this meeting.
    Rename { speaker: u32, name: String },
    /// Clear a speaker's name; it reads "Speaker N" again.
    ClearName { speaker: u32 },
    /// Give lines to a speaker, or to a new one (`new`).
    Assign {
        /// A speaker's number, or `new`.
        to: String,
        /// A line as `show --json` lists it: `system:<start_ms>-<end_ms>` or
        /// `microphone:<start_ms>-<end_ms>`. Repeat for more lines.
        #[arg(long = "line", required = true)]
        lines: Vec<String>,
    },
    /// Same person as: every line of FROM becomes INTO's.
    Merge { from: u32, into: u32 },
    /// Move some of a speaker's lines to a new speaker.
    Split {
        speaker: u32,
        #[arg(long = "line", required = true)]
        lines: Vec<String>,
    },
    /// Mark the speaker who is you, or `none`.
    Me { speaker: String },
    /// Take back the latest correction.
    Undo,
    /// Answer an identity question as `show` lists it: is that voice its
    /// speaker (`yes`) or not (`no`)?
    Answer { question: u64, answer: String },
    /// Settle a line given to someone that the transcript has since split
    /// or rewritten, as `show` lists it: give it the lines there now, or
    /// `--none` to let it go.
    Settle {
        /// The orphaned line as `show --json` lists it.
        line: String,
        #[arg(long = "to")]
        lines: Vec<String>,
        #[arg(long)]
        none: bool,
    },
    /// "Keep what I confirmed, treat the rest as new voices": close these
    /// open questions (as `show` lists them) without changing who said
    /// anything; `undo` reopens them all.
    KeepConfirmed {
        #[arg(required = true)]
        questions: Vec<u64>,
    },
    /// Tell the speakers apart from the meeting's kept audio, keeping every
    /// correction.
    Analyze,
}

/// The correction an action asks the running Hex for; `None` for Analyze.
pub fn fix_of(action: &SpeakersAction) -> Result<Option<Fix>> {
    Ok(Some(match action {
        SpeakersAction::Rename { speaker, name } => Fix::Rename {
            speaker: *speaker,
            name: name.clone(),
            remember: false,
        },
        SpeakersAction::ClearName { speaker } => Fix::ClearName { speaker: *speaker },
        SpeakersAction::Assign { to, lines } => Fix::Assign {
            lines: lines
                .iter()
                .map(|line| parse_line(line))
                .collect::<Result<_>>()?,
            to: match to.as_str() {
                "new" => Target::New,
                number => Target::Speaker(
                    number
                        .parse()
                        .map_err(|_| eyre!("give a speaker's number or `new`, not {number:?}"))?,
                ),
            },
        },
        SpeakersAction::Merge { from, into } => Fix::Merge {
            from: *from,
            into: *into,
        },
        SpeakersAction::Split { speaker, lines } => Fix::Split {
            speaker: *speaker,
            lines: lines
                .iter()
                .map(|line| parse_line(line))
                .collect::<Result<_>>()?,
        },
        SpeakersAction::Me { speaker } => Fix::Me {
            speaker: match speaker.as_str() {
                "none" => None,
                number => Some(
                    number
                        .parse()
                        .map_err(|_| eyre!("give a speaker's number or `none`, not {number:?}"))?,
                ),
            },
        },
        SpeakersAction::Undo => Fix::Undo,
        SpeakersAction::Answer { question, answer } => Fix::Answer {
            question: *question,
            yes: match answer.as_str() {
                "yes" => true,
                "no" => false,
                other => return Err(eyre!("Answer yes or no, not {other}")),
            },
        },
        SpeakersAction::Settle { line, lines, none } => {
            if *none != lines.is_empty() {
                return Err(eyre!("Give the lines there now with --to, or --none"));
            }
            Fix::Settle {
                line: serde_json::from_str(line)
                    .map_err(|error| eyre!("That is not a line `show --json` lists: {error}"))?,
                lines: lines
                    .iter()
                    .map(|line| parse_line(line))
                    .collect::<Result<_>>()?,
            }
        }
        SpeakersAction::KeepConfirmed { questions } => Fix::Resolve {
            questions: questions.clone(),
        },
        SpeakersAction::Analyze => return Ok(None),
    }))
}

/// `system:12000-14500` (or `microphone:…`) as a line key.
pub fn parse_line(line: &str) -> Result<TranscriptEntryKey> {
    let bad = || eyre!("a line is `system:<start_ms>-<end_ms>` or `microphone:…`, not {line:?}");
    let (source, span) = line.split_once(':').ok_or_else(bad)?;
    let (start, end) = span.split_once('-').ok_or_else(bad)?;
    Ok(TranscriptEntryKey {
        source: match source {
            "system" => MeetingSource::System,
            "microphone" => MeetingSource::Microphone,
            _ => return Err(bad()),
        },
        start_ms: start.trim().parse().map_err(|_| bad())?,
        end_ms: end.trim().parse().map_err(|_| bad())?,
    })
}

/// `hex meetings speakers <id>`: the speakers and the lines worth checking.
pub fn show(library: &Library, meeting: &Meeting, json: bool, out: &mut impl Write) -> Result<()> {
    let _ = library;
    let voices = &meeting.voices;
    let to_check: Vec<_> = meeting
        .entries
        .iter()
        .filter(|entry| {
            matches!(
                entry.voice,
                Some(Voice::Unclear | Voice::Overlap | Voice::Multiple)
            )
        })
        .collect();
    if json {
        let value = serde_json::json!({
            "version": 1,
            "meeting": meeting.id,
            "speakers": voices.speakers().iter().map(|speaker| serde_json::json!({
                "id": speaker.id, "label": speaker.label.english(), "name": speaker.name,
                "source": speaker.source, "lines": speaker.lines, "me": speaker.me,
            })).collect::<Vec<_>>(),
            "to_check": to_check.iter().map(|entry| serde_json::json!({
                "line": line_name(entry), "label": voices.label_of(entry).english(),
                "candidates": voices.attribution(entry).map(|found| found.candidates.clone()),
                "text": entry.text,
            })).collect::<Vec<_>>(),
            "review": voices.review.iter().map(|item| serde_json::json!({
                "question": item.question,
                "kind": item.kind,
                "speaker": item.speaker, "label": item.label.english(),
                "candidate": item.candidate.as_ref().map(|(id, label)| serde_json::json!({
                    "id": id, "label": label.english(),
                })),
                "sample": item.sample,
                "lines": item.lines.iter().map(|key| key_name(*key)).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
            "orphans": voices.orphans.iter().map(|orphan| serde_json::json!({
                "line": orphan.line, "words": orphan.words,
                "speaker": orphan.speaker, "label": orphan.label.english(),
                "now": orphan.now.iter().map(|key| key_name(*key)).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
            "undo": voices.undo,
            "revision": voices.revision,
            "error": voices.error,
            "export_error": voices.export_error,
        });
        serde_json::to_writer_pretty(&mut *out, &value)?;
        writeln!(out)?;
        return Ok(());
    }
    if voices.speakers().is_empty() {
        writeln!(out, "{} has no speakers told apart.", meeting.id)?;
    }
    for speaker in voices.speakers() {
        let lines = if speaker.lines == 1 { "line" } else { "lines" };
        writeln!(
            out,
            "{} · {} · {} {lines}",
            speaker.id,
            speaker.label.english(),
            speaker.lines
        )?;
    }
    for entry in to_check {
        writeln!(
            out,
            "check {} {}: {}",
            line_name(entry),
            voices.label_of(entry).english(),
            entry.text
        )?;
    }
    for item in &voices.review {
        if item.kind == crate::meeting::speakers::QuestionKind::Unheard {
            writeln!(
                out,
                "ask {}: confirmed as {} ({}), but the latest analysis heard no one there or couldn't tell; still them? answer with: answer {} yes|no",
                item.question,
                item.label.english(),
                item.speaker,
                item.question
            )?;
            continue;
        }
        let voice = item.candidate.as_ref().map_or_else(
            || "a voice the latest analysis didn't hear".to_string(),
            |(id, label)| format!("{id} ({})", label.english()),
        );
        writeln!(
            out,
            "ask {}: is {voice} {} ({})? answer with: answer {} yes|no",
            item.question,
            item.label.english(),
            item.speaker,
            item.question
        )?;
    }
    if !voices.review.is_empty() {
        writeln!(
            out,
            "or keep what you confirmed and treat the rest as new voices: keep-confirmed {}",
            voices
                .review
                .iter()
                .map(|item| item.question.to_string())
                .collect::<Vec<_>>()
                .join(" ")
        )?;
    }
    for orphan in &voices.orphans {
        writeln!(
            out,
            "settle: a line given to {} ({}) changed in the transcript: {}",
            orphan.label.english(),
            orphan.speaker,
            orphan.words.as_deref().unwrap_or("(words not kept)")
        )?;
    }
    if let Some(error) = &voices.error {
        writeln!(out, "last run: {error}")?;
    }
    Ok(())
}

fn line_name(entry: &crate::meeting::TranscriptEntry) -> String {
    key_name(TranscriptEntryKey::of(entry))
}

fn key_name(key: TranscriptEntryKey) -> String {
    let source = match key.source {
        MeetingSource::System => "system",
        MeetingSource::Microphone => "microphone",
    };
    format!("{source}:{}-{}", key.start_ms, key.end_ms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_are_named_by_source_and_exact_span() {
        assert_eq!(
            parse_line("system:12000-14500").unwrap(),
            TranscriptEntryKey {
                source: MeetingSource::System,
                start_ms: 12_000,
                end_ms: 14_500
            }
        );
        assert!(parse_line("them:1-2").is_err());
        assert!(parse_line("system:12000").is_err());
    }

    #[test]
    fn every_action_but_analyze_asks_for_a_correction() {
        let assign = SpeakersAction::Assign {
            to: "new".into(),
            lines: vec!["microphone:0-900".into()],
        };
        assert!(matches!(
            fix_of(&assign).unwrap(),
            Some(Fix::Assign {
                to: Target::New,
                ..
            })
        ));
        assert_eq!(
            fix_of(&SpeakersAction::Me {
                speaker: "none".into()
            })
            .unwrap(),
            Some(Fix::Me { speaker: None })
        );
        assert!(
            fix_of(&SpeakersAction::Me {
                speaker: "me".into()
            })
            .is_err()
        );
        assert_eq!(fix_of(&SpeakersAction::Analyze).unwrap(), None);
    }
}
