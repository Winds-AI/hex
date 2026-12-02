use super::*;
use crate::transcription::models::{
    AUTO_LANGUAGE, HINGLISH_LANGUAGE, LANGUAGES, Recommendation, TranscriptionModelId,
    TranscriptionSelection, choices_for_runtime, definition, is_known_language, language_name,
    menu_order, recommended_selection, validate,
};

fn romanized(text: &str) -> String {
    let mut transcript = transcribe_cpp::Transcript {
        text: text.into(),
        ..Default::default()
    };
    clean_transcript(&mut transcript);
    transcript.text
}

fn word(text: &str) -> String {
    clean_word(text).unwrap_or_default()
}

// --- the language ---------------------------------------------------------

#[test]
fn hinglish_is_listed_right_after_hindi_and_is_a_known_language() {
    let position = |code: &str| LANGUAGES.iter().position(|(listed, _)| *listed == code);
    assert_eq!(position(HINGLISH_LANGUAGE), position("hi").map(|hi| hi + 1));
    assert_eq!(language_name(HINGLISH_LANGUAGE), "Hinglish (Romanized)");
    assert!(is_known_language(HINGLISH_LANGUAGE));
    let ordered = menu_order(&["hu", HINGLISH_LANGUAGE, "hi", "he"]);
    assert_eq!(ordered, ["he", "hi", HINGLISH_LANGUAGE, "hu"]);
}

#[test]
fn only_models_that_hear_hindi_and_english_by_themselves_support_hinglish() {
    use TranscriptionModelId::*;
    for model in [WhisperLargeV3Turbo, Qwen3Asr06B, Nemotron35Asr] {
        assert!(
            definition(model).supports_language(HINGLISH_LANGUAGE),
            "{model:?}"
        );
    }
    for model in [
        ParakeetUnifiedEnglish,
        ParakeetV2,
        ParakeetV3,
        Orukeet,
        IvritWhisperLargeV3Turbo,
        SenseVoiceSmall,
        CohereTranscribe,
        GigaAmV3,
        NbWhisperMedium,
        KbWhisperMedium,
        GraniteSpeech5,
        AppleSpeech,
    ] {
        assert!(
            !definition(model).supports_language(HINGLISH_LANGUAGE),
            "{model:?}"
        );
    }
}

#[test]
fn hinglish_is_never_sent_to_the_engine() {
    use TranscriptionModelId::*;
    for model in [WhisperLargeV3Turbo, Qwen3Asr06B, Nemotron35Asr] {
        let definition = definition(model);
        assert_eq!(
            definition.runtime_language_hint(HINGLISH_LANGUAGE),
            None,
            "{model:?}"
        );
        assert_eq!(definition.runtime_language_hint(AUTO_LANGUAGE), None);
    }
    // Hindi itself is untouched.
    assert_eq!(
        definition(WhisperLargeV3Turbo).runtime_language_hint("hi"),
        Some("hi")
    );
}

#[test]
fn hinglish_recommends_qwen_with_whisper_for_vocabulary_and_hindi_is_unchanged() {
    let selection = recommended_selection(HINGLISH_LANGUAGE);
    assert_eq!(selection.model, TranscriptionModelId::Qwen3Asr06B);
    assert_eq!(selection.language, HINGLISH_LANGUAGE);
    assert!(validate(&selection).is_ok());
    let choices = |language: &str| {
        choices_for_runtime(language)
            .into_iter()
            .map(|choice| (choice.model.id, choice.recommendation))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        choices(HINGLISH_LANGUAGE),
        [
            (
                TranscriptionModelId::Qwen3Asr06B,
                Recommendation::Recommended
            ),
            (
                TranscriptionModelId::WhisperLargeV3Turbo,
                Recommendation::Vocabulary
            ),
        ]
    );
    assert_eq!(choices(HINGLISH_LANGUAGE), choices("hi"));
}

#[test]
fn a_model_that_cannot_hear_hindi_is_refused_for_hinglish() {
    let refused = validate(&TranscriptionSelection {
        model: TranscriptionModelId::ParakeetV3,
        language: HINGLISH_LANGUAGE.into(),
    });
    assert!(refused.is_err());
}

// --- words ----------------------------------------------------------------

#[test]
fn everyday_hindi_words_are_spelled_the_way_people_type_them() {
    for (devanagari, typed) in [
        ("नहीं", "nahi"),
        ("में", "mein"),
        ("मैं", "main"),
        ("हाँ", "haan"),
        ("तो", "toh"),
        ("यह", "yeh"),
        ("वो", "woh"),
        ("क्या", "kya"),
        ("क्यों", "kyun"),
        ("ठीक", "theek"),
        ("अच्छा", "accha"),
        ("चाहिए", "chahiye"),
        ("सिर्फ", "sirf"),
        ("बहुत", "bahut"),
        ("करना", "karna"),
        ("है", "hai"),
        ("हैं", "hain"),
        ("हूँ", "hoon"),
        ("लेकिन", "lekin"),
        ("मैंने", "maine"),
        ("आज", "aaj"),
        ("परसों", "parson"),
        ("भेजी", "bheji"),
        ("हफ्ते", "hafte"),
        ("पिछले", "pichhle"),
        ("पर", "par"),
        ("पे", "pe"),
        ("की", "ki"),
    ] {
        assert_eq!(word(devanagari), typed, "{devanagari}");
    }
}

#[test]
fn spelling_variants_of_a_listed_word_find_it() {
    // Chandrabindu or anusvara, a nukta or none, and a precomposed nukta letter.
    assert_eq!(word("हां"), "haan");
    assert_eq!(word("कहां"), "kahan");
    assert_eq!(word("हूं"), "hoon");
    assert_eq!(word("थो\u{095C}ा"), "thoda");
    assert_eq!(word("थो\u{0921}\u{093C}ा"), "thoda");
    assert_eq!(word("ऑफ़िस"), "office");
    assert_eq!(word("सिर्फ\u{093C}"), "sirf");
}

#[test]
fn english_words_in_devanagari_go_back_to_english() {
    for (devanagari, english) in [
        ("मीटिंग", "meeting"),
        ("ऑफिस", "office"),
        ("डेटा", "data"),
        ("शीट", "sheet"),
        ("रिपोर्ट", "report"),
        ("प्रोजेक्ट", "project"),
        ("क्लाइंट", "client"),
        ("फीवर", "fever"),
        ("पॉइजनिंग", "poisoning"),
        ("सैटरडे", "Saturday"),
        ("ईमेल", "email"),
        ("ट्राय", "try"),
    ] {
        assert_eq!(word(devanagari), english, "{devanagari}");
    }
}

#[test]
fn other_words_are_spelled_by_the_letters_with_hindis_schwa_deletion() {
    for (devanagari, typed) in [
        // A final `a` goes; a middle one goes between two sounded vowels.
        ("कमल", "kamal"),
        ("जनता", "janta"),
        ("चलना", "chalna"),
        ("पढ़ना", "padhna"),
        ("समझदार", "samajhdar"),
        ("दुकान", "dukan"),
        ("किताब", "kitab"),
        ("शादी", "shaadi"),
        // A conjunct, nukta letters, and the nasals.
        ("ज्ञान", "gyaan"),
        ("बच्चा", "bachcha"),
        ("इच्छा", "ichha"),
        ("फ़ोन", "fon"),
        ("बड़ा", "bada"),
        ("ज़रा", "zara"),
        ("क़ीमत", "qeemat"),
        ("संपर्क", "sampark"),
        ("गंगा", "ganga"),
        ("अंदर", "andar"),
        ("आँख", "aankh"),
        ("करें", "karein"),
    ] {
        assert_eq!(word(devanagari), typed, "{devanagari}");
    }
}

#[test]
fn the_danda_is_a_full_stop_even_inside_a_word_and_digits_are_ascii() {
    assert_eq!(word("है।"), "hai.");
    assert_eq!(word("नहीं॥"), "nahi.");
    assert_eq!(word("हैं।नहीं"), "hain.nahi");
    assert_eq!(word("।"), ".");
    assert_eq!(word("२०२६"), "2026");
    assert_eq!(word("१२३४५६७८९०"), "1234567890");
    assert_eq!(word("५०%"), "50%");
    assert_eq!(word("तीन३"), "teen3");
}

#[test]
fn latin_stays_exactly_as_it_is_around_devanagari() {
    assert_eq!(word("meeting"), "meeting");
    assert_eq!(
        word("https://example.com/a?b=1"),
        "https://example.com/a?b=1"
    );
    assert_eq!(word("user@example.org,"), "user@example.org,");
    assert_eq!(word("Café"), "Café");
    assert_eq!(word("(नहीं?)"), "(nahi?)");
    assert_eq!(word("Q3में"), "Q3mein");
}

#[test]
fn every_lexicon_entry_is_devanagari_unique_and_not_the_sentinel() {
    for table in [TYPED_WORDS, LOANWORDS] {
        let words: Vec<&str> = table.split_whitespace().collect();
        assert_eq!(words.len() % 2, 0, "a table is Devanagari and Latin pairs");
        for pair in words.chunks_exact(2) {
            assert!(
                pair[0].chars().all(is_devanagari) && pair[1].is_ascii(),
                "{pair:?}"
            );
            assert!(
                !pair[0]
                    .chars()
                    .any(|c| matches!(c, '\u{0958}'..='\u{095F}'))
            );
            assert!(!has_nan(pair[1]), "{pair:?}");
        }
    }
    let all: Vec<&str> = TYPED_WORDS
        .split_whitespace()
        .chain(LOANWORDS.split_whitespace())
        .collect();
    let keys: Vec<String> = all.chunks_exact(2).map(|pair| canonical(pair[0])).collect();
    assert_eq!(LEXICON.len(), keys.len(), "no two entries share a spelling");
}

// --- the sentinel and stray letters ----------------------------------------

#[test]
fn only_the_lowercase_sentinel_word_is_dropped() {
    for sentinel in ["nan", "nan.", "nan?", "nannannan", "(nan)", "nan,", " nan"] {
        assert_eq!(clean_word(sentinel), None, "{sentinel:?}");
    }
    for real in [
        "Nan",
        "NaN",
        "NAN",
        "banana",
        "finance",
        "anand",
        "nanosecond",
        "khana",
        "nano",
        "nan2",
        "nana",
        "ananas",
        "nan.example.com",
    ] {
        assert_eq!(clean_word(real).as_deref(), Some(real), "{real}");
    }
    // The letters of the sentinel never come out of a Devanagari word.
    assert_eq!(clean_word("नन").as_deref(), Some("nun"));
}

#[test]
fn glued_nan_sentinels_are_stripped_without_touching_real_words() {
    assert_eq!(word("ji.nan"), "ji.");
    assert_eq!(word("We.nan"), "We.");
    assert_eq!(word("namaskar,nan"), "namaskar,");
    assert_eq!(word("ok?nan."), "ok?");
    assert_eq!(word("ji.nan.nan"), "ji.");
    assert_eq!(word("ok-nan"), "ok");
    assert_eq!(clean_word("nan-nan"), None);
    assert_eq!(clean_word("nan.nan"), None);
    assert_eq!(romanized("thank you sir ji.nan"), "thank you sir ji.");
    assert_eq!(romanized("We.nan are ready"), "We. are ready");
    for kept in [
        "hello.Nan",
        "foo.nanosecond",
        "app.nanosecond.com",
        "https://example.com/report-nan",
        "docs/file-nan",
        "user@host-nan",
        "banana",
        "finance",
        "Nan",
        "---",
    ] {
        assert_eq!(clean_word(kept).as_deref(), Some(kept), "{kept}");
        assert_eq!(romanized(kept), kept, "{kept}");
    }
}

#[test]
fn a_dropped_sentinel_takes_its_space_and_leaves_the_rest_alone() {
    assert_eq!(romanized("good call nan."), "good call");
    assert_eq!(romanized("nan. good call"), "good call");
    assert_eq!(romanized("good  nan bye"), "good bye");
    assert_eq!(romanized(" nan hello "), " hello ");
    assert_eq!(romanized("nan nannan"), "");
    assert_eq!(romanized("the Nan family"), "the Nan family");
}

#[test]
fn a_stray_letter_is_removed_from_a_word_that_is_otherwise_ours() {
    assert_eq!(word("Room404в"), "Room404");
    assert_eq!(word("amazing.в"), "amazing.");
    assert_eq!(word("404в"), "404");
    assert_eq!(word("हैв"), "hai");
    assert_eq!(word("ok組"), "ok");
    assert_eq!(romanized("Room 404в mein"), "Room 404 mein");
    assert_eq!(romanized("404в"), "404");
    assert_eq!(romanized("amazing.в ok"), "amazing. ok");
}

#[test]
fn a_lone_stray_cjk_cyrillic_or_thai_letter_is_dropped() {
    for stray in ["組", "в", "ก", "組.", "(я)", "한"] {
        assert_eq!(clean_word(stray), None, "{stray}");
    }
    assert_eq!(romanized("thank you 組"), "thank you");
    assert_eq!(romanized("組 thank you"), "thank you");
}

#[test]
fn a_foreign_word_or_symbol_is_not_a_stray() {
    for kept in [
        "привет",
        "مرحبا",
        "你好",
        "Ω",
        "10μs",
        "5kΩ",
        "π",
        "2π",
        "µ",
        "5µm",
        "kΩ",
        "ab組組組",
    ] {
        assert_eq!(clean_word(kept).as_deref(), Some(kept), "{kept}");
    }
}

#[test]
fn a_mostly_foreign_segment_is_kept_whole() {
    let urdu = "یہ ایک ٹیسٹ ہے اور نان۔ nan";
    assert_eq!(romanized(urdu), urdu);
    let russian = "это тест в в ok";
    assert_eq!(romanized(russian), russian);

    let mut transcript = transcribe_cpp::Transcript {
        text: format!("{urdu} ok"),
        segments: vec![
            transcribe_cpp::Segment {
                text: urdu.into(),
                t0_ms: 0,
                t1_ms: 900,
                n_words: 1,
                ..Default::default()
            },
            transcribe_cpp::Segment {
                text: "nan.".into(),
                t0_ms: 900,
                t1_ms: 1000,
                first_word: 1,
                n_words: 1,
                ..Default::default()
            },
        ],
        words: vec![
            transcribe_cpp::Word {
                text: urdu.into(),
                t1_ms: 900,
                ..Default::default()
            },
            transcribe_cpp::Word {
                text: "nan.".into(),
                seg_index: 1,
                t0_ms: 900,
                t1_ms: 1000,
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    clean_transcript(&mut transcript);
    assert_eq!(transcript.text, urdu, "the sentinel segment alone goes");
    assert_eq!(transcript.segments.len(), 1);
    assert_eq!(transcript.segments[0].text, urdu);
    assert_eq!(transcript.words.len(), 1);
    assert_eq!(transcript.words[0].text, urdu);
}

// --- transcripts ----------------------------------------------------------

fn spoken(segments: &[(&str, &[&str])]) -> transcribe_cpp::Transcript {
    let mut transcript = transcribe_cpp::Transcript::default();
    for (index, (text, words)) in segments.iter().enumerate() {
        transcript.segments.push(transcribe_cpp::Segment {
            text: (*text).into(),
            t0_ms: index as i64 * 1000,
            t1_ms: index as i64 * 1000 + 900,
            first_word: transcript.words.len() as i32,
            n_words: words.len() as i32,
            ..Default::default()
        });
        for (at, word) in words.iter().enumerate() {
            transcript.words.push(transcribe_cpp::Word {
                text: (*word).into(),
                t0_ms: index as i64 * 1000 + at as i64 * 100,
                t1_ms: index as i64 * 1000 + at as i64 * 100 + 90,
                seg_index: index as i32,
                ..Default::default()
            });
        }
    }
    transcript.text = segments
        .iter()
        .map(|(text, _)| text.trim())
        .collect::<Vec<_>>()
        .join(" ");
    transcript
}

#[test]
fn text_segments_and_words_all_come_out_romanized_and_in_step() {
    let mut transcript = spoken(&[
        ("मैंने शीट भेजी थी।", &["मैंने", "शीट", "भेजी", "थी।"]),
        ("nan.", &["nan."]),
        ("meeting में नहीं nan", &["meeting", "में", "नहीं", "nan"]),
    ]);
    clean_transcript(&mut transcript);
    assert_eq!(transcript.text, "maine sheet bheji thi. meeting mein nahi");
    assert_eq!(transcript.segments.len(), 2);
    assert_eq!(transcript.segments[0].text, "maine sheet bheji thi.");
    assert_eq!(transcript.segments[1].text, "meeting mein nahi");
    let words: Vec<&str> = transcript.words.iter().map(|w| w.text.as_str()).collect();
    assert_eq!(
        words,
        ["maine", "sheet", "bheji", "thi.", "meeting", "mein", "nahi"]
    );
    assert_eq!(
        transcript
            .segments
            .iter()
            .map(|s| (s.first_word, s.n_words, s.t0_ms, s.t1_ms))
            .collect::<Vec<_>>(),
        [(0, 4, 0, 900), (4, 3, 2000, 2900)]
    );
    assert_eq!(
        transcript
            .words
            .iter()
            .map(|w| w.seg_index)
            .collect::<Vec<_>>(),
        [0, 0, 0, 0, 1, 1, 1]
    );
    // Dropping a word keeps the others' own times.
    assert_eq!(
        (transcript.words[6].t0_ms, transcript.words[6].t1_ms),
        (2200, 2290)
    );
}

#[test]
fn words_without_segments_are_cleaned_with_the_text() {
    let mut transcript = transcribe_cpp::Transcript {
        text: "ठीक है nan।".into(),
        words: ["ठीक", "है", "nan।"]
            .map(|text| transcribe_cpp::Word {
                text: text.into(),
                ..Default::default()
            })
            .into(),
        ..Default::default()
    };
    clean_transcript(&mut transcript);
    assert_eq!(transcript.text, "theek hai");
    assert_eq!(transcript.words.len(), 2);
}

#[test]
fn a_run_of_only_the_sentinel_is_no_speech() {
    let mut transcript = spoken(&[("nan.", &["nan."])]);
    clean_transcript(&mut transcript);
    assert_eq!(transcript, transcribe_cpp::Transcript::default());
    assert_eq!(romanized("nan"), "");
}

#[test]
fn a_clean_transcript_is_not_touched() {
    let mut transcript = spoken(&[(" hello  world ", &[" hello", " world"])]);
    transcript.text = "hello  world".into();
    let before = transcript.clone();
    clean_transcript(&mut transcript);
    assert_eq!(transcript, before);
}

// --- randomized properties -------------------------------------------------

struct Rng(u64);

impl Rng {
    fn case(index: u64) -> Self {
        Self(0x9E37_79B9_7F4A_7C15 ^ (index + 1).wrapping_mul(0xD1B5_4A32_D192_ED03))
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn pick<'a>(&mut self, items: &[&'a str]) -> &'a str {
        items[self.below(items.len())]
    }
}

const CASES: u64 = 600;

const LATIN: &[&str] = &[
    "hello",
    "meeting",
    "office",
    "sheet",
    "bheji",
    "thi",
    "karna",
    "nahi",
    "banana",
    "finance",
    "Nan",
    "anand",
    "nanosecond",
    "khana",
    "https://example.com/a?b=1&c=2",
    "user@example.org",
    "404",
    "3.14",
    "$5,000",
    "(ok)",
    "wait...",
    "don't",
    "naïve",
    "café",
    "Room404",
    "nan2",
    "NaN",
    "e-mail",
    "10%",
    "—",
    "Hello,",
    "world!",
    "can't?",
    "#42",
    "v1.2.3",
    "ok.",
    "Nan.",
];
const DEVANAGARI: &[&str] = &[
    "नहीं",
    "में",
    "मैं",
    "हाँ",
    "मीटिंग",
    "ऑफिस",
    "कमल",
    "समझना",
    "है।",
    "हैं॥",
    "२०२४",
    "आँख",
    "ज्ञान",
    "पढ़ना",
    "क्या?",
    "संपर्क",
    "शीट",
    "भेजी",
    "थी।",
    "ठीक",
    "ट्राय",
];
const SENTINEL: &[&str] = &[
    "nan",
    "nan.",
    "nan?",
    "nannannan",
    "(nan)",
    "nan,",
    "nan-nan",
    "nan.nan",
];
const GLUED_SENTINEL: &[&str] = &["ji.nan", "We.nan", "namaskar,nan", "ok?nan.", "ok-nan"];
const STRAY: &[&str] = &["組", "в", "Room404в", "amazing.в", "я", "ก", "ok組"];
/// Including one-letter words, which a Latin line would lose as strays.
const FOREIGN: &[&str] = &[
    "یہ",
    "ایک",
    "ٹیسٹ",
    "ہے",
    "و",
    "مرحبا",
    "شكرا",
    "это",
    "тест",
    "в",
    "я",
    "привет",
    "спасибо",
    "你好",
    "你",
];

/// A block of Devanagari in any order: marks, matras, and viramas where no
/// letter can take them.
fn soup(rng: &mut Rng) -> String {
    (0..1 + rng.below(8))
        .filter_map(|_| char::from_u32(0x0900 + rng.below(0x80) as u32))
        .collect()
}

fn latin_text(rng: &mut Rng) -> String {
    (0..1 + rng.below(9))
        .map(|_| rng.pick(LATIN))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Latin and Devanagari with sentinels, danda, and at most one stray letter
/// in a segment, so it stays mostly ours.
fn mixed_text(rng: &mut Rng) -> String {
    let mut words = vec!["ok".to_string(), "fine".to_string()];
    let mut strays = 0;
    for _ in 0..rng.below(7) {
        words.push(match rng.below(100) {
            0..=34 => rng.pick(LATIN).to_string(),
            35..=64 => rng.pick(DEVANAGARI).to_string(),
            65..=74 => rng.pick(SENTINEL).to_string(),
            75..=79 => rng.pick(GLUED_SENTINEL).to_string(),
            80..=89 => soup(rng),
            90..=94 if strays == 0 => {
                strays += 1;
                rng.pick(STRAY).to_string()
            }
            _ => format!("{}{}", rng.pick(DEVANAGARI), rng.pick(LATIN)),
        });
    }
    let at = rng.below(words.len());
    words.rotate_left(at);
    words.join(" ")
}

/// At least three foreign letters against at most two of ours.
fn foreign_text(rng: &mut Rng) -> String {
    let mut words: Vec<&str> = (0..3 + rng.below(6)).map(|_| rng.pick(FOREIGN)).collect();
    if rng.below(2) == 0 {
        words.insert(rng.below(words.len() + 1), "ok");
    }
    words.join(" ")
}

fn is_sentinel(word: &str) -> bool {
    has_nan(word)
}

fn texts(transcript: &transcribe_cpp::Transcript) -> Vec<&str> {
    std::iter::once(transcript.text.as_str())
        .chain(transcript.segments.iter().map(|s| s.text.as_str()))
        .chain(transcript.words.iter().map(|w| w.text.as_str()))
        .collect()
}

fn from_texts(segments: &[String], with_words: bool) -> transcribe_cpp::Transcript {
    let borrowed: Vec<(&str, Vec<&str>)> = segments
        .iter()
        .map(|text| {
            let words = if with_words {
                text.split_whitespace().collect()
            } else {
                Vec::new()
            };
            (text.as_str(), words)
        })
        .collect();
    let parts: Vec<(&str, &[&str])> = borrowed
        .iter()
        .map(|(text, words)| (*text, words.as_slice()))
        .collect();
    spoken(&parts)
}

fn cleaned(mut transcript: transcribe_cpp::Transcript) -> transcribe_cpp::Transcript {
    clean_transcript(&mut transcript);
    transcript
}

#[test]
fn property_latin_text_passes_through_byte_for_byte() {
    for case in 0..CASES {
        let mut rng = Rng::case(case);
        let segments: Vec<String> = (0..1 + rng.below(4))
            .map(|_| latin_text(&mut rng))
            .collect();
        let mut transcript = from_texts(&segments, rng.below(2) == 0);
        if rng.below(3) == 0 {
            transcript.segments.clear();
            transcript.text = segments.join("  ");
        }
        assert_eq!(cleaned(transcript.clone()), transcript, "case {case}");
    }
}

#[test]
fn property_cleaning_twice_is_cleaning_once() {
    for case in 0..CASES {
        let mut rng = Rng::case(1_000 + case);
        let segments: Vec<String> = (0..1 + rng.below(4))
            .map(|_| mixed_text(&mut rng))
            .collect();
        let mut transcript = from_texts(&segments, rng.below(3) != 0);
        if rng.below(4) == 0 {
            transcript.segments.clear();
            transcript.text = segments.join(" ");
        }
        let once = cleaned(transcript);
        assert_eq!(cleaned(once.clone()), once, "case {case}");
    }
}

#[test]
fn property_no_devanagari_and_no_sentinel_is_left() {
    for case in 0..CASES {
        let mut rng = Rng::case(2_000 + case);
        let segments: Vec<String> = (0..1 + rng.below(4))
            .map(|_| mixed_text(&mut rng))
            .collect();
        let mut transcript = from_texts(&segments, rng.below(3) != 0);
        if rng.below(4) == 0 {
            transcript.segments.clear();
            transcript.text = segments.join(" ");
        }
        let transcript = cleaned(transcript);
        for text in texts(&transcript) {
            assert!(
                !text.chars().any(is_devanagari),
                "case {case}: Devanagari left in {text:?}"
            );
            assert!(
                !text.split_whitespace().any(is_sentinel),
                "case {case}: sentinel left in {text:?}"
            );
        }
    }
}

#[test]
fn property_a_mostly_foreign_segment_is_never_lost() {
    for case in 0..CASES {
        let mut rng = Rng::case(3_000 + case);
        let segments: Vec<String> = (0..1 + rng.below(4))
            .map(|_| foreign_text(&mut rng))
            .collect();
        let before = from_texts(&segments, rng.below(2) == 0);
        let after = cleaned(before.clone());
        assert_eq!(after, before, "case {case}");
        assert!(after.segments.iter().all(|s| !s.text.trim().is_empty()));
        assert!(!after.text.trim().is_empty(), "case {case}");
    }
}

/// A segment of one kind, with or without its words.
fn segment_of_kind(rng: &mut Rng) -> String {
    match rng.below(5) {
        0 => latin_text(rng),
        1 => rng.pick(SENTINEL).to_string(),
        2 => mixed_text(rng),
        3 => String::new(),
        _ => format!("{} {}", rng.pick(DEVANAGARI), rng.pick(SENTINEL)),
    }
}

#[test]
fn property_segments_and_words_stay_in_step() {
    for case in 0..CASES {
        let mut rng = Rng::case(4_000 + case);
        let segments: Vec<String> = (0..rng.below(7))
            .map(|_| segment_of_kind(&mut rng))
            .collect();
        let before = {
            let mut transcript = from_texts(&segments, true);
            // Some segments carry no words at all.
            let keep: Vec<bool> = segments.iter().map(|_| rng.below(4) != 0).collect();
            let words = std::mem::take(&mut transcript.words);
            let mut kept = Vec::new();
            for (index, segment) in transcript.segments.iter_mut().enumerate() {
                let first = segment.first_word as usize;
                let end = first + segment.n_words as usize;
                segment.first_word = kept.len() as i32;
                if keep[index] {
                    kept.extend(words[first..end].iter().cloned());
                } else {
                    segment.n_words = 0;
                }
            }
            transcript.words = kept;
            transcript
        };
        let after = cleaned(before.clone());

        let mut next_word = 0;
        let mut joined = Vec::new();
        let mut earlier = -1;
        for (index, segment) in after.segments.iter().enumerate() {
            assert!(
                !segment.text.trim().is_empty(),
                "case {case}: empty segment"
            );
            assert!(
                !segment.text.split_whitespace().any(is_sentinel),
                "case {case}: {:?}",
                segment.text
            );
            let original = before
                .segments
                .iter()
                .position(|original| original.t0_ms == segment.t0_ms)
                .unwrap_or_else(|| panic!("case {case}: a segment was invented"));
            assert_eq!(
                before.segments[original].t1_ms, segment.t1_ms,
                "case {case}: segment times"
            );
            assert!(segment.t0_ms > earlier, "case {case}: order");
            earlier = segment.t0_ms;

            let first = segment.first_word as usize;
            let n = segment.n_words as usize;
            assert_eq!(first, next_word, "case {case}: words are contiguous");
            assert!(first + n <= after.words.len(), "case {case}: in bounds");
            next_word = first + n;
            for word in &after.words[first..first + n] {
                assert_eq!(word.seg_index, index as i32, "case {case}: seg_index");
                let own = before.words.iter().any(|w| {
                    (w.t0_ms, w.t1_ms) == (word.t0_ms, word.t1_ms) && w.seg_index == original as i32
                });
                assert!(own, "case {case}: a word's times moved");
            }
            joined.push(segment.text.trim());
        }
        assert_eq!(next_word, after.words.len(), "case {case}: no loose words");
        assert_eq!(after.text, joined.join(" "), "case {case}: text");
    }
}

#[test]
fn property_segment_text_and_words_agree() {
    for case in 0..CASES {
        let mut rng = Rng::case(5_000 + case);
        let segments: Vec<String> = (0..1 + rng.below(5))
            .map(|_| segment_of_kind(&mut rng))
            .collect();
        let after = cleaned(from_texts(&segments, true));
        for segment in &after.segments {
            let first = segment.first_word as usize;
            let end = first + segment.n_words as usize;
            let from_words: Vec<&str> = after.words[first..end]
                .iter()
                .map(|w| w.text.as_str())
                .collect();
            let from_text: Vec<&str> = segment.text.split_whitespace().collect();
            assert_eq!(
                from_words, from_text,
                "case {case}: segment text and timed words diverged"
            );
        }
    }
}

#[test]
fn property_generated_latin_and_latin1_pass_through() {
    const ASCII_AND_LATIN1: &[char] = &[
        'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r',
        's', 't', 'u', 'v', 'w', 'x', 'y', 'z', 'A', 'B', 'C', 'D', 'E', 'F', 'N', 'O', 'P', '0',
        '1', '2', '3', '4', '5', '6', '7', '8', '9', 'é', 'ü', 'ñ', 'ç', 'à', 'ô', '.', ',', '?',
        '!', '-', '_', '/', '@', ':',
    ];
    for case in 0..CASES {
        let mut rng = Rng::case(6_000 + case);
        let mut words = Vec::new();
        for _ in 0..1 + rng.below(10) {
            let w: String = (0..1 + rng.below(10))
                .map(|_| ASCII_AND_LATIN1[rng.below(ASCII_AND_LATIN1.len())])
                .collect();
            if !has_nan(&w) {
                words.push(w);
            }
        }
        if words.is_empty() {
            continue;
        }
        let line = words.join(" ");
        let before = from_texts(&[line], rng.below(2) == 0);
        assert_eq!(cleaned(before.clone()), before, "case {case}");
    }
}

#[test]
fn property_arbitrary_unicode_never_panics() {
    const RANGES: &[(u32, u32)] = &[
        (0x0020, 0x007E),   // ASCII
        (0x00A0, 0x024F),   // Latin-1 & Extended
        (0x0300, 0x036F),   // Combining marks
        (0x0400, 0x04FF),   // Cyrillic
        (0x0600, 0x06FF),   // Arabic/Urdu
        (0x0900, 0x097F),   // Devanagari
        (0x0E00, 0x0E7F),   // Thai
        (0x2000, 0x206F),   // General punctuation + ZWJ/ZWNJ
        (0x4E00, 0x4E80),   // CJK sample
        (0x1F600, 0x1F64F), // Emoji (supplementary plane)
    ];
    for case in 0..CASES {
        let mut rng = Rng::case(7_000 + case);
        let mut segments = Vec::new();
        for _ in 0..1 + rng.below(4) {
            let mut s = String::new();
            for _ in 0..1 + rng.below(24) {
                if rng.below(6) == 0 {
                    s.push(' ');
                    continue;
                }
                let (lo, hi) = RANGES[rng.below(RANGES.len())];
                let cp = lo + rng.below((hi - lo + 1) as usize) as u32;
                if let Some(ch) = char::from_u32(cp) {
                    s.push(ch);
                }
            }
            segments.push(s);
        }
        let after = cleaned(from_texts(&segments, rng.below(2) == 0));
        // Must remain valid and idempotent without panicking.
        assert_eq!(cleaned(after.clone()), after, "case {case}");
    }
}

#[test]
fn foreign_tie_boundary_and_mixed_cjk_latin_behave_consistently() {
    // Exact tie (foreign == ours): NOT strictly mostly_foreign, so minority
    // rules do not strip equal-count words either (`ab組組` has foreign == ours).
    assert_eq!(word("ab組組"), "ab組組");
    assert_eq!(word("abیہ"), "abیہ");
    // Strictly more foreign than ours inside a segment: kept whole.
    assert_eq!(romanized("ok 你好世界"), "ok 你好世界");
    // Equal letters in a segment (2 Latin vs 2 CJK): cleaned per word, keeping
    // the 2-letter CJK word intact rather than deleting it.
    assert_eq!(romanized("ok 你好"), "ok 你好");
}
