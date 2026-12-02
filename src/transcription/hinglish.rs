//! Romanized Hinglish (`hi-Latn`): Hindi mixed with English, written the way
//! people type it. The engine hears the language itself, so a model that
//! writes Devanagari (Whisper, Qwen3-ASR) or one that writes Latin and
//! sometimes leaks a sentinel (`nan`) or a stray character both come out the
//! same, as plain Latin text.
//!
//! One word-local function, [`clean_word`], does all of it, so the text, every
//! segment, and every timed word agree by construction: meetings read the
//! words, dictation reads the text. Only Devanagari is rewritten; Latin
//! letters, digits, URLs, and punctuation stay byte for byte.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::LazyLock;

use crate::transcription::gguf_session::rewrite_segments;

/// Everyday Hindi words the letter rules would spell as a textbook does,
/// each with the spelling people type. Pairs of Devanagari and Latin.
const TYPED_WORDS: &str = "\
नहीं nahi  में mein  मैं main  हाँ haan  तो toh  यह yeh  ये yeh  वह woh  वो woh
क्या kya  क्यों kyun  कैसे kaise  कब kab  कहाँ kahan  यहाँ yahan  वहाँ wahan
ठीक theek  अच्छा accha  चाहिए chahiye  वैसे waise  पहले pehle  अभी abhi  फिर phir
सिर्फ sirf  थोड़ा thoda  बहुत bahut  करना karna  किया kiya  हैं hain  है hai
था tha  थी thi  थे the  हूँ hoon  हो ho  और aur  लेकिन lekin  अगर agar  मगर magar
क्योंकि kyunki  मतलब matlab  वाला wala  वाली wali  वाले wale  हमने hamne
मैंने maine  उसने usne  मेरे mere  तेरे tere  उसके uske  इसके iske  इनको inko
उनको unko  हमारा hamara  तुम्हारा tumhara  कुछ kuch  सब sab  कोई koi  सभी sabhi
आज aaj  कल kal  परसों parson  रात raat  दिन din  बार baar  साथ saath  बाद baad
पास paas  ऊपर upar  नीचे neeche  अंदर andar  बाहर bahar  एक ek  दो do  तीन teen
पूरी poori  पूरा poora  लंबी lambi  पक्का pakka  गलत galat  सही sahi
समझा samjha  समझना samajhna  दिखा dikha  देगा dega  भेजी bheji  पूछे pooche
मिलता milta  करते karte  रही rahi  रहा raha  रहे rahe  जाएगा jayega  होगा hoga
न na  ना na  कि ki  की ki  का ka  के ke  को ko  से se  पर par  पे pe  भी bhi
ही hi  या ya  यार yaar  भैया bhaiya  पिछले pichhle  हफ्ते hafte  नन nun";

/// English words a model writes in Devanagari, back in Latin.
const LOANWORDS: &str = "\
मीटिंग meeting  ऑफिस office  डेटा data  डाटा data  शीट sheet  शीट्स sheets
रिपोर्ट report  रिपोर्ट्स reports  प्रोजेक्ट project  क्लाइंट client
क्लाइंट्स clients  टीम team  कॉल call  साइड side  फूड food  फीवर fever
फीबर fever  पॉइजनिंग poisoning  रिमोट remote  अटैच attach  मैसेज message
इश्यू issue  इश्यूज issues  इमेल email  ईमेल email  मेल mail  अपडेट update
टेस्ट test  डिस्कस discuss  हैलो hello  हेलो hello  ओके okay  यस yes  नो no
बट but  एंड and  लाइक like  सॉरी sorry  थैंक्स thanks  थैंक thank  प्लीज please
फाइन fine  डन done  रेडी ready  प्लान plan  टास्क task  कोड code  बग bug
फिक्स fix  बिल्ड build  डिप्लॉय deploy  रिव्यू review  डेमो demo
डॉक्यूमेंट document  लिंक link  स्क्रीन screen  शेयर share  फोल्डर folder
फाइल file  सेटअप setup  सेटिंग्स settings  वर्जन version  टाइम time  वीक week
मंथ month  सपोर्ट support  सर्विस service  यूजर user  अकाउंट account
एडमिन admin  परमिशन permission  सिस्टम system  मॉडल model  डैशबोर्ड dashboard
फीचर feature  ऑटोमेशन automation  नोटिफिकेशन notification
नोटिफिकेशंस notifications  चैट chat  ग्रुप group  चैनल channel  कमेंट comment
चेक check  स्टार्ट start  नेक्स्ट next  लास्ट last  न्यू new  ओल्ड old  रन run
क्लस्टर cluster  एम्बेडिंग embedding  एम्बेडिंग्स embeddings  मेटाडेटा metadata
कैटेगरी category  कंपनी company  प्रॉब्लम problem  सॉल्यूशन solution
ऑप्शन option  डिटेल्स details  स्टेटस status  फीडबैक feedback
प्रेजेंटेशन presentation  डाउनलोड download  अपलोड upload  सेंड send
रिप्लाई reply  इग्नोर ignore  कैंसिल cancel  अप्रूव approve  कंफर्म confirm
चेंज change  चेंजेस changes  ट्राय try  ट्राई try  होल्डिंग holding
होल्डिंग्स holdings  नथिंग nothing  एक्जांपल example  नॉर्मल normal
रेगुलर regular  बेसिक basic  एक्चुअली actually  बेसिकली basically
जनरली generally  डेफिनेटली definitely  ऑलरेडी already  संडे Sunday
मंडे Monday  ट्यूसडे Tuesday  वेडनेसडे Wednesday  थर्सडे Thursday
फ्राइडे Friday  सैटरडे Saturday";

/// [`TYPED_WORDS`] and [`LOANWORDS`] by [`canonical`] spelling.
static LEXICON: LazyLock<HashMap<String, &'static str>> = LazyLock::new(|| {
    let words: Vec<&'static str> = TYPED_WORDS
        .split_whitespace()
        .chain(LOANWORDS.split_whitespace())
        .collect();
    words
        .chunks_exact(2)
        .map(|pair| (canonical(pair[0]), pair[1]))
        .collect()
});

const NUKTA: char = '\u{093C}';
const VIRAMA: char = '\u{094D}';

/// Rewrites `transcript` as Romanized Hinglish: its text, each segment, and
/// each word. A segment (or word) left with nothing is dropped, and the
/// segments, words, and text stay consistent with each other.
pub(crate) fn clean_transcript(transcript: &mut transcribe_cpp::Transcript) {
    if !needs_cleaning(transcript) {
        return;
    }
    if transcript.segments.is_empty() {
        if !mostly_foreign(&transcript.text) {
            transcript.text = rewrite_words(&transcript.text).into_owned();
            clean_words(&mut transcript.words);
        }
        return;
    }
    rewrite_segments(transcript, |segment, words| {
        if mostly_foreign(&segment.text) {
            return true;
        }
        let text = rewrite_words(&segment.text);
        if text.trim().is_empty() {
            return false;
        }
        if let Cow::Owned(text) = text {
            segment.text = text;
        }
        clean_words(words);
        true
    });
}

/// `word` as Romanized Hinglish, or `None` when nothing of it should stay:
///
/// - minority non-Latin/non-Devanagari letters inside a Latin or Devanagari
///   word are removed (`Room404в` is `Room404`), and a word that is one such
///   stray letter (CJK, Cyrillic, Thai) is dropped;
/// - Devanagari becomes Latin, its danda becomes `.`, and its digits ASCII
///   (standalone non-phonetic marks like `ॐ` and `ऽ` are omitted);
/// - the lowercase sentinel `nan` (standalone repeats, punctuation-joined
///   repeats like `nan-nan`, or a trailing punctuation-glued suffix like
///   `ji.nan` or `namaskar,nan`) is dropped. `Nan`, `banana`, `finance`, and
///   `foo.nanosecond` stay untouched.
///
/// A clean word comes back unchanged.
pub(crate) fn clean_word(word: &str) -> Option<String> {
    // Romanize Devanagari before counting Latin/foreign letters so multi-letter
    // transliterations (e.g. `त` → `ta`) settle in a single pass (idempotent).
    let word = if !word.is_ascii() && word.chars().any(is_devanagari) {
        Cow::Owned(romanize(word))
    } else {
        Cow::Borrowed(word)
    };
    let word = scrub_foreign(&word)?;
    let word = strip_nan(&word)?;
    (!word.trim().is_empty()).then(|| word.into_owned())
}

fn clean_words(words: &mut Vec<transcribe_cpp::Word>) {
    words.retain_mut(|word| match clean_word(&word.text) {
        Some(text) => {
            word.text = text;
            true
        }
        None => false,
    });
}

/// `text` with each word cleaned. A dropped word takes the space before it,
/// so the rest keeps its own spacing.
fn rewrite_words(text: &str) -> Cow<'_, str> {
    if !text.split_whitespace().any(changes) {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    let mut done = text.len() - text.trim_start().len();
    out.push_str(&text[..done]);
    let mut kept = false;
    for word in text.split_whitespace() {
        let start = word.as_ptr() as usize - text.as_ptr() as usize;
        if let Some(cleaned) = clean_word(word) {
            if kept {
                out.push_str(&text[done..start]);
            }
            out.push_str(&cleaned);
            kept = true;
        }
        done = start + word.len();
    }
    if !kept {
        return Cow::Owned(String::new());
    }
    out.push_str(&text[done..]);
    Cow::Owned(out)
}

fn needs_cleaning(transcript: &transcribe_cpp::Transcript) -> bool {
    let dirty = |text: &str| text.split_whitespace().any(changes);
    dirty(&transcript.text)
        || transcript
            .segments
            .iter()
            .any(|segment| segment.text.trim().is_empty() || dirty(&segment.text))
        || transcript.words.iter().any(|word| dirty(&word.text))
}

/// Whether [`clean_word`] may change `word`: it has a letter that is neither
/// Latin nor punctuation, or it carries the `nan` sentinel.
fn changes(word: &str) -> bool {
    has_nan(word)
        || (!word.is_ascii()
            && word
                .chars()
                .any(|c| !matches!(script(c), Script::Latin | Script::Other)))
}

// --- scripts ---------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Script {
    Latin,
    Devanagari,
    /// A letter of any other script.
    Foreign,
    /// Digits, punctuation, marks, symbols, space.
    Other,
}

fn script(c: char) -> Script {
    match c {
        '\u{0900}'..='\u{097F}' => Script::Devanagari,
        _ if c.is_ascii_alphabetic() => Script::Latin,
        // Letters that are also the symbols of units and maths: `10μs`, `5kΩ`.
        'ª' | 'º' | '\u{B5}' | '\u{394}' | '\u{3A9}' | '\u{3BC}' | '\u{3C0}' | '\u{2126}' => {
            Script::Other
        }
        '\u{00C0}'..='\u{024F}' | '\u{1E00}'..='\u{1EFF}' if c.is_alphabetic() => Script::Latin,
        _ if c.is_alphabetic() => Script::Foreign,
        _ => Script::Other,
    }
}

fn is_devanagari(c: char) -> bool {
    script(c) == Script::Devanagari
}

/// The scripts a model hallucinates a lone character in.
fn is_stray(c: char) -> bool {
    matches!(
        c,
        '\u{0400}'..='\u{052F}'
            | '\u{0E00}'..='\u{0E7F}'
            | '\u{3040}'..='\u{30FF}'
            | '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}'
            | '\u{AC00}'..='\u{D7AF}'
            | '\u{F900}'..='\u{FAFF}'
            | '\u{20000}'..='\u{2FA1F}'
    )
}

/// Whether `text` is mostly a script Hex does not write Hinglish in: Arabic
/// where the model heard Urdu, say. Such a segment is a misdetection the
/// user should see, so it is kept whole.
fn mostly_foreign(text: &str) -> bool {
    if text.is_ascii() {
        return false;
    }
    let (mut ours, mut foreign) = (0usize, 0usize);
    for c in text.chars() {
        match script(c) {
            Script::Latin | Script::Devanagari => ours += 1,
            Script::Foreign => foreign += 1,
            Script::Other if c.is_ascii_digit() => ours += 1,
            Script::Other => {}
        }
    }
    let mostly = foreign > ours;
    if mostly {
        tracing::warn!("hinglish: keeping mostly non-Latin/Devanagari segment");
    }
    mostly
}

/// Removes the stray letters of a word that is mostly Latin or Devanagari,
/// and drops a word that is a single stray letter.
fn scrub_foreign(word: &str) -> Option<Cow<'_, str>> {
    if word.is_ascii() {
        return Some(Cow::Borrowed(word));
    }
    let (mut ours, mut foreign) = (0usize, 0usize);
    for c in word.chars() {
        match script(c) {
            Script::Latin | Script::Devanagari => ours += 1,
            Script::Foreign => foreign += 1,
            Script::Other if c.is_ascii_digit() => ours += 1,
            Script::Other => {}
        }
    }
    if foreign == 0 {
        return Some(Cow::Borrowed(word));
    }
    if ours == 0 {
        let core = word.trim_matches(|c: char| !c.is_alphanumeric());
        let mut letters = core.chars();
        return match (letters.next(), letters.next()) {
            (Some(letter), None) if is_stray(letter) => None,
            _ => Some(Cow::Borrowed(word)),
        };
    }
    if foreign < ours {
        let kept = word.chars().filter(|c| script(*c) != Script::Foreign);
        return Some(Cow::Owned(kept.collect()));
    }
    Some(Cow::Borrowed(word))
}

/// Whether `part` is one or more exact lowercase `nan` repeats.
fn is_nan_core(part: &str) -> bool {
    !part.is_empty()
        && part.len().is_multiple_of(3)
        && part.as_bytes().chunks_exact(3).all(|chunk| chunk == b"nan")
}

/// Whether `word` would be dropped or trimmed by [`strip_nan`].
fn has_nan(word: &str) -> bool {
    !matches!(strip_nan(word), Some(Cow::Borrowed(_)))
}

/// Drops standalone or punctuation-joined `nan` sentinels (`nan`, `nan.`,
/// `nannannan`, `nan-nan`) and strips a trailing punctuation-glued lowercase
/// `nan` suffix (`ji.nan` → `ji.`, `We.nan` → `We.`, `namaskar,nan` →
/// `namaskar,`, `ok-nan` → `ok`). Protects `Nan`, `banana`, `finance`, and
/// `foo.nanosecond`.
fn strip_nan(word: &str) -> Option<Cow<'_, str>> {
    // Fast path: cannot contain lowercase "nan", or is a structured URL/path/email.
    if !word.contains("nan") || word.contains("://") || word.contains('/') || word.contains('@') {
        return Some(Cow::Borrowed(word));
    }
    let mut parts = word
        .split(|c: char| !c.is_alphanumeric())
        .filter(|part| !part.is_empty());
    if let Some(first) = parts.next()
        && is_nan_core(first)
        && parts.all(is_nan_core)
    {
        return None;
    }

    let mut current = word;
    let mut changed = false;
    loop {
        let trimmed = current.trim_end_matches(|c: char| !c.is_alphanumeric());
        let tail_start = trimmed
            .rfind(|c: char| !c.is_alphanumeric())
            .map(|idx| idx + trimmed[idx..].chars().next().map_or(0, char::len_utf8))
            .unwrap_or(0);
        if tail_start == 0 {
            break;
        }
        let tail = &trimmed[tail_start..];
        if !is_nan_core(tail) {
            break;
        }
        let before_tail = &trimmed[..tail_start];
        let Some(sep) = before_tail.chars().next_back() else {
            break;
        };
        if !matches!(sep, '.' | ',' | '?' | '!' | ';' | ':' | '-') {
            break;
        }
        let prefix = &before_tail[..before_tail.len() - sep.len_utf8()];
        if !prefix.chars().any(char::is_alphanumeric) {
            break;
        }
        current = if sep == '-' { prefix } else { before_tail };
        changed = true;
    }

    if changed {
        Some(Cow::Owned(current.to_string()))
    } else {
        Some(Cow::Borrowed(word))
    }
}

// --- Devanagari to Latin ---------------------------------------------------

/// `word` with every run of Devanagari written in Latin; the rest stays.
fn romanize(word: &str) -> String {
    let mut out = String::with_capacity(word.len());
    let mut rest = word;
    while let Some(start) = rest.find(is_devanagari) {
        out.push_str(&rest[..start]);
        let run = &rest[start..];
        let len = run.find(|c| !is_devanagari(c)).unwrap_or(run.len());
        push_run(&mut out, &run[..len]);
        rest = &run[len..];
    }
    out.push_str(rest);
    out
}

/// A run of Devanagari: its words are spelled, its danda and digits mapped.
fn push_run(out: &mut String, run: &str) {
    let mut word_start = 0;
    for (at, c) in run.char_indices() {
        let mapped = match c {
            '\u{0964}' | '\u{0965}' | '\u{0970}' => '.',
            '\u{0966}'..='\u{096F}' => char::from(b'0' + (c as u32 - 0x0966) as u8),
            _ => continue,
        };
        push_word(out, &run[word_start..at]);
        out.push(mapped);
        word_start = at + c.len_utf8();
    }
    push_word(out, &run[word_start..]);
}

fn push_word(out: &mut String, word: &str) {
    if word.is_empty() {
        return;
    }
    match LEXICON.get(canonical(word).as_str()) {
        Some(typed) => out.push_str(typed),
        None => out.push_str(&transliterate(word)),
    }
}

/// `word` as a lookup key: the nukta, the joiners, and the chandrabindu
/// (`हाँ`, `हां`) are spelled either way, so they are not told apart.
fn canonical(word: &str) -> String {
    word.chars()
        .filter_map(|c| match c {
            NUKTA | '\u{200C}' | '\u{200D}' => None,
            '\u{0901}' => Some('\u{0902}'),
            '\u{0958}'..='\u{095F}' => Some(split_nukta(c).0),
            c => Some(c),
        })
        .collect()
}

/// The letter a precomposed nukta letter (`ड़`) is made of, and its nukta.
fn split_nukta(c: char) -> (char, char) {
    let base = match c {
        '\u{0958}' => 'क',
        '\u{0959}' => 'ख',
        '\u{095A}' => 'ग',
        '\u{095B}' => 'ज',
        '\u{095C}' => 'ड',
        '\u{095D}' => 'ढ',
        '\u{095E}' => 'फ',
        '\u{095F}' => 'य',
        _ => c,
    };
    (base, NUKTA)
}

/// How a unit carries its vowel.
#[derive(Clone, Copy)]
enum Carry {
    /// The consonant's inherent `a`, which Hindi often drops.
    Schwa,
    /// A virama: the consonant joins the next one.
    Bare,
    /// A written vowel, spelled long on a word's first letter and short
    /// elsewhere: `kaam`, `kitab`.
    Vowel(&'static str, &'static str),
}

/// One consonant (or independent vowel) with what it carries.
struct Unit {
    letters: &'static str,
    carry: Carry,
    nasal: &'static str,
}

/// A word the lexicon lacks: its letters, with Hindi's schwa deletion.
fn transliterate(word: &str) -> String {
    let units = units(word);
    let n = units.len();
    let mut dropped = vec![false; n];
    let carries = |k: usize, dropped: &[bool]| match units[k].carry {
        Carry::Schwa => !dropped[k],
        Carry::Bare => false,
        Carry::Vowel(..) => true,
    };
    let plain = |k: usize| matches!(units[k].carry, Carry::Schwa) && units[k].nasal.is_empty();
    // The last consonant's `a` goes (`kamal`), and so does a middle one
    // between two sounded vowels (`samajhna`, `karna`).
    if n > 1 && plain(n - 1) {
        dropped[n - 1] = true;
    }
    for k in (1..n.saturating_sub(1)).rev() {
        if plain(k) && carries(k - 1, &dropped) && carries(k + 1, &dropped) {
            dropped[k] = true;
        }
    }
    let mut out = String::with_capacity(word.len());
    for (k, unit) in units.iter().enumerate() {
        // `च्छ` is typed `chh`, not `chchh`.
        if matches!(unit.carry, Carry::Bare)
            && unit.letters == "ch"
            && units.get(k + 1).is_some_and(|next| next.letters == "chh")
        {
            continue;
        }
        out.push_str(unit.letters);
        match unit.carry {
            Carry::Schwa if !dropped[k] => out.push('a'),
            Carry::Schwa | Carry::Bare => {}
            Carry::Vowel(long, short) => {
                let vowel = if k == 0 { long } else { short };
                out.push_str(vowel);
                // `में`, `करें`: an `e` before a final nasal is `ein`.
                if k + 1 == n && vowel == "e" && !unit.nasal.is_empty() {
                    out.push('i');
                }
            }
        }
        out.push_str(unit.nasal);
    }
    out
}

fn units(word: &str) -> Vec<Unit> {
    let mut chars = Vec::with_capacity(word.len() / 3);
    for c in word.chars() {
        match c {
            '\u{0958}'..='\u{095F}' => chars.extend([split_nukta(c).0, NUKTA]),
            c => chars.push(c),
        }
    }
    let mut units = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        i += 1;
        let (letters, carry) = if let Some((long, short)) = independent_vowel(c) {
            ("", Carry::Vowel(long, short))
        } else if let Some(mut letters) = consonant(c) {
            if chars.get(i) == Some(&NUKTA) {
                letters = nukta_consonant(c).unwrap_or(letters);
                i += 1;
            }
            if c == 'ज' && chars.get(i) == Some(&VIRAMA) && chars.get(i + 1) == Some(&'ञ') {
                letters = "gy";
                i += 2;
            }
            let carry = match chars.get(i).copied() {
                Some(VIRAMA) => {
                    i += 1;
                    Carry::Bare
                }
                Some(mark) => matra(mark).map_or(Carry::Schwa, |(long, short)| {
                    i += 1;
                    Carry::Vowel(long, short)
                }),
                None => Carry::Schwa,
            };
            (letters, carry)
        } else {
            continue;
        };
        let nasal = match chars.get(i) {
            Some('\u{0902}') => {
                i += 1;
                match chars.get(i) {
                    Some('प' | 'फ' | 'ब' | 'भ' | 'म') => "m",
                    _ => "n",
                }
            }
            Some('\u{0901}') => {
                i += 1;
                "n"
            }
            Some('\u{0903}') => {
                i += 1;
                "h"
            }
            _ => "",
        };
        units.push(Unit {
            letters,
            carry,
            nasal,
        });
    }
    units
}

/// `(long, short)` spellings of an independent vowel.
fn independent_vowel(c: char) -> Option<(&'static str, &'static str)> {
    Some(match c {
        'अ' => ("a", "a"),
        'आ' => ("aa", "a"),
        'इ' => ("i", "i"),
        'ई' => ("ee", "i"),
        'उ' => ("u", "u"),
        'ऊ' => ("oo", "u"),
        'ऋ' => ("ri", "ri"),
        'ए' | 'ऍ' => ("e", "e"),
        'ऐ' => ("ai", "ai"),
        'ओ' | 'ऑ' => ("o", "o"),
        'औ' => ("au", "au"),
        _ => return None,
    })
}

fn matra(c: char) -> Option<(&'static str, &'static str)> {
    Some(match c {
        'ा' => ("aa", "a"),
        'ि' => ("i", "i"),
        'ी' => ("ee", "i"),
        'ु' => ("u", "u"),
        'ू' => ("oo", "u"),
        'ृ' => ("ri", "ri"),
        'े' | 'ॅ' => ("e", "e"),
        'ै' => ("ai", "ai"),
        'ो' | 'ॉ' => ("o", "o"),
        'ौ' => ("au", "au"),
        _ => return None,
    })
}

fn consonant(c: char) -> Option<&'static str> {
    Some(match c {
        'क' => "k",
        'ख' => "kh",
        'ग' => "g",
        'घ' => "gh",
        'ङ' | 'ञ' | 'ण' | 'न' => "n",
        'च' => "ch",
        'छ' => "chh",
        'ज' => "j",
        'झ' => "jh",
        'ट' | 'त' => "t",
        'ठ' | 'थ' => "th",
        'ड' | 'द' => "d",
        'ढ' | 'ध' => "dh",
        'प' => "p",
        'फ' => "ph",
        'ब' => "b",
        'भ' => "bh",
        'म' => "m",
        'य' => "y",
        'र' => "r",
        'ल' | 'ळ' => "l",
        'व' => "v",
        'श' | 'ष' => "sh",
        'स' => "s",
        'ह' => "h",
        _ => return None,
    })
}

/// The consonant with a nukta (`ज़` is `z`), where it sounds different.
fn nukta_consonant(c: char) -> Option<&'static str> {
    Some(match c {
        'क' => "q",
        'ख' => "kh",
        'ग' => "gh",
        'ज' => "z",
        'ड' => "d",
        'ढ' => "dh",
        'फ' => "f",
        _ => return None,
    })
}

#[cfg(test)]
#[path = "hinglish_tests.rs"]
mod tests;
