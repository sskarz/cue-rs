//! 1:1 port of Swift Cue's voice policy, turn-taking, hold, power, language plan, and lexicon system.
//!
//! Pure, deterministic, cross-platform logic with zero audio-thread blocking or network I/O:
//! - [`VoiceLexicon`] & [`ResolvedVoiceLexicon`]: shared wake/endpoint/control-word tables + STT domain term normalization.
//! - [`SpeechLanguagePlan`]: language routing between Parakeet v2 (English), Parakeet Ultra (25 languages), and native OS fallback.
//! - [`VoicePowerPolicy`]: battery / Low Power Mode and thermal-pressure throttling for local voice models.
//! - [`VoiceTurnPolicy`], [`VoiceEndpointPolicy`], [`ShortAnswerWindow`], [`OpenMicAddressee`], [`VoiceIntentClassifier`]:
//!   dormant wake direct-address detection, silence endpointing, side-chatter filtering, and transcript intent classification.
//! - [`VoiceHoldPolicy`]: mid-task speech hold/release/redirect decisions for corrections and follow-ups.

use std::collections::{BTreeMap, HashSet};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::parakeet::ParakeetModelChoice;

// ---------------------------------------------------------------------------
// SpeechLanguagePlan (1:1 from SpeechLanguagePlan.swift)
// ---------------------------------------------------------------------------

/// The 25 languages covered by Parakeet Ultra (`parakeet-tdt-0.6b-ultra`).
/// Parakeet v2 (`parakeet-tdt-0.6b-v2`) is English-only.
pub const PARAKEET_ULTRA_LANGUAGES: &[&str] = &[
    "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it", "lv", "lt", "mt",
    "pl", "pt", "ro", "ru", "sk", "sl", "es", "sv", "uk",
];

/// Cross-platform speech language routing plan.
///
/// Selects `ParakeetModelChoice::EnglishV2` whenever the primary language is English,
/// `ParakeetModelChoice::MultilingualUltra` for the other 24 European languages Parakeet covers,
/// or a platform fallback locale for languages outside Parakeet's 25-language coverage
/// (e.g. Japanese, Chinese, Korean, Arabic, Hindi).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeechLanguagePlan {
    /// First preferred BCP-47 language identifier (e.g. `"en-US"`, `"ja-JP"`).
    pub language: String,
    /// Two- or three-letter primary language subtag (e.g. `"en"`, `"ja"`).
    pub language_code: String,
    /// `true` when every preferred language is English (or no preference is set).
    pub all_english: bool,
    /// Platform fallback speech recognizer locale when Parakeet does not cover `language_code`.
    pub fallback_command_locale: Option<String>,
}

impl SpeechLanguagePlan {
    /// Extract the lowercase primary language subtag from a BCP-47 or POSIX identifier
    /// (`"pt-BR"` -> `"pt"`, `"zh-Hans-CN"` -> `"zh"`, `"en_US.UTF-8"` -> `"en"`).
    pub fn language_code_of(identifier: &str) -> String {
        let lower = identifier.trim().to_ascii_lowercase();
        let before_dot = lower.split('.').next().unwrap_or("");
        let code = before_dot.split(['-', '_']).next().unwrap_or("en").trim();
        if code.is_empty() {
            "en".to_string()
        } else {
            code.to_string()
        }
    }

    /// Resolve a [`SpeechLanguagePlan`] from preferred languages and a fallback locale resolver.
    pub fn resolve<F>(preferred_languages: &[String], fallback_locale: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let languages: Vec<String> = preferred_languages
            .iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let first = languages
            .first()
            .cloned()
            .unwrap_or_else(|| "en-US".to_string());
        let code = Self::language_code_of(&first);
        let all_english = languages.is_empty()
            || languages
                .iter()
                .all(|lang| Self::language_code_of(lang) == "en");
        let covered_by_parakeet = PARAKEET_ULTRA_LANGUAGES.contains(&code.as_str());
        let fallback_command_locale = if covered_by_parakeet {
            None
        } else {
            fallback_locale(&first)
        };
        Self {
            language: first,
            language_code: code,
            all_english,
            fallback_command_locale,
        }
    }

    /// Pure locale matcher mirroring Swift's `AppleSpeechCommandTranscriber.bestLocale(for:supported:)`.
    pub fn best_locale(identifier: &str, supported: &[&str]) -> Option<String> {
        let norm = |s: &str| {
            s.trim()
                .split('.')
                .next()
                .unwrap_or("")
                .replace('_', "-")
                .to_ascii_lowercase()
        };
        let wanted = norm(identifier);
        if wanted.is_empty() {
            return None;
        }
        if let Some(exact) = supported.iter().find(|&&cand| norm(cand) == wanted) {
            return Some((*exact).to_string());
        }
        let parts: Vec<&str> = wanted.split('-').collect();
        let code = parts[0];
        // "zh-Hans-CN" prefers a matching region first.
        if parts.len() >= 2 {
            let region = *parts.last().unwrap_or(&"");
            if let Some(same_region) = supported.iter().find(|&&cand| {
                let n = norm(cand);
                n.starts_with(&format!("{code}-")) && n.ends_with(&format!("-{region}"))
            }) {
                return Some((*same_region).to_string());
            }
            let script_prefix = format!("{code}-{}", parts[1]);
            if let Some(same_script) = supported
                .iter()
                .find(|&&cand| norm(cand).starts_with(&script_prefix))
            {
                return Some((*same_script).to_string());
            }
        }
        let code_prefix = format!("{code}-");
        supported
            .iter()
            .find(|&&cand| {
                let n = norm(cand);
                n == code || n.starts_with(&code_prefix)
            })
            .map(|&s| s.to_string())
    }

    /// `true` when the Parakeet voice pack handles commands for this language.
    pub fn uses_voice_pack(&self) -> bool {
        self.fallback_command_locale.is_none()
    }

    /// `true` when the first preferred language is English.
    pub fn primary_is_english(&self) -> bool {
        self.language_code == "en"
    }

    /// Voice pack choice decided by the first preferred language alone:
    /// English gets `EnglishV2`, any other Parakeet-covered language gets `MultilingualUltra`.
    pub fn parakeet_choice(
        &self,
        _has_v2_cached: bool,
        _has_ultra_cached: bool,
    ) -> ParakeetModelChoice {
        if self.primary_is_english() {
            ParakeetModelChoice::EnglishV2
        } else {
            ParakeetModelChoice::MultilingualUltra
        }
    }

    /// Stopgap model to use while the planned model downloads:
    /// `MultilingualUltra` for an English speaker who only has Ultra cached so far, else `None`.
    pub fn stopgap_choice(
        &self,
        has_v2_cached: bool,
        has_ultra_cached: bool,
    ) -> Option<ParakeetModelChoice> {
        if self.parakeet_choice(has_v2_cached, has_ultra_cached) == ParakeetModelChoice::EnglishV2
            && !has_v2_cached
            && has_ultra_cached
        {
            Some(ParakeetModelChoice::MultilingualUltra)
        } else {
            None
        }
    }

    /// Human-readable English language name for common ISO-639-1 codes.
    pub fn language_name(&self) -> &str {
        match self.language_code.as_str() {
            "en" => "English",
            "es" => "Spanish",
            "fr" => "French",
            "de" => "German",
            "it" => "Italian",
            "pt" => "Portuguese",
            "nl" => "Dutch",
            "pl" => "Polish",
            "ru" => "Russian",
            "uk" => "Ukrainian",
            "sv" => "Swedish",
            "da" => "Danish",
            "fi" => "Finnish",
            "cs" => "Czech",
            "sk" => "Slovak",
            "hu" => "Hungarian",
            "ro" => "Romanian",
            "bg" => "Bulgarian",
            "hr" => "Croatian",
            "sl" => "Slovenian",
            "el" => "Greek",
            "et" => "Estonian",
            "lv" => "Latvian",
            "lt" => "Lithuanian",
            "mt" => "Maltese",
            "ja" => "Japanese",
            "zh" => "Chinese",
            "ko" => "Korean",
            "ar" => "Arabic",
            "hi" => "Hindi",
            "tr" => "Turkish",
            _ => &self.language,
        }
    }

    /// One-line diagnostics summary without personal data.
    pub fn summary(&self) -> String {
        if let Some(ref locale) = self.fallback_command_locale {
            format!("Wake + Platform Speech ({locale})")
        } else {
            "Wake + Parakeet".to_string()
        }
    }

    /// Resolve the current host's language plan from standard environment variables (`LC_ALL`, `LANG`).
    pub fn current() -> Self {
        let mut prefs = Vec::new();
        for key in ["LC_ALL", "LC_MESSAGES", "LANG"] {
            if let Ok(val) = std::env::var(key) {
                let cleaned = val.trim();
                if !cleaned.is_empty() && cleaned != "C" && cleaned != "POSIX" {
                    let bcp47 = cleaned
                        .split('.')
                        .next()
                        .unwrap_or(cleaned)
                        .replace('_', "-");
                    if !prefs.contains(&bcp47) {
                        prefs.push(bcp47);
                    }
                }
            }
        }
        Self::resolve(&prefs, |id| Some(id.to_string()))
    }
}

// ---------------------------------------------------------------------------
// VoicePowerPolicy (1:1 from VoicePowerPolicy.swift)
// ---------------------------------------------------------------------------

/// Default seconds the Parakeet model lingers in RAM after the voice session goes dormant.
pub const DEFAULT_PARAKEET_LINGER_SECONDS: f64 = 300.0;

/// Power and thermal throttling policy for the always-on voice loop.
///
/// In Low Power Mode or under serious/critical thermal pressure, Cue eases off:
/// the local Parakeet model is released immediately when the session sleeps (`linger = 0s`),
/// and speculative drafts/refinements are skipped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct VoicePowerPolicy {
    pub low_power_mode: bool,
    pub thermal_pressure: bool,
}

impl VoicePowerPolicy {
    pub const fn new(low_power_mode: bool, thermal_pressure: bool) -> Self {
        Self {
            low_power_mode,
            thermal_pressure,
        }
    }

    /// Read the current host power/thermal state (best-effort cross-platform, never blocks).
    pub fn current() -> Self {
        let low_power = std::env::var("CUE_LOW_POWER_MODE").ok().is_some_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes")
        });
        let thermal = std::env::var("CUE_THERMAL_PRESSURE").ok().is_some_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes")
        });
        Self {
            low_power_mode: low_power,
            thermal_pressure: thermal,
        }
    }

    /// `true` when either Low Power Mode or serious thermal pressure is active.
    pub const fn is_constrained(&self) -> bool {
        self.low_power_mode || self.thermal_pressure
    }

    /// Seconds the refining Parakeet model stays loaded in RAM after the session sleeps.
    pub const fn parakeet_linger_seconds(&self) -> f64 {
        if self.is_constrained() {
            0.0
        } else {
            DEFAULT_PARAKEET_LINGER_SECONDS
        }
    }

    /// One-line description for activity logs and diagnostics.
    pub const fn summary(&self) -> &'static str {
        match (self.low_power_mode, self.thermal_pressure) {
            (false, false) => "normal",
            (true, false) => "easing off (Low Power Mode)",
            (false, true) => "easing off (thermal pressure)",
            (true, true) => "easing off (Low Power Mode, thermal pressure)",
        }
    }
}

// ---------------------------------------------------------------------------
// VoiceLexicon (1:1 from VoiceLexicon.swift + domain/command normalization)
// ---------------------------------------------------------------------------

/// Wake-word matching tables and bias parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WakeLexicon {
    pub default_wake_word: String,
    pub selectable_phrases: Vec<String>,
    pub variants: BTreeMap<String, Vec<String>>,
    pub near_misses: BTreeMap<String, Vec<String>>,
    pub fuzzy_blocked_words: Vec<String>,
    pub vocative_greetings: Vec<String>,
    pub lead_in_words: Vec<String>,
    pub non_address_preceding_words: Vec<String>,
    pub title_words: Vec<String>,
    pub core_action_verbs: Vec<String>,
    pub polite_modal_starters: Vec<String>,
    pub dormant_logit_bias: f64,
    pub ambiguous_bare_wake_delay_ms: u64,
}

/// Per-engine endpointing silence durations in milliseconds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineEndpointConfig {
    pub four_plus_words_ms: u64,
    pub three_words_ms: u64,
    pub short_ms: u64,
    pub instant_command_ms: u64,
    pub live_dictation_ms: u64,
    pub min_since_text_ms: u64,
    pub speculative_draft_ms: u64,
}

/// Endpointing timing constants and instant-command lists.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EndpointLexicon {
    pub earlybird: EngineEndpointConfig,
    pub apple: EngineEndpointConfig,
    pub trailing_continuation_ms: u64,
    pub pure_scroll_ms: u64,
    pub steering_trailing_ms: u64,
    pub steering_short_ms: u64,
    pub steering_ms: u64,
    pub perception_warmup_ms: u64,
    pub fallback_complete_ms: u64,
    pub fallback_short_ms: u64,
    pub fallback_trailing_ms: u64,
    pub empty_wake_listen_ms: u64,
    pub steering_continuation_grace_ms: u64,
    pub instant_commands: Vec<String>,
    pub instant_navigation_prefixes: Vec<String>,
}

/// English control words (always active).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EnglishLexiconPack {
    pub stop: Vec<String>,
    pub confirm: Vec<String>,
    pub deny: Vec<String>,
    pub yes: Vec<String>,
    pub sleep_phrases: Vec<String>,
    pub sleep_exact: Vec<String>,
    pub filler: Vec<String>,
    pub continuation: Vec<String>,
    pub short_answers: Vec<String>,
}

/// Localized control words for a single non-English language.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LocaleLexiconPack {
    pub stop: Vec<String>,
    pub confirm: Vec<String>,
    pub deny: Vec<String>,
    pub yes: Vec<String>,
}

/// Domain/tech STT correction entry (maps a misrecognized lowercase phrase to its canonical spelling).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DomainReplacement {
    pub misrecognized: String,
    pub canonical: String,
}

/// Shared voice-control lexicon: wake-word tables, endpoint timing, multilingual control words,
/// and domain/command STT normalization rules.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceLexicon {
    pub schema_version: u32,
    pub wake: WakeLexicon,
    pub endpoint: EndpointLexicon,
    pub english: EnglishLexiconPack,
    pub locales: BTreeMap<String, LocaleLexiconPack>,
    #[serde(default)]
    pub domain_replacements: Vec<DomainReplacement>,
}

/// Set-backed resolved view of [`VoiceLexicon`] for hot-path transcript evaluation.
#[derive(Debug, Clone)]
pub struct ResolvedVoiceLexicon {
    pub lexicon: VoiceLexicon,
    pub active_languages: Vec<String>,
    pub stop_words: HashSet<String>,
    pub confirm_words: HashSet<String>,
    pub deny_words: HashSet<String>,
    pub yes_words: HashSet<String>,
    pub filler_words: HashSet<String>,
    pub continuation_words: HashSet<String>,
    pub short_answer_words: HashSet<String>,
    pub sleep_exact: HashSet<String>,
    pub fuzzy_blocked_words: HashSet<String>,
    pub vocative_greetings: HashSet<String>,
    pub lead_in_words: HashSet<String>,
    pub non_address_preceding_words: HashSet<String>,
    pub title_words: HashSet<String>,
    pub core_action_verbs: HashSet<String>,
    pub polite_modal_starters: HashSet<String>,
    pub instant_commands: HashSet<String>,
}

fn s_vec(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

fn s_set(items: &[String]) -> HashSet<String> {
    items.iter().cloned().collect()
}

/// Default domain/app/tech STT corrections for Cue transcripts.
pub fn default_domain_replacements() -> Vec<DomainReplacement> {
    let pairs: &[(&str, &str)] = &[
        ("air cue", "Aere Cue"),
        ("aerie cue", "Aere Cue"),
        ("airy cue", "Aere Cue"),
        ("era cue", "Aere Cue"),
        ("hey queue", "hey Cue"),
        ("hey kew", "hey Cue"),
        // Parakeet frequently spells the spoken wake word "Cue" as the letter "Q"
        // ("Hey Q, open GitHub"); normalize it so wake-word stripping and early launch work.
        ("hey q", "hey Cue"),
        ("open router", "OpenRouter"),
        ("open-router", "OpenRouter"),
        ("open ai", "OpenAI"),
        ("open a i", "OpenAI"),
        ("chat gpt", "ChatGPT"),
        ("chat g p t", "ChatGPT"),
        ("dis chord", "Discord"),
        ("disk cord", "Discord"),
        ("git hub", "GitHub"),
        ("get hub", "GitHub"),
        ("you tube", "YouTube"),
        ("whats app", "WhatsApp"),
        ("what's app", "WhatsApp"),
        ("linked in", "LinkedIn"),
        ("vs code", "VS Code"),
        ("v s code", "VS Code"),
        ("ray cast", "Raycast"),
        ("ghost tea", "Ghostty"),
        ("o llama", "Ollama"),
        ("oh llama", "Ollama"),
        ("para keet", "Parakeet"),
        ("early bird", "Earlybird"),
        ("type script", "TypeScript"),
        ("java script", "JavaScript"),
        ("post gres", "Postgres"),
        ("kuber netes", "Kubernetes"),
        ("stack overflow", "Stack Overflow"),
        ("rost", "Rust"),
        ("sherpa on x", "sherpa-onnx"),
        ("sherpa onnx", "sherpa-onnx"),
    ];
    pairs
        .iter()
        .map(|(m, c)| DomainReplacement {
            misrecognized: (*m).to_string(),
            canonical: (*c).to_string(),
        })
        .collect()
}

impl VoiceLexicon {
    pub const SCHEMA_VERSION: u32 = 1;
    pub const FILE_NAME: &'static str = "voice-lexicon.json";

    /// Decode a lexicon from JSON bytes, rejecting mismatched schema versions or unusable packs.
    pub fn decode(data: &[u8]) -> Option<Self> {
        let mut lexicon: Self = serde_json::from_slice(data).ok()?;
        if lexicon.schema_version != Self::SCHEMA_VERSION || !lexicon.is_usable() {
            return None;
        }
        if lexicon.domain_replacements.is_empty() {
            lexicon.domain_replacements = default_domain_replacements();
        }
        Some(lexicon)
    }

    /// Guard against malformed/empty lexicon files that would silently disable the stop/deny kill switch.
    pub fn is_usable(&self) -> bool {
        !self.english.stop.is_empty()
            && !self.english.confirm.is_empty()
            && !self.english.deny.is_empty()
            && !self.english.sleep_exact.is_empty()
            && !self.wake.default_wake_word.trim().is_empty()
            && self.endpoint.earlybird.four_plus_words_ms > 0
            && self.endpoint.apple.four_plus_words_ms > 0
    }

    /// Build a set-backed [`ResolvedVoiceLexicon`] with locale packs enabled for `preferred_languages`.
    pub fn resolve(&self, preferred_languages: &[String]) -> ResolvedVoiceLexicon {
        let mut active_languages = Vec::new();
        for raw in preferred_languages {
            let code = SpeechLanguagePlan::language_code_of(raw);
            if code != "en" && self.locales.contains_key(&code) && !active_languages.contains(&code)
            {
                active_languages.push(code);
            }
        }

        let mut stop_words = s_set(&self.english.stop);
        let mut confirm_words = s_set(&self.english.confirm);
        let mut deny_words = s_set(&self.english.deny);
        let mut yes_words = s_set(&self.english.yes);

        for code in &active_languages {
            if let Some(pack) = self.locales.get(code) {
                stop_words.extend(pack.stop.iter().cloned());
                confirm_words.extend(pack.confirm.iter().cloned());
                deny_words.extend(pack.deny.iter().cloned());
                yes_words.extend(pack.yes.iter().cloned());
            }
        }

        ResolvedVoiceLexicon {
            lexicon: self.clone(),
            active_languages,
            stop_words,
            confirm_words,
            deny_words,
            yes_words,
            filler_words: s_set(&self.english.filler),
            continuation_words: s_set(&self.english.continuation),
            short_answer_words: s_set(&self.english.short_answers),
            sleep_exact: s_set(&self.english.sleep_exact),
            fuzzy_blocked_words: s_set(&self.wake.fuzzy_blocked_words),
            vocative_greetings: s_set(&self.wake.vocative_greetings),
            lead_in_words: s_set(&self.wake.lead_in_words),
            non_address_preceding_words: s_set(&self.wake.non_address_preceding_words),
            title_words: s_set(&self.wake.title_words),
            core_action_verbs: s_set(&self.wake.core_action_verbs),
            polite_modal_starters: s_set(&self.wake.polite_modal_starters),
            instant_commands: s_set(&self.endpoint.instant_commands),
        }
    }

    /// Normalize common STT misrecognitions of Cue, app names, and technical terms
    /// using case-insensitive word-boundary matching.
    pub fn normalize_domain_terms(&self, text: &str) -> String {
        let mut out = text.to_string();
        for rule in &self.domain_replacements {
            if rule.misrecognized.is_empty() {
                continue;
            }
            out = replace_case_insensitive_phrase(&out, &rule.misrecognized, &rule.canonical);
        }
        out
    }

    /// Built-in default lexicon (1:1 parity with Swift Cue's `VoiceLexicon.builtIn`).
    pub fn built_in() -> Self {
        let mut variants = BTreeMap::new();
        variants.insert(
            "jarvis".to_string(),
            s_vec(&[
                "jarvis's", "javis's", "javavis", "jarvish", "jarviss", "jarvice", "charvis",
                "jarvis", "java's", "jarves", "jarvus", "jarvas", "jarvez", "jervis", "garvis",
                "gervis", "jovis", "javis", "javas", "chvis", "jarv",
            ]),
        );
        variants.insert("cue".to_string(), s_vec(&["cue's", "cue"]));
        variants.insert("hey".to_string(), s_vec(&["hey", "hay", "hei", "heya"]));

        let mut near_misses = BTreeMap::new();
        near_misses.insert(
            "jarvis".to_string(),
            s_vec(&["drivers", "office", "travis", "davis", "chavis", "jovis"]),
        );
        near_misses.insert("cue".to_string(), s_vec(&["kew", "queue", "coo", "kyu"]));

        let mut locales = BTreeMap::new();
        locales.insert(
            "es".to_string(),
            LocaleLexiconPack {
                stop: s_vec(&["alto", "detente", "para", "basta"]),
                confirm: s_vec(&[
                    "confirmar",
                    "confirmo",
                    "confirma",
                    "adelante",
                    "aprobar",
                    "permitir",
                    "permite",
                ]),
                deny: s_vec(&["cancelar", "cancela", "no", "alto", "olvídalo", "denegar"]),
                yes: s_vec(&["sí", "si"]),
            },
        );
        locales.insert(
            "fr".to_string(),
            LocaleLexiconPack {
                stop: s_vec(&["arrête", "arrêter", "stoppe", "stop"]),
                confirm: s_vec(&[
                    "confirmer",
                    "confirme",
                    "valider",
                    "vas-y",
                    "approuver",
                    "autoriser",
                    "autorise",
                ]),
                deny: s_vec(&[
                    "annuler",
                    "annule",
                    "non",
                    "arrête",
                    "laisse tomber",
                    "refuser",
                    "pas",
                ]),
                yes: s_vec(&["oui", "ouais"]),
            },
        );
        locales.insert(
            "de".to_string(),
            LocaleLexiconPack {
                stop: s_vec(&["stopp", "halt", "anhalten", "abbrechen"]),
                confirm: s_vec(&[
                    "bestätigen",
                    "bestätige",
                    "bestätigt",
                    "mach weiter",
                    "genehmigen",
                    "erlauben",
                    "erlaube",
                ]),
                deny: s_vec(&[
                    "abbrechen",
                    "nein",
                    "stopp",
                    "vergiss es",
                    "ablehnen",
                    "nicht",
                ]),
                yes: s_vec(&["ja"]),
            },
        );
        locales.insert(
            "it".to_string(),
            LocaleLexiconPack {
                stop: s_vec(&["ferma", "fermati", "basta", "stop"]),
                confirm: s_vec(&[
                    "conferma",
                    "confermo",
                    "confermare",
                    "procedi",
                    "approva",
                    "consenti",
                    "permetti",
                ]),
                deny: s_vec(&[
                    "annulla",
                    "annullare",
                    "no",
                    "ferma",
                    "lascia stare",
                    "nega",
                    "non",
                ]),
                yes: s_vec(&["sì", "si"]),
            },
        );
        locales.insert(
            "pt".to_string(),
            LocaleLexiconPack {
                stop: s_vec(&["pare", "para", "parar", "chega"]),
                confirm: s_vec(&[
                    "confirmar",
                    "confirmo",
                    "confirma",
                    "pode ir",
                    "aprovar",
                    "permitir",
                    "permite",
                ]),
                deny: s_vec(&["cancelar", "cancela", "não", "pare", "esquece", "negar"]),
                yes: s_vec(&["sim"]),
            },
        );
        locales.insert(
            "nl".to_string(),
            LocaleLexiconPack {
                stop: s_vec(&["stop", "halt", "ophouden"]),
                confirm: s_vec(&[
                    "bevestig",
                    "bevestigen",
                    "ga door",
                    "goedkeuren",
                    "toestaan",
                ]),
                deny: s_vec(&[
                    "annuleer",
                    "annuleren",
                    "nee",
                    "stop",
                    "laat maar",
                    "weigeren",
                    "niet",
                ]),
                yes: s_vec(&["ja"]),
            },
        );

        Self {
            schema_version: Self::SCHEMA_VERSION,
            wake: WakeLexicon {
                default_wake_word: "cue".to_string(),
                selectable_phrases: s_vec(&["cue", "hey cue"]),
                variants,
                near_misses,
                fuzzy_blocked_words: s_vec(&[
                    "the", "and", "for", "that", "this", "with", "from", "your", "have", "will",
                    "what", "when", "where", "there", "their", "about", "never", "every", "other",
                    "another", "either", "neither", "over", "under", "after", "before", "know",
                    "just", "make", "more", "some", "into", "only", "also", "very", "even", "then",
                    "than", "them", "they", "here", "were", "been", "done", "does", "could",
                    "would", "should", "area", "error", "earlier", "service", "nervous", "harvest",
                    "office", "drivers", "travis", "davis", "open", "close", "click", "scroll",
                    "stop", "sleep", "pause", "play", "search", "please", "hello", "okay",
                    "alright", "element", "elevator", "dinner", "owner", "cleaner", "folder",
                    "window", "screen", "button", "message", "pension", "email", "video",
                    "channel", "google", "youtube", "safari", "chrome", "brave", "finder",
                ]),
                vocative_greetings: s_vec(&["hey", "hi", "yo", "ok", "okay", "hello"]),
                lead_in_words: s_vec(&[
                    "hey", "hi", "yo", "ok", "okay", "hello", "um", "uh", "so", "and", "well",
                    "alright", "please", "oh", "yeah", "yes", "no", "now", "then", "but", "thanks",
                    "right",
                ]),
                non_address_preceding_words: s_vec(&[
                    "the", "a", "an", "my", "our", "this", "that", "about", "of", "for", "from",
                    "is", "am", "im", "i'm", "it's", "that's", "name's", "was", "be", "to", "with",
                    "by", "as", "like", "called", "named", "signed", "say", "saying", "said",
                    "type", "write",
                ]),
                title_words: s_vec(&[
                    "mr",
                    "mrs",
                    "ms",
                    "miss",
                    "mister",
                    "dr",
                    "doctor",
                    "detective",
                    "officer",
                    "captain",
                    "sergeant",
                    "sargent",
                    "sarge",
                    "lieutenant",
                    "agent",
                    "professor",
                    "president",
                    "senator",
                    "judge",
                    "coach",
                    "uncle",
                    "aunt",
                    "sir",
                    "lord",
                    "lady",
                    "chief",
                    "inspector",
                    "commander",
                    "colonel",
                    "general",
                    "major",
                    "mayor",
                    "governor",
                    "madam",
                    "cousin",
                ]),
                core_action_verbs: s_vec(&[
                    "open",
                    "scroll",
                    "close",
                    "pause",
                    "play",
                    "search",
                    "stop",
                    "sleep",
                    "type",
                    "click",
                    "go",
                    "check",
                    "find",
                    "show",
                    "tell",
                    "write",
                    "send",
                    "make",
                    "create",
                    "navigate",
                    "pull",
                    "bring",
                    "switch",
                    "refresh",
                    "reload",
                    "read",
                    "look",
                    "clear",
                    "undo",
                    "redo",
                    "copy",
                    "paste",
                    "start",
                    "quit",
                    "mute",
                    "unmute",
                    "save",
                    "zoom",
                    "annotate",
                    "circle",
                    "highlight",
                    "draw",
                    "explain",
                    "summarize",
                    "translate",
                    "rewrite",
                    "reply",
                    "message",
                    "please",
                ]),
                polite_modal_starters: s_vec(&["can", "could", "would"]),
                dormant_logit_bias: 1.65,
                ambiguous_bare_wake_delay_ms: 450,
            },
            endpoint: EndpointLexicon {
                earlybird: EngineEndpointConfig {
                    four_plus_words_ms: 460,
                    three_words_ms: 540,
                    short_ms: 700,
                    instant_command_ms: 300,
                    live_dictation_ms: 600,
                    min_since_text_ms: 120,
                    speculative_draft_ms: 150,
                },
                apple: EngineEndpointConfig {
                    four_plus_words_ms: 480,
                    three_words_ms: 680,
                    short_ms: 820,
                    instant_command_ms: 340,
                    live_dictation_ms: 720,
                    min_since_text_ms: 160,
                    speculative_draft_ms: 180,
                },
                trailing_continuation_ms: 2200,
                pure_scroll_ms: 240,
                steering_trailing_ms: 1800,
                steering_short_ms: 620,
                steering_ms: 440,
                perception_warmup_ms: 130,
                fallback_complete_ms: 850,
                fallback_short_ms: 1100,
                fallback_trailing_ms: 2500,
                empty_wake_listen_ms: 3800,
                steering_continuation_grace_ms: 6000,
                instant_commands: s_vec(&[
                    "new tab",
                    "open new tab",
                    "open a new tab",
                    "next tab",
                    "previous tab",
                    "reopen tab",
                    "reopen closed tab",
                    "refresh",
                    "reload",
                    "reload page",
                    "go forward",
                    "zoom in",
                    "zoom out",
                    "reset zoom",
                    "tile left",
                    "tile right",
                    "snap left",
                    "snap right",
                    "maximize window",
                    "new window",
                    "open new window",
                    "open a new window",
                    "pause video",
                    "resume video",
                    "play video",
                    "pause music",
                    "resume music",
                    "next track",
                    "previous track",
                    "full screen",
                    "fullscreen",
                    "go full screen",
                    "exit full screen",
                    "captions on",
                    "captions off",
                    "toggle captions",
                    "page down",
                    "page up",
                    "volume up",
                    "volume down",
                    "unmute",
                    "brightness up",
                    "brightness down",
                    "toggle dark mode",
                    "dark mode on",
                    "dark mode off",
                    "light mode",
                    "what time is it",
                    "show last reply",
                    "repeat that",
                    "select all",
                    "copy link",
                    "copy url",
                ]),
                instant_navigation_prefixes: s_vec(&[
                    "open up ",
                    "open ",
                    "go onto ",
                    "go on ",
                    "go to ",
                    "head to ",
                    "navigate to ",
                    "take me to ",
                    "switch to ",
                    "pull up ",
                    "bring up ",
                    "launch ",
                    "visit ",
                ]),
            },
            english: EnglishLexiconPack {
                stop: s_vec(&["stop", "abort", "halt", "freeze"]),
                confirm: s_vec(&[
                    "allow",
                    "confirm",
                    "confirm action",
                    "approve",
                    "approved",
                    "go ahead",
                ]),
                deny: s_vec(&["cancel", "no", "stop", "abort", "never mind", "deny"]),
                yes: s_vec(&["yes", "yeah", "yep", "yup"]),
                sleep_phrases: s_vec(&[
                    "stop listening",
                    "pause listening",
                    "quit listening",
                    "turn off listening",
                    "don't listen",
                    "do not listen",
                    "no more listening",
                    "go to sleep",
                    "go sleep",
                    "sleep now",
                    "sleep mode",
                    "go dormant",
                    "go on standby",
                    "go standby",
                    "mute yourself",
                ]),
                sleep_exact: s_vec(&[
                    "stop listening",
                    "pause listening",
                    "quit listening",
                    "turn off listening",
                    "don't listen",
                    "do not listen",
                    "no more listening",
                    "sleep",
                    "go to sleep",
                    "go sleep",
                    "sleep mode",
                    "dormant",
                    "go dormant",
                    "standby",
                    "go standby",
                    "go on standby",
                    "mute yourself",
                    "be quiet",
                ]),
                filler: s_vec(&[
                    "um", "umm", "uh", "uhh", "er", "erm", "hm", "hmm", "ah", "oh", "or", "and",
                    "the", "a", "ok", "okay", "yeah", "yep", "yes", "no", "nah", "hey", "hi", "yo",
                    "so", "like", "well", "huh",
                ]),
                continuation: s_vec(&[
                    "about", "and", "or", "to", "for", "with", "the", "a", "an", "in", "on", "of",
                    "which", "saying", "where", "from", "into", "like", "my", "your", "our", "his",
                    "her", "their", "then", "but", "so", "if", "at", "by", "best", "top", "latest",
                    "newest", "new", "first", "second", "last", "next", "most", "some", "any",
                    "good", "great", "cheapest", "fastest", "nearest", "uh", "um", "umm", "er",
                    "erm", "hmm",
                ]),
                short_answers: s_vec(&[
                    "yes", "no", "yeah", "yep", "yup", "nope", "nah", "ok", "okay", "sure",
                    "correct", "right", "wrong", "first", "second", "third", "last", "both",
                    "neither", "either", "none", "all", "one", "two", "three", "four", "five",
                    "six", "seven", "eight", "nine", "ten",
                ]),
            },
            locales,
            domain_replacements: default_domain_replacements(),
        }
    }
}

impl Default for VoiceLexicon {
    fn default() -> Self {
        Self::built_in()
    }
}

impl ResolvedVoiceLexicon {
    /// Convenience constructor for the built-in English lexicon.
    pub fn built_in_default() -> Self {
        VoiceLexicon::built_in().resolve(&["en-US".to_string()])
    }

    pub fn sleep_phrases(&self) -> &[String] {
        &self.lexicon.english.sleep_phrases
    }

    pub fn wake(&self) -> &WakeLexicon {
        &self.lexicon.wake
    }

    pub fn endpoint(&self) -> &EndpointLexicon {
        &self.lexicon.endpoint
    }

    pub fn normalize_domain_terms(&self, text: &str) -> String {
        self.lexicon.normalize_domain_terms(text)
    }
}

/// Replace all ASCII case-insensitive whole-phrase occurrences of `needle` with `replacement`.
fn replace_case_insensitive_phrase(haystack: &str, needle: &str, replacement: &str) -> String {
    let h_lower = haystack.to_ascii_lowercase();
    let n_lower = needle.to_ascii_lowercase();
    if n_lower.is_empty() || h_lower.len() < n_lower.len() {
        return haystack.to_string();
    }
    // Only operate on ASCII-aligned byte offsets when lengths match (always true for ASCII).
    if h_lower.len() != haystack.len() {
        return haystack.to_string();
    }
    let bytes = haystack.as_bytes();
    let mut out = String::with_capacity(haystack.len());
    let mut cursor = 0;
    while let Some(rel) = h_lower[cursor..].find(&n_lower) {
        let start = cursor + rel;
        let end = start + n_lower.len();
        let left_ok = start == 0 || !bytes[start - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            out.push_str(&haystack[cursor..start]);
            out.push_str(replacement);
            cursor = end;
        } else {
            out.push_str(&haystack[cursor..start + 1]);
            cursor = start + 1;
        }
    }
    out.push_str(&haystack[cursor..]);
    out
}

/// Convenience helper: normalize common Cue/app/tech STT misrecognitions using the built-in lexicon.
pub fn normalize_stt_transcript(text: &str) -> String {
    VoiceLexicon::built_in().normalize_domain_terms(text)
}

// ---------------------------------------------------------------------------
// Shared text / tokenization / wake helpers (1:1 with WakeAndSTTManager.swift)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct TokenSpan {
    text: String,
    start: usize,
    end: usize,
}

fn tokenize_with_ranges(text: &str) -> Vec<TokenSpan> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in text.char_indices() {
        let is_word = ch.is_alphanumeric() || ch == '\'' || ch == '\u{2019}';
        if is_word {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            out.push(TokenSpan {
                text: text[s..idx].to_string(),
                start: s,
                end: idx,
            });
        }
    }
    if let Some(s) = start {
        out.push(TokenSpan {
            text: text[s..].to_string(),
            start: s,
            end: text.len(),
        });
    }
    out
}

fn norm_alpha_apostrophe(raw: &str) -> String {
    raw.to_lowercase()
        .replace('\u{2019}', "'")
        .chars()
        .filter(|c| c.is_ascii_lowercase() || *c == '\'')
        .collect()
}

fn split_words_keep_apostrophe(text: &str) -> Vec<String> {
    text.to_lowercase()
        .replace('\u{2019}', "'")
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

fn trim_edge_punct(text: &str) -> &str {
    text.trim_matches(|c: char| c.is_whitespace() || c.is_ascii_punctuation())
}

/// Canonical wake-word variants from the lexicon.
pub fn wake_word_variants(wake_word: &str, lexicon: &ResolvedVoiceLexicon) -> Vec<String> {
    let base = wake_word.trim().to_ascii_lowercase();
    if let Some(curated) = lexicon.wake().variants.get(&base) {
        return curated.clone();
    }
    if base.is_empty() {
        Vec::new()
    } else {
        vec![base]
    }
}

/// Phonetic near-misses accepted only after wake confirmation or vocative context.
pub fn phonetic_wake_near_misses(wake_word: &str, lexicon: &ResolvedVoiceLexicon) -> Vec<String> {
    let base = wake_word.trim().to_ascii_lowercase();
    lexicon
        .wake()
        .near_misses
        .get(&base)
        .cloned()
        .unwrap_or_default()
}

fn matches_single_wake_token(
    token: &str,
    wake_token: &str,
    lexicon: &ResolvedVoiceLexicon,
) -> bool {
    let tok = norm_alpha_apostrophe(token);
    let wt = norm_alpha_apostrophe(wake_token);
    if tok.is_empty() || wt.is_empty() {
        return false;
    }
    if tok == wt || tok.strip_suffix("'s") == Some(wt.as_str()) {
        return true;
    }
    if let Some(variants) = lexicon.wake().variants.get(&wt)
        && variants.iter().any(|v| v == &tok)
    {
        return true;
    }
    false
}

fn find_wake_match_ranges(
    transcript: &str,
    wake_word: &str,
    lexicon: &ResolvedVoiceLexicon,
) -> Vec<(usize, usize)> {
    let tokens = tokenize_with_ranges(transcript);
    let wake_tokens: Vec<String> = wake_word
        .split_whitespace()
        .map(norm_alpha_apostrophe)
        .filter(|s| !s.is_empty())
        .collect();
    if tokens.is_empty() || wake_tokens.is_empty() {
        return Vec::new();
    }

    let mut ranges = Vec::new();
    let wlen = wake_tokens.len();
    if tokens.len() >= wlen {
        for i in 0..=(tokens.len() - wlen) {
            let matched = (0..wlen)
                .all(|j| matches_single_wake_token(&tokens[i + j].text, &wake_tokens[j], lexicon));
            if matched {
                ranges.push((tokens[i].start, tokens[i + wlen - 1].end));
            }
        }
    }
    ranges
}

/// True when `text` reads as third-person or hypothetical ("if I say stop", "for example", etc.).
pub fn looks_like_third_person_or_hypothetical(text: &str) -> bool {
    let low = text.to_lowercase();
    const CUES: &[&str] = &[
        "if i say",
        "if you say",
        "when i say",
        "when you say",
        "when the user says",
        "if someone says",
        "if you tell",
        "if i tell",
        "when i tell",
        "like if i",
        "for example",
        "it will stop",
        "it stops",
        "it should stop",
        "it'll stop",
        "talking about",
        "telling it to",
        "suppose i say",
    ];
    CUES.iter().any(|cue| low.contains(cue))
}

/// Strip a leading wake word (with optional greeting such as "hey") if present.
pub fn strip_leading_wake_word_with_lexicon(
    transcript: &str,
    wake_word: &str,
    lexicon: &ResolvedVoiceLexicon,
) -> Option<String> {
    let tokens = tokenize_with_ranges(transcript);
    let ranges = find_wake_match_ranges(transcript, wake_word, lexicon);
    for (start, end) in ranges {
        let Some(start_idx) = tokens.iter().position(|t| t.start == start) else {
            continue;
        };
        let leading_ok = start_idx == 0
            || tokens[..start_idx].iter().all(|t| {
                lexicon
                    .lead_in_words
                    .contains(&norm_alpha_apostrophe(&t.text))
            });
        if leading_ok {
            return Some(trim_edge_punct(&transcript[end..]).to_string());
        }
    }
    None
}

/// True ONLY when a stop/abort word is standalone or utterance-final (never "click the stop button"
/// or "don't stop").
pub fn is_explicit_stop_intent(
    text: &str,
    wake_word: &str,
    lexicon: &ResolvedVoiceLexicon,
) -> bool {
    let trimmed = trim_edge_punct(text);
    if trimmed.is_empty() || looks_like_third_person_or_hypothetical(trimmed) {
        return false;
    }
    let stripped = strip_leading_wake_word_with_lexicon(trimmed, wake_word, lexicon)
        .unwrap_or_else(|| trimmed.to_string());
    let mut core = split_words_keep_apostrophe(&stripped);
    if core.is_empty() {
        return false;
    }
    let wake_low = wake_word.trim().to_ascii_lowercase();
    let trailing_fillers: HashSet<&str> = ["now", "please", "immediately", "right", "it", "cue"]
        .into_iter()
        .collect();
    while core.len() > 1 {
        let last = core.last().map(String::as_str).unwrap_or("");
        if trailing_fillers.contains(last)
            || last == wake_low
            || matches_single_wake_token(last, &wake_low, lexicon)
        {
            core.pop();
        } else {
            break;
        }
    }
    let Some(final_word) = core.last() else {
        return false;
    };
    if !lexicon.stop_words.contains(final_word) {
        return false;
    }
    if core.len() >= 2 {
        let prev = core[core.len() - 2].as_str();
        const BLOCKED_PREDECESSORS: &[&str] = &[
            "don't", "dont", "not", "never", "without", "the", "a", "that", "this", "click",
            "press", "hit", "tap", "push",
        ];
        if BLOCKED_PREDECESSORS.contains(&prev) {
            return false;
        }
        if core.len() >= 3 && core[core.len() - 3] == "do" && prev == "not" {
            return false;
        }
    }
    true
}

/// True when `partial` ends with a continuation word ("and", "of", "um") or an unfinished clause.
pub fn has_trailing_continuation_word(partial: &str, lexicon: &ResolvedVoiceLexicon) -> bool {
    let last_word = partial
        .to_lowercase()
        .split(|c: char| !c.is_alphabetic())
        .rfind(|s| !s.is_empty())
        .unwrap_or("")
        .to_string();
    lexicon.continuation_words.contains(&last_word) || UnfinishedSentence::ends_open(partial)
}

/// Detects small-model ASR silence/noise repetition loops (e.g. `"I'm not. I'm not. I'm not."`).
pub fn looks_like_asr_hallucination_loop(raw: &str) -> bool {
    let words = split_words_keep_apostrophe(raw);
    if words.len() < 4 {
        return false;
    }
    for gram_len in 1..=4 {
        let needed = if gram_len == 1 { 4 } else { 3 };
        if words.len() < gram_len * needed {
            continue;
        }
        let mut i = 0;
        while i + gram_len * needed <= words.len() {
            let slice = &words[i..i + gram_len];
            let mut reps = 1;
            let mut pos = i + gram_len;
            while pos + gram_len <= words.len() && &words[pos..pos + gram_len] == slice {
                reps += 1;
                pos += gram_len;
            }
            if reps >= needed {
                return true;
            }
            i += 1;
        }
    }
    false
}

/// Check if a confirmation card answer is confirm (`Some(true)`), deny (`Some(false)`), or neither (`None`).
pub fn confirmation_answer(low: &str, lexicon: &ResolvedVoiceLexicon) -> Option<bool> {
    let cleaned = trim_edge_punct(low).to_lowercase();
    if cleaned.is_empty() {
        return None;
    }
    if lexicon.deny_words.contains(&cleaned) {
        return Some(false);
    }
    if lexicon.confirm_words.contains(&cleaned) || lexicon.yes_words.contains(&cleaned) {
        return Some(true);
    }
    let words = split_words_keep_apostrophe(&cleaned);
    if words.is_empty() {
        return None;
    }
    if words.iter().any(|w| lexicon.deny_words.contains(w)) {
        return Some(false);
    }
    if words.iter().any(|w| lexicon.confirm_words.contains(w)) {
        return Some(true);
    }
    None
}

fn matches_unambiguous_sleep_phrase(low: &str, lexicon: &ResolvedVoiceLexicon) -> bool {
    lexicon
        .sleep_phrases()
        .iter()
        .any(|phrase| low.contains(phrase.as_str()))
}

fn is_direct_sleep_command(text: &str, wake_word: &str, lexicon: &ResolvedVoiceLexicon) -> bool {
    let stripped = strip_leading_wake_word_with_lexicon(text, wake_word, lexicon)
        .unwrap_or_else(|| text.to_string());
    let cleaned = trim_edge_punct(&stripped).to_lowercase();
    lexicon.sleep_exact.contains(&cleaned)
}

fn is_trivial_open_session_noise(
    text: &str,
    lexicon: &ResolvedVoiceLexicon,
    allow_short_answers: bool,
) -> bool {
    let words = split_words_keep_apostrophe(text);
    if words.is_empty() {
        return true;
    }
    if allow_short_answers && ShortAnswerWindow::is_short_answer(text, lexicon) {
        return false;
    }
    if words.len() == 1 {
        let w = &words[0];
        return w.len() <= 1 || lexicon.filler_words.contains(w);
    }
    words.iter().all(|w| lexicon.filler_words.contains(w))
}

/// Known popular sites and apps for instant-navigation endpointing.
fn is_known_site_or_app_target(target: &str) -> bool {
    const KNOWN_TARGETS: &[&str] = &[
        "youtube",
        "gmail",
        "mail",
        "calendar",
        "google",
        "github",
        "slack",
        "discord",
        "spotify",
        "notion",
        "figma",
        "linear",
        "whatsapp",
        "telegram",
        "safari",
        "chrome",
        "firefox",
        "brave",
        "arc",
        "cursor",
        "code",
        "vscode",
        "vs code",
        "terminal",
        "ghostty",
        "finder",
        "notes",
        "messages",
        "settings",
        "preferences",
        "twitter",
        "x",
        "reddit",
        "linkedin",
        "wikipedia",
        "chatgpt",
        "claude",
        "openrouter",
        "obsidian",
        "raycast",
        "vercel",
        "music",
        "photos",
        "downloads",
    ];
    KNOWN_TARGETS.contains(&target)
}

fn is_pure_live_scroll(low: &str) -> bool {
    let cleaned = trim_edge_punct(low);
    matches!(
        cleaned,
        "scroll down"
            | "scroll up"
            | "scroll left"
            | "scroll right"
            | "scroll down a bit"
            | "scroll up a bit"
            | "scroll down more"
            | "scroll up more"
            | "scroll down scroll down"
            | "scroll up scroll up"
    )
}

// ---------------------------------------------------------------------------
// UnfinishedSentence (1:1 from UnfinishedSentence.swift)
// ---------------------------------------------------------------------------

/// Distinguishes a finished sentence from one that paused mid-thought.
pub struct UnfinishedSentence;

impl UnfinishedSentence {
    pub const SHORT_PAUSE_SECS: f64 = 1.5;
    pub const PAUSE_WHILE_DICTATING_SECS: f64 = 3.0;
    pub const PAUSE_MID_SENTENCE_SECS: f64 = 6.0;

    /// `true` when the last words syntactically expect something after them
    /// (e.g. `"one of the issues is that"`, `"tell Anna that"`, `"I like it because"`).
    pub fn ends_open(text: &str) -> bool {
        const BE_FORMS: &[&str] = &["is", "are", "was", "were"];
        const PRONOUNS: &[&str] = &[
            "it", "this", "that", "these", "those", "he", "she", "they", "i", "you", "we",
        ];
        const OPENERS: &[&str] = &[
            "because",
            "while",
            "until",
            "unless",
            "than",
            "whether",
            "without",
            "between",
            "including",
            "include",
            "includes",
            "called",
            "named",
            "titled",
        ];
        const SAY_FORMS: &[&str] = &[
            "say",
            "says",
            "said",
            "saying",
            "tell",
            "tells",
            "told",
            "telling",
            "mention",
            "mentions",
            "mentioned",
            "mentioning",
        ];
        const ASKING_WORDS: &[&str] =
            &["what", "what's", "whats", "how", "how's", "why", "whatever"];
        const LINKING_WORDS: &[&str] = &["where", "where's", "who", "who's", "when", "which"];
        const BEFORE_A_QUESTION: &[&str] = &[
            "me",
            "us",
            "know",
            "see",
            "out",
            "show",
            "check",
            "explain",
            "ask",
            "understand",
            "remember",
            "and",
            "so",
            "of",
            "about",
        ];
        const QUESTION_STARTS: &[&str] = &[
            "is", "are", "was", "were", "do", "does", "did", "can", "could", "would", "should",
            "will", "has", "have",
        ];
        const HOLD_WORDS: &[&str] = &["don't", "dont", "not", "never", "didn't", "didnt"];

        let ws = split_words_keep_apostrophe(text);
        if ws.len() < 2 {
            return false;
        }
        let last = ws[ws.len() - 1].as_str();
        let before = &ws[..ws.len() - 1];

        let tells = before.len() >= 2
            && ASKING_WORDS.contains(&before[0].as_str())
            && PRONOUNS.contains(&before[1].as_str());
        let asks = before.iter().enumerate().any(|(i, w)| {
            (ASKING_WORDS.contains(&w.as_str()) && !(i == 0 && tells))
                || (LINKING_WORDS.contains(&w.as_str())
                    && (i == 0 || BEFORE_A_QUESTION.contains(&before[i - 1].as_str())))
        });
        if asks {
            return false;
        }
        if OPENERS.contains(&last) {
            return true;
        }
        let previous = before[before.len() - 1].as_str();
        if BE_FORMS.contains(&last) {
            return !PRONOUNS.contains(&previous);
        }
        if last != "that" || QUESTION_STARTS.contains(&ws[0].as_str()) {
            return false;
        }
        if BE_FORMS.contains(&previous) {
            return ws.len() >= 4;
        }
        let near_start = before.len().saturating_sub(4);
        let near = &before[near_start..];
        if near.iter().any(|w| HOLD_WORDS.contains(&w.as_str())) {
            return false;
        }
        let tail_start = near.len().saturating_sub(3);
        let tail = &near[tail_start..];
        tail.iter().any(|w| SAY_FORMS.contains(&w.as_str()))
            || (previous == "know" && near.iter().any(|w| w == "let"))
    }

    pub fn is_unfinished(text: &str, lexicon: &ResolvedVoiceLexicon) -> bool {
        has_trailing_continuation_word(text, lexicon)
            || VoiceEndpointPolicy::ends_on_mid_thought_pause(text)
    }

    pub fn carries_words(text: &str) -> bool {
        const CARRIERS: &[&str] = &[
            "say",
            "saying",
            "tell",
            "telling",
            "ask",
            "asking",
            "write",
            "writing",
            "type",
            "typing",
            "reply",
            "replying",
            "respond",
            "responding",
            "send",
            "sending",
            "dictate",
            "post",
            "tweet",
        ];
        let ws = split_words_keep_apostrophe(text);
        if ws.iter().any(|w| CARRIERS.contains(&w.as_str())) {
            return true;
        }
        if let Some(pos) = ws.iter().position(|w| w == "let") {
            return ws[pos..].iter().any(|w| w == "know");
        }
        false
    }

    pub fn join_window(previous: &str, lexicon: &ResolvedVoiceLexicon) -> f64 {
        if Self::is_unfinished(previous, lexicon) {
            Self::PAUSE_MID_SENTENCE_SECS
        } else if Self::carries_words(previous) {
            Self::PAUSE_WHILE_DICTATING_SECS
        } else {
            Self::SHORT_PAUSE_SECS
        }
    }

    pub fn is_rest(previous: &str, gap_secs: f64, lexicon: &ResolvedVoiceLexicon) -> bool {
        if !(Self::is_unfinished(previous, lexicon) || Self::carries_words(previous)) {
            return false;
        }
        gap_secs <= Self::join_window(previous, lexicon)
    }
}

// ---------------------------------------------------------------------------
// VoiceTurnPolicy: DormantWakeDecision, VoiceEndpointPolicy, ShortAnswerWindow,
// OpenMicAddressee, VoiceIntentClassifier (1:1 from VoiceTurnPolicy.swift)
// ---------------------------------------------------------------------------

/// Result of looking for a wake word in a transcript while Cue is dormant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DormantWakeDecision {
    /// No wake word, or only mentions of it (`"the Cue team"`, `"I told Cue"`).
    None,
    /// The speaker addressed Cue directly. `command` is empty for a bare wake.
    Direct { command: String },
    /// Wake word ended the transcript with one unexplained word before it (`"a cue"`).
    AmbiguousBare,
}

/// Decides whether a dormant transcript addresses Cue directly.
pub fn classify_dormant_wake(
    transcript: &str,
    wake_word: &str,
    lexicon: &ResolvedVoiceLexicon,
) -> DormantWakeDecision {
    let matches = find_wake_match_ranges(transcript, wake_word, lexicon);
    if matches.is_empty() {
        return DormantWakeDecision::None;
    }
    let tokens = tokenize_with_ranges(transcript);
    if tokens.is_empty() {
        return DormantWakeDecision::None;
    }

    let has_sentence_boundary = |start: usize, end: usize| -> bool {
        if start >= end || end > transcript.len() {
            return false;
        }
        transcript[start..end]
            .chars()
            .any(|c| matches!(c, '.' | '!' | '?' | ';' | '\n'))
    };

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Kind {
        Direct,
        Ambiguous,
        Mention,
    }

    let classify = |start: usize, end: usize| -> Kind {
        let Some(start_idx) = tokens.iter().position(|t| t.start == start) else {
            return Kind::Mention;
        };
        let Some(end_idx) = tokens.iter().rposition(|t| t.end == end) else {
            return Kind::Mention;
        };

        let next_norm = if end_idx + 1 < tokens.len()
            && !has_sentence_boundary(tokens[end_idx].end, tokens[end_idx + 1].start)
        {
            Some(norm_alpha_apostrophe(&tokens[end_idx + 1].text))
        } else {
            None
        };
        let next2_norm = if next_norm.is_some()
            && end_idx + 2 < tokens.len()
            && !has_sentence_boundary(tokens[end_idx + 1].end, tokens[end_idx + 2].start)
        {
            Some(norm_alpha_apostrophe(&tokens[end_idx + 2].text))
        } else {
            None
        };
        let has_following_word = end_idx + 1 < tokens.len();
        let command_cue = match next_norm.as_deref() {
            Some(next) => {
                lexicon.core_action_verbs.contains(next)
                    || (lexicon.polite_modal_starters.contains(next)
                        && next2_norm.as_deref() == Some("you"))
            }
            None => false,
        };

        if start_idx == 0 {
            return Kind::Direct;
        }
        let preceding: Vec<String> = tokens[..start_idx]
            .iter()
            .map(|t| norm_alpha_apostrophe(&t.text))
            .collect();
        if preceding.iter().all(|w| lexicon.lead_in_words.contains(w)) {
            return Kind::Direct;
        }
        if has_sentence_boundary(tokens[start_idx - 1].end, start) {
            return Kind::Direct;
        }

        let prev = preceding[preceding.len() - 1].as_str();
        let prev_is_mention = lexicon.non_address_preceding_words.contains(prev)
            || lexicon.title_words.contains(prev);
        if prev_is_mention {
            if start_idx == 1 && prev == "a" {
                if command_cue {
                    return Kind::Direct;
                }
                return if has_following_word {
                    Kind::Mention
                } else {
                    Kind::Ambiguous
                };
            }
            return Kind::Mention;
        }

        if command_cue {
            return Kind::Direct;
        }
        if !has_following_word && start_idx == 1 {
            return Kind::Ambiguous;
        }
        Kind::Mention
    };

    let remainder = |end: usize| -> String { trim_edge_punct(&transcript[end..]).to_string() };

    let classified: Vec<((usize, usize), Kind)> = matches
        .into_iter()
        .map(|r| (r, classify(r.0, r.1)))
        .collect();
    let directs: Vec<(usize, usize)> = classified
        .iter()
        .filter(|(_, k)| *k == Kind::Direct)
        .map(|(r, _)| *r)
        .collect();

    if let Some(&(_, end)) = directs
        .iter()
        .rev()
        .find(|&&(_, e)| !remainder(e).is_empty())
    {
        return DormantWakeDecision::Direct {
            command: remainder(end),
        };
    }
    if let Some(&(_, end)) = directs.last() {
        return DormantWakeDecision::Direct {
            command: remainder(end),
        };
    }
    if let Some(&(_, Kind::Ambiguous)) = classified.last() {
        return DormantWakeDecision::AmbiguousBare;
    }
    DormantWakeDecision::None
}

/// The part of a wake phrase worth biasing the recognizer toward while dormant
/// (`"hey cue"` -> `"cue"`).
pub fn wake_bias_phrase(wake_word: &str, lexicon: &ResolvedVoiceLexicon) -> String {
    let words: Vec<String> = wake_word
        .to_lowercase()
        .split_whitespace()
        .map(str::to_string)
        .collect();
    let core: Vec<&String> = words
        .iter()
        .skip_while(|w| lexicon.vocative_greetings.contains(*w))
        .collect();
    if core.is_empty() || core.len() == words.len() {
        wake_word.to_string()
    } else {
        core.into_iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Endpointing context for [`VoiceEndpointPolicy::target_silence_ms`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EndpointContext {
    pub using_earlybird: bool,
    pub is_steering: bool,
    pub is_live_dictating: bool,
    pub is_pure_live_scroll: bool,
}

/// How long Cue waits in silence before treating an utterance as finished.
pub struct VoiceEndpointPolicy;

impl VoiceEndpointPolicy {
    pub const MID_THOUGHT_PAUSE_MS: u64 = 700;

    /// `true` when `partial` is a complete, non-destructive command safe to commit early.
    pub fn is_complete_instant_command(partial: &str, lexicon: &ResolvedVoiceLexicon) -> bool {
        let mut low = trim_edge_punct(partial).to_lowercase();
        if low.is_empty() || looks_like_third_person_or_hypothetical(&low) {
            return false;
        }
        for polite in ["please ", "can you ", "could you "] {
            if let Some(rest) = low.strip_prefix(polite) {
                low = trim_edge_punct(rest).to_string();
                break;
            }
        }
        if let Some(rest) = low.strip_suffix(" please") {
            low = trim_edge_punct(rest).to_string();
        }
        if lexicon.instant_commands.contains(&low) {
            return true;
        }
        if !has_trailing_continuation_word(&low, lexicon) && is_pure_live_scroll(&low) {
            return true;
        }
        for prefix in &lexicon.endpoint().instant_navigation_prefixes {
            if let Some(rest) = low.strip_prefix(prefix.as_str()) {
                let mut target = trim_edge_punct(rest).to_string();
                for article in ["the ", "my "] {
                    if let Some(stripped) = target.strip_prefix(article) {
                        target = trim_edge_punct(stripped).to_string();
                    }
                }
                for suffix in [" app", " website", " site"] {
                    if let Some(stripped) = target.strip_suffix(suffix) {
                        target = trim_edge_punct(stripped).to_string();
                    }
                }
                if !target.is_empty()
                    && target.split_whitespace().count() <= 2
                    && is_known_site_or_app_target(&target)
                {
                    return true;
                }
            }
        }
        false
    }

    /// `true` when the speech stops on a comma/dash/ellipsis, correction opener, or bare `"no"`.
    pub fn ends_on_mid_thought_pause(partial: &str) -> bool {
        const CORRECTION_OPENERS: &[&str] = &["actually", "cancel", "sorry", "wait", "meant"];
        let trimmed = partial.trim();
        if trimmed.is_empty() {
            return false;
        }
        if let Some(last) = trimmed.chars().last()
            && matches!(last, ',' | '—' | '–' | '-' | '…' | ';' | ':')
        {
            return true;
        }
        if trimmed.ends_with("...") {
            return true;
        }
        let words: Vec<String> = trimmed
            .to_lowercase()
            .split(|c: char| !c.is_alphabetic() && c != '\'')
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        let Some(last) = words.last() else {
            return false;
        };
        if CORRECTION_OPENERS.contains(&last.as_str()) {
            return true;
        }
        if words.len() == 1 && matches!(last.as_str(), "no" | "nope" | "nah") {
            return true;
        }
        if words.len() >= 2 {
            let tail = format!("{} {}", words[words.len() - 2], words[words.len() - 1]);
            if matches!(tail.as_str(), "i mean" | "no wait" | "or rather") {
                return true;
            }
        }
        false
    }

    /// Target silence duration (ms) after the last word before committing the utterance.
    pub fn target_silence_ms(
        partial: &str,
        context: EndpointContext,
        lexicon: &ResolvedVoiceLexicon,
    ) -> u64 {
        let endpoint = lexicon.endpoint();
        let engine = if context.using_earlybird {
            &endpoint.earlybird
        } else {
            &endpoint.apple
        };
        let is_trailing = has_trailing_continuation_word(partial, lexicon);
        let word_count = partial.split_whitespace().count();

        if context.is_pure_live_scroll {
            return endpoint.pure_scroll_ms;
        }
        if context.is_steering {
            if is_trailing {
                return endpoint.steering_trailing_ms;
            }
            let base = if word_count <= 2 {
                endpoint.steering_short_ms
            } else {
                endpoint.steering_ms
            };
            return if Self::ends_on_mid_thought_pause(partial) {
                base.max(Self::MID_THOUGHT_PAUSE_MS)
            } else {
                base
            };
        }
        if context.is_live_dictating {
            return engine.live_dictation_ms;
        }
        if is_trailing {
            return endpoint.trailing_continuation_ms;
        }
        if Self::ends_on_mid_thought_pause(partial) {
            let base = if word_count <= 2 {
                engine.short_ms
            } else {
                engine.four_plus_words_ms
            };
            return base.max(Self::MID_THOUGHT_PAUSE_MS);
        }
        if Self::is_complete_instant_command(partial, lexicon) {
            return engine.instant_command_ms;
        }
        if word_count <= 2 {
            return engine.short_ms;
        }
        if word_count == 3 {
            return engine.three_words_ms;
        }
        engine.four_plus_words_ms
    }

    /// Fallback commit timer (ms) when room noise keeps the VAD open.
    pub fn fallback_silence_ms(partial: &str, lexicon: &ResolvedVoiceLexicon) -> u64 {
        let endpoint = lexicon.endpoint();
        if has_trailing_continuation_word(partial, lexicon)
            || Self::ends_on_mid_thought_pause(partial)
        {
            return endpoint.fallback_trailing_ms;
        }
        let word_count = partial.split_whitespace().count();
        if word_count <= 3 {
            endpoint.fallback_short_ms
        } else {
            endpoint.fallback_complete_ms
        }
    }
}

/// Tracks whether a clarifying question from Cue is currently awaiting a short reply (`"yes"`, `"no"`, `"the second one"`).
#[derive(Debug, Default)]
pub struct ShortAnswerWindow {
    deadline_secs: Mutex<f64>,
}

fn unix_now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

impl ShortAnswerWindow {
    pub fn new() -> Self {
        Self::default()
    }

    /// `true` when `reply` asks a question (ignoring `?` inside `http://` / `https://` URL query strings).
    pub fn reply_invites_answer(reply: &str) -> bool {
        if !reply.contains('?') {
            return false;
        }
        Self::strip_urls_preserving_trailing_qmark(reply).contains('?')
    }

    fn strip_urls_preserving_trailing_qmark(text: &str) -> String {
        let lower = text.to_ascii_lowercase();
        if !lower.contains("http://") && !lower.contains("https://") {
            return text.to_string();
        }
        let mut out = String::with_capacity(text.len());
        let mut cursor = 0;
        while cursor < text.len() {
            let rem_low = &lower[cursor..];
            let next_http = rem_low.find("http://").map(|i| (cursor + i, 7usize));
            let next_https = rem_low.find("https://").map(|i| (cursor + i, 8usize));
            let next = match (next_http, next_https) {
                (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };
            let Some((url_start, scheme_len)) = next else {
                out.push_str(&text[cursor..]);
                break;
            };
            out.push_str(&text[cursor..url_start]);
            let mut url_end = url_start + scheme_len;
            for (rel, ch) in text[url_end..].char_indices() {
                if ch.is_whitespace() || matches!(ch, ')' | ']' | '>' | '"' | '\'') {
                    url_end += rel;
                    break;
                }
                url_end = url_start + scheme_len + rel + ch.len_utf8();
            }
            while url_end > url_start + scheme_len && text[..url_end].ends_with('?') {
                url_end -= 1;
            }
            cursor = url_end;
        }
        out
    }

    pub fn open_at(&self, seconds: f64, now_secs: f64) {
        let clamped = seconds.clamp(1.0, 60.0);
        *self
            .deadline_secs
            .lock()
            .expect("ShortAnswerWindow mutex poisoned") = now_secs + clamped;
    }

    pub fn open(&self, seconds: f64) {
        self.open_at(seconds, unix_now_secs());
    }

    pub fn close(&self) {
        *self
            .deadline_secs
            .lock()
            .expect("ShortAnswerWindow mutex poisoned") = 0.0;
    }

    pub fn is_open_at(&self, now_secs: f64) -> bool {
        *self
            .deadline_secs
            .lock()
            .expect("ShortAnswerWindow mutex poisoned")
            > now_secs
    }

    pub fn is_open(&self) -> bool {
        self.is_open_at(unix_now_secs())
    }

    /// `true` when every word of `text` is a recognized short answer (up to 3 words).
    pub fn is_short_answer(text: &str, lexicon: &ResolvedVoiceLexicon) -> bool {
        const POLITE_OR_ARTICLE: &[&str] =
            &["please", "the", "one", "that", "this", "it", "do", "thanks"];
        let words: Vec<String> = trim_edge_punct(text)
            .to_lowercase()
            .split(|c: char| !c.is_alphabetic() && c != '\'')
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        if words.is_empty() || words.len() > 3 {
            return false;
        }
        let has_answer = words.iter().any(|w| lexicon.short_answer_words.contains(w));
        has_answer
            && words.iter().all(|w| {
                lexicon.short_answer_words.contains(w) || POLITE_OR_ARTICLE.contains(&w.as_str())
            })
    }
}

/// Addressee classification for open-mic speech without a wake word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddresseeVerdict {
    Addressed,
    Unclear,
    SideChatter,
}

/// Early reading of an in-progress utterance opening.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpeningKind {
    Instruction,
    Undecided,
    Other,
}

/// Conservative local open-mic addressee classifier (1:1 from Swift `OpenMicAddressee`).
pub struct OpenMicAddressee;

impl OpenMicAddressee {
    const COMMAND_VERBS: &'static [&'static str] = &[
        "open",
        "close",
        "click",
        "double",
        "right",
        "type",
        "scroll",
        "go",
        "search",
        "find",
        "show",
        "play",
        "pause",
        "resume",
        "switch",
        "copy",
        "paste",
        "cut",
        "undo",
        "redo",
        "send",
        "reply",
        "write",
        "read",
        "summarize",
        "summarise",
        "explain",
        "translate",
        "rewrite",
        "delete",
        "move",
        "drag",
        "select",
        "press",
        "hit",
        "tap",
        "zoom",
        "mute",
        "unmute",
        "save",
        "download",
        "refresh",
        "reload",
        "minimize",
        "maximize",
        "quit",
        "launch",
        "start",
        "stop",
        "take",
        "turn",
        "set",
        "add",
        "remove",
        "create",
        "make",
        "draw",
        "circle",
        "highlight",
        "annotate",
        "record",
        "remember",
        "forget",
        "help",
        "tile",
        "snap",
        "hide",
        "pull",
        "bring",
        "navigate",
        "visit",
        "check",
        "look",
        "tell",
        "watch",
        "cancel",
        "clear",
        "new",
        "next",
        "previous",
        "volume",
        "brightness",
        "page",
        "full",
        "dark",
        "light",
        "voice",
        "background",
        "sleep",
        "wake",
        "enter",
        "submit",
        "focus",
        "fill",
        "log",
        "sign",
        "share",
        "rename",
        "duplicate",
        "print",
        "skip",
        "rewind",
        "reopen",
        "toggle",
        "increase",
        "decrease",
        "lower",
        "raise",
        "answer",
        "message",
        "email",
        "call",
        "text",
        "dictate",
        "compose",
        "draft",
        "book",
        "schedule",
        "order",
        "buy",
        "compare",
        "list",
        "count",
        "sort",
        "filter",
        "export",
        "import",
        "attach",
        "upload",
        "change",
        "update",
        "edit",
        "replace",
    ];

    const REQUEST_LEADS: &'static [&'static str] = &[
        "can you",
        "could you",
        "would you",
        "will you",
        "please",
        "i want you to",
        "i need you to",
        "i'd like you to",
        "i would like you to",
        "are you able to",
        "let's",
        "lets",
        "help me",
        "show me",
        "tell me",
        "take me",
        "give me",
        "find me",
        "get me",
        "read me",
    ];

    const CHATTER_OPENERS: &'static [&'static str] = &[
        "i think",
        "i thought",
        "i know",
        "i knew",
        "i don't",
        "i dont",
        "i didn't",
        "i didnt",
        "i was",
        "i am",
        "i'm",
        "im ",
        "i've",
        "i had",
        "i have",
        "i guess",
        "i mean ",
        "i told",
        "i said",
        "i just",
        "i can't",
        "i cant",
        "i could",
        "i would",
        "i'll",
        "i feel",
        "i love",
        "i hate",
        "i saw",
        "i heard",
        "i went",
        "i got",
        "i never",
        "i always",
        "i really",
        "we ",
        "we're",
        "we've",
        "we'll",
        "he ",
        "he's",
        "she ",
        "she's",
        "they ",
        "they're",
        "it's",
        "it was",
        "that's",
        "that was",
        "there's",
        "there was",
        "there are",
        "you know",
        "you're",
        "you were",
        "do you",
        "did you",
        "are you",
        "were you",
        "have you",
        "how are you",
        "how was your",
        "what do you think",
        "what did you",
        "what are you",
        "see you",
        "love you",
        "thank you",
        "thanks",
        "wow",
        "haha",
        "lol",
        "exactly",
        "honestly",
        "seriously",
        "anyway",
        "basically",
        "literally",
        "his ",
        "her ",
        "their ",
        "so i",
        "so we",
        "so he",
        "so she",
        "so they",
        "and i",
        "and then i",
        "but i",
        "because",
        "good morning",
        "good night",
        "goodbye",
        "bye",
        "hello",
        "hi ",
    ];

    const NARRATION_CUES: &'static [&'static str] = &[
        "it said",
        "it says",
        "it did",
        "it didn't",
        "it didnt",
        "it doesn't",
        "it doesnt",
        "it knew",
        "it thought",
        "it asked",
        "it tried",
        "it kept",
        "it told me",
        "it gave me",
        "it showed",
        "it opened",
        "it clicked",
        "it typed",
        "it started",
        "it just",
        "it was like",
        "it got",
        "it seemed",
        "it seems",
        "it understood",
        "it misunderstood",
        "it heard",
        "it went",
        "don't think it",
        "dont think it",
        "cue said",
        "cue did",
        "cue didn't",
        "jarvis said",
        "jarvis did",
    ];

    const SCREEN_THINGS: &'static [&'static str] = &[
        "button",
        "buttons",
        "menu",
        "folder",
        "folders",
        "tab",
        "tabs",
        "window",
        "windows",
        "link",
        "links",
        "icon",
        "icons",
        "cursor",
        "desktop",
        "browser",
        "screenshot",
        "downloads",
        "settings",
        "page",
    ];

    const CORRECTION_CUES: &'static [&'static str] = &[
        "no", "not", "wait", "actually", "instead", "wrong", "other", "don't", "dont", "cancel",
        "back", "again", "retry", "skip", "also", "first", "second", "third", "last", "one", "yes",
        "correct", "right", "left", "top", "bottom", "use", "try", "pick", "choose",
    ];

    const CORRECTION_LEAD_INS: &'static [&'static str] =
        &["actually", "no", "nope", "nah", "wait", "sorry", "instead"];
    const CHOICE_VERBS: &'static [&'static str] = &["use", "try", "pick", "choose"];
    const INSTRUCTION_ADVERBS: &'static [&'static str] = &["also", "just", "maybe", "first"];

    fn lead_in_count(
        tokens: &[String],
        start: usize,
        extra: &[&str],
        lexicon: &ResolvedVoiceLexicon,
    ) -> usize {
        let mut idx = start;
        while idx + 1 < tokens.len()
            && (lexicon.lead_in_words.contains(&tokens[idx])
                || extra.contains(&tokens[idx].as_str()))
        {
            idx += 1;
        }
        idx
    }

    fn asks_for_something(tokens: &[String], extra_verbs: &[&str]) -> bool {
        let Some(first) = tokens.first() else {
            return false;
        };
        if Self::COMMAND_VERBS.contains(&first.as_str()) || extra_verbs.contains(&first.as_str()) {
            return true;
        }
        let joined = format!("{} ", tokens.join(" "));
        Self::REQUEST_LEADS
            .iter()
            .any(|lead| joined.starts_with(&format!("{lead} ")))
    }

    fn opens_conversation(tokens: &[String]) -> bool {
        let Some(first) = tokens.first().map(String::as_str) else {
            return false;
        };
        let next = tokens.get(1).map(String::as_str);
        if matches!(first, "right" | "double") && next != Some("click") {
            return true;
        }
        if first == "full" && next != Some("screen") {
            return true;
        }
        if matches!(first, "dark" | "light") && next != Some("mode") {
            return true;
        }
        if first == "page" && !matches!(next, Some("up" | "down")) {
            return true;
        }
        if matches!(first, "new" | "next" | "previous") {
            const UI_TARGETS: &[&str] = &[
                "tab", "window", "track", "page", "chat", "note", "email", "message", "song",
                "video",
            ];
            return next.is_none_or(|n| !UI_TARGETS.contains(&n));
        }
        if first == "look" {
            let rest = format!("{} ", tokens[1..].join(" "));
            return Self::CHATTER_OPENERS
                .iter()
                .any(|opener| rest.starts_with(opener));
        }
        false
    }

    fn asks_in_later_clause(raw: &str) -> bool {
        const CLAUSE_LEAD_INS: &[&str] = &[
            "so", "and", "then", "now", "please", "just", "okay", "ok", "but",
        ];
        raw.to_lowercase()
            .split([',', '.', ';', '!', '?'])
            .skip(1)
            .any(|clause| {
                let ws: Vec<String> = split_words_keep_apostrophe(clause)
                    .into_iter()
                    .skip_while(|w| CLAUSE_LEAD_INS.contains(&w.as_str()))
                    .collect();
                !Self::opens_conversation(&ws) && Self::asks_for_something(&ws, &[])
            })
    }

    fn narrates_assistant(raw: &str, tokens: &[String]) -> bool {
        let Some(first) = tokens.first() else {
            return false;
        };
        if first == "cue" || first == "jarvis" {
            return false;
        }
        let padded = format!(" {} ", tokens.join(" "));
        let hits = Self::NARRATION_CUES
            .iter()
            .filter(|cue| padded.contains(&format!(" {cue} ")))
            .count();
        if !(hits >= 2 || (hits >= 1 && tokens.len() >= 12)) {
            return false;
        }
        !Self::asks_in_later_clause(raw)
    }

    /// Reads the opening of an in-progress utterance.
    pub fn opening(partial: &str, lexicon: &ResolvedVoiceLexicon) -> OpeningKind {
        let tokens = split_words_keep_apostrophe(partial);
        if tokens.is_empty() {
            return OpeningKind::Undecided;
        }
        if VoiceEndpointPolicy::is_complete_instant_command(partial, lexicon) {
            return OpeningKind::Instruction;
        }
        let mut extra =
            Vec::with_capacity(Self::CORRECTION_LEAD_INS.len() + Self::INSTRUCTION_ADVERBS.len());
        extra.extend_from_slice(Self::CORRECTION_LEAD_INS);
        extra.extend_from_slice(Self::INSTRUCTION_ADVERBS);
        let leads = Self::lead_in_count(&tokens, 0, &extra, lexicon);
        let rest = &tokens[leads..];
        let Some(first) = rest.first() else {
            return OpeningKind::Undecided;
        };
        if rest.len() == 1
            && (lexicon.lead_in_words.contains(first)
                || Self::CORRECTION_LEAD_INS.contains(&first.as_str())
                || Self::INSTRUCTION_ADVERBS.contains(&first.as_str())
                || (Self::opens_conversation(rest)
                    && Self::COMMAND_VERBS.contains(&first.as_str())))
        {
            return OpeningKind::Undecided;
        }
        if Self::opens_conversation(rest) {
            return OpeningKind::Other;
        }
        let extra_verbs = if leads > 0 { Self::CHOICE_VERBS } else { &[] };
        if Self::asks_for_something(rest, extra_verbs) {
            return OpeningKind::Instruction;
        }
        let so_far = format!("{} ", rest.join(" "));
        if Self::REQUEST_LEADS.iter().any(|l| l.starts_with(&so_far)) {
            OpeningKind::Undecided
        } else {
            OpeningKind::Other
        }
    }

    /// Classify whether open-mic speech is addressed to Cue, unclear, or side chatter.
    pub fn assess(raw: &str, lexicon: &ResolvedVoiceLexicon) -> AddresseeVerdict {
        let tokens = split_words_keep_apostrophe(raw);
        if tokens.is_empty() {
            return AddresseeVerdict::Unclear;
        }
        let joined = tokens.join(" ");
        let padded = format!("{joined} ");

        if VoiceEndpointPolicy::is_complete_instant_command(raw, lexicon) {
            return AddresseeVerdict::Addressed;
        }

        let idx = Self::lead_in_count(&tokens, 0, &[], lexicon);
        let rest_slice = &tokens[idx..];
        let rest = format!("{} ", rest_slice.join(" "));
        let first = tokens[idx].as_str();

        if Self::asks_for_something(rest_slice, &[]) {
            return AddresseeVerdict::Addressed;
        }

        let corr_idx = Self::lead_in_count(&tokens, idx, Self::CORRECTION_LEAD_INS, lexicon);
        if corr_idx > idx {
            let after_slice = &tokens[corr_idx..];
            let after_corr = format!("{} ", after_slice.join(" "));
            if Self::asks_for_something(after_slice, Self::CHOICE_VERBS)
                || after_corr.starts_with("i meant ")
                || after_corr.starts_with("i mean ")
            {
                return AddresseeVerdict::Addressed;
            }
        }
        if rest.starts_with("i meant ") {
            return AddresseeVerdict::Addressed;
        }
        if Self::REQUEST_LEADS
            .iter()
            .any(|lead| padded.contains(&format!(" {lead} ")))
        {
            return AddresseeVerdict::Addressed;
        }

        const QUESTION_STARTERS: &[&str] = &[
            "what", "what's", "whats", "where", "where's", "which", "who", "who's", "how", "why",
            "when",
        ];
        const DEICTIC: &[&str] = &[
            "this", "that", "these", "those", "here", "screen", "page", "window", "tab", "it",
        ];
        if QUESTION_STARTERS.contains(&first)
            && tokens.iter().any(|t| DEICTIC.contains(&t.as_str()))
            && !Self::CHATTER_OPENERS.iter().any(|o| rest.starts_with(o))
        {
            return AddresseeVerdict::Addressed;
        }

        const ASSISTANT_QUESTION_LEADS: &[&str] = &[
            "do you know ",
            "do you see ",
            "do you recognize ",
            "do you recognise ",
            "what do you think of ",
        ];
        if ASSISTANT_QUESTION_LEADS.iter().any(|l| rest.starts_with(l))
            && tokens
                .iter()
                .any(|t| DEICTIC.contains(&t.as_str()) || QUESTION_STARTERS.contains(&t.as_str()))
        {
            return AddresseeVerdict::Addressed;
        }

        const ASSISTANT_STATUS_CHECKS: &[&str] = &[
            "what are you doing",
            "are you listening",
            "are you still there",
            "are you done",
            "have you finished",
        ];
        if ASSISTANT_STATUS_CHECKS.iter().any(|s| rest.starts_with(s)) {
            return AddresseeVerdict::Addressed;
        }

        if rest.starts_with("did you ")
            && tokens
                .get(idx + 2)
                .is_some_and(|w| Self::COMMAND_VERBS.contains(&w.as_str()))
        {
            return AddresseeVerdict::Addressed;
        }

        if rest.starts_with("that's ")
            || rest.starts_with("thats ")
            || rest.starts_with("it's ")
            || rest.starts_with("its ")
        {
            const FEEDBACK_CUES: &[&str] = &[
                "wrong", "right", "not", "working", "loading", "broken", "left", "top", "bottom",
                "button", "link", "tab", "one", "here", "there",
            ];
            if tokens.len() <= 8 && tokens.iter().any(|t| FEEDBACK_CUES.contains(&t.as_str())) {
                return AddresseeVerdict::Addressed;
            }
        }

        if Self::CHATTER_OPENERS
            .iter()
            .any(|o| rest.starts_with(o) || padded.starts_with(o))
        {
            let wants_action = tokens.iter().enumerate().any(|(offset, word)| {
                offset >= 1
                    && Self::COMMAND_VERBS.contains(&word.as_str())
                    && matches!(
                        tokens[offset - 1].as_str(),
                        "to" | "and" | "please" | "just"
                    )
            });
            const INTENT_VERBS: &[&str] =
                &["want", "need", "wanna", "gotta", "should", "let's", "lets"];
            if wants_action && tokens.iter().any(|t| INTENT_VERBS.contains(&t.as_str())) {
                return AddresseeVerdict::Unclear;
            }
            if tokens
                .iter()
                .any(|t| Self::SCREEN_THINGS.contains(&t.as_str()))
                || Self::asks_in_later_clause(raw)
            {
                return AddresseeVerdict::Unclear;
            }
            return AddresseeVerdict::SideChatter;
        }

        if Self::narrates_assistant(raw, &tokens) {
            return AddresseeVerdict::SideChatter;
        }
        AddresseeVerdict::Unclear
    }

    pub fn should_show_listening_orb(
        raw: &str,
        short_answer_window_open: bool,
        lexicon: &ResolvedVoiceLexicon,
    ) -> bool {
        if looks_like_third_person_or_hypothetical(raw) {
            return false;
        }
        if short_answer_window_open && ShortAnswerWindow::is_short_answer(raw, lexicon) {
            return true;
        }
        if VoiceEndpointPolicy::is_complete_instant_command(raw, lexicon) {
            return true;
        }
        let tokens = split_words_keep_apostrophe(raw);
        if tokens.len() < 2 {
            return false;
        }
        let idx = Self::lead_in_count(&tokens, 0, &[], lexicon);
        if Self::opens_conversation(&tokens[idx..]) {
            return false;
        }
        Self::assess(raw, lexicon) == AddresseeVerdict::Addressed
    }

    fn asks_what_is_being_done(raw: &str, lexicon: &ResolvedVoiceLexicon) -> bool {
        let tokens = split_words_keep_apostrophe(raw);
        if tokens.is_empty() {
            return false;
        }
        let idx = Self::lead_in_count(&tokens, 0, Self::CORRECTION_LEAD_INS, lexicon);
        let asked = &tokens[idx..];
        let Some(first) = asked.first() else {
            return false;
        };
        if first != "what" && first != "why" {
            return false;
        }
        if asked.get(2).map(String::as_str) != Some("you") {
            return false;
        }
        asked[2..]
            .iter()
            .any(|w| matches!(w.as_str(), "do" | "doing" | "done"))
    }

    pub fn allows_steering(raw: &str, lexicon: &ResolvedVoiceLexicon) -> bool {
        if Self::asks_what_is_being_done(raw, lexicon) {
            return true;
        }
        match Self::assess(raw, lexicon) {
            AddresseeVerdict::Addressed => true,
            AddresseeVerdict::SideChatter => false,
            AddresseeVerdict::Unclear => {
                let tokens = split_words_keep_apostrophe(raw);
                if tokens.len() <= 8
                    && tokens
                        .iter()
                        .any(|t| Self::CORRECTION_CUES.contains(&t.as_str()))
                {
                    return true;
                }
                let scan_limit = tokens.len().min(4);
                for i in 0..scan_limit {
                    if Self::CORRECTION_LEAD_INS.contains(&tokens[i].as_str()) {
                        let look_end = tokens.len().min(i + 4);
                        for tok in &tokens[(i + 1)..look_end] {
                            if Self::COMMAND_VERBS.contains(&tok.as_str())
                                || Self::CHOICE_VERBS.contains(&tok.as_str())
                            {
                                return true;
                            }
                        }
                    }
                }
                false
            }
        }
    }

    pub fn allows_steering_with_grace(
        raw: &str,
        seconds_since_own_command: Option<f64>,
        lexicon: &ResolvedVoiceLexicon,
    ) -> bool {
        if let Some(elapsed) = seconds_since_own_command
            && elapsed >= 0.0
            && elapsed * 1000.0 <= lexicon.endpoint().steering_continuation_grace_ms as f64
            && Self::assess(raw, lexicon) != AddresseeVerdict::SideChatter
        {
            return true;
        }
        Self::allows_steering(raw, lexicon)
    }
}

/// Active voice loop context for [`VoiceIntentClassifier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum VoiceIntentContext {
    Dormant,
    Awake,
    AwaitingAnswer,
    Working,
    Confirming,
}

/// Classified top-level intent for a transcript.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum VoiceIntent {
    None,
    Wake,
    WakeBare,
    WakePending,
    Stop,
    Sleep,
    Confirm,
    Deny,
    Command,
    Steer,
    Noise,
    SideChatter,
}

/// Output of [`VoiceIntentClassifier::classify`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoiceIntentResult {
    pub intent: VoiceIntent,
    pub command: String,
}

impl VoiceIntentResult {
    pub fn new(intent: VoiceIntent, command: impl Into<String>) -> Self {
        Self {
            intent,
            command: command.into(),
        }
    }
}

/// Pure transcript-to-intent classifier (1:1 from Swift `VoiceIntentClassifier`).
pub struct VoiceIntentClassifier;

impl VoiceIntentClassifier {
    pub fn classify(
        transcript: &str,
        context: VoiceIntentContext,
        wake_word: &str,
        lexicon: &ResolvedVoiceLexicon,
    ) -> VoiceIntentResult {
        let text = transcript.trim();
        let low = text.to_lowercase();
        if trim_edge_punct(text).is_empty() {
            return VoiceIntentResult::new(VoiceIntent::None, "");
        }
        let hypothetical = looks_like_third_person_or_hypothetical(text);

        match context {
            VoiceIntentContext::Confirming => match confirmation_answer(&low, lexicon) {
                Some(true) => VoiceIntentResult::new(VoiceIntent::Confirm, ""),
                Some(false) => VoiceIntentResult::new(VoiceIntent::Deny, ""),
                None => VoiceIntentResult::new(VoiceIntent::None, ""),
            },
            VoiceIntentContext::Dormant => {
                if hypothetical {
                    return VoiceIntentResult::new(VoiceIntent::None, "");
                }
                match classify_dormant_wake(text, wake_word, lexicon) {
                    DormantWakeDecision::None => VoiceIntentResult::new(VoiceIntent::None, ""),
                    DormantWakeDecision::AmbiguousBare => {
                        VoiceIntentResult::new(VoiceIntent::WakePending, "")
                    }
                    DormantWakeDecision::Direct { command } => {
                        if command.is_empty() {
                            return VoiceIntentResult::new(VoiceIntent::WakeBare, "");
                        }
                        if is_direct_sleep_command(&command, wake_word, lexicon) {
                            return VoiceIntentResult::new(VoiceIntent::Sleep, "");
                        }
                        VoiceIntentResult::new(VoiceIntent::Wake, command)
                    }
                }
            }
            VoiceIntentContext::Awake
            | VoiceIntentContext::AwaitingAnswer
            | VoiceIntentContext::Working => {
                if !hypothetical && matches_unambiguous_sleep_phrase(&low, lexicon) {
                    return VoiceIntentResult::new(VoiceIntent::Sleep, "");
                }
                if context == VoiceIntentContext::Working
                    && is_explicit_stop_intent(text, wake_word, lexicon)
                {
                    return VoiceIntentResult::new(VoiceIntent::Stop, "");
                }

                let mut body = text.to_string();
                let mut addressed_by_name = false;
                if !hypothetical
                    && let DormantWakeDecision::Direct { command } =
                        classify_dormant_wake(text, wake_word, lexicon)
                {
                    addressed_by_name = true;
                    body = command;
                    if body.is_empty() {
                        return VoiceIntentResult::new(VoiceIntent::WakeBare, "");
                    }
                }

                if is_direct_sleep_command(&body, wake_word, lexicon) {
                    return VoiceIntentResult::new(VoiceIntent::Sleep, "");
                }

                if context == VoiceIntentContext::Working {
                    if is_explicit_stop_intent(&body, wake_word, lexicon) {
                        return VoiceIntentResult::new(VoiceIntent::Stop, "");
                    }
                    if addressed_by_name {
                        return VoiceIntentResult::new(VoiceIntent::Steer, body);
                    }
                    if is_trivial_open_session_noise(&body, lexicon, false) {
                        return VoiceIntentResult::new(VoiceIntent::Noise, "");
                    }
                    return if OpenMicAddressee::allows_steering(&body, lexicon) {
                        VoiceIntentResult::new(VoiceIntent::Steer, body)
                    } else {
                        VoiceIntentResult::new(VoiceIntent::SideChatter, "")
                    };
                }

                if addressed_by_name {
                    return VoiceIntentResult::new(VoiceIntent::Wake, body);
                }
                let answering = context == VoiceIntentContext::AwaitingAnswer;
                if is_trivial_open_session_noise(&body, lexicon, answering) {
                    return VoiceIntentResult::new(VoiceIntent::Noise, "");
                }
                if answering && ShortAnswerWindow::is_short_answer(&body, lexicon) {
                    return VoiceIntentResult::new(VoiceIntent::Command, body);
                }
                if OpenMicAddressee::assess(&body, lexicon) == AddresseeVerdict::SideChatter {
                    return VoiceIntentResult::new(VoiceIntent::SideChatter, "");
                }
                VoiceIntentResult::new(VoiceIntent::Command, body)
            }
        }
    }
}

/// Facade namespace grouping Cue's turn-taking policies (dormant wake, endpointing, intent classification).
pub struct VoiceTurnPolicy;

impl VoiceTurnPolicy {
    pub fn classify_dormant_wake(
        transcript: &str,
        wake_word: &str,
        lexicon: &ResolvedVoiceLexicon,
    ) -> DormantWakeDecision {
        classify_dormant_wake(transcript, wake_word, lexicon)
    }

    pub fn target_silence_ms(
        partial: &str,
        context: EndpointContext,
        lexicon: &ResolvedVoiceLexicon,
    ) -> u64 {
        VoiceEndpointPolicy::target_silence_ms(partial, context, lexicon)
    }

    pub fn fallback_silence_ms(partial: &str, lexicon: &ResolvedVoiceLexicon) -> u64 {
        VoiceEndpointPolicy::fallback_silence_ms(partial, lexicon)
    }

    pub fn classify_intent(
        transcript: &str,
        context: VoiceIntentContext,
        wake_word: &str,
        lexicon: &ResolvedVoiceLexicon,
    ) -> VoiceIntentResult {
        VoiceIntentClassifier::classify(transcript, context, wake_word, lexicon)
    }
}

// ---------------------------------------------------------------------------
// VoiceHoldPolicy (1:1 from VoiceHoldPolicy.swift)
// ---------------------------------------------------------------------------

/// Decision returned by [`VoiceHoldPolicy::decide`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoiceHoldDecision {
    /// Keep holding new actions while the user speaks.
    Hold,
    /// Resume the running task with a human-readable release reason.
    Release(String),
    /// A correction, answer, or new instruction arrived: stop the in-flight plan and replan.
    Redirect,
}

/// Mid-task speech hold policy (1:1 from Swift `VoiceHoldPolicy`).
pub struct VoiceHoldPolicy;

impl VoiceHoldPolicy {
    pub const NO_WORDS_RELEASE_MS: u64 = 900;
    pub const COMMAND_TAIL_MS: u64 = 700;
    pub const RELEASE_AFTER_WORDS: usize = 3;
    pub const MAX_HOLD_MS: u64 = 3000;
    pub const MAX_CORRECTION_HOLD_MS: u64 = 60_000;
    pub const END_OF_SPEECH_SECONDS: f64 = 0.8;
    pub const STEERING_GRACE_SECONDS: f64 = 2.0;
    pub const OPEN_SENTENCE_GRACE_SECONDS: f64 = 8.0;

    const LEAD_WORDS: &'static [&'static str] = &[
        "no",
        "nope",
        "nah",
        "not",
        "wait",
        "actually",
        "instead",
        "wrong",
        "undo",
        "cancel",
        "different",
        "other",
        "another",
        "oops",
        "nevermind",
    ];

    const ANSWER_WORDS: &'static [&'static str] = &[
        "yes", "yeah", "yep", "yup", "sure", "ok", "okay", "correct", "right", "exactly",
    ];
    const MAX_ANSWER_WORDS: usize = 2;

    const LEAD_PHRASES: &'static [(&'static str, &'static str)] = &[
        ("hold", "on"),
        ("hang", "on"),
        ("one", "sec"),
        ("one", "second"),
        ("just", "a"),
        ("go", "back"),
        ("never", "mind"),
        ("the", "other"),
        ("that", "one"),
        ("this", "one"),
        ("the", "first"),
        ("the", "second"),
        ("the", "third"),
        ("the", "last"),
        ("the", "next"),
        ("the", "top"),
        ("the", "bottom"),
        ("the", "left"),
        ("the", "right"),
        ("not", "that"),
        ("not", "this"),
        ("do", "it"),
        ("go", "ahead"),
        ("try", "again"),
        ("the", "blue"),
        ("the", "red"),
        ("the", "green"),
        ("the", "big"),
        ("the", "small"),
    ];

    const FILLERS: &'static [&'static str] = &[
        "um", "umm", "uhm", "uh", "uhh", "er", "erm", "ah", "oh", "hm", "hmm", "mm", "mhm",
    ];

    fn words(text: &str) -> Vec<String> {
        text.to_lowercase()
            .split(|c: char| !c.is_alphanumeric() && c != '\'')
            .map(|s| s.replace('\'', ""))
            .filter(|s| !s.is_empty())
            .collect()
    }

    /// True when Cue is addressed directly (`"Cue, the other one"`), not merely mentioned.
    pub fn addresses_assistant(
        text: &str,
        wake_word: &str,
        lexicon: &ResolvedVoiceLexicon,
    ) -> bool {
        matches!(
            classify_dormant_wake(text, wake_word, lexicon),
            DormantWakeDecision::Direct { .. }
        )
    }

    /// True when `text` starts like a correction or short answer (`"no"`, `"wait"`, `"actually"`,
    /// `"not that one"`, `"the other one"`, `"yes"`), or directly addresses the wake word.
    pub fn starts_like_correction(
        text: &str,
        wake_word: &str,
        lexicon: &ResolvedVoiceLexicon,
    ) -> bool {
        let mut ws = Self::words(text);
        while ws
            .first()
            .is_some_and(|f| Self::FILLERS.contains(&f.as_str()))
        {
            ws.remove(0);
        }
        let Some(first) = ws.first() else {
            return false;
        };
        if Self::addresses_assistant(text, wake_word, lexicon) {
            return true;
        }
        if Self::LEAD_WORDS.contains(&first.as_str()) {
            return true;
        }
        if Self::ANSWER_WORDS.contains(&first.as_str()) && ws.len() <= Self::MAX_ANSWER_WORDS {
            return true;
        }
        if ws.len() >= 2
            && Self::LEAD_PHRASES
                .iter()
                .any(|&(a, b)| ws[0] == a && ws[1] == b)
        {
            return true;
        }
        false
    }

    /// Words capable of starting a hold (excludes fillers and single-character noise).
    pub fn hold_words(text: &str) -> Vec<String> {
        Self::words(text)
            .into_iter()
            .filter(|w| !Self::FILLERS.contains(&w.as_str()) && w.len() >= 2)
            .collect()
    }

    /// Whether speech heard during a running task should start a hold.
    pub fn should_start_hold(
        heard: &str,
        onset_ms_after_commit: Option<u64>,
        wake_word: &str,
        wake_word_required: bool,
        continues_command: bool,
        lexicon: &ResolvedVoiceLexicon,
    ) -> bool {
        if Self::hold_words(heard).is_empty() {
            return false;
        }
        if wake_word_required
            && classify_dormant_wake(heard, wake_word, lexicon) == DormantWakeDecision::None
        {
            return false;
        }
        if continues_command {
            return true;
        }
        let correction = Self::starts_like_correction(heard, wake_word, lexicon);
        if let Some(ms) = onset_ms_after_commit
            && ms < Self::COMMAND_TAIL_MS
            && !correction
        {
            return false;
        }
        let spoken: Vec<String> = Self::words(heard)
            .into_iter()
            .filter(|w| !Self::FILLERS.contains(&w.as_str()))
            .collect();
        !(spoken.len() >= Self::RELEASE_AFTER_WORDS
            && !correction
            && OpenMicAddressee::opening(heard, lexicon) == OpeningKind::Other)
    }

    /// Short correction/answer (<= 4 words) that should bypass minimum-length steering filters.
    pub fn is_short_correction(
        text: &str,
        wake_word: &str,
        lexicon: &ResolvedVoiceLexicon,
    ) -> bool {
        let ws = Self::words(text);
        if ws.is_empty() || ws.len() > 4 {
            return false;
        }
        Self::starts_like_correction(text, wake_word, lexicon)
    }

    /// Whether resumed speech after a pause keeps the hold open.
    pub const fn continues_after_pause(held_ms: u64) -> bool {
        held_ms < Self::MAX_CORRECTION_HOLD_MS
    }

    /// Decide whether to hold, release, or redirect given the speech heard so far.
    pub fn decide(
        utterance: &str,
        held_ms: u64,
        ended: bool,
        wake_word: &str,
        wake_word_required: bool,
        continues_command: bool,
        lexicon: &ResolvedVoiceLexicon,
    ) -> VoiceHoldDecision {
        let ws: Vec<String> = Self::words(utterance)
            .into_iter()
            .filter(|w| !Self::FILLERS.contains(&w.as_str()))
            .collect();
        if ws.is_empty() {
            if ended || held_ms >= Self::NO_WORDS_RELEASE_MS {
                return VoiceHoldDecision::Release("no words".to_string());
            }
            return VoiceHoldDecision::Hold;
        }
        if continues_command {
            if ended || held_ms >= Self::MAX_CORRECTION_HOLD_MS {
                return VoiceHoldDecision::Redirect;
            }
            return VoiceHoldDecision::Hold;
        }
        if looks_like_third_person_or_hypothetical(utterance) {
            return VoiceHoldDecision::Release("not meant for Cue".to_string());
        }
        let names_assistant = Self::addresses_assistant(utterance, wake_word, lexicon);
        let correction = if wake_word_required {
            names_assistant
        } else {
            names_assistant || Self::starts_like_correction(utterance, wake_word, lexicon)
        };
        if correction && !names_assistant && Self::ANSWER_WORDS.contains(&ws[0].as_str()) && !ended
        {
            return if held_ms >= Self::MAX_HOLD_MS {
                VoiceHoldDecision::Release("held too long".to_string())
            } else {
                VoiceHoldDecision::Hold
            };
        }
        if correction {
            if ended || held_ms >= Self::MAX_CORRECTION_HOLD_MS {
                return VoiceHoldDecision::Redirect;
            }
            return VoiceHoldDecision::Hold;
        }
        let opening = if wake_word_required {
            OpeningKind::Other
        } else {
            OpenMicAddressee::opening(utterance, lexicon)
        };
        if opening == OpeningKind::Instruction {
            if ended {
                return VoiceHoldDecision::Redirect;
            }
            return if held_ms >= Self::MAX_CORRECTION_HOLD_MS {
                VoiceHoldDecision::Release("held too long".to_string())
            } else {
                VoiceHoldDecision::Hold
            };
        }
        if ended || (ws.len() >= Self::RELEASE_AFTER_WORDS && opening == OpeningKind::Other) {
            return VoiceHoldDecision::Release("not a correction".to_string());
        }
        if held_ms >= Self::MAX_HOLD_MS {
            VoiceHoldDecision::Release("held too long".to_string())
        } else {
            VoiceHoldDecision::Hold
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lex() -> ResolvedVoiceLexicon {
        ResolvedVoiceLexicon::built_in_default()
    }

    #[test]
    fn speech_language_plan_routes_english_ultra_and_fallback() {
        let en = SpeechLanguagePlan::resolve(&["en-US".into(), "es-ES".into()], |_| None);
        assert!(en.primary_is_english());
        assert!(!en.all_english);
        assert!(en.uses_voice_pack());
        assert_eq!(
            en.parakeet_choice(false, true),
            ParakeetModelChoice::EnglishV2
        );
        assert_eq!(
            en.stopgap_choice(false, true),
            Some(ParakeetModelChoice::MultilingualUltra)
        );
        assert_eq!(en.stopgap_choice(true, true), None);

        let fr = SpeechLanguagePlan::resolve(&["fr-FR".into()], |_| None);
        assert!(!fr.primary_is_english());
        assert!(fr.uses_voice_pack());
        assert_eq!(
            fr.parakeet_choice(true, false),
            ParakeetModelChoice::MultilingualUltra
        );
        assert_eq!(fr.stopgap_choice(true, false), None);

        let ja = SpeechLanguagePlan::resolve(&["ja-JP".into()], |id| {
            SpeechLanguagePlan::best_locale(id, &["en-US", "ja-JP", "zh-CN"])
        });
        assert!(!ja.uses_voice_pack());
        assert_eq!(ja.fallback_command_locale.as_deref(), Some("ja-JP"));
        assert!(ja.summary().contains("ja-JP"));
    }

    #[test]
    fn speech_language_plan_best_locale_prefers_region_and_script() {
        let supported = &["zh-TW", "zh-Hans-CN", "zh-CN", "en-GB", "en-US"];
        assert_eq!(
            SpeechLanguagePlan::best_locale("zh-Hans-CN", supported).as_deref(),
            Some("zh-Hans-CN")
        );
        assert_eq!(
            SpeechLanguagePlan::best_locale("zh-CN", supported).as_deref(),
            Some("zh-CN")
        );
        assert_eq!(
            SpeechLanguagePlan::best_locale("en_AU", supported).as_deref(),
            Some("en-GB")
        );
    }

    #[test]
    fn voice_power_policy_easing_and_linger() {
        let normal = VoicePowerPolicy::new(false, false);
        assert!(!normal.is_constrained());
        assert_eq!(normal.parakeet_linger_seconds(), 300.0);
        assert_eq!(normal.summary(), "normal");

        let lpm = VoicePowerPolicy::new(true, false);
        assert!(lpm.is_constrained());
        assert_eq!(lpm.parakeet_linger_seconds(), 0.0);
        assert_eq!(lpm.summary(), "easing off (Low Power Mode)");

        let both = VoicePowerPolicy::new(true, true);
        assert!(both.is_constrained());
        assert_eq!(both.parakeet_linger_seconds(), 0.0);
        assert_eq!(
            both.summary(),
            "easing off (Low Power Mode, thermal pressure)"
        );
    }

    #[test]
    fn voice_lexicon_json_roundtrip_and_multilingual_packs() {
        let built = VoiceLexicon::built_in();
        let json = serde_json::to_vec(&built).unwrap();
        let decoded = VoiceLexicon::decode(&json).unwrap();
        assert_eq!(decoded, built);

        let resolved = built.resolve(&["es-ES".into(), "fr-FR".into()]);
        assert_eq!(resolved.active_languages, vec!["es", "fr"]);
        assert!(resolved.stop_words.contains("alto"));
        assert!(resolved.stop_words.contains("arrête"));
        assert!(resolved.confirm_words.contains("confirmar"));
        assert!(resolved.yes_words.contains("oui"));
    }

    #[test]
    fn voice_lexicon_normalizes_domain_terms() {
        assert_eq!(
            normalize_stt_transcript("hey queue open open router and dis chord"),
            "hey Cue open OpenRouter and Discord"
        );
        assert_eq!(
            normalize_stt_transcript("check get hub and chat gpt on you tube"),
            "check GitHub and ChatGPT on YouTube"
        );
        assert_eq!(
            normalize_stt_transcript("launch air cue with para keet and o llama"),
            "launch Aere Cue with Parakeet and Ollama"
        );
        assert_eq!(
            normalize_stt_transcript("Hey Q, open GitHub."),
            "hey Cue, open GitHub."
        );
        assert_eq!(normalize_stt_transcript("what is Rost?"), "what is Rust?");
    }

    #[test]
    fn dormant_wake_distinguishes_direct_address_from_mention() {
        let l = lex();
        assert_eq!(
            classify_dormant_wake("Cue open YouTube", "cue", &l),
            DormantWakeDecision::Direct {
                command: "open YouTube".into()
            }
        );
        assert_eq!(
            classify_dormant_wake("Hey Cue, refresh the page", "cue", &l),
            DormantWakeDecision::Direct {
                command: "refresh the page".into()
            }
        );
        assert_eq!(
            classify_dormant_wake("the Cue team is great", "cue", &l),
            DormantWakeDecision::None
        );
        assert_eq!(
            classify_dormant_wake("a cue", "cue", &l),
            DormantWakeDecision::AmbiguousBare
        );
        assert_eq!(wake_bias_phrase("hey cue", &l), "cue");
    }

    #[test]
    fn endpoint_policy_matches_swift_timings() {
        let l = lex();
        let eb = EndpointContext {
            using_earlybird: true,
            ..Default::default()
        };
        assert_eq!(
            VoiceEndpointPolicy::target_silence_ms("open YouTube", eb, &l),
            300
        );
        assert_eq!(
            VoiceEndpointPolicy::target_silence_ms("new tab", eb, &l),
            300
        );
        assert_eq!(
            VoiceEndpointPolicy::target_silence_ms("open the document and", eb, &l),
            2200
        );
        assert_eq!(
            VoiceEndpointPolicy::target_silence_ms("reply to Anna,", eb, &l),
            700
        );
        assert_eq!(
            VoiceEndpointPolicy::target_silence_ms("check my calendar for tomorrow", eb, &l),
            460
        );
        assert_eq!(
            VoiceEndpointPolicy::fallback_silence_ms("open and", &l),
            2500
        );
        assert_eq!(
            VoiceEndpointPolicy::fallback_silence_ms("check my calendar for tomorrow", &l),
            850
        );
    }

    #[test]
    fn short_answer_window_ignores_url_query_question_marks() {
        assert!(!ShortAnswerWindow::reply_invites_answer(
            "Opened https://example.com/search?q=rust"
        ));
        assert!(ShortAnswerWindow::reply_invites_answer(
            "Should I send the email to Alex?"
        ));

        let win = ShortAnswerWindow::new();
        win.open_at(10.0, 100.0);
        assert!(win.is_open_at(105.0));
        assert!(!win.is_open_at(115.0));

        let l = lex();
        assert!(ShortAnswerWindow::is_short_answer("the second one", &l));
        assert!(!ShortAnswerWindow::is_short_answer(
            "open the second tab please",
            &l
        ));
    }

    #[test]
    fn open_mic_addressee_and_intent_classifier() {
        let l = lex();
        assert_eq!(
            OpenMicAddressee::assess("open Spotify", &l),
            AddresseeVerdict::Addressed
        );
        assert_eq!(
            OpenMicAddressee::assess("I think he went to the store yesterday", &l),
            AddresseeVerdict::SideChatter
        );
        assert!(OpenMicAddressee::allows_steering("no, the second one", &l));
        assert!(!OpenMicAddressee::allows_steering(
            "I think we should grab lunch later",
            &l
        ));

        assert_eq!(
            VoiceIntentClassifier::classify("stop", VoiceIntentContext::Working, "cue", &l).intent,
            VoiceIntent::Stop
        );
        assert_eq!(
            VoiceIntentClassifier::classify(
                "click the stop button",
                VoiceIntentContext::Working,
                "cue",
                &l
            )
            .intent,
            VoiceIntent::Steer
        );
        assert_eq!(
            VoiceIntentClassifier::classify("go to sleep", VoiceIntentContext::Awake, "cue", &l)
                .intent,
            VoiceIntent::Sleep
        );
        assert_eq!(
            VoiceIntentClassifier::classify("confirm", VoiceIntentContext::Confirming, "cue", &l)
                .intent,
            VoiceIntent::Confirm
        );
        assert_eq!(
            VoiceIntentClassifier::classify("cancel", VoiceIntentContext::Confirming, "cue", &l)
                .intent,
            VoiceIntent::Deny
        );
    }

    #[test]
    fn voice_hold_policy_handles_corrections_tails_and_side_talk() {
        let l = lex();
        assert!(VoiceHoldPolicy::starts_like_correction(
            "no, the other one",
            "cue",
            &l
        ));
        assert!(VoiceHoldPolicy::starts_like_correction(
            "Cue, wait",
            "cue",
            &l
        ));
        assert!(VoiceHoldPolicy::is_short_correction("not that", "cue", &l));

        // Command tail (<700ms) that isn't a correction does not hold.
        assert!(!VoiceHoldPolicy::should_start_hold(
            "please",
            Some(250),
            "cue",
            false,
            false,
            &l
        ));
        // Command tail that opens a correction DOES hold.
        assert!(VoiceHoldPolicy::should_start_hold(
            "no, Spotify",
            Some(250),
            "cue",
            false,
            false,
            &l
        ));

        assert_eq!(
            VoiceHoldPolicy::decide("actually use Safari", 1200, true, "cue", false, false, &l),
            VoiceHoldDecision::Redirect
        );
        assert_eq!(
            VoiceHoldPolicy::decide(
                "he told me yesterday about lunch",
                800,
                false,
                "cue",
                false,
                false,
                &l
            ),
            VoiceHoldDecision::Release("not a correction".into())
        );
        assert_eq!(
            VoiceHoldPolicy::decide("um uh", 950, false, "cue", false, false, &l),
            VoiceHoldDecision::Release("no words".into())
        );
    }

    #[test]
    fn unfinished_sentence_and_hallucination_loop_detection() {
        let l = lex();
        assert!(UnfinishedSentence::ends_open("I like it because"));
        assert!(UnfinishedSentence::ends_open("tell Anna that"));
        assert!(!UnfinishedSentence::ends_open("what is that"));
        assert!(UnfinishedSentence::is_rest("tell Anna I am late", 2.0, &l));
        assert!(!UnfinishedSentence::is_rest("open Safari", 2.0, &l));

        assert!(looks_like_asr_hallucination_loop("I'm not I'm not I'm not"));
        assert!(!looks_like_asr_hallucination_loop(
            "open my calendar please"
        ));
    }
}
