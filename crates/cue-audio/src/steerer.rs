//! Mid-Speech Streaming Voice Steerer ("Three Words at a Time").
//!
//! Processes incremental partial transcripts as the user speaks so actions can
//! launch before the utterance completes:
//! - Holds incomplete polite lead-ins (e.g. `"Can you"`, `"Please open"`, `"I want you to"`)
//!   until an actionable verb + destination/target arrives.
//! - Emits [`SteerEmission::EarlyLaunch`] as soon as a clear command appears
//!   (e.g. `"Open YouTube and"` -> `EarlyLaunch("Open YouTube")`).
//! - Emits [`SteerEmission::SteerUpdate`] every `word_stride` (~3) new words as
//!   the user refines or steers the command mid-sentence.
//! - Detects instant cancel/undo phrases (`"scratch that"`, `"never mind"`, `"stop"`,
//!   `"don't do the previous task"`) and emits [`SteerEmission::Cancel`] immediately.
//! - Emits [`SteerEmission::Final`] on silence / end-of-turn.

use serde::{Deserialize, Serialize};

use crate::pipeline::{DEFAULT_WAKE_WORD, strip_wake_word};

/// Default number of new words required between incremental steering updates.
pub const DEFAULT_STEER_WORD_STRIDE: usize = 3;

/// Default minimum meaningful words (after stripping polite lead-ins and trailing
/// connectors) required to trigger an early launch.
pub const DEFAULT_MIN_LAUNCH_WORDS: usize = 2;

/// Configuration for [`StreamingSteerer`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SteererConfig {
    /// Minimum number of new words required to trigger a subsequent [`SteerEmission::SteerUpdate`]
    /// after [`SteerEmission::EarlyLaunch`] has fired. Defaults to `3`.
    pub word_stride: usize,
    /// Minimum number of meaningful core words required before firing
    /// [`SteerEmission::EarlyLaunch`]. Defaults to `2` (e.g. `"Open YouTube"`).
    pub min_launch_words: usize,
    /// Leading wake words stripped case-insensitively before steering analysis.
    /// Defaults to `["hey cue", "cue"]`.
    pub wake_words: Vec<String>,
}

impl Default for SteererConfig {
    fn default() -> Self {
        Self {
            word_stride: DEFAULT_STEER_WORD_STRIDE,
            min_launch_words: DEFAULT_MIN_LAUNCH_WORDS,
            wake_words: vec!["hey cue".to_string(), DEFAULT_WAKE_WORD.to_string()],
        }
    }
}

/// Instant cancel or undo intent detected mid-speech.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CancelIntent {
    /// Drop the currently active task and resume the previous paused task
    /// (e.g. `"scratch that"`, `"never mind"`, `"undo that"`).
    ScratchActive,
    /// Remove the top paused task while keeping the active task running
    /// (e.g. `"don't do the previous task"`, `"drop previous"`).
    DropPrevious,
    /// Immediately halt the active task and clear all paused tasks
    /// (e.g. `"stop"`, `"stop everything"`, `"cancel all"`).
    StopAll,
}

/// Steering emission produced by [`StreamingSteerer`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SteerEmission {
    /// First actionable command/destination detected while the user is still speaking.
    EarlyLaunch(String),
    /// Incremental steering update emitted on subsequent ~3-word increments.
    SteerUpdate(String),
    /// Instant cancel/undo directive detected in speech.
    Cancel {
        /// Classified cancellation intent.
        intent: CancelIntent,
        /// Cleaned transcript text that triggered the cancellation.
        raw: String,
    },
    /// Finalized transcript emitted at end-of-turn / silence.
    Final(String),
}

/// Multi-word polite or conversational lead-ins that carry no actionable target on their own.
/// Ordered longest-first so compound lead-ins strip in a single pass.
const POLITE_LEAD_INS: &[&[&str]] = &[
    &["i", "would", "like", "you", "to"],
    &["i", "would", "like", "you"],
    &["i", "would", "like", "to"],
    &["i", "would", "like"],
    &["i'd", "like", "you", "to"],
    &["i'd", "like", "you"],
    &["i'd", "like", "to"],
    &["i'd", "like"],
    &["i", "want", "you", "to"],
    &["i", "want", "you"],
    &["i", "want", "to"],
    &["i", "need", "you", "to"],
    &["i", "need", "you"],
    &["i", "need", "to"],
    &["can", "you", "please"],
    &["could", "you", "please"],
    &["would", "you", "please"],
    &["will", "you", "please"],
    &["go", "ahead", "and"],
    &["go", "ahead"],
    &["can", "you"],
    &["could", "you"],
    &["would", "you"],
    &["will", "you"],
    &["help", "me"],
    &["let", "me"],
    &["please"],
    &["actually"],
    &["just"],
    &["okay"],
    &["ok"],
    &["hey"],
    &["so"],
    &["um"],
    &["uh"],
];

/// Trailing connectors, articles, prepositions, or verb particles that indicate
/// the speaker is mid-clause and should be trimmed from an early-launch prefix.
const DANGLING_TRAILING_WORDS: &[&str] = &[
    "and", "or", "but", "then", "so", "to", "for", "with", "from", "into", "onto", "of", "about",
    "in", "on", "at", "by", "up", "out", "down", "off", "over", "the", "a", "an", "my", "our",
    "your", "this", "that", "these", "those", "me", "us",
];

/// Phrases that trigger [`CancelIntent::DropPrevious`].
const DROP_PREVIOUS_PHRASES: &[&str] = &[
    "don't do the previous task",
    "dont do the previous task",
    "do not do the previous task",
    "drop the previous task",
    "drop previous task",
    "drop previous",
    "cancel the previous task",
    "cancel previous task",
    "forget the previous task",
    "forget previous task",
    "skip the previous task",
    "skip previous task",
];

/// Phrases that trigger [`CancelIntent::ScratchActive`] when standalone or at the end of a partial.
const SCRATCH_ACTIVE_PHRASES: &[&str] = &[
    "actually never mind",
    "actually nevermind",
    "scratch that",
    "never mind",
    "nevermind",
    "undo that",
    "forget that",
    "cancel that",
];

/// Phrases that trigger [`CancelIntent::StopAll`] when standalone or at the end of a partial.
const STOP_ALL_TRAILING_PHRASES: &[&str] = &[
    "stop everything",
    "stop all",
    "cancel everything",
    "cancel all",
    "abort everything",
    "abort all",
];

/// Short standalone stop commands that only match when the entire (lead-in-stripped) utterance
/// is the command itself, preventing false positives on phrases like `"open bus stop"`.
const STOP_ALL_EXACT_PHRASES: &[&str] = &["stop", "stop it", "abort", "halt"];

/// Stateful streaming voice steerer for a single spoken turn.
///
/// Feed partial transcripts via [`StreamingSteerer::feed_partial`] as they arrive from STT,
/// and call [`StreamingSteerer::finish`] (or [`StreamingSteerer::finish_with`]) on silence /
/// end-of-turn. The steerer resets automatically after `finish` / `finish_with` so it is
/// ready for the next turn.
#[derive(Debug, Clone)]
pub struct StreamingSteerer {
    config: SteererConfig,
    launched: bool,
    last_emitted_word_count: usize,
    last_emitted_text: Option<String>,
    latest_text: Option<String>,
    cancelled_intent: Option<CancelIntent>,
}

impl Default for StreamingSteerer {
    fn default() -> Self {
        Self::new(SteererConfig::default())
    }
}

impl StreamingSteerer {
    /// Create a new [`StreamingSteerer`] with the given configuration.
    pub fn new(config: SteererConfig) -> Self {
        Self {
            config,
            launched: false,
            last_emitted_word_count: 0,
            last_emitted_text: None,
            latest_text: None,
            cancelled_intent: None,
        }
    }

    /// Access the active [`SteererConfig`].
    pub fn config(&self) -> &SteererConfig {
        &self.config
    }

    /// Returns `true` if [`SteerEmission::EarlyLaunch`] has already fired for the current turn.
    pub fn has_launched(&self) -> bool {
        self.launched
    }

    /// Returns `true` if an instant cancel/undo phrase was detected during the current turn.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled_intent.is_some()
    }

    /// Reset all per-turn state for a new utterance.
    pub fn reset(&mut self) {
        self.launched = false;
        self.last_emitted_word_count = 0;
        self.last_emitted_text = None;
        self.latest_text = None;
        self.cancelled_intent = None;
    }

    /// Feed a streaming partial transcript for the current turn.
    ///
    /// Returns:
    /// - `Some(SteerEmission::Cancel { .. })` immediately if an undo/cancel phrase is detected.
    /// - `Some(SteerEmission::EarlyLaunch(cmd))` once an actionable command/destination appears
    ///   (holding incomplete lead-ins until a destination arrives).
    /// - `Some(SteerEmission::SteerUpdate(full))` every `word_stride` (~3) new words after launch.
    /// - `None` while holding an incomplete lead-in or waiting for the next word stride.
    pub fn feed_partial(&mut self, partial: &str) -> Option<SteerEmission> {
        let cleaned = self.clean_input(partial);
        if cleaned.is_empty() {
            return None;
        }
        self.latest_text = Some(cleaned.clone());

        if let Some(intent) = detect_cancel_intent(&cleaned) {
            if self.cancelled_intent == Some(intent) {
                return None;
            }
            self.cancelled_intent = Some(intent);
            return Some(SteerEmission::Cancel {
                intent,
                raw: cleaned,
            });
        }

        // Once cancelled in this turn, suppress further launch/steer updates until reset/finish.
        if self.cancelled_intent.is_some() {
            return None;
        }

        if !self.launched {
            let launch_candidate = extract_early_launch(&cleaned, self.config.min_launch_words)?;
            self.launched = true;
            self.last_emitted_word_count = word_count(&launch_candidate);
            self.last_emitted_text = Some(launch_candidate.clone());
            return Some(SteerEmission::EarlyLaunch(launch_candidate));
        }

        let current_words = word_count(&cleaned);
        let stride = self.config.word_stride.max(1);
        if current_words >= self.last_emitted_word_count.saturating_add(stride)
            && self.last_emitted_text.as_deref() != Some(cleaned.as_str())
        {
            self.last_emitted_word_count = current_words;
            self.last_emitted_text = Some(cleaned.clone());
            return Some(SteerEmission::SteerUpdate(cleaned));
        }

        None
    }

    /// Finalize the current turn on silence / end-of-utterance using the latest partial seen.
    ///
    /// Resets per-turn state before returning. Returns `None` if no transcript was seen or
    /// if the turn was already handled by a [`SteerEmission::Cancel`].
    pub fn finish(&mut self) -> Option<SteerEmission> {
        let was_cancelled = self.cancelled_intent.is_some();
        let latest = self.latest_text.take();
        self.reset();

        if was_cancelled {
            return None;
        }
        latest.map(SteerEmission::Final)
    }

    /// Finalize the current turn with an explicit final STT transcript.
    ///
    /// If the final transcript contains a cancel/undo phrase that was not yet emitted,
    /// returns [`SteerEmission::Cancel`]; otherwise returns [`SteerEmission::Final`].
    /// Resets per-turn state before returning.
    pub fn finish_with(&mut self, final_transcript: &str) -> Option<SteerEmission> {
        let cleaned = self.clean_input(final_transcript);
        let prev_cancel = self.cancelled_intent;
        let fallback_latest = self.latest_text.take();
        self.reset();

        let text = if cleaned.is_empty() {
            fallback_latest?
        } else {
            cleaned
        };

        if let Some(intent) = detect_cancel_intent(&text) {
            if prev_cancel == Some(intent) {
                return None;
            }
            return Some(SteerEmission::Cancel { intent, raw: text });
        }

        if prev_cancel.is_some() {
            return None;
        }

        Some(SteerEmission::Final(text))
    }

    fn clean_input(&self, raw: &str) -> String {
        let normalized = collapse_whitespace(raw);
        if normalized.is_empty() {
            return String::new();
        }
        if self.config.wake_words.is_empty() {
            return normalized;
        }
        let (stripped, matched) = strip_wake_word(&normalized, &self.config.wake_words);
        if matched {
            collapse_whitespace(&stripped)
        } else {
            normalized
        }
    }
}

/// Detect whether `text` expresses an instant cancel/undo intent.
pub fn detect_cancel_intent(text: &str) -> Option<CancelIntent> {
    let normalized = normalize_for_matching(text);
    if normalized.is_empty() {
        return None;
    }

    for phrase in DROP_PREVIOUS_PHRASES {
        if contains_word_phrase(&normalized, phrase) {
            return Some(CancelIntent::DropPrevious);
        }
    }

    for phrase in SCRATCH_ACTIVE_PHRASES {
        if equals_or_ends_with_phrase(&normalized, phrase) {
            return Some(CancelIntent::ScratchActive);
        }
    }

    for phrase in STOP_ALL_TRAILING_PHRASES {
        if equals_or_ends_with_phrase(&normalized, phrase) {
            return Some(CancelIntent::StopAll);
        }
    }

    // For short stop commands ("stop", "abort"), strip polite lead-ins first so
    // "please stop" or "can you stop" triggers StopAll without matching "open bus stop".
    let words: Vec<&str> = normalized.split_whitespace().collect();
    let core_words = strip_leading_polite_words(&words);
    let core = core_words.join(" ");
    for phrase in STOP_ALL_EXACT_PHRASES {
        if core == *phrase {
            return Some(CancelIntent::StopAll);
        }
    }

    None
}

/// Extract an actionable early-launch command from `cleaned`, or return `None` if the
/// partial is still an incomplete lead-in without a clear destination/target.
fn extract_early_launch(cleaned: &str, min_launch_words: usize) -> Option<String> {
    let min_words = min_launch_words.max(2);
    let orig_tokens: Vec<&str> = cleaned.split_whitespace().collect();
    if orig_tokens.is_empty() {
        return None;
    }

    let lower_tokens: Vec<String> = orig_tokens.iter().map(|tok| normalize_token(tok)).collect();
    let lower_refs: Vec<&str> = lower_tokens.iter().map(String::as_str).collect();

    // Strip polite lead-ins BEFORE trimming trailing connectors so phrases like
    // "I want you to" are stripped completely instead of leaving "I want you".
    let core_after_lead_in = strip_leading_polite_words(&lower_refs);
    let mut core_end = core_after_lead_in.len();
    while core_end > 0 && is_dangling_trailing(core_after_lead_in[core_end - 1]) {
        core_end -= 1;
    }
    let meaningful_core = core_after_lead_in[..core_end]
        .iter()
        .filter(|w| !w.is_empty())
        .count();
    if meaningful_core < min_words {
        return None;
    }

    // Trim trailing dangling connectors/articles/prepositions from the emitted command
    // so e.g. "Open YouTube and" -> "Open YouTube".
    let mut end = orig_tokens.len();
    while end > 0 && is_dangling_trailing(lower_refs[end - 1]) {
        end -= 1;
    }
    if end == 0 {
        return None;
    }

    let launch = orig_tokens[..end].join(" ");
    let launch = launch.trim_end_matches([',', ';', ':']).trim().to_string();
    if launch.is_empty() {
        None
    } else {
        Some(launch)
    }
}

fn strip_leading_polite_words<'a, 'b>(words: &'a [&'b str]) -> &'a [&'b str] {
    let mut rest = words;
    loop {
        let mut stripped_any = false;
        for prefix in POLITE_LEAD_INS {
            if rest.len() >= prefix.len() && rest[..prefix.len()] == **prefix {
                rest = &rest[prefix.len()..];
                stripped_any = true;
                break;
            }
        }
        if !stripped_any {
            break;
        }
    }
    rest
}

fn is_dangling_trailing(token: &str) -> bool {
    token.is_empty() || DANGLING_TRAILING_WORDS.contains(&token)
}

fn collapse_whitespace(input: &str) -> String {
    input.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn word_count(input: &str) -> usize {
    input.split_whitespace().count()
}

fn normalize_token(token: &str) -> String {
    token
        .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '\u{2019}')
        .to_lowercase()
        .replace('\u{2019}', "'")
}

fn normalize_for_matching(text: &str) -> String {
    text.split_whitespace()
        .map(normalize_token)
        .filter(|tok| !tok.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn contains_word_phrase(haystack: &str, phrase: &str) -> bool {
    if haystack == phrase {
        return true;
    }
    let bytes = haystack.as_bytes();
    let mut offset = 0;
    while let Some(pos) = haystack[offset..].find(phrase) {
        let start = offset + pos;
        let end = start + phrase.len();
        let left_ok = start == 0 || bytes[start - 1] == b' ';
        let right_ok = end == bytes.len() || bytes[end] == b' ';
        if left_ok && right_ok {
            return true;
        }
        offset = start + 1;
    }
    false
}

fn equals_or_ends_with_phrase(haystack: &str, phrase: &str) -> bool {
    if haystack == phrase {
        return true;
    }
    haystack
        .strip_suffix(phrase)
        .is_some_and(|prefix| prefix.ends_with(' '))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holds_incomplete_lead_ins_until_destination_arrives() {
        let mut steerer = StreamingSteerer::default();

        assert_eq!(steerer.feed_partial("Can you"), None);
        assert_eq!(steerer.feed_partial("Can you open"), None);
        assert_eq!(steerer.feed_partial("Can you open the"), None);
        assert!(!steerer.has_launched());

        assert_eq!(
            steerer.feed_partial("Can you open YouTube"),
            Some(SteerEmission::EarlyLaunch("Can you open YouTube".into()))
        );
        assert!(steerer.has_launched());
    }

    #[test]
    fn holds_please_open_and_i_want_you_to_lead_ins() {
        let mut steerer = StreamingSteerer::default();
        assert_eq!(steerer.feed_partial("Please open"), None);
        assert_eq!(steerer.feed_partial("Please open up"), None);
        assert!(!steerer.has_launched());

        steerer.reset();
        assert_eq!(steerer.feed_partial("I want you to"), None);
        assert_eq!(steerer.feed_partial("I want you to open"), None);
        assert!(!steerer.has_launched());

        assert_eq!(
            steerer.feed_partial("I want you to open Calculator"),
            Some(SteerEmission::EarlyLaunch(
                "I want you to open Calculator".into()
            ))
        );
    }

    #[test]
    fn trims_trailing_connector_on_early_launch_and_emits_three_word_steer_updates() {
        let mut steerer = StreamingSteerer::default();

        // "Open YouTube and" -> emits "Open YouTube" immediately!
        assert_eq!(
            steerer.feed_partial("Open YouTube and"),
            Some(SteerEmission::EarlyLaunch("Open YouTube".into()))
        );

        // +2 words from launch ("Open YouTube" = 2 words, now 4 words) -> wait for stride 3
        assert_eq!(steerer.feed_partial("Open YouTube and find"), None);

        // +3 words (5 words total) -> SteerUpdate
        assert_eq!(
            steerer.feed_partial("Open YouTube and find a"),
            Some(SteerEmission::SteerUpdate("Open YouTube and find a".into()))
        );

        // +2 words (7 words total) -> wait
        assert_eq!(
            steerer.feed_partial("Open YouTube and find a Rust tutorial"),
            None
        );

        // +3 words (8 words total) -> SteerUpdate
        assert_eq!(
            steerer.feed_partial("Open YouTube and find a Rust tutorial actually"),
            Some(SteerEmission::SteerUpdate(
                "Open YouTube and find a Rust tutorial actually".into()
            ))
        );

        // +4 words (12 words total) -> SteerUpdate
        assert_eq!(
            steerer.feed_partial(
                "Open YouTube and find a Rust tutorial actually make it about ownership"
            ),
            Some(SteerEmission::SteerUpdate(
                "Open YouTube and find a Rust tutorial actually make it about ownership".into()
            ))
        );

        // End of turn -> Final and auto-reset
        assert_eq!(
            steerer.finish(),
            Some(SteerEmission::Final(
                "Open YouTube and find a Rust tutorial actually make it about ownership".into()
            ))
        );
        assert!(!steerer.has_launched());
    }

    #[test]
    fn detects_instant_cancel_and_undo_phrases_without_false_positives() {
        let mut steerer = StreamingSteerer::default();

        assert_eq!(
            steerer.feed_partial("scratch that"),
            Some(SteerEmission::Cancel {
                intent: CancelIntent::ScratchActive,
                raw: "scratch that".into(),
            })
        );
        // Duplicate partial does not re-emit; finish returns None because turn was cancelled.
        assert_eq!(steerer.feed_partial("scratch that"), None);
        assert_eq!(steerer.finish(), None);

        assert_eq!(
            steerer.feed_partial("never mind"),
            Some(SteerEmission::Cancel {
                intent: CancelIntent::ScratchActive,
                raw: "never mind".into(),
            })
        );
        steerer.reset();

        assert_eq!(
            steerer.feed_partial("Cue, stop"),
            Some(SteerEmission::Cancel {
                intent: CancelIntent::StopAll,
                raw: "stop".into(),
            })
        );
        steerer.reset();

        assert_eq!(
            steerer.feed_partial("don't do the previous task"),
            Some(SteerEmission::Cancel {
                intent: CancelIntent::DropPrevious,
                raw: "don't do the previous task".into(),
            })
        );
        steerer.reset();

        // "open bus stop" must NOT trigger StopAll.
        assert_eq!(
            steerer.feed_partial("open bus stop"),
            Some(SteerEmission::EarlyLaunch("open bus stop".into()))
        );
    }

    #[test]
    fn simulated_streaming_speech_proves_early_dispatch_lead_time() {
        // Simulate an 8-word utterance spoken at 250ms per word (2000ms total speech + 300ms
        // VAD end-of-turn hangover = 2300ms traditional dispatch time).
        const MS_PER_WORD: u64 = 250;
        const VAD_HANGOVER_MS: u64 = 300;
        let words = [
            "Open",
            "YouTube",
            "and",
            "find",
            "a",
            "Rust",
            "ownership",
            "tutorial",
        ];

        let mut steerer = StreamingSteerer::default();
        let mut early_launch_ms: Option<u64> = None;
        let mut early_launch_cmd: Option<String> = None;
        let mut steer_updates: Vec<(u64, String)> = Vec::new();
        let mut partial = String::new();

        for (idx, word) in words.iter().enumerate() {
            if !partial.is_empty() {
                partial.push(' ');
            }
            partial.push_str(word);
            let elapsed_ms = (idx as u64 + 1) * MS_PER_WORD;

            match steerer.feed_partial(&partial) {
                Some(SteerEmission::EarlyLaunch(cmd)) => {
                    early_launch_ms = Some(elapsed_ms);
                    early_launch_cmd = Some(cmd);
                }
                Some(SteerEmission::SteerUpdate(update)) => {
                    steer_updates.push((elapsed_ms, update));
                }
                _ => {}
            }
        }

        let utterance_end_ms = words.len() as u64 * MS_PER_WORD;
        let traditional_dispatch_ms = utterance_end_ms + VAD_HANGOVER_MS;
        let final_emission = steerer.finish();

        // EarlyLaunch must fire on word 2 ("Open YouTube") at 500ms — 1500ms before speech
        // ends and 1800ms before traditional VAD end-of-turn dispatch!
        assert_eq!(early_launch_cmd.as_deref(), Some("Open YouTube"));
        assert_eq!(early_launch_ms, Some(500));

        let speech_lead_time_ms = utterance_end_ms - early_launch_ms.unwrap();
        let end_to_end_lead_time_ms = traditional_dispatch_ms - early_launch_ms.unwrap();
        assert_eq!(speech_lead_time_ms, 1500);
        assert_eq!(end_to_end_lead_time_ms, 1800);

        // Subsequent 3-word updates fire at word 5 (1250ms) and word 8 (2000ms).
        assert_eq!(steer_updates.len(), 2);
        assert_eq!(steer_updates[0].0, 1250);
        assert_eq!(steer_updates[1].0, 2000);

        assert_eq!(
            final_emission,
            Some(SteerEmission::Final(
                "Open YouTube and find a Rust ownership tutorial".into()
            ))
        );
    }

    #[test]
    fn steerer_and_task_agenda_end_to_end_interrupt_steer_scratch_and_stop() {
        use cue_core::state::TaskAgenda;

        let mut steerer = StreamingSteerer::default();
        let mut agenda = TaskAgenda::new();

        // Turn 1: Start drafting a doc, save checkpoint progress.
        if let Some(SteerEmission::EarlyLaunch(cmd)) = steerer.feed_partial("Draft quarterly doc") {
            agenda.start_or_interrupt(cmd);
        }
        steerer.finish();
        agenda.checkpoint_active("Outlined metrics table", 3);
        assert_eq!(agenda.active().unwrap().goal, "Draft quarterly doc");

        // Turn 2: Mid-speech interruption — launches on "Open YouTube" and steers mid-flight.
        assert_eq!(steerer.feed_partial("Can you"), None);
        assert_eq!(steerer.feed_partial("Can you open"), None);
        steerer.reset();

        if let Some(SteerEmission::EarlyLaunch(cmd)) = steerer.feed_partial("Open YouTube and") {
            let outcome = agenda.start_or_interrupt(cmd);
            assert_eq!(outcome.started.goal, "Open YouTube");
            assert_eq!(outcome.paused.unwrap().goal, "Draft quarterly doc");
        } else {
            panic!("expected EarlyLaunch");
        }

        if let Some(SteerEmission::SteerUpdate(update)) =
            steerer.feed_partial("Open YouTube and find a Rust tutorial")
        {
            agenda.steer_active(update);
        } else {
            panic!("expected SteerUpdate");
        }

        if let Some(SteerEmission::SteerUpdate(update)) = steerer
            .feed_partial("Open YouTube and find a Rust tutorial actually make it about ownership")
        {
            agenda.steer_active(update);
        } else {
            panic!("expected second SteerUpdate");
        }
        assert_eq!(agenda.active().unwrap().steer_updates.len(), 2);
        steerer.finish();

        // Turn 3: User says "scratch that" -> drops YouTube task and auto-resumes doc with context.
        match steerer.feed_partial("scratch that") {
            Some(SteerEmission::Cancel {
                intent: CancelIntent::ScratchActive,
                ..
            }) => {
                let outcome = agenda.scratch_active();
                assert_eq!(outcome.scratched.unwrap().goal, "Open YouTube");
                let resumed = outcome.resumed.unwrap();
                assert_eq!(resumed.goal, "Draft quarterly doc");
                assert_eq!(resumed.context.completed_steps, 3);
                assert_eq!(
                    resumed.context.checkpoint.as_deref(),
                    Some("Outlined metrics table")
                );
            }
            other => panic!("expected ScratchActive cancel, got {other:?}"),
        }
        assert_eq!(steerer.finish(), None);

        // Turn 4: Interrupt again, then "don't do the previous task", then "stop".
        agenda.start_or_interrupt("Open Calculator");
        match steerer.feed_partial("don't do the previous task") {
            Some(SteerEmission::Cancel {
                intent: CancelIntent::DropPrevious,
                ..
            }) => {
                let dropped = agenda.drop_previous().unwrap();
                assert_eq!(dropped.goal, "Draft quarterly doc");
                assert_eq!(agenda.active().unwrap().goal, "Open Calculator");
                assert!(agenda.paused_stack().is_empty());
            }
            other => panic!("expected DropPrevious cancel, got {other:?}"),
        }
        steerer.finish();

        match steerer.feed_partial("please stop") {
            Some(SteerEmission::Cancel {
                intent: CancelIntent::StopAll,
                ..
            }) => {
                let cancelled = agenda.cancel_all();
                assert_eq!(cancelled.total_cancelled(), 1);
                assert!(agenda.is_idle());
            }
            other => panic!("expected StopAll cancel, got {other:?}"),
        }
    }
}
