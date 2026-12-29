//! Daily & session USD spending guard across Anthropic, OpenAI, OpenRouter, DeepSeek,
//! Gemini, and OpenAI-compatible models.
//!
//! Tracks token usage and estimated USD spend per UTC calendar day (and across the
//! lifetime of the guard as a "session" budget), enforcing configurable caps.

use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

const SECONDS_PER_DAY: u64 = 86_400;
/// Anthropic charges 1.25x the base input rate for 5-minute prompt-cache writes.
const CACHE_WRITE_MULTIPLIER: f64 = 1.25;

/// Errors returned by [`SpendingGuard`].
#[derive(Debug, Error, PartialEq)]
pub enum SpendingError {
    #[error(
        "daily spending cap exceeded: spent ${current_usd:.4}, projected ${projected_usd:.4}, cap ${cap_usd:.4}"
    )]
    CapExceeded {
        current_usd: f64,
        projected_usd: f64,
        cap_usd: f64,
    },
    #[error(
        "session spending cap exceeded: spent ${current_usd:.4}, projected ${projected_usd:.4}, cap ${cap_usd:.4}"
    )]
    SessionCapExceeded {
        current_usd: f64,
        projected_usd: f64,
        cap_usd: f64,
    },
    #[error("invalid spending cap: {0} (must be finite and >= 0.0)")]
    InvalidCap(f64),
}

/// UTC calendar day represented as days since Unix epoch (`1970-01-01`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct UtcDay(pub u64);

impl UtcDay {
    /// Returns the current UTC day according to the system clock.
    pub fn today() -> Self {
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        Self::from_unix_secs(secs)
    }

    /// Converts a Unix timestamp in seconds to its UTC day number.
    pub const fn from_unix_secs(unix_secs: u64) -> Self {
        Self(unix_secs / SECONDS_PER_DAY)
    }
}

/// Token counts reported by an LLM provider for a single request.
///
/// `input_tokens` is the **total** prompt token count and is inclusive of cached
/// prompt tokens (`cache_read_tokens` and `cache_creation_tokens`). This matches
/// OpenAI/OpenRouter/DeepSeek `prompt_tokens` semantics, and Anthropic usage is
/// normalized to the same convention when parsed (`input_tokens + cache_read +
/// cache_creation`). [`ModelPricing::estimate_cost`] subtracts cache subsets from
/// the base input count so cached tokens are never billed twice.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    #[serde(default)]
    pub cache_read_tokens: u64,
    #[serde(default)]
    pub cache_creation_tokens: u64,
}

impl TokenUsage {
    pub const fn new(input_tokens: u64, output_tokens: u64) -> Self {
        Self {
            input_tokens,
            output_tokens,
            cache_read_tokens: 0,
            cache_creation_tokens: 0,
        }
    }

    pub const fn with_cache_read(mut self, cache_read_tokens: u64) -> Self {
        self.cache_read_tokens = cache_read_tokens;
        self
    }

    pub const fn with_cache_creation(mut self, cache_creation_tokens: u64) -> Self {
        self.cache_creation_tokens = cache_creation_tokens;
        self
    }

    /// Merges another usage update (e.g. Anthropic `message_start` + `message_delta`)
    /// by taking the maximum of each counter, so partial updates never reduce usage.
    pub fn merge_max(&mut self, other: TokenUsage) {
        self.input_tokens = self.input_tokens.max(other.input_tokens);
        self.output_tokens = self.output_tokens.max(other.output_tokens);
        self.cache_read_tokens = self.cache_read_tokens.max(other.cache_read_tokens);
        self.cache_creation_tokens = self.cache_creation_tokens.max(other.cache_creation_tokens);
    }

    /// Total billable tokens across input (inclusive of cached prompt tokens) and output.
    pub const fn total_tokens(&self) -> u64 {
        self.input_tokens.saturating_add(self.output_tokens)
    }

    /// Returns true when no token counts were reported.
    pub const fn is_empty(&self) -> bool {
        self.input_tokens == 0
            && self.output_tokens == 0
            && self.cache_read_tokens == 0
            && self.cache_creation_tokens == 0
    }
}

/// Per-million-token USD pricing for a model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ModelPricing {
    pub input_per_million_usd: f64,
    pub output_per_million_usd: f64,
    pub cache_read_per_million_usd: f64,
}

impl ModelPricing {
    pub const fn new(
        input_per_million_usd: f64,
        output_per_million_usd: f64,
        cache_read_per_million_usd: f64,
    ) -> Self {
        Self {
            input_per_million_usd,
            output_per_million_usd,
            cache_read_per_million_usd,
        }
    }

    /// Computes total USD cost for the given [`TokenUsage`].
    ///
    /// `usage.input_tokens` is inclusive of `cache_read_tokens` and
    /// `cache_creation_tokens`. Non-cached input is billed at the base input
    /// rate, cache reads at the discounted cache-read rate, and cache writes at
    /// `1.25x` the input rate (Anthropic prompt caching).
    pub fn estimate_cost(&self, usage: &TokenUsage) -> f64 {
        let cache_read = usage.cache_read_tokens;
        let cache_creation = usage.cache_creation_tokens;
        let total_input = usage
            .input_tokens
            .max(cache_read.saturating_add(cache_creation));
        let uncached_input = total_input
            .saturating_sub(cache_read)
            .saturating_sub(cache_creation);

        let input_cost = (uncached_input as f64 / 1_000_000.0) * self.input_per_million_usd;
        let cache_read_cost = (cache_read as f64 / 1_000_000.0) * self.cache_read_per_million_usd;
        let cache_creation_cost = (cache_creation as f64 / 1_000_000.0)
            * self.input_per_million_usd
            * CACHE_WRITE_MULTIPLIER;
        let output_cost = (usage.output_tokens as f64 / 1_000_000.0) * self.output_per_million_usd;

        input_cost + cache_read_cost + cache_creation_cost + output_cost
    }
}

/// Normalizes an OpenRouter/direct model identifier for pricing lookup.
fn normalize_model_id(raw_model: &str) -> String {
    let lower = raw_model.trim().to_ascii_lowercase();
    // Strip any provider prefixes (OpenRouter uses `provider/model`, some
    // proxies use multi-level prefixes) and variant suffixes (`:free`, `:beta`).
    let after_prefix = lower.rsplit('/').next().unwrap_or(lower.as_str());
    after_prefix
        .split(':')
        .next()
        .unwrap_or(after_prefix)
        .trim()
        .to_string()
}

/// Returns per-million-token USD pricing for Anthropic, OpenAI, OpenRouter,
/// DeepSeek, Gemini, and OpenAI-compatible model IDs.
///
/// OpenRouter provider prefixes (e.g. `anthropic/`, `openai/`, `google/`) and
/// variant/date suffixes are normalized automatically. Unknown models fall back
/// to a conservative default tariff so the guard fails safe rather than
/// under-counting spend.
pub fn pricing_for_model(raw_model: &str) -> ModelPricing {
    let stripped = normalize_model_id(raw_model);
    let model = stripped.as_str();

    // Anthropic Claude family
    if model.contains("claude") {
        if model.contains("opus") {
            if model.contains("4-5") || model.contains("4.5") {
                return ModelPricing::new(5.0, 25.0, 0.50);
            }
            return ModelPricing::new(15.0, 75.0, 1.50);
        }
        if model.contains("haiku") {
            if model.contains("4-5") || model.contains("4.5") {
                return ModelPricing::new(1.0, 5.0, 0.10);
            }
            if model.contains("3-haiku") || model.contains("3.0-haiku") {
                return ModelPricing::new(0.25, 1.25, 0.03);
            }
            return ModelPricing::new(0.80, 4.0, 0.08);
        }
        // Sonnet (3.5, 3.7, 4, 4.5, etc.) and legacy Claude 2
        if model.contains("claude-2") || model.contains("claude-instant") {
            return ModelPricing::new(8.0, 24.0, 0.80);
        }
        return ModelPricing::new(3.0, 15.0, 0.30);
    }

    // DeepSeek family (direct or via OpenRouter)
    if model.contains("deepseek") || model.contains("deep-seek") {
        if model.contains("v3.2") || model.contains("v3-2") {
            return ModelPricing::new(0.28, 0.42, 0.028);
        }
        if model.contains("reasoner") || model.contains("r1") || model.contains("r2") {
            return ModelPricing::new(0.55, 2.19, 0.14);
        }
        // deepseek-chat / deepseek-v3
        return ModelPricing::new(0.27, 1.10, 0.07);
    }

    // OpenAI family
    if model.starts_with("gpt-6") {
        if model.contains("luna") {
            return ModelPricing::new(0.25, 2.0, 0.025);
        }
        if model.contains("sol") || model.contains("terra") {
            return ModelPricing::new(1.25, 10.0, 0.125);
        }
        return ModelPricing::new(2.50, 15.0, 0.25);
    }
    if model.starts_with("gpt-5") {
        if model.starts_with("gpt-5-nano") {
            return ModelPricing::new(0.05, 0.40, 0.005);
        }
        if model.starts_with("gpt-5-mini") {
            return ModelPricing::new(0.25, 2.0, 0.025);
        }
        return ModelPricing::new(1.25, 10.0, 0.125);
    }
    if model.starts_with("gpt-4o-mini") {
        return ModelPricing::new(0.15, 0.60, 0.075);
    }
    if model.starts_with("gpt-4o") {
        return ModelPricing::new(2.50, 10.0, 1.25);
    }
    if model.starts_with("gpt-4.1-nano") {
        return ModelPricing::new(0.10, 0.40, 0.025);
    }
    if model.starts_with("gpt-4.1-mini") {
        return ModelPricing::new(0.40, 1.60, 0.10);
    }
    if model.starts_with("gpt-4.1") {
        return ModelPricing::new(2.0, 8.0, 0.50);
    }
    if model.starts_with("gpt-4-turbo") {
        return ModelPricing::new(10.0, 30.0, 5.0);
    }
    if model.starts_with("gpt-3.5-turbo") {
        return ModelPricing::new(0.50, 1.50, 0.25);
    }
    if model.starts_with("gpt-4") {
        return ModelPricing::new(30.0, 60.0, 15.0);
    }
    if model.starts_with("o4-mini") {
        return ModelPricing::new(1.10, 4.40, 0.275);
    }
    if model.starts_with("o3-mini") {
        return ModelPricing::new(1.10, 4.40, 0.55);
    }
    if model.starts_with("o3") {
        return ModelPricing::new(2.0, 8.0, 0.50);
    }
    if model.starts_with("o1") {
        return ModelPricing::new(15.0, 60.0, 7.50);
    }

    // Google Gemini family (commonly accessed via OpenRouter or the OpenAI-compatible endpoint)
    if model.contains("gemini") {
        if model.contains("gemini-4") || model.contains("gemini-helium") {
            if model.contains("argon") || model.contains("flash") {
                return ModelPricing::new(0.30, 2.50, 0.03);
            }
            return ModelPricing::new(1.50, 12.0, 0.35);
        }
        if model.contains("2.5") || model.contains("2-5") {
            if model.contains("flash-lite") {
                return ModelPricing::new(0.10, 0.40, 0.01);
            }
            if model.contains("flash") {
                return ModelPricing::new(0.30, 2.50, 0.03);
            }
            return ModelPricing::new(1.25, 10.0, 0.31);
        }
        if model.contains("flash-lite") {
            return ModelPricing::new(0.075, 0.30, 0.02);
        }
        if model.contains("flash") {
            return ModelPricing::new(0.15, 0.60, 0.0375);
        }
        return ModelPricing::new(1.25, 10.0, 0.31);
    }

    // Conservative fallback for unknown models
    ModelPricing::new(5.0, 15.0, 1.0)
}

/// Single recorded spend entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpendingRecord {
    pub model: String,
    pub usage: TokenUsage,
    pub cost_usd: f64,
    pub day: UtcDay,
}

/// Tracks daily and session USD spend and enforces configurable daily and session caps.
#[derive(Debug, Clone)]
pub struct SpendingGuard {
    daily_cap_usd: Option<f64>,
    session_cap_usd: Option<f64>,
    current_day: UtcDay,
    spent_today_usd: f64,
    spent_session_usd: f64,
    records: Vec<SpendingRecord>,
}

impl Default for SpendingGuard {
    fn default() -> Self {
        Self {
            daily_cap_usd: Some(5.0),
            session_cap_usd: None,
            current_day: UtcDay::today(),
            spent_today_usd: 0.0,
            spent_session_usd: 0.0,
            records: Vec::new(),
        }
    }
}

impl SpendingGuard {
    /// Creates a new `SpendingGuard` for today's UTC day.
    /// Pass `None` for no daily cap, or `Some(usd)` for a strict daily cap.
    pub fn new(daily_cap_usd: Option<f64>) -> Result<Self, SpendingError> {
        Self::with_day(daily_cap_usd, UtcDay::today())
    }

    /// Creates a `SpendingGuard` pinned to an explicit [`UtcDay`] (useful for deterministic tests).
    pub fn with_day(daily_cap_usd: Option<f64>, day: UtcDay) -> Result<Self, SpendingError> {
        Self::with_caps_and_day(daily_cap_usd, None, day)
    }

    /// Creates a `SpendingGuard` with both a daily cap and a session (lifetime of this
    /// guard) cap. Either cap may be `None` for unlimited.
    pub fn with_caps(
        daily_cap_usd: Option<f64>,
        session_cap_usd: Option<f64>,
    ) -> Result<Self, SpendingError> {
        Self::with_caps_and_day(daily_cap_usd, session_cap_usd, UtcDay::today())
    }

    /// Creates a `SpendingGuard` with explicit caps pinned to an explicit [`UtcDay`].
    pub fn with_caps_and_day(
        daily_cap_usd: Option<f64>,
        session_cap_usd: Option<f64>,
        day: UtcDay,
    ) -> Result<Self, SpendingError> {
        validate_cap(daily_cap_usd)?;
        validate_cap(session_cap_usd)?;
        Ok(Self {
            daily_cap_usd,
            session_cap_usd,
            current_day: day,
            spent_today_usd: 0.0,
            spent_session_usd: 0.0,
            records: Vec::new(),
        })
    }

    pub fn daily_cap_usd(&self) -> Option<f64> {
        self.daily_cap_usd
    }

    pub fn set_daily_cap_usd(&mut self, cap: Option<f64>) -> Result<(), SpendingError> {
        validate_cap(cap)?;
        self.daily_cap_usd = cap;
        Ok(())
    }

    pub fn session_cap_usd(&self) -> Option<f64> {
        self.session_cap_usd
    }

    pub fn set_session_cap_usd(&mut self, cap: Option<f64>) -> Result<(), SpendingError> {
        validate_cap(cap)?;
        self.session_cap_usd = cap;
        Ok(())
    }

    pub fn current_day(&self) -> UtcDay {
        self.current_day
    }

    pub fn spent_today_usd(&self) -> f64 {
        self.spent_today_usd
    }

    /// Total USD spent since this guard was created (persists across UTC day rollovers).
    pub fn spent_session_usd(&self) -> f64 {
        self.spent_session_usd
    }

    pub fn remaining_today_usd(&self) -> Option<f64> {
        self.daily_cap_usd
            .map(|cap| (cap - self.spent_today_usd).max(0.0))
    }

    pub fn remaining_session_usd(&self) -> Option<f64> {
        self.session_cap_usd
            .map(|cap| (cap - self.spent_session_usd).max(0.0))
    }

    /// Clears the session accumulator (leaving daily spend and records untouched).
    pub fn reset_session_spend(&mut self) {
        self.spent_session_usd = 0.0;
    }

    pub fn records(&self) -> &[SpendingRecord] {
        &self.records
    }

    /// Rolls over the daily accumulator if `day` is newer than `self.current_day`.
    /// Session spend intentionally persists across day rollovers.
    fn maybe_rollover(&mut self, day: UtcDay) {
        if day > self.current_day {
            self.current_day = day;
            self.spent_today_usd = 0.0;
            self.records.clear();
        }
    }

    /// Pre-flight budget check for an estimated upcoming cost on `day`.
    pub fn check_budget(
        &mut self,
        estimated_additional_usd: f64,
        day: UtcDay,
    ) -> Result<(), SpendingError> {
        self.maybe_rollover(day);
        let additional = if estimated_additional_usd.is_nan() {
            0.0
        } else {
            estimated_additional_usd.max(0.0)
        };

        if let Some(cap_usd) = self.daily_cap_usd {
            let projected_usd = self.spent_today_usd + additional;
            if projected_usd > cap_usd + 1e-9 {
                return Err(SpendingError::CapExceeded {
                    current_usd: self.spent_today_usd,
                    projected_usd,
                    cap_usd,
                });
            }
        }

        if let Some(cap_usd) = self.session_cap_usd {
            let projected_usd = self.spent_session_usd + additional;
            if projected_usd > cap_usd + 1e-9 {
                return Err(SpendingError::SessionCapExceeded {
                    current_usd: self.spent_session_usd,
                    projected_usd,
                    cap_usd,
                });
            }
        }

        Ok(())
    }

    /// Pre-flight budget check against today's UTC day.
    pub fn check_budget_now(&mut self, estimated_additional_usd: f64) -> Result<(), SpendingError> {
        self.check_budget(estimated_additional_usd, UtcDay::today())
    }

    /// Records actual token usage on `day` and returns the computed USD cost.
    pub fn record_usage(&mut self, model: &str, usage: TokenUsage, day: UtcDay) -> f64 {
        self.maybe_rollover(day);
        let pricing = pricing_for_model(model);
        let cost_usd = pricing.estimate_cost(&usage);
        self.spent_today_usd += cost_usd;
        self.spent_session_usd += cost_usd;
        self.records.push(SpendingRecord {
            model: model.to_string(),
            usage,
            cost_usd,
            day: self.current_day,
        });
        cost_usd
    }

    /// Records actual token usage against today's UTC day.
    pub fn record_usage_now(&mut self, model: &str, usage: TokenUsage) -> f64 {
        self.record_usage(model, usage, UtcDay::today())
    }

    /// Checks whether recording `usage` would stay within the daily & session caps; if so,
    /// records it and returns the cost, otherwise returns the cap error without recording.
    pub fn try_record_usage(
        &mut self,
        model: &str,
        usage: TokenUsage,
        day: UtcDay,
    ) -> Result<f64, SpendingError> {
        let cost_usd = pricing_for_model(model).estimate_cost(&usage);
        self.check_budget(cost_usd, day)?;
        Ok(self.record_usage(model, usage, day))
    }

    /// Returns total USD spent today grouped by model identifier.
    pub fn spend_by_model(&self) -> HashMap<String, f64> {
        let mut by_model = HashMap::new();
        for rec in &self.records {
            *by_model.entry(rec.model.clone()).or_insert(0.0) += rec.cost_usd;
        }
        by_model
    }
}

fn validate_cap(cap: Option<f64>) -> Result<(), SpendingError> {
    if let Some(value) = cap
        && (!value.is_finite() || value < 0.0)
    {
        return Err(SpendingError::InvalidCap(value));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn pricing_normalizes_anthropic_openai_and_openrouter_ids() {
        let sonnet_direct = pricing_for_model("claude-3-7-sonnet-20250219");
        let sonnet_or = pricing_for_model("anthropic/claude-3.5-sonnet:beta");
        assert_eq!(sonnet_direct, sonnet_or);
        assert!(approx(sonnet_direct.input_per_million_usd, 3.0));
        assert!(approx(sonnet_direct.output_per_million_usd, 15.0));
        assert!(approx(sonnet_direct.cache_read_per_million_usd, 0.30));

        let gpt4o = pricing_for_model("openai/gpt-4o");
        assert!(approx(gpt4o.input_per_million_usd, 2.50));
        assert!(approx(gpt4o.output_per_million_usd, 10.0));
        assert!(approx(gpt4o.cache_read_per_million_usd, 1.25));

        let mini = pricing_for_model("gpt-4o-mini");
        assert!(approx(mini.input_per_million_usd, 0.15));

        let fallback = pricing_for_model("custom/unknown-model-v1");
        assert!(approx(fallback.input_per_million_usd, 5.0));

        // Case-insensitive, whitespace-tolerant, multi-level prefixes and :free variants
        assert_eq!(
            pricing_for_model("  OPENROUTER/Anthropic/Claude-Sonnet-4:free  "),
            pricing_for_model("claude-sonnet-4")
        );
    }

    #[test]
    fn pricing_covers_claude_versions() {
        let opus = pricing_for_model("anthropic/claude-opus-4-1");
        assert!(approx(opus.input_per_million_usd, 15.0));
        assert!(approx(opus.output_per_million_usd, 75.0));
        assert!(approx(opus.cache_read_per_million_usd, 1.50));

        let opus45 = pricing_for_model("claude-opus-4-5");
        assert!(approx(opus45.input_per_million_usd, 5.0));
        assert!(approx(opus45.output_per_million_usd, 25.0));
        assert!(approx(opus45.cache_read_per_million_usd, 0.50));

        let haiku = pricing_for_model("claude-3-5-haiku-20241022");
        assert!(approx(haiku.input_per_million_usd, 0.80));
        assert!(approx(haiku.output_per_million_usd, 4.0));
        assert!(approx(haiku.cache_read_per_million_usd, 0.08));

        let haiku3 = pricing_for_model("claude-3-haiku-20240307");
        assert!(approx(haiku3.input_per_million_usd, 0.25));
        assert!(approx(haiku3.output_per_million_usd, 1.25));

        let haiku45 = pricing_for_model("anthropic/claude-haiku-4.5");
        assert!(approx(haiku45.input_per_million_usd, 1.0));
        assert!(approx(haiku45.output_per_million_usd, 5.0));

        let sonnet45 = pricing_for_model("anthropic/claude-sonnet-4.5");
        assert!(approx(sonnet45.input_per_million_usd, 3.0));
        assert!(approx(sonnet45.output_per_million_usd, 15.0));
    }

    #[test]
    fn pricing_covers_deepseek_and_openai_generations() {
        let ds_chat = pricing_for_model("deepseek/deepseek-chat");
        assert!(approx(ds_chat.input_per_million_usd, 0.27));
        assert!(approx(ds_chat.output_per_million_usd, 1.10));
        assert!(approx(ds_chat.cache_read_per_million_usd, 0.07));

        let ds_reasoner = pricing_for_model("deepseek-reasoner");
        assert!(approx(ds_reasoner.input_per_million_usd, 0.55));
        assert!(approx(ds_reasoner.output_per_million_usd, 2.19));
        assert!(approx(ds_reasoner.cache_read_per_million_usd, 0.14));

        let ds_r1 = pricing_for_model("deepseek/deepseek-r1:free");
        assert_eq!(ds_r1, ds_reasoner);

        let ds_v32 = pricing_for_model("deepseek/deepseek-v3.2-exp");
        assert!(approx(ds_v32.input_per_million_usd, 0.28));
        assert!(approx(ds_v32.output_per_million_usd, 0.42));

        let gpt41 = pricing_for_model("gpt-4.1");
        assert!(approx(gpt41.input_per_million_usd, 2.0));
        let gpt41_mini = pricing_for_model("gpt-4.1-mini");
        assert!(approx(gpt41_mini.input_per_million_usd, 0.40));
        let gpt41_nano = pricing_for_model("gpt-4.1-nano");
        assert!(approx(gpt41_nano.input_per_million_usd, 0.10));

        let gpt5 = pricing_for_model("openai/gpt-5");
        assert!(approx(gpt5.input_per_million_usd, 1.25));
        assert!(approx(gpt5.output_per_million_usd, 10.0));
        let gpt5_mini = pricing_for_model("gpt-5-mini");
        assert!(approx(gpt5_mini.input_per_million_usd, 0.25));
        let gpt5_nano = pricing_for_model("gpt-5-nano");
        assert!(approx(gpt5_nano.input_per_million_usd, 0.05));

        let o3_mini = pricing_for_model("o3-mini");
        assert!(approx(o3_mini.input_per_million_usd, 1.10));
        let o4_mini = pricing_for_model("o4-mini");
        assert!(approx(o4_mini.input_per_million_usd, 1.10));
        assert!(approx(o4_mini.cache_read_per_million_usd, 0.275));
        let o1 = pricing_for_model("o1-preview");
        assert!(approx(o1.input_per_million_usd, 15.0));
        let o3 = pricing_for_model("o3");
        assert!(approx(o3.input_per_million_usd, 2.0));
    }

    #[test]
    fn pricing_covers_gemini_variants() {
        let flash_25 = pricing_for_model("google/gemini-2.5-flash");
        assert!(approx(flash_25.input_per_million_usd, 0.30));
        assert!(approx(flash_25.output_per_million_usd, 2.50));
        let lite_25 = pricing_for_model("google/gemini-2.5-flash-lite");
        assert!(approx(lite_25.input_per_million_usd, 0.10));
        let pro_25 = pricing_for_model("google/gemini-2.5-pro");
        assert!(approx(pro_25.input_per_million_usd, 1.25));
        let flash_20 = pricing_for_model("gemini-2.0-flash");
        assert!(approx(flash_20.input_per_million_usd, 0.15));
    }

    #[test]
    fn cost_does_not_double_count_openai_cached_tokens() {
        let pricing = pricing_for_model("gpt-4o");
        // OpenAI prompt_tokens=1_000_000 inclusive of cached_tokens=400_000
        let usage = TokenUsage::new(1_000_000, 100_000).with_cache_read(400_000);
        let cost = pricing.estimate_cost(&usage);
        // 600k uncached * $2.50 + 400k cached * $1.25 + 100k output * $10
        let expected = 1.50 + 0.50 + 1.0;
        assert!(approx(cost, expected), "cost={cost} expected={expected}");
    }

    #[test]
    fn cost_bills_anthropic_cache_reads_and_writes_separately() {
        let pricing = pricing_for_model("claude-sonnet-4");
        // Total input 1_000_000 = 600k uncached + 300k cache read + 100k cache write
        let usage = TokenUsage::new(1_000_000, 200_000)
            .with_cache_read(300_000)
            .with_cache_creation(100_000);
        let cost = pricing.estimate_cost(&usage);
        // 600k * $3 + 300k * $0.30 + 100k * $3 * 1.25 + 200k * $15
        let expected = 1.80 + 0.09 + 0.375 + 3.0;
        assert!(approx(cost, expected), "cost={cost} expected={expected}");
    }

    #[test]
    fn cost_handles_cache_counts_larger_than_input_without_going_negative() {
        let pricing = ModelPricing::new(10.0, 20.0, 1.0);
        let usage = TokenUsage::new(100, 0).with_cache_read(1_000_000);
        let cost = pricing.estimate_cost(&usage);
        assert!(approx(cost, 1.0));
        assert!(cost >= 0.0);

        let zero = pricing.estimate_cost(&TokenUsage::default());
        assert_eq!(zero, 0.0);
    }

    #[test]
    fn token_usage_merge_max_and_helpers() {
        let mut a = TokenUsage::new(100, 5).with_cache_read(20);
        let b = TokenUsage::new(120, 50)
            .with_cache_read(10)
            .with_cache_creation(30);
        a.merge_max(b);
        assert_eq!(a.input_tokens, 120);
        assert_eq!(a.output_tokens, 50);
        assert_eq!(a.cache_read_tokens, 20);
        assert_eq!(a.cache_creation_tokens, 30);
        assert_eq!(a.total_tokens(), 120 + 50);
        assert!(!a.is_empty());
        assert!(TokenUsage::default().is_empty());
    }

    #[test]
    fn enforces_daily_cap_and_tracks_spend_by_model() {
        let day = UtcDay(20_000);
        let mut guard = SpendingGuard::with_day(Some(0.05), day).unwrap();

        // 10k input ($0.03) + 1k output ($0.015) = $0.045 on Claude Sonnet
        let usage = TokenUsage::new(10_000, 1_000);
        let cost = guard
            .try_record_usage("anthropic/claude-sonnet-4", usage, day)
            .unwrap();
        assert!(approx(cost, 0.045));
        assert!(approx(guard.remaining_today_usd().unwrap(), 0.005));
        assert!(approx(guard.spent_session_usd(), 0.045));

        // Another $0.01 exceeds the $0.05 daily cap
        let err = guard.check_budget(0.01, day).unwrap_err();
        assert!(matches!(err, SpendingError::CapExceeded { .. }));

        // Per-model breakdown matches
        let by_model = guard.spend_by_model();
        assert!(approx(by_model["anthropic/claude-sonnet-4"], 0.045));
    }

    #[test]
    fn try_record_usage_fails_closed_without_recording_when_capped() {
        let day = UtcDay(20_000);
        let mut guard = SpendingGuard::with_day(Some(0.001), day).unwrap();
        let err = guard
            .try_record_usage("gpt-4o", TokenUsage::new(1_000_000, 100_000), day)
            .unwrap_err();
        assert!(matches!(err, SpendingError::CapExceeded { .. }));
        assert_eq!(guard.spent_today_usd(), 0.0);
        assert_eq!(guard.spent_session_usd(), 0.0);
        assert!(guard.records().is_empty());
    }

    #[test]
    fn enforces_session_cap_across_utc_day_rollover() {
        let day1 = UtcDay(20_000);
        let day2 = UtcDay(20_001);
        let mut guard = SpendingGuard::with_caps_and_day(Some(1.0), Some(0.05), day1).unwrap();

        // Day 1: $0.045
        guard
            .try_record_usage("claude-sonnet-4", TokenUsage::new(10_000, 1_000), day1)
            .unwrap();
        assert!(approx(guard.remaining_session_usd().unwrap(), 0.005));

        // Day 2: daily budget resets, but session budget persists ($0.045 + $0.015 > $0.05)
        let err = guard
            .try_record_usage("claude-sonnet-4", TokenUsage::new(2_000, 600), day2)
            .unwrap_err();
        assert!(matches!(err, SpendingError::SessionCapExceeded { .. }));
        assert_eq!(guard.current_day(), day2);
        assert_eq!(guard.spent_today_usd(), 0.0);
        assert!(approx(guard.spent_session_usd(), 0.045));

        // A small request that fits the remaining session budget succeeds on day 2
        let cost = guard
            .try_record_usage("claude-sonnet-4", TokenUsage::new(1_000, 100), day2)
            .unwrap();
        assert!(approx(cost, 0.0045));
        assert!(approx(guard.spent_today_usd(), 0.0045));
        assert!(approx(guard.spent_session_usd(), 0.0495));

        // Resetting session spend allows more work
        guard.reset_session_spend();
        assert_eq!(guard.spent_session_usd(), 0.0);
        guard.check_budget(0.02, day2).unwrap();
    }

    #[test]
    fn session_cap_can_be_used_without_a_daily_cap() {
        let day = UtcDay(20_000);
        let mut guard = SpendingGuard::with_caps_and_day(None, Some(0.02), day).unwrap();
        assert_eq!(guard.daily_cap_usd(), None);
        assert_eq!(guard.remaining_today_usd(), None);
        assert!(approx(guard.remaining_session_usd().unwrap(), 0.02));

        guard.record_usage("gpt-4o-mini", TokenUsage::new(10_000, 1_000), day);
        assert!(guard.check_budget(0.02, day).is_err());
        guard.set_session_cap_usd(Some(1.0)).unwrap();
        guard.check_budget(0.02, day).unwrap();
        assert!(matches!(
            guard.set_session_cap_usd(Some(-1.0)),
            Err(SpendingError::InvalidCap(_))
        ));
    }

    #[test]
    fn rolls_over_cleanly_on_next_utc_day() {
        let day1 = UtcDay::from_unix_secs(86_400 * 100);
        let day2 = UtcDay::from_unix_secs(86_400 * 101);

        let mut guard = SpendingGuard::with_day(Some(0.02), day1).unwrap();
        guard.record_usage("gpt-4o", TokenUsage::new(4_000, 1_000), day1);
        assert!(guard.check_budget(0.005, day1).is_err());

        // Next UTC day resets budget and records
        guard.check_budget(0.015, day2).unwrap();
        assert_eq!(guard.current_day(), day2);
        assert_eq!(guard.spent_today_usd(), 0.0);
        assert!(guard.records().is_empty());
        // Session totals are still tracked across days
        assert!(guard.spent_session_usd() > 0.0);

        // Old day timestamps do not roll the guard backwards
        guard.check_budget(0.0, day1).unwrap();
        assert_eq!(guard.current_day(), day2);
    }

    #[test]
    fn check_budget_tolerates_exact_cap_and_sanitizes_estimates() {
        let day = UtcDay(20_000);
        let mut guard = SpendingGuard::with_day(Some(0.05), day).unwrap();
        guard.record_usage("claude-sonnet-4", TokenUsage::new(10_000, 1_000), day);
        // Exactly at cap is allowed (within float tolerance)
        guard.check_budget(0.005, day).unwrap();
        // Negative / NaN estimates are clamped to zero and never block
        guard.check_budget(-10.0, day).unwrap();
        guard.check_budget(f64::NAN, day).unwrap();
        // Infinitely large estimate is blocked
        assert!(guard.check_budget(f64::INFINITY, day).is_err());
    }

    #[test]
    fn validates_cap_and_supports_unlimited_mode() {
        assert!(matches!(
            SpendingGuard::new(Some(-1.0)),
            Err(SpendingError::InvalidCap(_))
        ));
        assert!(matches!(
            SpendingGuard::new(Some(f64::NAN)),
            Err(SpendingError::InvalidCap(_))
        ));
        assert!(matches!(
            SpendingGuard::with_caps(Some(1.0), Some(f64::INFINITY)),
            Err(SpendingError::InvalidCap(_))
        ));

        let day = UtcDay(20_000);
        let mut unlimited = SpendingGuard::with_day(None, day).unwrap();
        unlimited.check_budget(1_000.0, day).unwrap();
        assert_eq!(unlimited.remaining_today_usd(), None);
    }
}
