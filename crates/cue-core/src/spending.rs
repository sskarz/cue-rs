//! Daily USD spending guard across Anthropic, OpenAI, and OpenRouter models.
//!
//! Tracks token usage and estimated USD spend per UTC calendar day and enforces
//! a configurable daily budget cap.

use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

const SECONDS_PER_DAY: u64 = 86_400;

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
    #[error("invalid daily spending cap: {0} (must be finite and >= 0.0)")]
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
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    #[serde(default)]
    pub cache_read_tokens: u64,
}

impl TokenUsage {
    pub const fn new(input_tokens: u64, output_tokens: u64) -> Self {
        Self {
            input_tokens,
            output_tokens,
            cache_read_tokens: 0,
        }
    }

    pub const fn with_cache_read(mut self, cache_read_tokens: u64) -> Self {
        self.cache_read_tokens = cache_read_tokens;
        self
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
    pub fn estimate_cost(&self, usage: &TokenUsage) -> f64 {
        let input = (usage.input_tokens as f64 / 1_000_000.0) * self.input_per_million_usd;
        let output = (usage.output_tokens as f64 / 1_000_000.0) * self.output_per_million_usd;
        let cache =
            (usage.cache_read_tokens as f64 / 1_000_000.0) * self.cache_read_per_million_usd;
        input + output + cache
    }
}

/// Returns per-million-token USD pricing for Anthropic, OpenAI, and OpenRouter model IDs.
///
/// OpenRouter provider prefixes (e.g. `anthropic/`, `openai/`, `google/`) and date suffixes
/// are normalized automatically. Unknown models fall back to a conservative default tariff
/// so the guard fails safe rather than under-counting spend.
pub fn pricing_for_model(raw_model: &str) -> ModelPricing {
    let lower = raw_model.trim().to_ascii_lowercase();
    let stripped = lower
        .split_once('/')
        .map(|(_, rest)| rest)
        .unwrap_or(lower.as_str())
        .split(':')
        .next()
        .unwrap_or(lower.as_str());

    // Anthropic Claude family
    if stripped.contains("claude") {
        if stripped.contains("opus") {
            return ModelPricing::new(15.0, 75.0, 1.50);
        }
        if stripped.contains("haiku") {
            return ModelPricing::new(0.80, 4.0, 0.08);
        }
        // Sonnet (3.5, 3.7, 4, etc.)
        return ModelPricing::new(3.0, 15.0, 0.30);
    }

    // OpenAI family
    if stripped.starts_with("gpt-4o-mini") {
        return ModelPricing::new(0.15, 0.60, 0.075);
    }
    if stripped.starts_with("gpt-4o") {
        return ModelPricing::new(2.50, 10.0, 1.25);
    }
    if stripped.starts_with("gpt-4.1-nano") {
        return ModelPricing::new(0.10, 0.40, 0.025);
    }
    if stripped.starts_with("gpt-4.1-mini") {
        return ModelPricing::new(0.40, 1.60, 0.10);
    }
    if stripped.starts_with("gpt-4.1") {
        return ModelPricing::new(2.0, 8.0, 0.50);
    }
    if stripped.starts_with("o3-mini") || stripped.starts_with("o4-mini") {
        return ModelPricing::new(1.10, 4.40, 0.55);
    }
    if stripped.starts_with("o1") || stripped.starts_with("o3") {
        return ModelPricing::new(15.0, 60.0, 7.50);
    }

    // Google Gemini family (commonly accessed via OpenRouter)
    if stripped.contains("gemini") {
        if stripped.contains("flash-lite") {
            return ModelPricing::new(0.075, 0.30, 0.02);
        }
        if stripped.contains("flash") {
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

/// Tracks daily USD spend per UTC day and enforces a configurable daily cap.
#[derive(Debug, Clone)]
pub struct SpendingGuard {
    daily_cap_usd: Option<f64>,
    current_day: UtcDay,
    spent_today_usd: f64,
    records: Vec<SpendingRecord>,
}

impl Default for SpendingGuard {
    fn default() -> Self {
        Self {
            daily_cap_usd: Some(5.0),
            current_day: UtcDay::today(),
            spent_today_usd: 0.0,
            records: Vec::new(),
        }
    }
}

impl SpendingGuard {
    /// Creates a new `SpendingGuard` for today's UTC day.
    /// Pass `None` for no daily cap, or `Some(usd)` for a strict cap.
    pub fn new(daily_cap_usd: Option<f64>) -> Result<Self, SpendingError> {
        Self::with_day(daily_cap_usd, UtcDay::today())
    }

    /// Creates a `SpendingGuard` pinned to an explicit [`UtcDay`] (useful for deterministic tests).
    pub fn with_day(daily_cap_usd: Option<f64>, day: UtcDay) -> Result<Self, SpendingError> {
        validate_cap(daily_cap_usd)?;
        Ok(Self {
            daily_cap_usd,
            current_day: day,
            spent_today_usd: 0.0,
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

    pub fn current_day(&self) -> UtcDay {
        self.current_day
    }

    pub fn spent_today_usd(&self) -> f64 {
        self.spent_today_usd
    }

    pub fn remaining_today_usd(&self) -> Option<f64> {
        self.daily_cap_usd
            .map(|cap| (cap - self.spent_today_usd).max(0.0))
    }

    pub fn records(&self) -> &[SpendingRecord] {
        &self.records
    }

    /// Rolls over the daily accumulator if `day` is newer than `self.current_day`.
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
        let Some(cap_usd) = self.daily_cap_usd else {
            return Ok(());
        };
        let additional = estimated_additional_usd.max(0.0);
        let projected_usd = self.spent_today_usd + additional;
        if projected_usd > cap_usd + 1e-9 {
            return Err(SpendingError::CapExceeded {
                current_usd: self.spent_today_usd,
                projected_usd,
                cap_usd,
            });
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

    /// Checks whether recording `usage` would stay within the daily cap; if so, records it
    /// and returns the cost, otherwise returns [`SpendingError::CapExceeded`] without recording.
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

    #[test]
    fn pricing_normalizes_anthropic_openai_and_openrouter_ids() {
        let sonnet_direct = pricing_for_model("claude-3-7-sonnet-20250219");
        let sonnet_or = pricing_for_model("anthropic/claude-3.5-sonnet:beta");
        assert_eq!(sonnet_direct, sonnet_or);
        assert!((sonnet_direct.input_per_million_usd - 3.0).abs() < 1e-9);
        assert!((sonnet_direct.output_per_million_usd - 15.0).abs() < 1e-9);

        let gpt4o = pricing_for_model("openai/gpt-4o");
        assert!((gpt4o.input_per_million_usd - 2.50).abs() < 1e-9);
        assert!((gpt4o.output_per_million_usd - 10.0).abs() < 1e-9);

        let mini = pricing_for_model("gpt-4o-mini");
        assert!((mini.input_per_million_usd - 0.15).abs() < 1e-9);

        let fallback = pricing_for_model("custom/unknown-model-v1");
        assert!((fallback.input_per_million_usd - 5.0).abs() < 1e-9);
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
        assert!((cost - 0.045).abs() < 1e-9);
        assert!((guard.remaining_today_usd().unwrap() - 0.005).abs() < 1e-9);

        // Another $0.01 exceeds the $0.05 daily cap
        let err = guard.check_budget(0.01, day).unwrap_err();
        assert!(matches!(err, SpendingError::CapExceeded { .. }));

        // Per-model breakdown matches
        let by_model = guard.spend_by_model();
        assert!((by_model["anthropic/claude-sonnet-4"] - 0.045).abs() < 1e-9);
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

        let day = UtcDay(20_000);
        let mut unlimited = SpendingGuard::with_day(None, day).unwrap();
        unlimited.check_budget(1_000.0, day).unwrap();
        assert_eq!(unlimited.remaining_today_usd(), None);
    }
}
