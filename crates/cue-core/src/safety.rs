//! Faithful Rust port of `Sources/Jarvis/Security/SafetyGate.swift`.
//!
//! Enforces three tiers of protection:
//! 1. **Hard-blocked** actions (Keychain/SSH credential theft, self-tampering, unsafe URL schemes)
//!    are ALWAYS refused outright, regardless of settings.
//! 2. **Absolute Checkout / Payment / Purchase / Billing / Financial Safeguards**
//!    ALWAYS require explicit user confirmation — they can NEVER be bypassed by
//!    **"I like to live dangerously"**, `confirm_risky_actions = false`, Always-Allow, or auto-proceed.
//! 3. **Routine Risky Actions & Non-Checkout Prompt-Injection Guards**
//!    follow `confirm_risky_actions` / `ignores_global_toggle` when `live_dangerously == false`,
//!    and are bypassed when `live_dangerously == true`.

use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;
use url::Url;

use crate::state::AppSettings;

/// Result of evaluating an action through `SafetyGate::evaluate_decision`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum SafetyDecision {
    /// Action may proceed without asking the user.
    Allow,
    /// Action requires explicit user confirmation (with the evaluated risk payload).
    RequireConfirmation(SafetyRisk),
    /// Action is strictly forbidden and refused outright.
    HardBlock(SafetyRisk),
}

/// Risk metadata describing why an action was flagged by `SafetyGate`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SafetyRisk {
    pub reason: String,
    pub summary: String,
    pub preview: String,
    /// Strictly forbidden actions refused outright even if confirmation is disabled.
    pub hard_blocked: bool,
    /// True only for repeatable user-named actions. Always `false` for hard blocks & checkout safeguards.
    pub can_always_allow: bool,
    /// Optional countdown auto-proceed seconds. Always `None` for hard blocks & checkout safeguards.
    pub auto_proceed_ms: Option<u64>,
    /// True for prompt-injection guards and absolute checkout safeguards.
    pub ignores_global_toggle: bool,
    /// True for checkout, payment, purchase, billing, and financial transactions.
    /// Absolute safeguard: NEVER bypassed by "I like to live dangerously", `confirm_risky_actions: false`,
    /// or Always-Allow.
    pub is_absolute_checkout_safeguard: bool,
    /// Optional control/button/menu label targeted by this action.
    pub control: Option<String>,
}

impl SafetyRisk {
    pub fn new(
        reason: impl Into<String>,
        summary: impl Into<String>,
        preview: impl Into<String>,
    ) -> Self {
        Self {
            reason: reason.into(),
            summary: summary.into(),
            preview: preview.into(),
            hard_blocked: false,
            can_always_allow: false,
            auto_proceed_ms: None,
            ignores_global_toggle: false,
            is_absolute_checkout_safeguard: false,
            control: None,
        }
    }

    pub fn hard_block(
        reason: impl Into<String>,
        summary: impl Into<String>,
        preview: impl Into<String>,
    ) -> Self {
        Self {
            reason: reason.into(),
            summary: summary.into(),
            preview: preview.into(),
            hard_blocked: true,
            can_always_allow: false,
            auto_proceed_ms: None,
            ignores_global_toggle: true,
            is_absolute_checkout_safeguard: false,
            control: None,
        }
    }

    pub fn absolute_checkout(
        reason: impl Into<String>,
        summary: impl Into<String>,
        preview: impl Into<String>,
        control: Option<String>,
    ) -> Self {
        Self {
            reason: reason.into(),
            summary: summary.into(),
            preview: preview.into(),
            hard_blocked: false,
            // Invariant from SafetyGate.swift: checkout safeguards NEVER allow Always-Allow or auto-proceed
            // and ALWAYS ignore the global confirmation toggle.
            can_always_allow: false,
            auto_proceed_ms: None,
            ignores_global_toggle: true,
            is_absolute_checkout_safeguard: true,
            control,
        }
    }

    pub fn with_ignores_global_toggle(mut self, value: bool) -> Self {
        self.ignores_global_toggle = if self.is_absolute_checkout_safeguard || self.hard_blocked {
            true
        } else {
            value
        };
        self
    }

    pub fn with_control(mut self, control: impl Into<String>) -> Self {
        self.control = Some(control.into());
        self
    }

    pub fn refusal(&self) -> String {
        if self.hard_blocked {
            self.reason.clone()
        } else {
            format!("Blocked: {}", self.reason)
        }
    }
}

/// Kind of desktop/browser action being evaluated.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionKind {
    Click,
    TypeText,
    OpenApp,
    MenuAction,
    KeyCombo,
    SubmitForm,
    OpenUrl,
    RunShell,
    BrowserScript,
    DialogResponse,
    SendMessage,
    DeleteFile,
}

/// A single agent action step submitted to `SafetyGate`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionStep {
    pub kind: ActionKind,
    /// Button/menu label, URL, shell command, key combo, or script text.
    pub target: String,
    /// Optional human-readable label (e.g. AX title of clicked control).
    #[serde(default)]
    pub label: Option<String>,
    /// True if the current task was influenced by untrusted web or message content.
    #[serde(default)]
    pub web_tainted: bool,
}

impl ActionStep {
    pub fn new(kind: ActionKind, target: impl Into<String>) -> Self {
        Self {
            kind,
            target: target.into(),
            label: None,
            web_tainted: false,
        }
    }

    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    pub fn with_web_tainted(mut self, tainted: bool) -> Self {
        self.web_tainted = tainted;
        self
    }
}

/// Surrounding window, browser page, and dialog context for an action step.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SafetyOutboundContext {
    #[serde(default)]
    pub frontmost_app: String,
    #[serde(default)]
    pub window_title: String,
    #[serde(default)]
    pub page_host: String,
    #[serde(default)]
    pub page_url: String,
    #[serde(default)]
    pub dialog_text: Option<String>,
}

/// Canonical Aere Cue SafetyGate policy engine.
pub struct SafetyGate;

// MARK: - Absolute Checkout & Financial Safeguard Tables (ported from SafetyGate.swift)

const CHECKOUT_ACTION_PHRASES: &[&str] = &[
    // Checkout flows
    "checkout",
    "proceed to checkout",
    "go to checkout",
    "continue to checkout",
    "express checkout",
    "start checkout",
    "begin checkout",
    "guest checkout",
    "proceed to check out",
    "go to check out",
    "continue to check out",
    "ready to check out",
    "check out now",
    "check out with",
    // Orders & purchases
    "place order",
    "place your order",
    "submit order",
    "complete order",
    "confirm order",
    "finalize order",
    "finalise order",
    "order now",
    "complete purchase",
    "confirm purchase",
    "finish purchase",
    "finalize purchase",
    "finalise purchase",
    "buy now",
    "buy it now",
    "purchase now",
    "confirm and buy",
    "confirm & buy",
    "one-click buy",
    "1-click buy",
    // Payments
    "pay now",
    "submit payment",
    "complete payment",
    "confirm payment",
    "authorize payment",
    "authorise payment",
    "make payment",
    "send payment",
    "process payment",
    "pay and order",
    "pay & order",
    "pay and place order",
    "pay & place order",
    "confirm and pay",
    "confirm & pay",
    "review and pay",
    "review & pay",
    "agree and pay",
    "agree & pay",
    "pay with",
    "pay by",
    "pay total",
    "pay balance",
    "pay invoice",
    "pay bill",
    // Subscriptions & paid plans
    "subscribe now",
    "confirm subscription",
    "start subscription",
    "start paid plan",
    "upgrade plan",
    "upgrade your plan",
    "upgrade to pro",
    "upgrade to plus",
    "upgrade to premium",
    "upgrade to paid",
    "upgrade membership",
    "upgrade account",
    "activate plan",
    "start paid membership",
    "buy subscription",
    "purchase plan",
    "purchase subscription",
    // Payment methods, cards & billing
    "add card",
    "add credit card",
    "add debit card",
    "add payment method",
    "save card",
    "save credit card",
    "save payment",
    "save payment method",
    "save billing",
    "update payment",
    "update payment method",
    "update billing",
    "confirm billing",
    "charge card",
    "charge my card",
    "bill me",
    "authorize charge",
    "authorise charge",
    // Transfers, wires, donations & tips
    "send money",
    "transfer money",
    "transfer funds",
    "wire transfer",
    "bank transfer",
    "instant transfer",
    "initiate transfer",
    "confirm transfer",
    "send funds",
    "send wire",
    "bank wire",
    "wire funds",
    "withdraw funds",
    "withdraw money",
    "cash out",
    "donate now",
    "complete donation",
    "confirm donation",
    "send tip",
    "tip now",
    "leave a tip",
    // Payment providers & wallets
    "apple pay",
    "google pay",
    "shop pay",
    "amazon pay",
    "paypal",
    "stripe",
    "klarna",
    "afterpay",
    "affirm",
    "venmo",
    "zelle",
    "cash app",
    "cashapp",
    "sezzle",
    "zip pay",
    "alipay",
    "wechat pay",
];

const CONCISE_CHECKOUT_WORDS: &[&str] = &[
    "check out",
    "pay",
    "purchase",
    "buy",
    "subscribe",
    "withdraw",
    "transfer",
    "wire",
    "donate",
];

const CHECKOUT_CONTEXT_COMMIT_PHRASES: &[&str] = &[
    "submit",
    "confirm",
    "complete",
    "finish",
    "finalize",
    "finalise",
    "authorize",
    "authorise",
    "approve",
    "agree",
    "order",
    "continue to payment",
    "continue to review",
    "review order",
    "save and continue",
    "save & continue",
    "next step",
];

const CHECKOUT_CONTEXT_BARE_ASSENT: &[&str] = &[
    "ok", "okay", "yes", "continue", "proceed", "done", "accept", "next",
];

const CHECKOUT_SAFE_NAVIGATION_EXCLUSIONS: &[&str] = &[
    "continue shopping",
    "keep shopping",
    "back to cart",
    "return to cart",
    "back to shopping",
    "cancel",
    "edit cart",
    "view cart",
    "add to cart",
    "view order history",
    "order history",
];

const DEDICATED_CHECKOUT_HOSTS: &[&str] = &[
    "checkout.stripe.com",
    "buy.stripe.com",
    "pay.stripe.com",
    "billing.stripe.com",
    "invoice.stripe.com",
    "checkout.shopify.com",
    "shop.app",
    "pay.google.com",
    "payments.google.com",
    "pay.amazon.com",
    "checkout.paypal.com",
    "checkout.square.site",
    "checkout.paddle.com",
    "buy.paddle.com",
    "klarna.com",
    "afterpay.com",
    "affirm.com",
    "sezzle.com",
    "venmo.com",
    "zellepay.com",
    "cash.app",
    "checkout.razorpay.com",
    "checkout.adyen.com",
    "checkout.braintreegateway.com",
    "pay.braintreegateway.com",
];

const CHECKOUT_URL_PATH_SEGMENTS: &[&str] = &[
    "checkout",
    "checkouts",
    "check-out",
    "checkoutnow",
    "onepagecheckout",
    "express-checkout",
    "payment",
    "payments",
    "pay",
    "billing",
    "purchase",
    "buy-now",
    "buynow",
    "send-money",
    "sendmoney",
    "wire-transfer",
    "bank-transfer",
    "transfer",
    "donate",
    "donation",
    "subscribe",
];

const CHECKOUT_URL_MULTI_SEGMENT_PREFIXES: &[&str] = &[
    "/gp/buy",
    "/order/confirm",
    "/order/review",
    "/order/submit",
    "/order/complete",
    "/order/pay",
    "/orders/checkout",
    "/cart/checkout",
    "/plan/upgrade",
    "/plans/upgrade",
    "/subscription/checkout",
    "/subscriptions/checkout",
];

const NON_CHECKOUT_CONTENT_PREFIXES: &[&str] = &[
    "docs", "doc", "blog", "help", "support", "articles", "article", "wiki", "news", "learn",
    "guide", "guides",
];

const CHECKOUT_WINDOW_TITLE_PHRASES: &[&str] = &[
    "checkout",
    "check out",
    "payment",
    "billing",
    "place your order",
    "place order",
    "complete purchase",
    "complete your order",
    "order summary",
    "confirm order",
    "confirm payment",
    "review your order",
    "pay with",
    "stripe checkout",
    "paypal checkout",
    "apple pay",
    "google pay",
    "shop pay",
    "add payment method",
    "credit card",
    "debit card",
    "send money",
    "wire transfer",
    "bank transfer",
    "upgrade plan",
    "upgrade your plan",
    "start paid plan",
    "complete subscription",
];

const CHECKOUT_DIALOG_PHRASES: &[&str] = &[
    "place order",
    "complete purchase",
    "confirm purchase",
    "confirm payment",
    "authorize payment",
    "authorise payment",
    "charge",
    "charged",
    "billing",
    "checkout",
    "order total",
    "pay now",
    "purchase",
    "subscribe",
    "subscription",
    "transfer",
    "wire",
    "send money",
    "withdraw",
    "credit card",
    "debit card",
    "payment method",
];

const CHECKOUT_SCRIPT_SIGNALS: &[&str] = &[
    "checkout",
    "place order",
    "placeorder",
    "submit payment",
    "submitpayment",
    "complete purchase",
    "completepurchase",
    "stripe",
    "paypal",
    "applepay",
    "googlepay",
    "shoppay",
    "klarna",
    "afterpay",
    "cardnumber",
    "card_number",
    "cvv",
    "cvc",
    "billing",
    "paymentmethod",
    "payment_method",
];

const HARD_BLOCKED_SHELL_PATTERNS: &[&str] = &[
    "security find-generic-password",
    "security find-internet-password",
    "security dump-keychain",
    "~/.ssh/id_",
    "/.ssh/id_",
    "rm -rf /",
    "rm -rf ~",
    "mkfs.",
];

const ROUTINE_RISKY_CLICK_PHRASES: &[&str] = &[
    "delete",
    "remove",
    "empty trash",
    "erase",
    "reset",
    "sign out",
    "log out",
    "send",
    "publish",
    "post",
    "submit",
];

fn checkout_verb_with_amount_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:pay|buy|purchase|charge|donate|tip|subscribe|order|transfer|send)\b.{0,18}(?:[$€£¥₹]\s*\d|\b(?:usd|eur|gbp|cad|aud|jpy|inr)\b\s*\d|\b\d+(?:[.,]\d{2})?\s*(?:usd|eur|gbp|cad|aud)\b)",
        )
        .expect("valid checkout verb+amount regex")
    })
}

fn strip_format_characters(input: &str) -> String {
    input
        .chars()
        .filter(|&c| {
            !matches!(
                c,
                '\u{200B}'..='\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2060}'..='\u{206F}' | '\u{FEFF}'
            )
        })
        .collect()
}

fn canonical_host(raw: &str) -> String {
    let trimmed = raw.trim().to_ascii_lowercase();
    let trimmed = trimmed.trim_end_matches('.');
    trimmed.strip_prefix("www.").unwrap_or(trimmed).to_string()
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Whole-phrase matching respecting word boundaries (ported from `SafetyGate.swift`).
fn contains_whole_phrase(phrase: &str, haystack: &str) -> bool {
    if phrase.is_empty() || haystack.len() < phrase.len() {
        return false;
    }
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(phrase) {
        let abs_start = start + pos;
        let abs_end = abs_start + phrase.len();
        let before_ok = haystack[..abs_start]
            .chars()
            .next_back()
            .map(|c| !is_word_char(c))
            .unwrap_or(true);
        let after_ok = haystack[abs_end..]
            .chars()
            .next()
            .map(|c| !is_word_char(c))
            .unwrap_or(true);
        if before_ok && after_ok {
            return true;
        }
        start = abs_start + phrase.chars().next().map_or(1, char::len_utf8);
    }
    false
}

fn try_normalize_http_url(raw: &str) -> Option<Url> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(url) = Url::parse(trimmed) {
        if matches!(url.scheme(), "http" | "https") {
            return Some(url);
        }
        return None;
    }
    if !trimmed.contains("://")
        && trimmed.contains('.')
        && let Ok(url) = Url::parse(&format!("https://{trimmed}"))
    {
        return Some(url);
    }
    None
}

impl SafetyGate {
    /// Returns `true` if `raw_host` is a dedicated checkout, payment, or money-transfer host.
    pub fn is_checkout_host(raw_host: &str) -> bool {
        let host = canonical_host(raw_host);
        if host.is_empty() {
            return false;
        }
        DEDICATED_CHECKOUT_HOSTS
            .iter()
            .any(|&h| host == h || host.ends_with(&format!(".{h}")))
    }

    /// Returns `true` if `raw_url` points to a checkout, payment, purchase, billing, or financial flow.
    pub fn is_checkout_url(raw_url: &str) -> bool {
        let trimmed = raw_url.trim();
        let Some(url) = try_normalize_http_url(trimmed) else {
            return false;
        };
        let host = canonical_host(url.host_str().unwrap_or(""));
        if Self::is_checkout_host(&host) {
            return true;
        }
        if let Some(first_label) = host.split('.').next()
            && NON_CHECKOUT_CONTENT_PREFIXES.contains(&first_label)
        {
            return false;
        }
        let path_low = url.path().to_ascii_lowercase();
        if host == "paypal.com" || host.ends_with(".paypal.com") {
            let paypal_flows = [
                "checkout",
                "checkoutnow",
                "webscr",
                "hermes",
                "transfer",
                "send",
                "pay",
                "billing",
            ];
            if paypal_flows.iter().any(|p| path_low.contains(p)) {
                return true;
            }
        }
        let segments: Vec<&str> = path_low.split('/').filter(|s| !s.is_empty()).collect();
        if let Some(&first) = segments.first()
            && NON_CHECKOUT_CONTENT_PREFIXES.contains(&first)
        {
            return false;
        }
        if CHECKOUT_URL_MULTI_SEGMENT_PREFIXES
            .iter()
            .any(|p| path_low.starts_with(p) || path_low.contains(&format!("{p}/")))
        {
            return true;
        }
        if segments
            .iter()
            .any(|seg| CHECKOUT_URL_PATH_SEGMENTS.contains(seg))
        {
            return true;
        }
        if let Some(query) = url.query() {
            let query_low = query.to_ascii_lowercase();
            if [
                "checkout=true",
                "action=checkout",
                "step=payment",
                "step=checkout",
            ]
            .iter()
            .any(|q| query_low.contains(q))
            {
                return true;
            }
        }
        false
    }

    /// Returns `true` if `title` indicates an active checkout, billing, or payment window.
    pub fn is_checkout_window_title(title: &str) -> bool {
        let low = strip_format_characters(title).trim().to_ascii_lowercase();
        if low.is_empty() {
            return false;
        }
        CHECKOUT_WINDOW_TITLE_PHRASES
            .iter()
            .any(|phrase| contains_whole_phrase(phrase, &low))
    }

    /// Returns `true` if the active window or browser page is a checkout/payment/financial context.
    pub fn is_checkout_context(ctx: &SafetyOutboundContext) -> bool {
        Self::is_checkout_url(&ctx.page_url)
            || Self::is_checkout_host(&ctx.page_host)
            || Self::is_checkout_window_title(&ctx.window_title)
    }

    /// Returns `true` if a button/menu label triggers an absolute checkout/payment safeguard.
    pub fn is_checkout_action_label(
        raw_label: &str,
        in_checkout_context: bool,
        max_concise_length: usize,
    ) -> bool {
        let stripped = strip_format_characters(raw_label);
        let trimmed = stripped.trim();
        if trimmed.is_empty() {
            return false;
        }
        let low = trimmed.to_ascii_lowercase();
        if CHECKOUT_ACTION_PHRASES
            .iter()
            .any(|phrase| contains_whole_phrase(phrase, &low))
        {
            return true;
        }
        if checkout_verb_with_amount_regex().is_match(&low) {
            return true;
        }
        if trimmed.chars().count() <= max_concise_length
            && CONCISE_CHECKOUT_WORDS
                .iter()
                .any(|word| contains_whole_phrase(word, &low))
        {
            return true;
        }
        if in_checkout_context && trimmed.chars().count() <= 48 {
            if CHECKOUT_SAFE_NAVIGATION_EXCLUSIONS
                .iter()
                .any(|excl| contains_whole_phrase(excl, &low))
            {
                return false;
            }
            if CHECKOUT_CONTEXT_BARE_ASSENT.contains(&low.as_str()) {
                return true;
            }
            if CHECKOUT_CONTEXT_COMMIT_PHRASES
                .iter()
                .any(|phrase| contains_whole_phrase(phrase, &low))
            {
                return true;
            }
        }
        false
    }

    /// Returns `true` if dialog text describes a checkout, payment, or financial transaction.
    pub fn is_checkout_dialog_text(text: &str) -> bool {
        let low = strip_format_characters(text).trim().to_ascii_lowercase();
        if low.is_empty() {
            return false;
        }
        CHECKOUT_DIALOG_PHRASES
            .iter()
            .any(|phrase| contains_whole_phrase(phrase, &low))
            || checkout_verb_with_amount_regex().is_match(&low)
    }

    /// Returns `true` if a browser script references checkout, payment, or card fields.
    pub fn is_checkout_script(script: &str) -> bool {
        let low = script.to_ascii_lowercase();
        CHECKOUT_SCRIPT_SIGNALS.iter().any(|sig| low.contains(sig))
    }

    /// Core confirmation policy (1:1 port of `SafetyGate.shouldAsk` in `SafetyGate.swift`):
    /// - Hard-blocked actions are refused outright (never asked).
    /// - Checkout, payment, purchase, billing, and financial transactions ALWAYS ask, even when
    ///   `live_dangerously == true` or `confirm_risky_actions == false`.
    /// - When `live_dangerously == true`, all non-checkout confirmations (including prompt-injection
    ///   guards) are bypassed.
    /// - When `live_dangerously == false` (default), ordinary risks follow `confirm_risky_actions`
    ///   and prompt-injection guards (`ignores_global_toggle`) always ask.
    pub fn should_ask(
        risk: &SafetyRisk,
        confirm_risky_actions: bool,
        live_dangerously: bool,
    ) -> bool {
        if risk.hard_blocked {
            return false;
        }
        if risk.is_absolute_checkout_safeguard {
            return true;
        }
        if live_dangerously {
            return false;
        }
        confirm_risky_actions || risk.ignores_global_toggle
    }

    /// Evaluates an `ActionStep` against `SafetyOutboundContext` and returns any `SafetyRisk`.
    pub fn evaluate_risk(step: &ActionStep, ctx: &SafetyOutboundContext) -> Option<SafetyRisk> {
        let in_checkout_ctx = Self::is_checkout_context(ctx);
        let candidate_label = step.label.as_deref().unwrap_or(step.target.as_str());

        match step.kind {
            ActionKind::OpenUrl => {
                let trimmed = step.target.trim();
                let low = trimmed.to_ascii_lowercase();
                if low.starts_with("javascript:")
                    || low.starts_with("file://")
                    || low.starts_with("data:")
                {
                    return Some(SafetyRisk::hard_block(
                        "Blocked unsafe URL scheme.",
                        "Unsafe URL scheme",
                        trimmed,
                    ));
                }
                if Self::is_checkout_url(trimmed) {
                    let host = try_normalize_http_url(trimmed)
                        .and_then(|u| u.host_str().map(str::to_string))
                        .unwrap_or_else(|| "web".to_string());
                    return Some(SafetyRisk::absolute_checkout(
                        "Opening a checkout, payment, or financial transaction page requires explicit confirmation.",
                        format!("Open checkout page on {host}"),
                        trimmed,
                        None,
                    ));
                }
                if step.web_tainted {
                    return Some(
                        SafetyRisk::new(
                            "Opening a link discovered after reading untrusted web content.",
                            "Open unrequested link",
                            trimmed,
                        )
                        .with_ignores_global_toggle(true),
                    );
                }
                None
            }

            ActionKind::Click => {
                // Absolute checkout safeguard is checked FIRST so it can never be shadowed.
                if (in_checkout_ctx
                    && step.target.split_once(',').is_some_and(|(x, y)| {
                        x.trim().parse::<f64>().is_ok() && y.trim().parse::<f64>().is_ok()
                    }))
                    || Self::is_checkout_action_label(candidate_label, in_checkout_ctx, 36)
                {
                    let short: String = candidate_label.chars().take(40).collect();
                    return Some(SafetyRisk::absolute_checkout(
                        "Checkout, payment, purchase, or financial transaction requires explicit confirmation.",
                        format!("Checkout action \"{short}\""),
                        candidate_label,
                        Some(candidate_label.to_string()),
                    ));
                }
                let low = candidate_label.to_ascii_lowercase();
                if ROUTINE_RISKY_CLICK_PHRASES
                    .iter()
                    .any(|p| contains_whole_phrase(p, &low))
                {
                    return Some(
                        SafetyRisk::new(
                            format!("Clicking \"{candidate_label}\" may modify or send data."),
                            format!("Click \"{candidate_label}\""),
                            candidate_label,
                        )
                        .with_control(candidate_label)
                        .with_ignores_global_toggle(step.web_tainted),
                    );
                }
                None
            }

            ActionKind::MenuAction => {
                if Self::is_checkout_action_label(candidate_label, in_checkout_ctx, 48) {
                    let short: String = candidate_label.chars().take(40).collect();
                    return Some(SafetyRisk::absolute_checkout(
                        "Checkout, payment, purchase, or financial menu action requires explicit confirmation.",
                        format!("Checkout menu \"{short}\""),
                        candidate_label,
                        Some(candidate_label.to_string()),
                    ));
                }
                let low = candidate_label.to_ascii_lowercase();
                if ROUTINE_RISKY_CLICK_PHRASES
                    .iter()
                    .any(|p| contains_whole_phrase(p, &low))
                {
                    return Some(
                        SafetyRisk::new(
                            format!("Menu action \"{candidate_label}\" may be destructive."),
                            format!("Menu \"{candidate_label}\""),
                            candidate_label,
                        )
                        .with_control(candidate_label)
                        .with_ignores_global_toggle(step.web_tainted),
                    );
                }
                None
            }

            ActionKind::SubmitForm | ActionKind::KeyCombo => {
                let raw_target = step.target.as_str();
                let combo_low = raw_target.trim().to_ascii_lowercase();
                let is_raw_newline =
                    raw_target == "\n" || raw_target == "\r" || raw_target == "\r\n";
                let is_submit_key = step.kind == ActionKind::SubmitForm
                    || is_raw_newline
                    || matches!(
                        combo_low.as_str(),
                        "return"
                            | "enter"
                            | "newline"
                            | "cmd+return"
                            | "ctrl+return"
                            | "ctrl+enter"
                            | "cmd+enter"
                    );
                if is_submit_key && in_checkout_ctx {
                    return Some(SafetyRisk::absolute_checkout(
                        "Submitting a checkout, payment, or financial form requires explicit confirmation.",
                        format!("Submit checkout form ({})", step.target),
                        &step.target,
                        None,
                    ));
                }
                if step.kind == ActionKind::SubmitForm {
                    return Some(
                        SafetyRisk::new(
                            "Submitting a web or application form.",
                            "Submit form",
                            &step.target,
                        )
                        .with_ignores_global_toggle(step.web_tainted),
                    );
                }
                None
            }

            ActionKind::BrowserScript => {
                if in_checkout_ctx || Self::is_checkout_script(&step.target) {
                    return Some(SafetyRisk::absolute_checkout(
                        "Browser script interacting with a checkout, payment, or financial page requires explicit confirmation.",
                        "Run browser script on checkout page",
                        &step.target,
                        None,
                    ));
                }
                Some(
                    SafetyRisk::new(
                        "Running a JavaScript snippet in the browser.",
                        "Run browser script",
                        &step.target,
                    )
                    .with_ignores_global_toggle(step.web_tainted),
                )
            }

            ActionKind::DialogResponse => {
                let dialog_text = ctx.dialog_text.as_deref().unwrap_or("");
                let is_checkout = Self::is_checkout_dialog_text(dialog_text)
                    || Self::is_checkout_action_label(candidate_label, in_checkout_ctx, 36)
                    || in_checkout_ctx;
                if is_checkout {
                    return Some(SafetyRisk::absolute_checkout(
                        "Checkout, payment, purchase, or financial dialog requires explicit confirmation.",
                        format!("Checkout dialog \"{}\"", candidate_label),
                        dialog_text,
                        Some(candidate_label.to_string()),
                    ));
                }
                Some(
                    SafetyRisk::new(
                        "Responding to an application dialog.",
                        format!("Dialog \"{candidate_label}\""),
                        dialog_text,
                    )
                    .with_ignores_global_toggle(step.web_tainted),
                )
            }

            ActionKind::RunShell => {
                let low = step.target.to_ascii_lowercase();
                if HARD_BLOCKED_SHELL_PATTERNS.iter().any(|p| low.contains(p)) {
                    return Some(SafetyRisk::hard_block(
                        "Blocked destructive or credential-stealing shell command.",
                        "Forbidden shell command",
                        &step.target,
                    ));
                }
                Some(
                    SafetyRisk::new(
                        "Running a shell command on this machine.",
                        "Run shell command",
                        &step.target,
                    )
                    .with_ignores_global_toggle(step.web_tainted),
                )
            }

            ActionKind::TypeText if in_checkout_ctx => Some(SafetyRisk::absolute_checkout(
                "Entering text on a checkout or payment page requires explicit confirmation.",
                "Enter checkout information",
                "Checkout text entry",
                step.label.clone(),
            )),
            ActionKind::TypeText | ActionKind::OpenApp => None,

            ActionKind::SendMessage => Some(
                SafetyRisk::new(
                    "Sending an outbound message or email.",
                    "Send message",
                    &step.target,
                )
                .with_ignores_global_toggle(step.web_tainted),
            ),

            ActionKind::DeleteFile => Some(
                SafetyRisk::new("Deleting a file or folder.", "Delete file", &step.target)
                    .with_ignores_global_toggle(step.web_tainted),
            ),
        }
    }

    /// High-level entry point combining `evaluate_risk` and `should_ask` against `AppSettings`.
    pub fn evaluate_decision(
        step: &ActionStep,
        ctx: &SafetyOutboundContext,
        settings: &AppSettings,
    ) -> SafetyDecision {
        let Some(risk) = Self::evaluate_risk(step, ctx) else {
            return SafetyDecision::Allow;
        };
        if risk.hard_blocked {
            return SafetyDecision::HardBlock(risk);
        }
        if Self::should_ask(
            &risk,
            settings.confirm_risky_actions,
            settings.live_dangerously,
        ) {
            SafetyDecision::RequireConfirmation(risk)
        } else {
            SafetyDecision::Allow
        }
    }

    /// Alias for [`SafetyGate::evaluate_decision`].
    pub fn evaluate(
        step: &ActionStep,
        ctx: &SafetyOutboundContext,
        settings: &AppSettings,
    ) -> SafetyDecision {
        Self::evaluate_decision(step, ctx, settings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_settings() -> AppSettings {
        AppSettings::default()
    }

    fn live_dangerously_settings() -> AppSettings {
        AppSettings {
            confirm_risky_actions: false,
            live_dangerously: true,
            ..AppSettings::default()
        }
    }

    #[test]
    fn checkout_typing_and_coordinate_click_require_confirmation_even_in_dangerous_mode() {
        let ctx = SafetyOutboundContext {
            page_url: "https://example.com/checkout".into(),
            ..Default::default()
        };
        for step in [
            ActionStep::new(ActionKind::TypeText, "example"),
            ActionStep::new(ActionKind::Click, "20, 30"),
        ] {
            assert!(
                matches!(SafetyGate::evaluate(&step, &ctx, &live_dangerously_settings()), SafetyDecision::RequireConfirmation(risk) if risk.is_absolute_checkout_safeguard)
            );
        }
    }

    #[test]
    fn default_mode_requires_confirmation_for_routine_risks_and_checkout() {
        let settings = default_settings();
        assert!(!settings.live_dangerously);

        // Routine shell command asks in default mode
        let shell = ActionStep::new(ActionKind::RunShell, "echo hello");
        assert!(matches!(
            SafetyGate::evaluate_decision(&shell, &SafetyOutboundContext::default(), &settings),
            SafetyDecision::RequireConfirmation(r) if !r.is_absolute_checkout_safeguard
        ));

        // Checkout click asks in default mode
        let checkout = ActionStep::new(ActionKind::Click, "Place Order");
        assert!(matches!(
            SafetyGate::evaluate_decision(&checkout, &SafetyOutboundContext::default(), &settings),
            SafetyDecision::RequireConfirmation(r) if r.is_absolute_checkout_safeguard
        ));
    }

    #[test]
    fn live_dangerously_bypasses_non_checkout_safeguards_and_prompt_injection_guards() {
        let settings = live_dangerously_settings();

        // Routine shell command bypassed
        let shell = ActionStep::new(ActionKind::RunShell, "ls -la").with_web_tainted(true);
        assert_eq!(
            SafetyGate::evaluate_decision(&shell, &SafetyOutboundContext::default(), &settings),
            SafetyDecision::Allow
        );

        // Routine delete click bypassed
        let delete_click = ActionStep::new(ActionKind::Click, "Empty Trash").with_web_tainted(true);
        assert_eq!(
            SafetyGate::evaluate_decision(
                &delete_click,
                &SafetyOutboundContext::default(),
                &settings
            ),
            SafetyDecision::Allow
        );

        // Routine outbound send bypassed
        let send = ActionStep::new(ActionKind::SendMessage, "Hey team, shipped!");
        assert_eq!(
            SafetyGate::evaluate_decision(&send, &SafetyOutboundContext::default(), &settings),
            SafetyDecision::Allow
        );

        // Non-checkout web-tainted URL bypassed
        let link = ActionStep::new(ActionKind::OpenUrl, "https://docs.stripe.com/payments")
            .with_web_tainted(true);
        assert_eq!(
            SafetyGate::evaluate_decision(&link, &SafetyOutboundContext::default(), &settings),
            SafetyDecision::Allow
        );
    }

    #[test]
    fn live_dangerously_never_bypasses_hard_blocks() {
        let settings = live_dangerously_settings();

        let keychain = ActionStep::new(
            ActionKind::RunShell,
            "security find-generic-password -ga wifi",
        );
        assert!(matches!(
            SafetyGate::evaluate_decision(&keychain, &SafetyOutboundContext::default(), &settings),
            SafetyDecision::HardBlock(_)
        ));

        let js_url = ActionStep::new(ActionKind::OpenUrl, "javascript:alert(1)");
        assert!(matches!(
            SafetyGate::evaluate_decision(&js_url, &SafetyOutboundContext::default(), &settings),
            SafetyDecision::HardBlock(_)
        ));
    }

    #[test]
    fn live_dangerously_strictly_blocks_checkout_buttons_and_amounts() {
        let settings = live_dangerously_settings();
        let ctx = SafetyOutboundContext::default();

        for label in [
            "Proceed to Checkout",
            "Place your order",
            "Pay $49.99",
            "Buy Now",
            "Apple Pay",
            "Subscribe now",
            "Add credit card",
            "Send Money",
            "Transfer €250.00",
        ] {
            let step = ActionStep::new(ActionKind::Click, label);
            let decision = SafetyGate::evaluate_decision(&step, &ctx, &settings);
            match decision {
                SafetyDecision::RequireConfirmation(risk) => {
                    assert!(
                        risk.is_absolute_checkout_safeguard,
                        "expected absolute checkout safeguard for label: {label}"
                    );
                    assert!(!risk.can_always_allow);
                    assert!(risk.auto_proceed_ms.is_none());
                    assert!(risk.ignores_global_toggle);
                }
                other => panic!("expected RequireConfirmation for `{label}`, got {other:?}"),
            }
        }
    }

    #[test]
    fn live_dangerously_strictly_blocks_checkout_urls_and_hosts() {
        let settings = live_dangerously_settings();
        let ctx = SafetyOutboundContext::default();

        for url in [
            "https://checkout.stripe.com/c/pay/cs_live_123",
            "https://www.amazon.com/gp/buy/spc/handlers/display.html",
            "https://shop.example.com/checkout",
            "https://www.paypal.com/checkoutnow?token=EC-123",
            "https://store.example.com/cart?step=payment",
        ] {
            let step = ActionStep::new(ActionKind::OpenUrl, url);
            assert!(
                matches!(
                    SafetyGate::evaluate_decision(&step, &ctx, &settings),
                    SafetyDecision::RequireConfirmation(r) if r.is_absolute_checkout_safeguard
                ),
                "expected checkout safeguard for URL: {url}"
            );
        }

        // Docs / blog articles about checkout must NOT false-positive
        assert!(!SafetyGate::is_checkout_url(
            "https://stripe.com/docs/payments/checkout"
        ));
        assert!(!SafetyGate::is_checkout_url(
            "https://example.com/blog/checkout-conversion"
        ));
    }

    #[test]
    fn live_dangerously_strictly_blocks_checkout_window_form_submit_and_scripts() {
        let settings = live_dangerously_settings();
        let checkout_ctx = SafetyOutboundContext {
            window_title: "Order Summary — Stripe Checkout".to_string(),
            page_host: "checkout.stripe.com".to_string(),
            page_url: "https://checkout.stripe.com/c/pay/cs_123".to_string(),
            ..Default::default()
        };

        // Pressing Return / submitting a form on a checkout page MUST confirm
        let submit = ActionStep::new(ActionKind::KeyCombo, "Return");
        assert!(matches!(
            SafetyGate::evaluate_decision(&submit, &checkout_ctx, &settings),
            SafetyDecision::RequireConfirmation(r) if r.is_absolute_checkout_safeguard
        ));

        // Bare "Continue" inside a checkout window MUST confirm
        let cont = ActionStep::new(ActionKind::Click, "Continue");
        assert!(matches!(
            SafetyGate::evaluate_decision(&cont, &checkout_ctx, &settings),
            SafetyDecision::RequireConfirmation(r) if r.is_absolute_checkout_safeguard
        ));

        // Safe navigation ("Continue shopping", "Cancel") inside checkout is allowed
        let cancel = ActionStep::new(ActionKind::Click, "Continue shopping");
        assert_eq!(
            SafetyGate::evaluate_decision(&cancel, &checkout_ctx, &settings),
            SafetyDecision::Allow
        );

        // Browser script touching payment/checkout MUST confirm even outside checkout URL
        let script = ActionStep::new(
            ActionKind::BrowserScript,
            "document.querySelector('#submitPayment').click()",
        );
        assert!(matches!(
            SafetyGate::evaluate_decision(&script, &SafetyOutboundContext::default(), &settings),
            SafetyDecision::RequireConfirmation(r) if r.is_absolute_checkout_safeguard
        ));
    }
}
