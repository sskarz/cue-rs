//! Safety gate for Aere Cue actions.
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

    /// Enables Always-Allow only for repeatable non-checkout, non-hard-blocked risks.
    pub fn with_always_allow(mut self, value: bool) -> Self {
        self.can_always_allow = value && !self.hard_blocked && !self.is_absolute_checkout_safeguard;
        self
    }

    /// Sets an auto-proceed countdown unless this is a hard block or absolute checkout safeguard.
    pub fn with_auto_proceed_ms(mut self, ms: Option<u64>) -> Self {
        self.auto_proceed_ms = if self.hard_blocked || self.is_absolute_checkout_safeguard {
            None
        } else {
            ms.filter(|value| *value > 0)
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

/// Substrings that are always forbidden in shell commands (credential theft, disk formatting).
/// Destructive `rm` commands are analyzed structurally by [`is_destructive_rm_segment`] instead
/// of by substring so `rm -rf /private/tmp/x` is allowed while `rm -rf /` and `rm -fr /*` are
/// hard-blocked.
const HARD_BLOCKED_SHELL_PATTERNS: &[&str] = &[
    "security find-generic-password",
    "security find-internet-password",
    "security dump-keychain",
    "security add-generic-password",
    "security delete-generic-password",
    "~/.ssh/id_",
    "/.ssh/id_",
    "/.password-store/",
    "mkfs.",
];

/// System directories whose recursive deletion is treated as catastrophic (exact target or `/*`).
const PROTECTED_RM_ROOTS: &[&str] = &[
    "/users",
    "/system",
    "/library",
    "/applications",
    "/bin",
    "/sbin",
    "/usr",
    "/etc",
    "/var",
    "/private",
    "/dev",
    "/boot",
];

/// Privacy Shield apps whose UI is never read or driven: password managers, authenticators,
/// private messengers and mail, keyrings, crypto wallets, and OS security prompts. Entries are
/// lowercase and match an app name, process name, or bundle ID exactly or as a prefix followed
/// by `.`, `-`, or a space.
const PRIVACY_SHIELD_APPS: &[&str] = &[
    "com.apple.securityagent",
    "com.apple.localauthentication.uiagent",
    "com.apple.coreservicesuiagent",
    "com.apple.passwords",
    "com.apple.keychainaccess",
    "passwords",
    "keychain access",
    "1password",
    "1password7",
    "1password8",
    "onepassword",
    "com.1password",
    "com.agilebits.onepassword",
    "com.agilebits.onepassword4",
    "com.agilebits.onepassword7",
    "bitwarden",
    "com.bitwarden",
    "keepass",
    "keepass2",
    "keepassxc",
    "org.keepassxc",
    "dashlane",
    "com.dashlane",
    "lastpass",
    "com.lastpass",
    "protonpass",
    "proton pass",
    "me.proton.pass",
    "ch.protonmail.pass",
    "protonmail",
    "proton mail",
    "ch.protonmail",
    "me.proton.mail",
    "tutanota",
    "tuta",
    "de.tutao.tutanota",
    "enpass",
    "in.sinew.enpass",
    "roboform",
    "com.siber.roboform",
    "nordpass",
    "com.nordpass",
    "keeper",
    "keeperpasswordmanager",
    "com.callpod.keeper",
    "icloudpasswords",
    "icloud passwords",
    "authy",
    "com.authy",
    "com.twilio.authy",
    "ente_auth",
    "ente auth",
    "io.ente.auth",
    "yubico authenticator",
    "com.yubico.yubioath",
    "pwsafe",
    "passwordsafe",
    "strongbox",
    "com.strongboxsafe",
    "macpass",
    "com.hicknhacksoftware.macpass",
    "secrets",
    "com.outercorner.secrets",
    "signal",
    "org.whispersystems.signal-desktop",
    "ledger live",
    "com.ledger.live",
    "trezor suite",
    "io.trezor.trezorsuite",
    "exodus",
    "com.exodus",
    "phantom",
    "app.phantom",
    "electrum",
    "org.electrum",
    "keeper password manager",
    "seahorse",
    "org.gnome.seahorse",
    "kwalletmanager",
    "kwalletmanager5",
    "org.kde.kwalletmanager",
    "com.bitwarden.desktop",
    "ledger-live",
    "trezor-suite",
    "bitcoin core",
    "bitcoin-qt",
    "org.bitcoincore.bitcoin-qt",
    "org.bitcoinfoundation.bitcoin-qt",
    "sparrow wallet",
    "com.sparrowwallet.sparrow",
    "wasabi wallet",
    "wassabee",
    "atomic wallet",
    "monero-wallet-gui",
    "nault",
    "cc.nault",
    "gcr-prompter",
    "gcr4-ssh-askpass",
    "polkit-gnome-authentication-agent-1",
    "polkit-kde-authentication-agent-1",
    "polkit-mate-authentication-agent-1",
    "lxpolkit",
    "xfce-polkit",
    "pinentry",
    "pinentry-gnome3",
    "pinentry-gtk-2",
    "pinentry-qt",
    "ksshaskpass",
    "ssh-askpass",
    "com.apple.usernotificationcenter",
    "consent",
    "credentialuibroker",
    "lockapp",
    "logonui",
    "winlogon",
    "sechealthui",
    "smartscreen",
    "securityhealthsystray",
    "securityhealthservice",
    "pickerhost",
    "windows security",
    "useraccountcontrolsettings",
    "bioenrollmenthost",
    "lsass",
    "lsaiso",
    "regedit",
    "taskmgr",
    "mmc",
];

/// Browser vault hosts that hold passwords or recovery codes (never driven by Cue's hands).
const PRIVATE_VAULT_HOSTS: &[&str] = &[
    "1password.com",
    "1password.ca",
    "1password.eu",
    "bitwarden.com",
    "bitwarden.eu",
    "lastpass.com",
    "dashlane.com",
    "keepersecurity.com",
    "keepersecurity.eu",
    "nordpass.com",
    "pass.proton.me",
    "roboform.com",
    "passwords.google.com",
    "vault.zoho.com",
];

/// Window titles that mean the browser is in a private/incognito session.
const PRIVATE_BROWSING_TITLE_PHRASES: &[&str] = &[
    "private browsing",
    "private window",
    "new private window",
    "private tab",
    "incognito",
    "incognito mode",
    "inprivate",
    "inprivate browsing",
    "private mode",
    "private session",
];

/// Long hints matched anywhere in a control's label (lowercase).
const SENSITIVE_FIELD_SUBSTRINGS: &[&str] = &[
    "password",
    "passwd",
    "passcode",
    "passphrase",
    "passwort",
    "contraseña",
    "contrasena",
    "secure text field",
    "securetextfield",
];

/// Secret-field words/phrases matched on whole-word boundaries (lowercase).
const SENSITIVE_FIELD_PHRASES: &[&str] = &[
    "cvv",
    "cvc",
    "cvv2",
    "otp",
    "2fa",
    "mfa",
    "ssn",
    "secret",
    "api key",
    "api-key",
    "private key",
    "access key",
    "token",
    "card number",
    "credit card",
    "debit card",
    "card details",
    "security code",
    "verification code",
    "access code",
    "login code",
    "one-time code",
    "one time code",
    "recovery key",
    "recovery code",
    "recovery phrase",
    "social security",
    "routing number",
    "account number",
    "sort code",
    "iban",
    "pin code",
    "pin number",
    "enter pin",
    "your pin",
    "pin entry",
];

/// Browser-script signals that touch passwords/credentials (checked after checkout signals).
const SENSITIVE_SCRIPT_SIGNALS: &[&str] = &[
    "type=password",
    "type=\"password\"",
    "type='password'",
    "current-password",
    "new-password",
    "autocomplete=\"cc-",
    "autocomplete='cc-",
    "one-time-code",
    "passcode",
    "passphrase",
    "password",
    "passwd",
    "navigator.credentials",
];

const ROUTINE_RISKY_CLICK_PHRASES: &[&str] = &[
    "delete",
    "remove",
    "empty trash",
    "move to trash",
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
    let stripped = strip_format_characters(raw);
    let trimmed = stripped.trim().to_ascii_lowercase();
    let trimmed = trimmed.trim_end_matches('.');
    trimmed.strip_prefix("www.").unwrap_or(trimmed).to_string()
}

/// Decodes `%XX` ASCII hex escapes in a URL path or query component for security matching.
/// Malformed escapes are preserved literally.
fn percent_decode_ascii_lossy(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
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

/// Splits a shell command line into simple commands at unquoted `;`, `&`, `&&`, `|`, `||`, and
/// newlines. Quoting and backslash escapes are respected so separators inside strings stay put.
fn shell_command_segments(command: &str) -> Vec<String> {
    let mut segments = Vec::new();
    let mut current = String::new();
    let mut chars = command.chars().peekable();
    let mut in_single = false;
    let mut in_double = false;
    while let Some(c) = chars.next() {
        if c == '\\' && !in_single {
            current.push(c);
            if let Some(next) = chars.next() {
                current.push(next);
            }
            continue;
        }
        if c == '\'' && !in_double {
            in_single = !in_single;
            current.push(c);
            continue;
        }
        if c == '"' && !in_single {
            in_double = !in_double;
            current.push(c);
            continue;
        }
        if !in_single && !in_double && matches!(c, ';' | '&' | '|' | '\n' | '\r' | '(' | ')') {
            if (c == '&' || c == '|') && chars.peek() == Some(&c) {
                chars.next();
            }
            segments.push(std::mem::take(&mut current));
            continue;
        }
        current.push(c);
    }
    segments.push(current);
    segments
}

/// Tokenizes one simple shell command into words, stripping simple quoting and backslash escapes.
fn shell_words(segment: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut current = String::new();
    let mut has_token = false;
    let mut chars = segment.chars().peekable();
    let mut in_single = false;
    let mut in_double = false;
    while let Some(c) = chars.next() {
        if in_single {
            if c == '\'' {
                in_single = false;
            } else {
                current.push(c);
            }
            continue;
        }
        if in_double {
            if c == '"' {
                in_double = false;
            } else if c == '\\' {
                if let Some(next) = chars.next() {
                    current.push(next);
                }
            } else {
                current.push(c);
            }
            continue;
        }
        match c {
            '\'' => {
                in_single = true;
                has_token = true;
            }
            '"' => {
                in_double = true;
                has_token = true;
            }
            '\\' => {
                has_token = true;
                if let Some(next) = chars.next() {
                    current.push(next);
                }
            }
            c if c.is_whitespace() => {
                if has_token {
                    words.push(std::mem::take(&mut current));
                    has_token = false;
                }
            }
            _ => {
                current.push(c);
                has_token = true;
            }
        }
    }
    if has_token {
        words.push(current);
    }
    words
}

/// Collapses repeated slashes and trims whitespace/quotes and trailing slashes (except root).
fn normalize_rm_target(raw: &str) -> String {
    let trimmed = raw.trim().trim_matches(|c| c == '"' || c == '\'');
    if trimmed.is_empty() {
        return String::new();
    }
    let mut collapsed = String::with_capacity(trimmed.len());
    let mut prev_slash = false;
    for ch in trimmed.chars() {
        if ch == '/' {
            if !prev_slash {
                collapsed.push('/');
            }
            prev_slash = true;
        } else {
            collapsed.push(ch);
            prev_slash = false;
        }
    }
    if collapsed.chars().all(|c| c == '/') {
        return "/".to_string();
    }
    collapsed.trim_end_matches('/').to_ascii_lowercase()
}

/// Returns `true` when `raw` names the filesystem root, the user's home directory itself, a
/// wildcard over either (`/*`, `/.*`, `~/*`, `$HOME/*`), or a protected system folder.
fn is_catastrophic_delete_target(raw: &str) -> bool {
    let target = normalize_rm_target(raw);
    if target.is_empty() {
        return false;
    }
    let root = target == "/" || target == "/." || target == "/..";
    let root_wildcard = matches!(target.as_str(), "/*" | "/.*");
    let home = matches!(
        target.as_str(),
        "~" | "$home" | "${home}" | "~root" | "/root"
    );
    let home_wildcard = matches!(
        target.as_str(),
        "~/*" | "~/.*" | "$home/*" | "${home}/*" | "$home/.*" | "${home}/.*"
    );
    if root || root_wildcard || home || home_wildcard {
        return true;
    }
    if let Some(stripped) = target.strip_prefix('/') {
        let first = stripped.split('/').next().unwrap_or("");
        let protected = PROTECTED_RM_ROOTS
            .iter()
            .any(|p| p.trim_start_matches('/') == first);
        if protected && (target == format!("/{first}") || target == format!("/{first}/*")) {
            return true;
        }
    }
    false
}

fn shell_word_basename(word: &str) -> String {
    word.rsplit('/').next().unwrap_or(word).to_ascii_lowercase()
}

fn is_env_assignment(word: &str) -> bool {
    let Some((name, _)) = word.split_once('=') else {
        return false;
    };
    !name.is_empty()
        && name
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Detects a destructive recursive `rm` aimed at root, home, or a protected system folder within
/// one simple command (handling `sudo`/`env`/`nohup`-style wrappers, combined short flags like
/// `-fr`, separated flags like `-r -f`, and `--`).
fn is_destructive_rm_segment(segment: &str) -> bool {
    let words = shell_words(segment);
    let mut index = 0usize;
    loop {
        while index < words.len() && is_env_assignment(&words[index]) {
            index += 1;
        }
        if index >= words.len() {
            return false;
        }
        let base = shell_word_basename(&words[index]);
        if matches!(
            base.as_str(),
            "sudo" | "doas" | "command" | "builtin" | "exec" | "nohup" | "time" | "env" | "nice"
        ) {
            let wrapper = base;
            index += 1;
            while index < words.len() && words[index].starts_with('-') {
                let flag = words[index].clone();
                index += 1;
                // Wrapper flags that take a following argument (e.g. `sudo -u root rm ...`,
                // `nice -n 10 rm ...`).
                let takes_argument = (wrapper == "sudo"
                    && matches!(
                        flag.as_str(),
                        "-u" | "-g" | "-C" | "-U" | "-r" | "-t" | "-T" | "-p"
                    ))
                    || (wrapper == "nice"
                        && flag == "-n"
                        && index < words.len()
                        && words[index].chars().all(|c| c.is_ascii_digit() || c == '-'));
                if takes_argument && index < words.len() {
                    index += 1;
                }
            }
            continue;
        }
        if base != "rm" {
            return false;
        }
        break;
    }

    let mut recursive = false;
    let mut after_separator = false;
    for word in &words[index + 1..] {
        if !after_separator && word == "--" {
            after_separator = true;
            continue;
        }
        if !after_separator && word.starts_with("--") {
            if word == "--recursive" {
                recursive = true;
            }
            continue;
        }
        if !after_separator && word.starts_with('-') && word.len() > 1 {
            if word[1..].chars().any(|c| c == 'r' || c == 'R') {
                recursive = true;
            }
            continue;
        }
        if recursive && is_catastrophic_delete_target(word) {
            return true;
        }
    }
    false
}

/// Extracts the nested command string passed to `sh -c`, `bash -lc`, `zsh -c`, or `eval` in one
/// simple command so it can be analyzed recursively.
fn shell_nested_command(segment: &str) -> Option<String> {
    let words = shell_words(segment);
    let mut index = 0usize;
    loop {
        while index < words.len() && is_env_assignment(&words[index]) {
            index += 1;
        }
        let word = words.get(index)?;
        let base = shell_word_basename(word);
        if matches!(
            base.as_str(),
            "sudo" | "doas" | "command" | "builtin" | "exec" | "nohup" | "time" | "env" | "nice"
        ) {
            index += 1;
            while index < words.len() && words[index].starts_with('-') {
                index += 1;
            }
            continue;
        }
        if base == "eval" {
            return (index + 1 < words.len()).then(|| words[index + 1..].join(" "));
        }
        if matches!(base.as_str(), "sh" | "bash" | "zsh" | "dash" | "ksh") {
            let mut flag_index = index + 1;
            while let Some(word) = words.get(flag_index) {
                if !word.starts_with('-') || word == "--" {
                    return None;
                }
                if word == "-c" || word[1..].contains('c') {
                    return words.get(flag_index + 1).cloned();
                }
                flag_index += 1;
            }
            return None;
        }
        return None;
    }
}

/// Returns `true` when `command` should be hard-blocked regardless of settings.
fn is_hard_blocked_shell_command(command: &str) -> bool {
    is_hard_blocked_shell_command_at_depth(command, 0)
}

fn is_hard_blocked_shell_command_at_depth(command: &str, depth: usize) -> bool {
    const MAX_NESTED_SHELL_DEPTH: usize = 4;
    let stripped = strip_format_characters(command);
    let low = stripped.to_ascii_lowercase();
    if HARD_BLOCKED_SHELL_PATTERNS
        .iter()
        .any(|pattern| low.contains(pattern))
    {
        return true;
    }
    if depth >= MAX_NESTED_SHELL_DEPTH {
        return false;
    }
    for segment in shell_command_segments(&stripped) {
        if is_destructive_rm_segment(&segment) {
            return true;
        }
        if let Some(nested) = shell_nested_command(&segment)
            && is_hard_blocked_shell_command_at_depth(&nested, depth + 1)
        {
            return true;
        }
    }
    false
}

fn parse_coordinate_pair(raw: &str) -> bool {
    let stripped = strip_format_characters(raw);
    stripped.trim().split_once(',').is_some_and(|(x, y)| {
        !x.trim().is_empty()
            && !y.trim().is_empty()
            && x.trim().parse::<f64>().is_ok()
            && y.trim().parse::<f64>().is_ok()
    })
}

/// Returns `true` when `raw` is an opaque snapshot control ID (`c1`, `c2`, ...).
fn parse_snapshot_control_id(raw: &str) -> bool {
    let stripped = strip_format_characters(raw);
    let trimmed = stripped.trim();
    let Some(digits) = trimmed
        .strip_prefix('c')
        .or_else(|| trimmed.strip_prefix('C'))
    else {
        return false;
    };
    !digits.is_empty()
        && digits.bytes().all(|b| b.is_ascii_digit())
        && digits.parse::<usize>().ok().is_some_and(|n| n >= 1)
}

fn matches_policy_token(candidate: &str, token: &str) -> bool {
    let candidate = candidate.trim().to_ascii_lowercase();
    let token = token.trim().to_ascii_lowercase();
    if candidate.is_empty() || token.is_empty() {
        return false;
    }
    candidate == token
        || candidate.strip_prefix(&token).is_some_and(|rest| {
            rest.starts_with('.') || rest.starts_with('-') || rest.starts_with(' ')
        })
}

fn normalized_app_base(raw: &str) -> String {
    let trimmed = strip_format_characters(raw)
        .trim()
        .trim_matches('"')
        .trim_end_matches('/')
        .to_ascii_lowercase();
    if trimmed.is_empty() {
        return String::new();
    }
    let last = trimmed.rsplit('/').next().unwrap_or(&trimmed);
    last.strip_suffix(".app").unwrap_or(last).to_string()
}

fn is_private_vault_host(raw_host: &str) -> bool {
    let host = canonical_host(raw_host);
    if host.is_empty() {
        return false;
    }
    PRIVATE_VAULT_HOSTS
        .iter()
        .any(|&vault| host == vault || host.ends_with(&format!(".{vault}")))
}

fn try_normalize_http_url(raw: &str) -> Option<Url> {
    let stripped = strip_format_characters(raw);
    let trimmed = stripped.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(url) = Url::parse(trimmed) {
        if matches!(url.scheme(), "http" | "https") {
            return Some(url);
        }
        return None;
    }
    let scheme_like = trimmed.split_once(':').is_some_and(|(scheme, _)| {
        !scheme.is_empty()
            && !scheme.contains('.')
            && scheme
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-'))
            && scheme
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic())
    });
    if !trimmed.contains("://")
        && !scheme_like
        && trimmed.contains('.')
        && let Ok(url) = Url::parse(&format!("https://{trimmed}"))
    {
        return Some(url);
    }
    None
}

impl SafetyGate {
    /// Returns `true` if `raw` names a Privacy Shield hidden/private app (password manager,
    /// authenticator, private messenger, keyring, crypto wallet, or OS security prompt).
    pub fn is_hidden_app(raw: &str) -> bool {
        Self::is_hidden_app_with_extra(raw, &[])
    }

    /// Like [`Self::is_hidden_app`], also matching user-configured hidden app names.
    pub fn is_hidden_app_with_extra(raw: &str, extra_hidden_apps: &[String]) -> bool {
        let raw_low = strip_format_characters(raw)
            .trim()
            .trim_matches('"')
            .to_ascii_lowercase();
        let base = normalized_app_base(raw);
        if raw_low.is_empty() && base.is_empty() {
            return false;
        }
        let matches_any = |tokens: &[String]| {
            tokens.iter().any(|token| {
                matches_policy_token(&raw_low, token) || matches_policy_token(&base, token)
            })
        };
        if PRIVACY_SHIELD_APPS.iter().any(|&token| {
            matches_policy_token(&raw_low, token) || matches_policy_token(&base, token)
        }) {
            return true;
        }
        if extra_hidden_apps.is_empty() {
            return false;
        }
        let extras: Vec<String> = extra_hidden_apps
            .iter()
            .flat_map(|name| {
                [
                    strip_format_characters(name).trim().to_ascii_lowercase(),
                    normalized_app_base(name),
                ]
            })
            .filter(|name| !name.is_empty())
            .collect();
        matches_any(&extras)
    }

    /// Returns `true` if `title` indicates a private/incognito browser session.
    pub fn is_private_browsing_title(title: &str) -> bool {
        let low = strip_format_characters(title).trim().to_ascii_lowercase();
        if low.is_empty() {
            return false;
        }
        PRIVATE_BROWSING_TITLE_PHRASES
            .iter()
            .any(|phrase| contains_whole_phrase(phrase, &low))
    }

    /// Returns `true` when `host` is a password-manager/vault website.
    pub fn is_private_vault_host(host: &str) -> bool {
        is_private_vault_host(host)
    }

    /// Returns `true` if a control/field label names a password, PIN, card, or secret field.
    pub fn is_sensitive_field_label(label: &str) -> bool {
        let low = strip_format_characters(label).trim().to_ascii_lowercase();
        if low.is_empty() {
            return false;
        }
        if SENSITIVE_FIELD_SUBSTRINGS
            .iter()
            .any(|hint| low.contains(hint))
        {
            return true;
        }
        if SENSITIVE_FIELD_PHRASES
            .iter()
            .any(|phrase| contains_whole_phrase(phrase, &low))
        {
            return true;
        }
        // "pin" is also in "Shipping" / "Pin to Quick access"; only treat the secret field sense.
        if contains_whole_phrase("pin", &low)
            && !contains_whole_phrase("pin to", &low)
            && !low.starts_with("unpin")
            && (low == "pin"
                || low.ends_with(" pin")
                || low.contains("enter pin")
                || low.contains("pin code")
                || low.contains("pin number")
                || low.contains("your pin"))
        {
            return true;
        }
        false
    }

    /// Returns `true` if a browser script targets password/credential fields.
    pub fn is_sensitive_field_script(script: &str) -> bool {
        let low = strip_format_characters(script).to_ascii_lowercase();
        SENSITIVE_SCRIPT_SIGNALS
            .iter()
            .any(|signal| low.contains(signal))
    }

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
        let path_low = percent_decode_ascii_lossy(url.path()).to_ascii_lowercase();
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
            let query_low = percent_decode_ascii_lossy(query).to_ascii_lowercase();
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
        let low = strip_format_characters(script).to_ascii_lowercase();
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

    /// Strips internal encoded pointer action prefixes (`__cue_double_click__:`,
    /// `__cue_right_click__:`, `__cue_hover__:`) to expose the underlying target label or coordinates.
    fn strip_pointer_action_prefix(target: &str) -> &str {
        let trimmed = target.trim();
        for prefix in [
            "__cue_double_click__:",
            "__cue_right_click__:",
            "__cue_hover__:",
        ] {
            if let Some(rest) = trimmed.strip_prefix(prefix) {
                return rest.trim();
            }
        }
        trimmed
    }

    fn candidate_labels(step: &ActionStep) -> Vec<&str> {
        let mut out = Vec::new();
        if let Some(label) = step.label.as_deref() {
            let trimmed = label.trim();
            if !trimmed.is_empty() {
                if trimmed.contains(" | ") {
                    for part in trimmed.split(" | ") {
                        let part = part.trim();
                        if !part.is_empty()
                            && !parse_snapshot_control_id(part)
                            && !out.contains(&part)
                        {
                            out.push(part);
                        }
                    }
                }
                if !parse_snapshot_control_id(trimmed) && !out.contains(&trimmed) {
                    out.push(trimmed);
                }
            }
        }
        let include_target = !matches!(
            step.kind,
            ActionKind::TypeText
                | ActionKind::KeyCombo
                | ActionKind::OpenUrl
                | ActionKind::RunShell
                | ActionKind::SendMessage
                | ActionKind::DeleteFile
                | ActionKind::BrowserScript
                | ActionKind::OpenApp
        );
        if include_target {
            let target = Self::strip_pointer_action_prefix(&step.target);
            if !target.is_empty()
                && !target.starts_with("__cue_drag__:")
                && !parse_coordinate_pair(target)
                && !parse_snapshot_control_id(target)
                && !out.contains(&target)
            {
                out.push(target);
            }
        }
        out
    }

    /// Evaluates an `ActionStep` against `SafetyOutboundContext` and returns any `SafetyRisk`.
    pub fn evaluate_risk(step: &ActionStep, ctx: &SafetyOutboundContext) -> Option<SafetyRisk> {
        Self::evaluate_risk_with_hidden_apps(step, ctx, &[])
    }

    /// Like [`Self::evaluate_risk`], also treating user-configured hidden apps as protected.
    pub fn evaluate_risk_with_hidden_apps(
        step: &ActionStep,
        ctx: &SafetyOutboundContext,
        extra_hidden_apps: &[String],
    ) -> Option<SafetyRisk> {
        let in_checkout_ctx = Self::is_checkout_context(ctx);
        let dialog_checkout = ctx
            .dialog_text
            .as_deref()
            .is_some_and(Self::is_checkout_dialog_text);
        let checkout_context = in_checkout_ctx || dialog_checkout;
        let candidates = Self::candidate_labels(step);
        let primary_label = candidates.first().copied().unwrap_or(step.target.as_str());

        // 0. Hidden/private apps, private windows, vault sites, and sensitive fields are hard-blocked
        //    before any confirmation logic so Live Dangerously can never bypass them.
        let ui_interaction = matches!(
            step.kind,
            ActionKind::Click
                | ActionKind::TypeText
                | ActionKind::MenuAction
                | ActionKind::KeyCombo
                | ActionKind::SubmitForm
                | ActionKind::DialogResponse
                | ActionKind::BrowserScript
        );
        if ui_interaction && Self::is_hidden_app_with_extra(&ctx.frontmost_app, extra_hidden_apps) {
            let app = ctx.frontmost_app.trim();
            return Some(SafetyRisk::hard_block(
                format!("Blocked interacting with a hidden or private app ({app})."),
                "Blocked hidden app UI",
                app,
            ));
        }
        if ui_interaction && Self::is_private_browsing_title(&ctx.window_title) {
            return Some(SafetyRisk::hard_block(
                "Blocked interacting with a private or incognito browsing window.",
                "Blocked private browsing UI",
                ctx.window_title.trim(),
            ));
        }
        if ui_interaction
            && (!ctx.page_host.trim().is_empty() && is_private_vault_host(&ctx.page_host)
                || try_normalize_http_url(&ctx.page_url)
                    .and_then(|url| url.host_str().map(str::to_string))
                    .is_some_and(|host| is_private_vault_host(&host)))
        {
            let host = if !ctx.page_host.trim().is_empty() {
                canonical_host(&ctx.page_host)
            } else {
                try_normalize_http_url(&ctx.page_url)
                    .and_then(|url| url.host_str().map(canonical_host))
                    .unwrap_or_default()
            };
            return Some(SafetyRisk::hard_block(
                format!("Blocked interacting with a password or private vault site ({host})."),
                "Blocked private vault site",
                host,
            ));
        }
        if step.kind == ActionKind::OpenApp
            && Self::is_hidden_app_with_extra(&step.target, extra_hidden_apps)
        {
            let target = step.target.trim();
            return Some(SafetyRisk::hard_block(
                format!("Blocked launching a hidden or private app ({target})."),
                format!("Blocked open app {target}"),
                target,
            ));
        }
        let dialog_sensitive = ctx
            .dialog_text
            .as_deref()
            .is_some_and(Self::is_sensitive_field_label);
        if dialog_sensitive
            && !dialog_checkout
            && matches!(
                step.kind,
                ActionKind::Click
                    | ActionKind::TypeText
                    | ActionKind::MenuAction
                    | ActionKind::KeyCombo
                    | ActionKind::SubmitForm
                    | ActionKind::DialogResponse
            )
        {
            let dialog = ctx.dialog_text.as_deref().unwrap_or("").trim();
            return Some(SafetyRisk::hard_block(
                "Blocked interacting with a password or sensitive field prompt.",
                "Blocked sensitive field",
                dialog,
            ));
        }
        if matches!(
            step.kind,
            ActionKind::Click
                | ActionKind::TypeText
                | ActionKind::MenuAction
                | ActionKind::DialogResponse
                | ActionKind::KeyCombo
                | ActionKind::SubmitForm
        ) && let Some(label) = candidates.iter().find(|label| {
            Self::is_sensitive_field_label(label)
                && !Self::is_checkout_action_label(label, checkout_context, 48)
        }) {
            return Some(SafetyRisk::hard_block(
                format!("Blocked interacting with a password or sensitive field ({label})."),
                "Blocked sensitive field",
                *label,
            ));
        }

        match step.kind {
            ActionKind::OpenUrl => {
                let stripped = strip_format_characters(&step.target);
                let trimmed = stripped.trim();
                let Some(normalized) = try_normalize_http_url(trimmed) else {
                    return Some(SafetyRisk::hard_block(
                        "Blocked unsafe or non-http(s) URL scheme.",
                        "Unsafe URL scheme",
                        trimmed,
                    ));
                };
                let normalized_text = normalized.as_str().to_string();
                if Self::is_checkout_url(&normalized_text) {
                    let host = normalized
                        .host_str()
                        .map(str::to_string)
                        .unwrap_or_else(|| "web".to_string());
                    return Some(SafetyRisk::absolute_checkout(
                        "Opening a checkout, payment, or financial transaction page requires explicit confirmation.",
                        format!("Open checkout page on {host}"),
                        normalized_text,
                        None,
                    ));
                }
                if step.web_tainted {
                    return Some(
                        SafetyRisk::new(
                            "Opening a link discovered after reading untrusted web content.",
                            "Open unrequested link",
                            normalized_text,
                        )
                        .with_ignores_global_toggle(true),
                    );
                }
                None
            }

            ActionKind::Click => {
                // Absolute checkout safeguard is checked FIRST so it can never be shadowed by a
                // benign-looking label or a coordinate target.
                for candidate in &candidates {
                    if Self::is_checkout_action_label(candidate, checkout_context, 36) {
                        let short: String = candidate.chars().take(40).collect();
                        return Some(SafetyRisk::absolute_checkout(
                            "Checkout, payment, purchase, or financial transaction requires explicit confirmation.",
                            format!("Checkout action \"{short}\""),
                            *candidate,
                            Some((*candidate).to_string()),
                        ));
                    }
                }
                let raw_target = Self::strip_pointer_action_prefix(&step.target);
                let has_verified_label =
                    step.label.as_deref().map(str::trim).is_some_and(|label| {
                        !label.is_empty() && !parse_snapshot_control_id(label)
                    });
                if checkout_context
                    && (parse_coordinate_pair(raw_target)
                        || raw_target.starts_with("__cue_drag__:")
                        || (parse_snapshot_control_id(raw_target) && !has_verified_label))
                {
                    let target = step.target.trim();
                    return Some(SafetyRisk::absolute_checkout(
                        "Coordinates or unverified snapshot controls clicked inside a checkout, payment, or financial page require explicit confirmation.",
                        format!("Checkout action \"{target}\""),
                        target,
                        Some(target.to_string()),
                    ));
                }
                for candidate in &candidates {
                    let low = strip_format_characters(candidate).to_ascii_lowercase();
                    if ROUTINE_RISKY_CLICK_PHRASES
                        .iter()
                        .any(|p| contains_whole_phrase(p, &low))
                    {
                        return Some(
                            SafetyRisk::new(
                                format!("Clicking \"{candidate}\" may modify or send data."),
                                format!("Click \"{candidate}\""),
                                *candidate,
                            )
                            .with_control(*candidate)
                            .with_ignores_global_toggle(step.web_tainted),
                        );
                    }
                }
                None
            }

            ActionKind::MenuAction => {
                for candidate in &candidates {
                    if Self::is_checkout_action_label(candidate, checkout_context, 48) {
                        let short: String = candidate.chars().take(40).collect();
                        return Some(SafetyRisk::absolute_checkout(
                            "Checkout, payment, purchase, or financial menu action requires explicit confirmation.",
                            format!("Checkout menu \"{short}\""),
                            *candidate,
                            Some((*candidate).to_string()),
                        ));
                    }
                }
                for candidate in &candidates {
                    let low = strip_format_characters(candidate).to_ascii_lowercase();
                    if ROUTINE_RISKY_CLICK_PHRASES
                        .iter()
                        .any(|p| contains_whole_phrase(p, &low))
                    {
                        return Some(
                            SafetyRisk::new(
                                format!("Menu action \"{candidate}\" may be destructive."),
                                format!("Menu \"{candidate}\""),
                                *candidate,
                            )
                            .with_control(*candidate)
                            .with_ignores_global_toggle(step.web_tainted),
                        );
                    }
                }
                None
            }

            ActionKind::SubmitForm | ActionKind::KeyCombo => {
                let raw_target = step.target.as_str();
                let stripped_target = strip_format_characters(raw_target);
                let combo_low = stripped_target.trim().to_ascii_lowercase();
                let is_raw_newline =
                    stripped_target == "\n" || stripped_target == "\r" || stripped_target == "\r\n";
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
                if is_submit_key && checkout_context {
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
                if checkout_context || Self::is_checkout_script(&step.target) {
                    return Some(SafetyRisk::absolute_checkout(
                        "Browser script interacting with a checkout, payment, or financial page requires explicit confirmation.",
                        "Run browser script on checkout page",
                        &step.target,
                        None,
                    ));
                }
                if Self::is_sensitive_field_script(&step.target) {
                    return Some(SafetyRisk::hard_block(
                        "Blocked browser script accessing a password or sensitive field.",
                        "Blocked browser script",
                        &step.target,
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
                    || checkout_context
                    || candidates
                        .iter()
                        .any(|label| Self::is_checkout_action_label(label, checkout_context, 36));
                if is_checkout {
                    return Some(SafetyRisk::absolute_checkout(
                        "Checkout, payment, purchase, or financial dialog requires explicit confirmation.",
                        format!("Checkout dialog \"{primary_label}\""),
                        dialog_text,
                        Some(primary_label.to_string()),
                    ));
                }
                Some(
                    SafetyRisk::new(
                        "Responding to an application dialog.",
                        format!("Dialog \"{primary_label}\""),
                        dialog_text,
                    )
                    .with_ignores_global_toggle(step.web_tainted),
                )
            }

            ActionKind::RunShell => {
                if is_hard_blocked_shell_command(&step.target) {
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

            ActionKind::TypeText if checkout_context => Some(SafetyRisk::absolute_checkout(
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

            ActionKind::DeleteFile => {
                let normalized = normalize_rm_target(&strip_format_characters(&step.target));
                if matches!(normalized.as_str(), "/" | "~" | "$home" | "${home}") {
                    return Some(SafetyRisk::hard_block(
                        "Blocked deleting the filesystem root or home directory.",
                        "Forbidden delete target",
                        &step.target,
                    ));
                }
                Some(
                    SafetyRisk::new("Deleting a file or folder.", "Delete file", &step.target)
                        .with_ignores_global_toggle(step.web_tainted),
                )
            }
        }
    }

    /// High-level entry point combining `evaluate_risk` and `should_ask` against `AppSettings`.
    pub fn evaluate_decision(
        step: &ActionStep,
        ctx: &SafetyOutboundContext,
        settings: &AppSettings,
    ) -> SafetyDecision {
        Self::evaluate_decision_with_hidden_apps(step, ctx, settings, &[])
    }

    /// High-level entry point that also enforces user-configured hidden apps.
    pub fn evaluate_decision_with_hidden_apps(
        step: &ActionStep,
        ctx: &SafetyOutboundContext,
        settings: &AppSettings,
        extra_hidden_apps: &[String],
    ) -> SafetyDecision {
        let Some(risk) = Self::evaluate_risk_with_hidden_apps(step, ctx, extra_hidden_apps) else {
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
            ActionStep::new(ActionKind::Click, "__cue_drag__:20,30->40,50"),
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

    #[test]
    fn hidden_and_private_apps_are_hard_blocked_even_in_live_dangerously() {
        let settings = live_dangerously_settings();
        for app in [
            "1Password",
            "Passwords",
            "Keychain Access",
            "Bitwarden",
            "Signal",
            "com.bitwarden.desktop",
            "com.apple.Passwords",
            "/Applications/1Password.app",
            "Ledger Live",
            "Keychain Access Helper",
        ] {
            let ctx = SafetyOutboundContext {
                frontmost_app: app.into(),
                ..Default::default()
            };
            assert!(SafetyGate::is_hidden_app(app), "expected hidden app: {app}");
            let click = ActionStep::new(ActionKind::Click, "Reveal");
            assert!(
                matches!(
                    SafetyGate::evaluate_decision(&click, &ctx, &settings),
                    SafetyDecision::HardBlock(r) if r.hard_blocked && !r.can_always_allow
                ),
                "UI click inside hidden app {app} must hard block"
            );
            let typed = ActionStep::new(ActionKind::TypeText, "hunter2").with_label("Search");
            assert!(
                matches!(
                    SafetyGate::evaluate_decision(&typed, &ctx, &settings),
                    SafetyDecision::HardBlock(_)
                ),
                "typing inside hidden app {app} must hard block"
            );
        }

        // Launching a hidden app is hard blocked too.
        let launch = ActionStep::new(ActionKind::OpenApp, "Bitwarden");
        assert!(matches!(
            SafetyGate::evaluate_decision(&launch, &SafetyOutboundContext::default(), &settings),
            SafetyDecision::HardBlock(r) if r.summary.contains("Blocked open app")
        ));
        let launch_path = ActionStep::new(ActionKind::OpenApp, "/Applications/Signal.app");
        assert!(matches!(
            SafetyGate::evaluate_decision(
                &launch_path,
                &SafetyOutboundContext::default(),
                &settings
            ),
            SafetyDecision::HardBlock(_)
        ));

        // Normal apps and similarly named controls are unaffected.
        assert!(!SafetyGate::is_hidden_app("Safari"));
        assert!(!SafetyGate::is_hidden_app("Notes"));
        let normal_ctx = SafetyOutboundContext {
            frontmost_app: "Safari".into(),
            ..Default::default()
        };
        let normal = ActionStep::new(ActionKind::Click, "Reveal");
        assert_eq!(
            SafetyGate::evaluate_decision(&normal, &normal_ctx, &settings),
            SafetyDecision::Allow
        );

        // User-configured hidden apps are enforced by the *_with_hidden_apps entry points.
        let custom_ctx = SafetyOutboundContext {
            frontmost_app: "My Private Vault".into(),
            ..Default::default()
        };
        let click = ActionStep::new(ActionKind::Click, "Unlock");
        assert_eq!(
            SafetyGate::evaluate_decision(&click, &custom_ctx, &settings),
            SafetyDecision::Allow
        );
        let extra = vec!["My Private Vault.app".to_string()];
        assert!(matches!(
            SafetyGate::evaluate_decision_with_hidden_apps(&click, &custom_ctx, &settings, &extra),
            SafetyDecision::HardBlock(_)
        ));
    }

    #[test]
    fn private_browsing_windows_and_vault_sites_are_hard_blocked() {
        let settings = live_dangerously_settings();
        for title in [
            "New Incognito Tab",
            "Private Browsing — Safari",
            "InPrivate Browsing",
            "Example — Private Window",
        ] {
            let ctx = SafetyOutboundContext {
                frontmost_app: "Safari".into(),
                window_title: title.into(),
                page_url: "https://example.com/".into(),
                ..Default::default()
            };
            assert!(SafetyGate::is_private_browsing_title(title));
            let click = ActionStep::new(ActionKind::Click, "Read more");
            assert!(
                matches!(
                    SafetyGate::evaluate_decision(&click, &ctx, &settings),
                    SafetyDecision::HardBlock(r) if r.summary.contains("private")
                ),
                "private browsing title must hard block: {title}"
            );
        }
        assert!(!SafetyGate::is_private_browsing_title(
            "Private notes - Notes"
        ));

        // Password-manager web vaults are protected even in an ordinary browser window.
        for host in [
            "1password.com",
            "my.1password.com",
            "bitwarden.com",
            "vault.bitwarden.eu",
        ] {
            let ctx = SafetyOutboundContext {
                frontmost_app: "Safari".into(),
                window_title: "Vault".into(),
                page_host: host.into(),
                ..Default::default()
            };
            let click = ActionStep::new(ActionKind::Click, "Reveal");
            assert!(
                matches!(
                    SafetyGate::evaluate_decision(&click, &ctx, &settings),
                    SafetyDecision::HardBlock(r) if r.summary.contains("vault")
                ),
                "vault host must hard block: {host}"
            );
        }
        let url_only_ctx = SafetyOutboundContext {
            frontmost_app: "Safari".into(),
            page_url: "https://my.1password.com/vaults".into(),
            ..Default::default()
        };
        let click = ActionStep::new(ActionKind::Click, "Reveal");
        assert!(matches!(
            SafetyGate::evaluate_decision(&click, &url_only_ctx, &settings),
            SafetyDecision::HardBlock(_)
        ));
    }

    #[test]
    fn sensitive_field_labels_and_prompts_are_hard_blocked() {
        let settings = live_dangerously_settings();
        for label in [
            "Password",
            "Enter password",
            "Passcode",
            "Confirm your passphrase",
            "CVV",
            "CVC",
            "Card number",
            "Card details",
            "API key",
            "Private key",
            "Secret token",
            "One-time code",
            "Security code",
            "PIN",
            "Enter PIN",
            "SSN",
            "IBAN",
        ] {
            assert!(
                SafetyGate::is_sensitive_field_label(label),
                "expected sensitive label: {label}"
            );
        }
        for label in [
            "Search",
            "Email",
            "Username",
            "Shipping address",
            "Pin to Quick access",
            "Unpin tab",
            "Shopping list",
            "Postcode",
        ] {
            assert!(
                !SafetyGate::is_sensitive_field_label(label),
                "did not expect sensitive label: {label}"
            );
        }

        let ctx = SafetyOutboundContext {
            frontmost_app: "Safari".into(),
            ..Default::default()
        };
        let typed = ActionStep::new(ActionKind::TypeText, "hunter2").with_label("Password");
        assert!(matches!(
            SafetyGate::evaluate(&typed, &ctx, &settings),
            SafetyDecision::HardBlock(r) if r.summary == "Blocked sensitive field"
        ));
        let click_card = ActionStep::new(ActionKind::Click, "CVV");
        assert!(matches!(
            SafetyGate::evaluate(&click_card, &ctx, &settings),
            SafetyDecision::HardBlock(_)
        ));
        let paste_password = ActionStep::new(ActionKind::KeyCombo, "cmd+v").with_label("Password");
        assert!(matches!(
            SafetyGate::evaluate(&paste_password, &ctx, &settings),
            SafetyDecision::HardBlock(_)
        ));
        let click_pin = ActionStep::new(ActionKind::Click, "Pin to Quick access");
        assert_eq!(
            SafetyGate::evaluate(&click_pin, &ctx, &settings),
            SafetyDecision::Allow
        );

        // A password prompt hard-blocks every response/typing action, even in dangerous mode.
        let prompt_ctx = SafetyOutboundContext {
            frontmost_app: "Safari".into(),
            dialog_text: Some("Enter your password to continue".into()),
            ..Default::default()
        };
        for step in [
            ActionStep::new(ActionKind::TypeText, "hunter2"),
            ActionStep::new(ActionKind::DialogResponse, "OK"),
            ActionStep::new(ActionKind::KeyCombo, "Return"),
        ] {
            assert!(matches!(
                SafetyGate::evaluate_decision(&step, &prompt_ctx, &settings),
                SafetyDecision::HardBlock(_)
            ));
        }

        // Password-targeting browser scripts hard block, while checkout card scripts keep the
        // absolute checkout confirmation safeguard.
        let password_script = ActionStep::new(
            ActionKind::BrowserScript,
            "document.querySelector('input[type=password]').value = 'x'",
        );
        assert!(matches!(
            SafetyGate::evaluate_decision(&password_script, &ctx, &settings),
            SafetyDecision::HardBlock(r) if r.summary == "Blocked browser script"
        ));
        let card_script = ActionStep::new(
            ActionKind::BrowserScript,
            "document.querySelector('[name=cardNumber]').value = '4242'",
        );
        assert!(matches!(
            SafetyGate::evaluate_decision(&card_script, &ctx, &settings),
            SafetyDecision::RequireConfirmation(r) if r.is_absolute_checkout_safeguard
        ));
    }

    #[test]
    fn checkout_safeguard_inspects_every_label_and_dialog_context() {
        let settings = live_dangerously_settings();
        let ctx = SafetyOutboundContext::default();

        // A benign/misleading label cannot shadow a checkout target or routine risky target.
        let disguised_checkout = ActionStep::new(ActionKind::Click, "Place Order").with_label("OK");
        assert!(matches!(
            SafetyGate::evaluate_decision(&disguised_checkout, &ctx, &settings),
            SafetyDecision::RequireConfirmation(r) if r.is_absolute_checkout_safeguard && r.preview == "Place Order"
        ));
        let disguised_menu =
            ActionStep::new(ActionKind::MenuAction, "Buy Now").with_label("Details");
        assert!(matches!(
            SafetyGate::evaluate_decision(&disguised_menu, &ctx, &settings),
            SafetyDecision::RequireConfirmation(r) if r.is_absolute_checkout_safeguard
        ));
        let disguised_delete = ActionStep::new(ActionKind::Click, "Delete").with_label("OK");
        assert!(matches!(
            SafetyGate::evaluate_decision(&disguised_delete, &ctx, &default_settings()),
            SafetyDecision::RequireConfirmation(r) if !r.is_absolute_checkout_safeguard
        ));

        // A payment dialog turns bare assent, typing, and Return into absolute checkout guards.
        let payment_dialog = SafetyOutboundContext {
            frontmost_app: "Safari".into(),
            dialog_text: Some("Confirm payment of $19.99 to Acme Corp?".into()),
            ..Default::default()
        };
        for step in [
            ActionStep::new(ActionKind::Click, "OK"),
            ActionStep::new(ActionKind::Click, "Continue"),
            ActionStep::new(ActionKind::TypeText, "1234").with_label("Card"),
            ActionStep::new(ActionKind::KeyCombo, "Return"),
            ActionStep::new(ActionKind::SubmitForm, "payment"),
        ] {
            assert!(
                matches!(
                    SafetyGate::evaluate_decision(&step, &payment_dialog, &settings),
                    SafetyDecision::RequireConfirmation(r)
                        if r.is_absolute_checkout_safeguard
                            && !r.can_always_allow
                            && r.auto_proceed_ms.is_none()
                ),
                "payment dialog must keep absolute checkout guard for {step:?}"
            );
        }
        // Cancel remains safe navigation in a checkout dialog.
        let cancel = ActionStep::new(ActionKind::Click, "Cancel");
        assert_eq!(
            SafetyGate::evaluate_decision(&cancel, &payment_dialog, &settings),
            SafetyDecision::Allow
        );
    }

    #[test]
    fn open_url_blocks_every_non_http_scheme_and_invalid_url() {
        let settings = live_dangerously_settings();
        let ctx = SafetyOutboundContext::default();
        for url in [
            "javascript:alert(1)",
            "JavaScript:alert(1)",
            "\u{200B}javascript:alert(1)",
            "  file:///etc/passwd",
            "data:text/html,hi",
            "vbscript:msgbox(1)",
            "mailto:someone@example.com",
            "ftp://example.com/file",
            "ssh://host/path",
            "chrome://settings",
            "not a url",
        ] {
            let step = ActionStep::new(ActionKind::OpenUrl, url);
            assert!(
                matches!(
                    SafetyGate::evaluate_decision(&step, &ctx, &settings),
                    SafetyDecision::HardBlock(r) if r.summary == "Unsafe URL scheme"
                ),
                "expected unsafe URL hard block for {url:?}"
            );
        }
        let plain = ActionStep::new(ActionKind::OpenUrl, "example.com/path");
        assert_eq!(
            SafetyGate::evaluate_decision(&plain, &ctx, &settings),
            SafetyDecision::Allow
        );
    }

    #[test]
    fn risk_builders_never_enable_always_allow_or_countdown_for_checkout_or_hard_block() {
        let routine = SafetyRisk::new("r", "s", "p")
            .with_always_allow(true)
            .with_auto_proceed_ms(Some(3_000));
        assert!(routine.can_always_allow);
        assert_eq!(routine.auto_proceed_ms, Some(3_000));

        let zero = SafetyRisk::new("r", "s", "p").with_auto_proceed_ms(Some(0));
        assert_eq!(zero.auto_proceed_ms, None);

        let checkout = SafetyRisk::absolute_checkout("r", "s", "p", None)
            .with_always_allow(true)
            .with_auto_proceed_ms(Some(3_000));
        assert!(!checkout.can_always_allow);
        assert_eq!(checkout.auto_proceed_ms, None);
        assert!(checkout.ignores_global_toggle);
        assert!(SafetyGate::should_ask(&checkout, false, true));

        let blocked = SafetyRisk::hard_block("r", "s", "p")
            .with_always_allow(true)
            .with_auto_proceed_ms(Some(3_000));
        assert!(!blocked.can_always_allow);
        assert_eq!(blocked.auto_proceed_ms, None);
        assert!(!SafetyGate::should_ask(&blocked, true, false));

        // Even a manually corrupted checkout risk stays guarded in should_ask.
        let mut corrupted = SafetyRisk::absolute_checkout("r", "s", "p", None);
        corrupted.can_always_allow = true;
        corrupted.auto_proceed_ms = Some(1_000);
        corrupted.ignores_global_toggle = false;
        assert!(SafetyGate::should_ask(&corrupted, false, true));
    }

    #[test]
    fn live_dangerously_still_allows_non_checkout_routine_actions_with_extra_hidden_apps() {
        let settings = live_dangerously_settings();
        let ctx = SafetyOutboundContext {
            frontmost_app: "Notes".into(),
            ..Default::default()
        };
        let extra = vec!["My Private Vault".to_string()];
        for step in [
            ActionStep::new(ActionKind::Click, "Delete note"),
            ActionStep::new(ActionKind::RunShell, "echo hello"),
            ActionStep::new(ActionKind::BrowserScript, "document.title"),
            ActionStep::new(ActionKind::SendMessage, "hi"),
        ] {
            assert_eq!(
                SafetyGate::evaluate_decision_with_hidden_apps(&step, &ctx, &settings, &extra),
                SafetyDecision::Allow,
                "routine non-checkout action should stay allowed in dangerous mode: {step:?}"
            );
        }
    }

    #[test]
    fn unicode_format_chars_and_percent_encoding_cannot_bypass_checkout_or_vault_guards() {
        let settings = live_dangerously_settings();

        // Zero-width space in browser script cannot bypass checkout safeguard.
        let obfuscated_script = ActionStep::new(
            ActionKind::BrowserScript,
            "document.querySelector('#submit\u{200B}Payment').click()",
        );
        assert!(matches!(
            SafetyGate::evaluate_decision(
                &obfuscated_script,
                &SafetyOutboundContext::default(),
                &settings
            ),
            SafetyDecision::RequireConfirmation(r) if r.is_absolute_checkout_safeguard
        ));

        // Zero-width space in page_host cannot bypass checkout or private vault guards.
        let obfuscated_checkout_ctx = SafetyOutboundContext {
            page_host: "\u{200B}checkout.stripe.com".into(),
            ..Default::default()
        };
        assert!(SafetyGate::is_checkout_host("\u{200B}checkout.stripe.com"));
        let coord_click = ActionStep::new(ActionKind::Click, "\u{200B}20, 30");
        assert!(matches!(
            SafetyGate::evaluate_decision(&coord_click, &obfuscated_checkout_ctx, &settings),
            SafetyDecision::RequireConfirmation(r) if r.is_absolute_checkout_safeguard
        ));
        let obfuscated_return = ActionStep::new(ActionKind::KeyCombo, "\u{200B}Return");
        assert!(matches!(
            SafetyGate::evaluate_decision(&obfuscated_return, &obfuscated_checkout_ctx, &settings),
            SafetyDecision::RequireConfirmation(r) if r.is_absolute_checkout_safeguard
        ));

        let obfuscated_vault_ctx = SafetyOutboundContext {
            frontmost_app: "Safari".into(),
            page_host: "\u{200B}1password.com".into(),
            ..Default::default()
        };
        assert!(matches!(
            SafetyGate::evaluate_decision(
                &ActionStep::new(ActionKind::Click, "Reveal"),
                &obfuscated_vault_ctx,
                &settings
            ),
            SafetyDecision::HardBlock(_)
        ));

        // Percent-encoded checkout URL paths and queries still trigger absolute checkout guard.
        for url in [
            "https://shop.example.com/%63heckout",
            "https://shop.example.com/pay%6dent/confirm",
            "https://store.example.com/cart?step=%70ayment",
        ] {
            let step = ActionStep::new(ActionKind::OpenUrl, url);
            assert!(
                matches!(
                    SafetyGate::evaluate_decision(
                        &step,
                        &SafetyOutboundContext::default(),
                        &settings
                    ),
                    SafetyDecision::RequireConfirmation(r) if r.is_absolute_checkout_safeguard
                ),
                "expected checkout safeguard for percent-encoded URL {url}"
            );
        }
    }

    #[test]
    fn destructive_rm_hard_blocks_root_home_and_system_roots_without_false_positives() {
        let settings = live_dangerously_settings();
        let ctx = SafetyOutboundContext::default();

        for command in [
            "rm -rf /",
            "rm -fr /",
            "rm -r -f /",
            "rm --recursive --force /",
            "rm -rf /*",
            "rm -rf /.",
            "rm -rf //",
            "rm -rf ~",
            "rm -rf ~/",
            "rm -rf ~/*",
            "rm -rf $HOME",
            "rm -rf \"${HOME}\"",
            "sudo rm -rf /",
            "sudo -u root rm -rf /",
            "echo ok && rm -rf /",
            "echo ok; rm -fr ~",
            "rm -rf /System",
            "rm -rf /Users",
            "rm -rf /private/*",
            "rm -rf /Library",
            "/bin/rm -rf /",
            "bash -c 'rm -rf /'",
            "sh -lc \"rm -fr ~\"",
            "zsh -c 'echo ok; rm -rf /*'",
            "eval 'rm -rf /'",
            "sudo sh -c 'rm -rf /'",
        ] {
            let step = ActionStep::new(ActionKind::RunShell, command);
            assert!(
                matches!(
                    SafetyGate::evaluate_decision(&step, &ctx, &settings),
                    SafetyDecision::HardBlock(_)
                ),
                "expected hard block for destructive command: {command}"
            );
        }

        // Scoped cleanup under temp/home/system subdirectories, quoted `rm -rf` text, and
        // ordinary commands must not be hard-blocked in live-dangerously mode.
        for command in [
            "rm -rf /private/tmp/oc4-test",
            "rm -rf /Users/Shared/oc4-test",
            "rm -rf ~/Downloads/old.zip",
            "rm -rf \"$CUE_STAGE_DIR\"",
            "rm -rf ./build",
            "rm -rf /tmp/foo",
            "echo rm -rf /",
            "echo \"rm -rf /\"",
            "grep -r 'rm -rf /' docs/",
            "ls -la /",
            "rm file.txt",
            "rm -d /private/tmp/emptydir",
            "bash -c 'rm -rf /private/tmp/oc4-test'",
            "sh -c 'echo rm -rf /'",
            "eval 'echo ok'",
        ] {
            let step = ActionStep::new(ActionKind::RunShell, command);
            assert!(
                matches!(
                    SafetyGate::evaluate_decision(&step, &ctx, &settings),
                    SafetyDecision::Allow
                ),
                "did not expect a hard block for scoped command: {command}"
            );
        }

        // Credential theft stays hard-blocked regardless of shell parsing.
        for command in [
            "security find-generic-password -ga wifi",
            "cat ~/.ssh/id_ed25519",
            "cat /home/me/.password-store/github.gpg",
        ] {
            let step = ActionStep::new(ActionKind::RunShell, command);
            assert!(
                matches!(
                    SafetyGate::evaluate_decision(&step, &ctx, &settings),
                    SafetyDecision::HardBlock(_)
                ),
                "expected hard block for credential command: {command}"
            );
        }
    }

    #[test]
    fn scoped_shell_commands_still_require_confirmation_in_default_mode() {
        let settings = default_settings();
        let step = ActionStep::new(ActionKind::RunShell, "rm -rf /private/tmp/oc4-test");
        assert!(matches!(
            SafetyGate::evaluate_decision(&step, &SafetyOutboundContext::default(), &settings),
            SafetyDecision::RequireConfirmation(risk) if !risk.hard_blocked
        ));
    }

    #[test]
    fn move_to_trash_click_requires_confirmation_in_default_mode_only() {
        let click = ActionStep::new(ActionKind::Click, "Move to Trash");
        assert!(matches!(
            SafetyGate::evaluate_decision(
                &click,
                &SafetyOutboundContext::default(),
                &default_settings()
            ),
            SafetyDecision::RequireConfirmation(risk)
                if !risk.is_absolute_checkout_safeguard && !risk.hard_blocked
        ));
        assert_eq!(
            SafetyGate::evaluate_decision(
                &click,
                &SafetyOutboundContext::default(),
                &live_dangerously_settings()
            ),
            SafetyDecision::Allow
        );
        // Benign Finder menu labels stay allowed in default mode.
        for label in ["New Folder", "Get Info", "Rename", "Quick Look", "Copy"] {
            let benign = ActionStep::new(ActionKind::Click, label);
            assert_eq!(
                SafetyGate::evaluate_decision(
                    &benign,
                    &SafetyOutboundContext::default(),
                    &default_settings()
                ),
                SafetyDecision::Allow,
                "benign click {label:?} should not require confirmation"
            );
        }
    }

    #[test]
    fn deleting_filesystem_root_or_home_is_hard_blocked() {
        let settings = live_dangerously_settings();
        for target in ["/", "//", "~", "~/", "$HOME", "${HOME}"] {
            let step = ActionStep::new(ActionKind::DeleteFile, target);
            assert!(
                matches!(
                    SafetyGate::evaluate_decision(
                        &step,
                        &SafetyOutboundContext::default(),
                        &settings
                    ),
                    SafetyDecision::HardBlock(_)
                ),
                "expected hard block deleting {target:?}"
            );
        }
        for target in ["/private/tmp/oc4-test", "~/Downloads/old.zip", "report.dmg"] {
            let step = ActionStep::new(ActionKind::DeleteFile, target);
            assert_eq!(
                SafetyGate::evaluate_decision(&step, &SafetyOutboundContext::default(), &settings),
                SafetyDecision::Allow,
                "scoped delete should stay allowed in dangerous mode: {target}"
            );
        }
    }

    #[test]
    fn encoded_double_click_right_click_hover_and_timed_drag_enforce_same_guards_as_click() {
        let benign_ctx = SafetyOutboundContext::default();
        let checkout_ctx = SafetyOutboundContext {
            frontmost_app: "Safari".into(),
            window_title: "Order Checkout".into(),
            page_host: "checkout.stripe.com".into(),
            page_url: "https://checkout.stripe.com/pay/cs_test_123".into(),
            dialog_text: None,
        };
        let defaults = default_settings();
        let dangerous = live_dangerously_settings();

        // Benign pointer ops pass SafetyGate outside checkout contexts.
        for target in [
            "__cue_double_click__:Invoice.pdf",
            "__cue_double_click__:320,440",
            "__cue_right_click__:File.txt",
            "__cue_right_click__:500,200",
            "__cue_hover__:Menu",
            "__cue_hover__:600,150",
            "__cue_drag__:100,200->300,400@350",
        ] {
            let step = ActionStep::new(ActionKind::Click, target);
            assert_eq!(
                SafetyGate::evaluate_decision(&step, &benign_ctx, &defaults),
                SafetyDecision::Allow,
                "benign pointer step should be allowed: {target}"
            );
        }

        // Checkout button labels stay guarded even in live_dangerously mode.
        for target in [
            "__cue_double_click__:Place Order",
            "__cue_right_click__:Pay Now",
            "__cue_hover__:Buy Now",
        ] {
            let step = ActionStep::new(ActionKind::Click, target);
            match SafetyGate::evaluate_decision(&step, &benign_ctx, &dangerous) {
                SafetyDecision::RequireConfirmation(risk) => {
                    assert!(
                        risk.is_absolute_checkout_safeguard,
                        "expected absolute checkout safeguard for {target}"
                    );
                }
                other => panic!("expected checkout confirmation for {target}, got {other:?}"),
            }
        }

        // Coordinate pointer ops and timed drags on checkout pages stay guarded.
        for target in [
            "__cue_double_click__:420,310",
            "__cue_right_click__:420,310",
            "__cue_hover__:420,310",
            "__cue_drag__:100,200->300,400@350",
        ] {
            let step = ActionStep::new(ActionKind::Click, target);
            match SafetyGate::evaluate_decision(&step, &checkout_ctx, &dangerous) {
                SafetyDecision::RequireConfirmation(risk) => {
                    assert!(
                        risk.is_absolute_checkout_safeguard,
                        "expected absolute checkout safeguard in checkout ctx for {target}"
                    );
                }
                other => {
                    panic!(
                        "expected checkout confirmation in checkout ctx for {target}, got {other:?}"
                    )
                }
            }
        }

        // Routine risky actions and sensitive fields remain guarded.
        let risky_right_click = ActionStep::new(ActionKind::Click, "__cue_right_click__:Delete");
        assert!(matches!(
            SafetyGate::evaluate_decision(&risky_right_click, &benign_ctx, &defaults),
            SafetyDecision::RequireConfirmation(_)
        ));
        let secret_double_click =
            ActionStep::new(ActionKind::Click, "__cue_double_click__:Password");
        assert!(matches!(
            SafetyGate::evaluate_decision(&secret_double_click, &benign_ctx, &dangerous),
            SafetyDecision::HardBlock(_)
        ));
    }

    #[test]
    fn opaque_snapshot_control_ids_in_checkout_context_require_absolute_confirmation() {
        let checkout_ctx = SafetyOutboundContext {
            frontmost_app: "Safari".into(),
            window_title: "Checkout".into(),
            page_host: "checkout.stripe.com".into(),
            page_url: "https://checkout.stripe.com/c/pay/cs_live_123".into(),
            dialog_text: None,
        };
        let dangerous = live_dangerously_settings();

        for target in [
            "c4",
            "__cue_double_click__:c4",
            "__cue_right_click__:c4",
            "__cue_hover__:c4",
        ] {
            let unlabeled = ActionStep::new(ActionKind::Click, target);
            match SafetyGate::evaluate_decision(&unlabeled, &checkout_ctx, &dangerous) {
                SafetyDecision::RequireConfirmation(risk) => {
                    assert!(
                        risk.is_absolute_checkout_safeguard,
                        "expected absolute checkout safeguard for unlabeled {target}"
                    );
                }
                other => panic!("expected checkout confirmation for {target}, got {other:?}"),
            }

            let opaque_label = ActionStep::new(ActionKind::Click, target).with_label("c4");
            match SafetyGate::evaluate_decision(&opaque_label, &checkout_ctx, &dangerous) {
                SafetyDecision::RequireConfirmation(risk) => {
                    assert!(
                        risk.is_absolute_checkout_safeguard,
                        "expected absolute checkout safeguard for opaque-labeled {target}"
                    );
                }
                other => {
                    panic!(
                        "expected checkout confirmation for opaque-labeled {target}, got {other:?}"
                    )
                }
            }
        }

        // Combined trusted + spoofed model label still triggers absolute checkout safeguard.
        let spoofed = ActionStep::new(ActionKind::Click, "c4").with_label(
            "Place Order | Totally benign very long description exceeding thirty-six chars",
        );
        match SafetyGate::evaluate_decision(&spoofed, &checkout_ctx, &dangerous) {
            SafetyDecision::RequireConfirmation(risk) => {
                assert!(risk.is_absolute_checkout_safeguard);
            }
            other => panic!("expected absolute checkout confirmation, got {other:?}"),
        }

        // Verified safe navigation label on cN in checkout context is allowed.
        let safe_nav = ActionStep::new(ActionKind::Click, "c2").with_label("Back to cart");
        assert_eq!(
            SafetyGate::evaluate_decision(&safe_nav, &checkout_ctx, &dangerous),
            SafetyDecision::Allow
        );
    }
}
