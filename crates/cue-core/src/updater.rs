//! Cross-platform GitHub Releases auto-updater (`UpdateChecker`).
//!
//! Provides pure-Rust semantic version parsing and comparison with pre-release
//! ordering (`alpha < beta < rc < stable`), GitHub Releases discovery via
//! `reqwest` (paginated), per-OS/per-architecture release asset resolution
//! (`macos-arm64.dmg`, `windows-x64.zip`, `windows-arm64.zip`,
//! `linux-x64.tar.gz`, `linux-arm64.tar.gz`), `SHA256SUMS.txt` parsing, and
//! built-in SHA-256 verification (no extra crates required).

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;
use std::time::Duration;

use futures::StreamExt;
use reqwest::header::{ACCEPT, HeaderMap, HeaderValue, LINK, USER_AGENT};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tracing::debug;

/// Default GitHub Releases API endpoint for Aere Cue.
pub const DEFAULT_GITHUB_RELEASES_URL: &str = "https://api.github.com/repos/sskarz/cue-rs/releases";

/// Canonical checksum manifest filename attached to GitHub Releases.
pub const SHA256SUMS_ASSET_NAME: &str = "SHA256SUMS.txt";

/// Upper bound on a downloaded release asset (512 MiB).
pub const MAX_RELEASE_ASSET_BYTES: usize = 512 * 1024 * 1024;

/// Upper bound on a downloaded `SHA256SUMS.txt` manifest (1 MiB).
pub const MAX_CHECKSUM_MANIFEST_BYTES: usize = 1024 * 1024;

const GITHUB_API_VERSION_HEADER: &str = "X-GitHub-Api-Version";
const GITHUB_API_VERSION: &str = "2022-11-28";
const GITHUB_PER_PAGE: &str = "100";
const GITHUB_MAX_RELEASE_PAGES: usize = 10;
const DEFAULT_HTTP_TIMEOUT: Duration = Duration::from_secs(30);
const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_ERROR_BODY_BYTES: usize = 512;

/// Errors returned by [`AppVersion::parse`], checksum verification, and [`UpdateChecker`].
#[derive(Debug, Error)]
pub enum UpdateError {
    #[error("invalid semantic version '{0}'")]
    InvalidVersion(String),
    #[error("HTTP request error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("failed to parse GitHub Releases JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("GitHub API returned HTTP {status}: {message}")]
    ApiError { status: u16, message: String },
    #[error("unsupported target operating system or architecture for release assets")]
    UnsupportedPlatform,
    #[error("invalid SHA-256 digest '{0}'")]
    InvalidChecksum(String),
    #[error("SHA-256 mismatch: expected {expected}, got {actual}")]
    ChecksumMismatch { expected: String, actual: String },
    #[error("release asset '{0}' is not listed in SHA256SUMS.txt")]
    MissingChecksum(String),
    #[error("release '{0}' does not publish SHA256SUMS.txt")]
    MissingChecksumManifest(String),
    #[error("release asset '{asset}' exceeds the {max} byte download limit")]
    AssetTooLarge { asset: String, max: usize },
}

/// Pre-release channel and optional numeric suffix (e.g. `alpha`, `beta.2`, `rc.1`).
///
/// Ordered as `Alpha < Beta < Rc < Other`, and all pre-release versions sort
/// strictly below the corresponding stable release (`None`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PreRelease {
    Alpha(Option<u64>),
    Beta(Option<u64>),
    Rc(Option<u64>),
    Other(String),
}

impl PreRelease {
    fn parse(raw: &str) -> Result<Self, UpdateError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(UpdateError::InvalidVersion(raw.to_string()));
        }

        let lower = trimmed.to_ascii_lowercase();
        if let Some(num) = parse_channel_tag(&lower, "alpha")? {
            return Ok(Self::Alpha(num));
        }
        if let Some(num) = parse_channel_tag(&lower, "beta")? {
            return Ok(Self::Beta(num));
        }
        if let Some(num) = parse_channel_tag(&lower, "rc")? {
            return Ok(Self::Rc(num));
        }

        // SemVer 2.0.0 pre-release identifiers are dot-separated, non-empty, and consist
        // only of ASCII alphanumerics and hyphens.
        let valid_other = lower.split('.').all(|identifier| {
            !identifier.is_empty()
                && identifier
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        });
        if !valid_other {
            return Err(UpdateError::InvalidVersion(raw.to_string()));
        }

        Ok(Self::Other(lower))
    }

    const fn rank(&self) -> u8 {
        match self {
            Self::Alpha(_) => 0,
            Self::Beta(_) => 1,
            Self::Rc(_) => 2,
            Self::Other(_) => 3,
        }
    }
}

/// Matches `<channel>`, `<channel>.<u64>`, or `<channel>-<u64>`.
///
/// Returns `Ok(Some(opt_num))` if the tag matches `channel`, `Ok(None)` if it
/// belongs to another channel, or `Err` if the channel matches but the numeric
/// suffix is empty/invalid.
fn parse_channel_tag(lower: &str, channel: &str) -> Result<Option<Option<u64>>, UpdateError> {
    if lower == channel {
        return Ok(Some(None));
    }
    if let Some(rest) = lower.strip_prefix(channel)
        && let Some(suffix) = rest.strip_prefix('.').or_else(|| rest.strip_prefix('-'))
    {
        if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
            return Err(UpdateError::InvalidVersion(lower.to_string()));
        }
        let num = suffix
            .parse::<u64>()
            .map_err(|_| UpdateError::InvalidVersion(lower.to_string()))?;
        return Ok(Some(Some(num)));
    }
    Ok(None)
}

impl Ord for PreRelease {
    fn cmp(&self, other: &Self) -> Ordering {
        self.rank()
            .cmp(&other.rank())
            .then_with(|| match (self, other) {
                (Self::Alpha(a), Self::Alpha(b))
                | (Self::Beta(a), Self::Beta(b))
                | (Self::Rc(a), Self::Rc(b)) => a.cmp(b),
                (Self::Other(a), Self::Other(b)) => a.cmp(b),
                _ => Ordering::Equal,
            })
    }
}

impl PartialOrd for PreRelease {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for PreRelease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Alpha(None) => f.write_str("alpha"),
            Self::Alpha(Some(n)) => write!(f, "alpha.{n}"),
            Self::Beta(None) => f.write_str("beta"),
            Self::Beta(Some(n)) => write!(f, "beta.{n}"),
            Self::Rc(None) => f.write_str("rc"),
            Self::Rc(Some(n)) => write!(f, "rc.{n}"),
            Self::Other(s) => f.write_str(s),
        }
    }
}

/// Pure-Rust semantic version (`major.minor.patch[-prerelease]`).
///
/// Supports optional leading `v`/`V`, optional `+build` metadata (ignored for
/// precedence per SemVer 2.0.0), and pre-release ordering
/// `alpha < beta < rc < stable`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppVersion {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pub pre_release: Option<PreRelease>,
}

impl AppVersion {
    /// Creates a new [`AppVersion`].
    pub const fn new(major: u64, minor: u64, patch: u64, pre_release: Option<PreRelease>) -> Self {
        Self {
            major,
            minor,
            patch,
            pre_release,
        }
    }

    /// Parses a version string such as `"v0.1.0-alpha"`, `"0.2.0"`, or `"v1.0.0-rc.1"`.
    pub fn parse(input: &str) -> Result<Self, UpdateError> {
        let trimmed = input.trim();
        let without_v = trimmed
            .strip_prefix('v')
            .or_else(|| trimmed.strip_prefix('V'))
            .unwrap_or(trimmed);

        // Strip SemVer build metadata (`+...`) if present.
        let without_build = match without_v.split_once('+') {
            Some((before, build)) if !build.is_empty() => before,
            Some(_) => return Err(UpdateError::InvalidVersion(input.to_string())),
            None => without_v,
        };

        let (core, pre_release) = match without_build.split_once('-') {
            Some((core_part, pre_part)) => {
                let pre = PreRelease::parse(pre_part)
                    .map_err(|_| UpdateError::InvalidVersion(input.to_string()))?;
                (core_part, Some(pre))
            }
            None => (without_build, None),
        };

        let mut parts = core.split('.');
        let major_str = parts
            .next()
            .ok_or_else(|| UpdateError::InvalidVersion(input.to_string()))?;
        let minor_str = parts
            .next()
            .ok_or_else(|| UpdateError::InvalidVersion(input.to_string()))?;
        let patch_str = parts
            .next()
            .ok_or_else(|| UpdateError::InvalidVersion(input.to_string()))?;
        if parts.next().is_some() {
            return Err(UpdateError::InvalidVersion(input.to_string()));
        }

        let major = parse_numeric_component(major_str, input)?;
        let minor = parse_numeric_component(minor_str, input)?;
        let patch = parse_numeric_component(patch_str, input)?;

        Ok(Self {
            major,
            minor,
            patch,
            pre_release,
        })
    }

    /// Returns the compiled crate version (`CARGO_PKG_VERSION`).
    pub fn current() -> Self {
        Self::parse(env!("CARGO_PKG_VERSION"))
            .expect("CARGO_PKG_VERSION must be a valid AppVersion")
    }

    /// Returns `true` if this version carries a pre-release tag (e.g. `-alpha`, `-beta`, `-rc`).
    pub const fn is_prerelease(&self) -> bool {
        self.pre_release.is_some()
    }
}

fn parse_numeric_component(segment: &str, full_input: &str) -> Result<u64, UpdateError> {
    if segment.is_empty() || !segment.bytes().all(|b| b.is_ascii_digit()) {
        return Err(UpdateError::InvalidVersion(full_input.to_string()));
    }
    segment
        .parse::<u64>()
        .map_err(|_| UpdateError::InvalidVersion(full_input.to_string()))
}

impl Ord for AppVersion {
    fn cmp(&self, other: &Self) -> Ordering {
        self.major
            .cmp(&other.major)
            .then_with(|| self.minor.cmp(&other.minor))
            .then_with(|| self.patch.cmp(&other.patch))
            .then_with(|| match (&self.pre_release, &other.pre_release) {
                (None, None) => Ordering::Equal,
                (Some(_), None) => Ordering::Less,
                (None, Some(_)) => Ordering::Greater,
                (Some(a), Some(b)) => a.cmp(b),
            })
    }
}

impl PartialOrd for AppVersion {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for AppVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.pre_release {
            Some(pre) => write!(f, "{}.{}.{}-{pre}", self.major, self.minor, self.patch),
            None => write!(f, "{}.{}.{}", self.major, self.minor, self.patch),
        }
    }
}

impl FromStr for AppVersion {
    type Err = UpdateError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// Target CPU architecture for release binary selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetArch {
    X64,
    Arm64,
}

impl TargetArch {
    /// Returns the [`TargetArch`] for the current host, or `None` on unsupported architectures.
    pub const fn current() -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        {
            Some(Self::X64)
        }
        #[cfg(target_arch = "aarch64")]
        {
            Some(Self::Arm64)
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            None
        }
    }
}

/// Target operating system for release binary selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetOs {
    MacOs,
    Windows,
    Linux,
}

impl TargetOs {
    /// Returns the [`TargetOs`] for the current host platform, or `None` on unsupported OSes.
    pub const fn current() -> Option<Self> {
        #[cfg(target_os = "macos")]
        {
            Some(Self::MacOs)
        }
        #[cfg(target_os = "windows")]
        {
            Some(Self::Windows)
        }
        #[cfg(target_os = "linux")]
        {
            Some(Self::Linux)
        }
        #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
        {
            None
        }
    }

    /// Default published architecture for this OS: `arm64` for macOS, `x64` for Windows/Linux.
    pub const fn default_arch(self) -> TargetArch {
        match self {
            Self::MacOs => TargetArch::Arm64,
            Self::Windows | Self::Linux => TargetArch::X64,
        }
    }

    /// Architectures for which this OS publishes release assets.
    ///
    /// macOS only ships `arm64`; Windows and Linux ship both `x64` and `arm64`.
    pub const fn supported_architectures(self) -> &'static [TargetArch] {
        match self {
            Self::MacOs => &[TargetArch::Arm64],
            Self::Windows | Self::Linux => &[TargetArch::X64, TargetArch::Arm64],
        }
    }

    /// Returns the GitHub Release asset filename for this OS and `arch` under `tag`,
    /// or `None` when that combination is not published (macOS x64).
    pub fn expected_asset_name_for(self, tag: &str, arch: TargetArch) -> Option<String> {
        match (self, arch) {
            (Self::MacOs, TargetArch::Arm64) => Some(format!("Cue-{tag}-macos-arm64.dmg")),
            (Self::Windows, TargetArch::X64) => Some(format!("Cue-{tag}-windows-x64.zip")),
            (Self::Windows, TargetArch::Arm64) => Some(format!("Cue-{tag}-windows-arm64.zip")),
            (Self::Linux, TargetArch::X64) => Some(format!("Cue-{tag}-linux-x64.tar.gz")),
            (Self::Linux, TargetArch::Arm64) => Some(format!("Cue-{tag}-linux-arm64.tar.gz")),
            (Self::MacOs, TargetArch::X64) => None,
        }
    }

    /// Returns the expected GitHub Release asset filename for this OS's default architecture.
    ///
    /// For explicit architecture selection use [`TargetOs::expected_asset_name_for`].
    pub fn expected_asset_name(self, tag: &str) -> String {
        self.expected_asset_name_for(tag, self.default_arch())
            .expect("default architecture is always published")
    }
}

/// Subset of a GitHub Release JSON object returned by the Releases API.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitHubRelease {
    pub tag_name: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub body: Option<String>,
    #[serde(default)]
    pub html_url: String,
    #[serde(default)]
    pub draft: bool,
    #[serde(default)]
    pub prerelease: bool,
    #[serde(default)]
    pub published_at: Option<String>,
    #[serde(default)]
    pub assets: Vec<GitHubAsset>,
}

/// Subset of a GitHub Release asset JSON object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitHubAsset {
    pub name: String,
    pub browser_download_url: String,
    #[serde(default)]
    pub size: u64,
    #[serde(default)]
    pub content_type: Option<String>,
}

/// Resolved release metadata and platform-specific download URLs for an available update.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseInfo {
    pub version: AppVersion,
    pub tag_name: String,
    pub name: String,
    pub notes: String,
    pub html_url: String,
    pub published_at: Option<String>,
    pub prerelease: bool,
    pub asset_name: String,
    pub asset_download_url: String,
    pub asset_size: u64,
    pub sha256sums_download_url: Option<String>,
}

/// Result of checking GitHub Releases for a newer version of Aere Cue.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[allow(clippy::large_enum_variant)]
pub enum UpdateStatus {
    UpToDate,
    UpdateAvailable(ReleaseInfo),
}

/// Parses a standard `SHA256SUMS.txt` manifest into a map of `filename -> lowercase sha256 hex`.
///
/// Accepts standard `sha256sum` / `shasum -a 256` lines (`<64-hex>  <filename>`,
/// `<64-hex> *<filename>`, or single-space/tab separated), strips optional leading
/// `*` or `./` prefixes on filenames, tolerates a UTF-8 BOM and CRLF line endings,
/// and ignores blank lines, `#` comments, and malformed entries.
pub fn parse_sha256sums(text: &str) -> BTreeMap<String, String> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut map = BTreeMap::new();

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        let Some((digest_raw, rest)) = trimmed.split_once(|c: char| c.is_ascii_whitespace()) else {
            continue;
        };

        if digest_raw.len() != 64 || !digest_raw.bytes().all(|b| b.is_ascii_hexdigit()) {
            continue;
        }

        let rest = rest.trim_start();
        let filename = rest.strip_prefix('*').unwrap_or(rest).trim();
        let filename = filename.strip_prefix("./").unwrap_or(filename).trim();

        if filename.is_empty() || filename.contains('\0') {
            continue;
        }

        map.insert(filename.to_string(), digest_raw.to_ascii_lowercase());
    }

    map
}

/// Looks up the expected lowercase SHA-256 hex digest for `asset_name` inside a
/// `SHA256SUMS.txt` document.
pub fn lookup_sha256sum(text: &str, asset_name: &str) -> Option<String> {
    parse_sha256sums(text).remove(asset_name)
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const SHA256_INITIAL_STATE: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

fn sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for (word, chunk) in w.iter_mut().zip(block.as_chunks::<4>().0) {
        *word = u32::from_be_bytes(*chunk);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// Computes the lowercase hexadecimal SHA-256 digest of `data` (FIPS 180-4).
pub fn sha256_hex(data: &[u8]) -> String {
    use std::fmt::Write as _;

    let mut state = SHA256_INITIAL_STATE;
    let (blocks, remainder) = data.as_chunks::<64>();
    for block in blocks {
        sha256_compress(&mut state, block);
    }

    let mut tail = [0u8; 128];
    tail[..remainder.len()].copy_from_slice(remainder);
    tail[remainder.len()] = 0x80;
    let tail_len = if remainder.len() < 56 { 64 } else { 128 };
    let bit_len = (data.len() as u64).wrapping_mul(8);
    tail[tail_len - 8..tail_len].copy_from_slice(&bit_len.to_be_bytes());
    for block in tail[..tail_len].as_chunks::<64>().0 {
        sha256_compress(&mut state, block);
    }

    let mut out = String::with_capacity(64);
    for word in state {
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

fn normalize_sha256_digest(expected: &str) -> Result<String, UpdateError> {
    let trimmed = expected.trim();
    if trimmed.len() != 64 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(UpdateError::InvalidChecksum(trimmed.to_string()));
    }
    Ok(trimmed.to_ascii_lowercase())
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Verifies that `bytes` has the SHA-256 digest given by `expected_hex` (case-insensitive).
pub fn verify_sha256(bytes: &[u8], expected_hex: &str) -> Result<(), UpdateError> {
    let expected = normalize_sha256_digest(expected_hex)?;
    let actual = sha256_hex(bytes);
    if constant_time_eq(expected.as_bytes(), actual.as_bytes()) {
        Ok(())
    } else {
        Err(UpdateError::ChecksumMismatch { expected, actual })
    }
}

/// Verifies `bytes` against the digest listed for `asset_name` in a `SHA256SUMS.txt` manifest.
pub fn verify_asset_checksum(
    asset_name: &str,
    bytes: &[u8],
    manifest_text: &str,
) -> Result<(), UpdateError> {
    let sums = parse_sha256sums(manifest_text);
    let expected = sums
        .get(asset_name)
        .ok_or_else(|| UpdateError::MissingChecksum(asset_name.to_string()))?;
    verify_sha256(bytes, expected)
}

/// Extracts the `rel="next"` URL from a GitHub/HTTP `Link` header, if present.
fn parse_next_link(header: &str) -> Option<String> {
    for part in header.split(',') {
        let mut segments = part.split(';');
        let Some(url_part) = segments.next() else {
            continue;
        };
        let url_part = url_part.trim();
        let Some(url) = url_part
            .strip_prefix('<')
            .and_then(|rest| rest.strip_suffix('>'))
        else {
            continue;
        };
        let is_next = segments.any(|segment| {
            let segment = segment.trim();
            segment.eq_ignore_ascii_case("rel=\"next\"") || segment.eq_ignore_ascii_case("rel=next")
        });
        if is_next && !url.trim().is_empty() {
            return Some(url.trim().to_string());
        }
    }
    None
}

fn truncate_error_body(body: String) -> String {
    let trimmed = body.trim();
    if trimmed.len() <= MAX_ERROR_BODY_BYTES {
        return trimmed.to_string();
    }
    let mut end = MAX_ERROR_BODY_BYTES;
    while !trimmed.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…", &trimmed[..end])
}

/// Checks GitHub Releases for newer versions of Aere Cue and resolves the
/// matching OS + architecture release artifact and `SHA256SUMS.txt` URL.
#[derive(Debug, Clone)]
pub struct UpdateChecker {
    client: reqwest::Client,
    releases_url: String,
    current_version: AppVersion,
    include_prereleases: bool,
    target_os: Option<TargetOs>,
    target_arch: Option<TargetArch>,
    user_agent: String,
}

impl UpdateChecker {
    /// Creates an [`UpdateChecker`] for `current_version`.
    ///
    /// Automatically enables `include_prereleases` when `current_version` is a
    /// pre-release (such as `-alpha` or `-beta`) and targets the current host's
    /// OS and CPU architecture.
    pub fn new(current_version: AppVersion) -> Self {
        let include_prereleases = current_version.is_prerelease();
        let user_agent = format!("AereCue/{current_version}");
        let client = reqwest::Client::builder()
            .timeout(DEFAULT_HTTP_TIMEOUT)
            .connect_timeout(DEFAULT_CONNECT_TIMEOUT)
            .user_agent(user_agent.clone())
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            client,
            releases_url: DEFAULT_GITHUB_RELEASES_URL.to_string(),
            current_version,
            include_prereleases,
            target_os: TargetOs::current(),
            target_arch: TargetArch::current(),
            user_agent,
        }
    }

    /// Creates an [`UpdateChecker`] initialized with the compiled crate version.
    pub fn for_current_app() -> Self {
        Self::new(AppVersion::current())
    }

    /// Overrides the `reqwest::Client` used for HTTP requests.
    pub fn with_client(mut self, client: reqwest::Client) -> Self {
        self.client = client;
        self
    }

    /// Overrides the GitHub Releases API URL (useful for mirrors or tests).
    pub fn with_releases_url(mut self, url: impl Into<String>) -> Self {
        self.releases_url = url.into();
        self
    }

    /// Explicitly sets whether pre-release versions are eligible update targets.
    pub fn with_include_prereleases(mut self, include_prereleases: bool) -> Self {
        self.include_prereleases = include_prereleases;
        self
    }

    /// Overrides the target operating system used to match release assets.
    ///
    /// Also resets the target architecture to that OS's default (`arm64` for macOS,
    /// `x64` for Windows/Linux). Chain [`UpdateChecker::with_target_arch`] afterward to
    /// select an `arm64` Windows/Linux build explicitly.
    pub fn with_target_os(mut self, target_os: TargetOs) -> Self {
        self.target_os = Some(target_os);
        self.target_arch = Some(target_os.default_arch());
        self
    }

    /// Overrides the target CPU architecture used to match release assets.
    pub fn with_target_arch(mut self, target_arch: TargetArch) -> Self {
        self.target_arch = Some(target_arch);
        self
    }

    /// Returns the currently configured application version.
    pub fn current_version(&self) -> &AppVersion {
        &self.current_version
    }

    /// Returns whether pre-releases are included in update discovery.
    pub const fn include_prereleases(&self) -> bool {
        self.include_prereleases
    }

    /// Returns the configured target operating system, if supported.
    pub const fn target_os(&self) -> Option<TargetOs> {
        self.target_os
    }

    /// Returns the configured target CPU architecture, if supported.
    pub const fn target_arch(&self) -> Option<TargetArch> {
        self.target_arch
    }

    /// Returns the configured GitHub Releases API URL.
    pub fn releases_url(&self) -> &str {
        &self.releases_url
    }

    /// Returns the expected asset filename for `tag` on the configured OS + architecture,
    /// or `None` when no target is configured or the combination is unsupported.
    pub fn expected_asset_name(&self, tag: &str) -> Option<String> {
        let target_os = self.target_os?;
        let target_arch = self.target_arch?;
        target_os.expected_asset_name_for(tag, target_arch)
    }

    /// Parses a raw GitHub Releases API JSON payload.
    pub fn parse_releases_json(json: &str) -> Result<Vec<GitHubRelease>, UpdateError> {
        Ok(serde_json::from_str(json)?)
    }

    /// Evaluates a list of [`GitHubRelease`] entries offline and selects the
    /// highest eligible release for the configured OS and architecture.
    ///
    /// * drafts are ignored,
    /// * releases whose tag is not valid SemVer are ignored,
    /// * releases marked `prerelease` by GitHub or whose tag carries a pre-release suffix
    ///   are only considered when `include_prereleases` is enabled (automatic for
    ///   pre-release current versions; off for stable current versions), and
    /// * only releases carrying the exact asset for the target OS + architecture qualify.
    pub fn select_update(&self, releases: &[GitHubRelease]) -> Result<UpdateStatus, UpdateError> {
        let target_os = self.target_os.ok_or(UpdateError::UnsupportedPlatform)?;
        let target_arch = self.target_arch.ok_or(UpdateError::UnsupportedPlatform)?;
        if target_os
            .expected_asset_name_for("probe", target_arch)
            .is_none()
        {
            return Err(UpdateError::UnsupportedPlatform);
        }

        let mut best: Option<ReleaseInfo> = None;

        for release in releases {
            if release.draft {
                continue;
            }

            let Ok(version) = AppVersion::parse(&release.tag_name) else {
                debug!(tag = %release.tag_name, "Skipping release with non-SemVer tag");
                continue;
            };

            let is_prerelease = release.prerelease || version.is_prerelease();
            if is_prerelease && !self.include_prereleases {
                continue;
            }

            if version <= self.current_version {
                continue;
            }

            let Some(expected_asset) =
                target_os.expected_asset_name_for(&release.tag_name, target_arch)
            else {
                continue;
            };
            let Some(asset) = release
                .assets
                .iter()
                .find(|a| a.name == expected_asset && !a.browser_download_url.trim().is_empty())
            else {
                debug!(
                    tag = %release.tag_name,
                    expected_asset = %expected_asset,
                    "Skipping release without matching platform asset"
                );
                continue;
            };

            let sha256sums_download_url = release
                .assets
                .iter()
                .find(|a| {
                    a.name == SHA256SUMS_ASSET_NAME && !a.browser_download_url.trim().is_empty()
                })
                .map(|a| a.browser_download_url.clone());

            let candidate = ReleaseInfo {
                version,
                tag_name: release.tag_name.clone(),
                name: release
                    .name
                    .clone()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| release.tag_name.clone()),
                notes: release.body.clone().unwrap_or_default(),
                html_url: release.html_url.clone(),
                published_at: release.published_at.clone(),
                prerelease: is_prerelease,
                asset_name: asset.name.clone(),
                asset_download_url: asset.browser_download_url.clone(),
                asset_size: asset.size,
                sha256sums_download_url,
            };

            let should_replace = match &best {
                None => true,
                Some(current_best) => candidate.version > current_best.version,
            };
            if should_replace {
                best = Some(candidate);
            }
        }

        match best {
            Some(info) => Ok(UpdateStatus::UpdateAvailable(info)),
            None => Ok(UpdateStatus::UpToDate),
        }
    }

    /// Convenience method that parses a GitHub Releases JSON payload and evaluates it.
    pub fn check_from_json(&self, json: &str) -> Result<UpdateStatus, UpdateError> {
        let releases = Self::parse_releases_json(json)?;
        self.select_update(&releases)
    }

    fn github_headers(&self) -> HeaderMap {
        let mut headers = HeaderMap::new();
        if let Ok(ua) = HeaderValue::from_str(&self.user_agent) {
            headers.insert(USER_AGENT, ua);
        }
        headers.insert(
            ACCEPT,
            HeaderValue::from_static("application/vnd.github+json"),
        );
        headers.insert(
            GITHUB_API_VERSION_HEADER,
            HeaderValue::from_static(GITHUB_API_VERSION),
        );
        headers
    }

    fn asset_headers(&self) -> HeaderMap {
        let mut headers = HeaderMap::new();
        if let Ok(ua) = HeaderValue::from_str(&self.user_agent) {
            headers.insert(USER_AGENT, ua);
        }
        headers
    }

    fn releases_page_url(&self) -> String {
        let Ok(mut url) = reqwest::Url::parse(&self.releases_url) else {
            return self.releases_url.clone();
        };
        if !url.query_pairs().any(|(key, _)| key == "per_page") {
            url.query_pairs_mut()
                .append_pair("per_page", GITHUB_PER_PAGE);
        }
        url.to_string()
    }

    /// Fetches releases from the configured GitHub Releases API endpoint.
    ///
    /// Requests 100 releases per page and follows `Link: rel="next"` pagination (up to
    /// [`GITHUB_MAX_RELEASE_PAGES`] pages) so a stable client is not blinded to stable
    /// releases hidden behind a page full of pre-releases.
    pub async fn fetch_releases(&self) -> Result<Vec<GitHubRelease>, UpdateError> {
        let mut url = self.releases_page_url();
        let mut releases = Vec::new();

        for page in 0..GITHUB_MAX_RELEASE_PAGES {
            let response = self
                .client
                .get(&url)
                .headers(self.github_headers())
                .send()
                .await?;

            let status = response.status();
            if !status.is_success() {
                let message = response.text().await.unwrap_or_default();
                return Err(UpdateError::ApiError {
                    status: status.as_u16(),
                    message: truncate_error_body(message),
                });
            }

            let next_url = response
                .headers()
                .get(LINK)
                .and_then(|value| value.to_str().ok())
                .and_then(parse_next_link);
            let mut page_releases: Vec<GitHubRelease> = response.json().await?;
            releases.append(&mut page_releases);

            match next_url {
                Some(next) if page + 1 < GITHUB_MAX_RELEASE_PAGES => url = next,
                _ => break,
            }
        }

        Ok(releases)
    }

    /// Queries GitHub Releases and returns whether an update is available.
    pub async fn check_for_updates(&self) -> Result<UpdateStatus, UpdateError> {
        let releases = self.fetch_releases().await?;
        self.select_update(&releases)
    }

    async fn fetch_sha256sums_text(&self, url: &str) -> Result<String, UpdateError> {
        let response = self
            .client
            .get(url)
            .headers(self.github_headers())
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let message = response.text().await.unwrap_or_default();
            return Err(UpdateError::ApiError {
                status: status.as_u16(),
                message: truncate_error_body(message),
            });
        }
        if let Some(length) = response.content_length()
            && length > MAX_CHECKSUM_MANIFEST_BYTES as u64
        {
            return Err(UpdateError::AssetTooLarge {
                asset: SHA256SUMS_ASSET_NAME.to_string(),
                max: MAX_CHECKSUM_MANIFEST_BYTES,
            });
        }

        let text = response.text().await?;
        if text.len() > MAX_CHECKSUM_MANIFEST_BYTES {
            return Err(UpdateError::AssetTooLarge {
                asset: SHA256SUMS_ASSET_NAME.to_string(),
                max: MAX_CHECKSUM_MANIFEST_BYTES,
            });
        }
        Ok(text)
    }

    /// Downloads and parses a `SHA256SUMS.txt` file from the given URL.
    pub async fn fetch_sha256sums(
        &self,
        url: &str,
    ) -> Result<BTreeMap<String, String>, UpdateError> {
        let text = self.fetch_sha256sums_text(url).await?;
        Ok(parse_sha256sums(&text))
    }

    /// Downloads the raw bytes of `info`'s release asset, enforcing [`MAX_RELEASE_ASSET_BYTES`].
    pub async fn download_asset(&self, info: &ReleaseInfo) -> Result<Vec<u8>, UpdateError> {
        let response = self
            .client
            .get(&info.asset_download_url)
            .headers(self.asset_headers())
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let message = response.text().await.unwrap_or_default();
            return Err(UpdateError::ApiError {
                status: status.as_u16(),
                message: truncate_error_body(message),
            });
        }
        if let Some(length) = response.content_length()
            && length > MAX_RELEASE_ASSET_BYTES as u64
        {
            return Err(UpdateError::AssetTooLarge {
                asset: info.asset_name.clone(),
                max: MAX_RELEASE_ASSET_BYTES,
            });
        }

        let mut data = Vec::new();
        let mut stream = response.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            if data.len().saturating_add(chunk.len()) > MAX_RELEASE_ASSET_BYTES {
                return Err(UpdateError::AssetTooLarge {
                    asset: info.asset_name.clone(),
                    max: MAX_RELEASE_ASSET_BYTES,
                });
            }
            data.extend_from_slice(&chunk);
        }
        Ok(data)
    }

    /// Downloads `info`'s release asset, fetches its `SHA256SUMS.txt` manifest, and verifies
    /// the downloaded bytes match the published SHA-256 digest before returning them.
    ///
    /// The manifest is fetched first so a missing checksum aborts before downloading a large
    /// binary, and the manifest must list the exact `asset_name`.
    pub async fn download_and_verify_asset(
        &self,
        info: &ReleaseInfo,
    ) -> Result<Vec<u8>, UpdateError> {
        let manifest_url = info
            .sha256sums_download_url
            .as_deref()
            .ok_or_else(|| UpdateError::MissingChecksumManifest(info.tag_name.clone()))?;
        let manifest = self.fetch_sha256sums_text(manifest_url).await?;
        let expected = lookup_sha256sum(&manifest, &info.asset_name)
            .ok_or_else(|| UpdateError::MissingChecksum(info.asset_name.clone()))?;
        let bytes = self.download_asset(info).await?;
        verify_sha256(&bytes, &expected)?;
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::{Read as _, Write as _};
    use std::net::{SocketAddr, TcpListener};
    use std::sync::{Arc, Mutex};
    use std::thread;

    const RELEASES_FIXTURE: &str = r#"[
      {
        "tag_name": "v0.3.0-draft",
        "name": "Draft 0.3.0",
        "body": "Internal draft",
        "html_url": "https://github.com/sskarz/cue-rs/releases/tag/v0.3.0-draft",
        "draft": true,
        "prerelease": true,
        "published_at": "2026-12-27T10:00:00Z",
        "assets": [
          {
            "name": "Cue-v0.3.0-draft-macos-arm64.dmg",
            "browser_download_url": "https://github.com/sskarz/cue-rs/releases/download/v0.3.0-draft/Cue-v0.3.0-draft-macos-arm64.dmg",
            "size": 100
          }
        ]
      },
      {
        "tag_name": "v0.2.0-beta.1",
        "name": "Aere Cue 0.2.0 Beta 1",
        "body": "Beta notes",
        "html_url": "https://github.com/sskarz/cue-rs/releases/tag/v0.2.0-beta.1",
        "draft": false,
        "prerelease": true,
        "published_at": "2026-12-26T10:00:00Z",
        "assets": [
          {
            "name": "Cue-v0.2.0-beta.1-macos-arm64.dmg",
            "browser_download_url": "https://github.com/sskarz/cue-rs/releases/download/v0.2.0-beta.1/Cue-v0.2.0-beta.1-macos-arm64.dmg",
            "size": 24000000
          },
          {
            "name": "Cue-v0.2.0-beta.1-windows-x64.zip",
            "browser_download_url": "https://github.com/sskarz/cue-rs/releases/download/v0.2.0-beta.1/Cue-v0.2.0-beta.1-windows-x64.zip",
            "size": 21000000
          },
          {
            "name": "Cue-v0.2.0-beta.1-linux-x64.tar.gz",
            "browser_download_url": "https://github.com/sskarz/cue-rs/releases/download/v0.2.0-beta.1/Cue-v0.2.0-beta.1-linux-x64.tar.gz",
            "size": 19500000
          },
          {
            "name": "SHA256SUMS.txt",
            "browser_download_url": "https://github.com/sskarz/cue-rs/releases/download/v0.2.0-beta.1/SHA256SUMS.txt",
            "size": 512
          }
        ]
      },
      {
        "tag_name": "v0.1.5",
        "name": "Aere Cue 0.1.5",
        "body": "Stable release notes",
        "html_url": "https://github.com/sskarz/cue-rs/releases/tag/v0.1.5",
        "draft": false,
        "prerelease": false,
        "published_at": "2026-12-20T10:00:00Z",
        "assets": [
          {
            "name": "Cue-v0.1.5-macos-arm64.dmg",
            "browser_download_url": "https://github.com/sskarz/cue-rs/releases/download/v0.1.5/Cue-v0.1.5-macos-arm64.dmg",
            "size": 22000000
          },
          {
            "name": "Cue-v0.1.5-windows-x64.zip",
            "browser_download_url": "https://github.com/sskarz/cue-rs/releases/download/v0.1.5/Cue-v0.1.5-windows-x64.zip",
            "size": 20000000
          },
          {
            "name": "Cue-v0.1.5-linux-x64.tar.gz",
            "browser_download_url": "https://github.com/sskarz/cue-rs/releases/download/v0.1.5/Cue-v0.1.5-linux-x64.tar.gz",
            "size": 18500000
          },
          {
            "name": "SHA256SUMS.txt",
            "browser_download_url": "https://github.com/sskarz/cue-rs/releases/download/v0.1.5/SHA256SUMS.txt",
            "size": 480
          }
        ]
      },
      {
        "tag_name": "non-semver-tag",
        "name": "Ignored tag",
        "draft": false,
        "prerelease": false,
        "assets": []
      }
    ]"#;

    fn arm64_release(tag: &str, prerelease: bool) -> serde_json::Value {
        let assets: Vec<serde_json::Value> = [
            "macos-arm64.dmg",
            "windows-x64.zip",
            "windows-arm64.zip",
            "linux-x64.tar.gz",
            "linux-arm64.tar.gz",
        ]
        .into_iter()
        .map(|suffix| {
            let name = format!("Cue-{tag}-{suffix}");
            json!({
                "name": name,
                "browser_download_url": format!("https://example.test/download/{tag}/{name}"),
                "size": 1000
            })
        })
        .chain(std::iter::once(json!({
            "name": SHA256SUMS_ASSET_NAME,
            "browser_download_url": format!("https://example.test/download/{tag}/SHA256SUMS.txt"),
            "size": 256
        })))
        .collect();
        json!({
            "tag_name": tag,
            "name": format!("Aere Cue {tag}"),
            "body": "notes",
            "html_url": format!("https://example.test/tag/{tag}"),
            "draft": false,
            "prerelease": prerelease,
            "assets": assets
        })
    }

    fn selected_asset(checker: &UpdateChecker, releases: &[serde_json::Value]) -> String {
        let parsed: Vec<GitHubRelease> =
            serde_json::from_value(serde_json::Value::Array(releases.to_vec())).unwrap();
        match checker.select_update(&parsed).unwrap() {
            UpdateStatus::UpdateAvailable(info) => info.asset_name,
            UpdateStatus::UpToDate => panic!("expected an update"),
        }
    }

    #[test]
    fn parses_versions_with_and_without_v_prefix() {
        let v1 = AppVersion::parse("v0.1.0-alpha").unwrap();
        assert_eq!(v1, AppVersion::new(0, 1, 0, Some(PreRelease::Alpha(None))));
        assert!(v1.is_prerelease());
        assert_eq!(v1.to_string(), "0.1.0-alpha");

        let v2 = AppVersion::parse("V1.2.3-rc.2+build.99").unwrap();
        assert_eq!(v2, AppVersion::new(1, 2, 3, Some(PreRelease::Rc(Some(2)))));
        assert_eq!(v2.to_string(), "1.2.3-rc.2");

        let v3: AppVersion = "0.2.0".parse().unwrap();
        assert_eq!(v3, AppVersion::new(0, 2, 0, None));
        assert!(!v3.is_prerelease());
        assert_eq!(v3.to_string(), "0.2.0");

        // Build metadata is ignored for precedence and equality.
        assert_eq!(
            AppVersion::parse("1.2.3+abc").unwrap(),
            AppVersion::parse("1.2.3").unwrap()
        );
        assert_eq!(
            AppVersion::parse("1.2.3-beta.1+sha.5").unwrap(),
            AppVersion::parse("1.2.3-beta.1").unwrap()
        );
        // Case-insensitive channel parsing and hyphenated numeric suffixes.
        assert_eq!(
            AppVersion::parse("1.2.3-BETA-4").unwrap(),
            AppVersion::new(1, 2, 3, Some(PreRelease::Beta(Some(4))))
        );
        // Unknown pre-release identifiers are preserved (lowercased).
        assert_eq!(
            AppVersion::parse("1.2.3-Preview.1").unwrap(),
            AppVersion::new(1, 2, 3, Some(PreRelease::Other("preview.1".into())))
        );
    }

    #[test]
    fn rejects_invalid_versions() {
        for bad in [
            "",
            "v",
            "1.2",
            "1.2.3.4",
            "1.2.x",
            "0.1.0-",
            "0.1.0-alpha.",
            "0.1.0-beta.xyz",
            "0.1.0+",
            "-1.0.0",
            "1.2.3+",
            "1.2.3-\u{00e9}",
        ] {
            assert!(
                AppVersion::parse(bad).is_err(),
                "expected '{bad}' to fail parsing"
            );
        }
    }

    #[test]
    fn orders_semver_and_prerelease_channels_correctly() {
        let ordered = [
            "0.1.0-alpha",
            "0.1.0-alpha.1",
            "0.1.0-alpha.2",
            "0.1.0-alpha.10",
            "0.1.0-beta",
            "0.1.0-beta.1",
            "0.1.0-rc",
            "0.1.0-rc.1",
            "0.1.0",
            "0.1.1-alpha",
            "0.1.1",
            "0.2.0-alpha",
            "0.2.0",
            "1.0.0",
        ];

        let parsed: Vec<AppVersion> = ordered
            .iter()
            .map(|s| AppVersion::parse(s).unwrap())
            .collect();

        for window in parsed.windows(2) {
            assert!(
                window[0] < window[1],
                "expected {} < {}",
                window[0],
                window[1]
            );
        }
        // Numeric suffix ordering is numeric, not lexicographic.
        assert!(
            AppVersion::parse("0.1.0-alpha.9").unwrap()
                < AppVersion::parse("0.1.0-alpha.10").unwrap()
        );
    }

    #[test]
    fn auto_enables_prereleases_for_alpha_and_beta_current_versions() {
        let alpha_checker = UpdateChecker::new(AppVersion::parse("v0.1.0-alpha").unwrap());
        assert!(alpha_checker.include_prereleases());

        let beta_checker = UpdateChecker::new(AppVersion::parse("0.1.0-beta.1").unwrap());
        assert!(beta_checker.include_prereleases());

        let rc_checker = UpdateChecker::new(AppVersion::parse("0.1.0-rc.1").unwrap());
        assert!(rc_checker.include_prereleases());

        let stable_checker = UpdateChecker::new(AppVersion::parse("0.1.0").unwrap());
        assert!(!stable_checker.include_prereleases());
    }

    #[test]
    fn selects_correct_os_assets_for_macos_windows_and_linux() {
        let current = AppVersion::parse("v0.1.0-alpha").unwrap();

        let mac = UpdateChecker::new(current.clone())
            .with_target_os(TargetOs::MacOs)
            .check_from_json(RELEASES_FIXTURE)
            .unwrap();
        match mac {
            UpdateStatus::UpdateAvailable(info) => {
                assert_eq!(info.tag_name, "v0.2.0-beta.1");
                assert_eq!(info.asset_name, "Cue-v0.2.0-beta.1-macos-arm64.dmg");
                assert!(info.asset_download_url.ends_with("macos-arm64.dmg"));
                assert_eq!(
                    info.sha256sums_download_url.as_deref(),
                    Some(
                        "https://github.com/sskarz/cue-rs/releases/download/v0.2.0-beta.1/SHA256SUMS.txt"
                    )
                );
            }
            UpdateStatus::UpToDate => panic!("expected update for macOS"),
        }

        let win = UpdateChecker::new(current.clone())
            .with_target_os(TargetOs::Windows)
            .check_from_json(RELEASES_FIXTURE)
            .unwrap();
        match win {
            UpdateStatus::UpdateAvailable(info) => {
                assert_eq!(info.tag_name, "v0.2.0-beta.1");
                assert_eq!(info.asset_name, "Cue-v0.2.0-beta.1-windows-x64.zip");
                assert!(info.asset_download_url.ends_with("windows-x64.zip"));
            }
            UpdateStatus::UpToDate => panic!("expected update for Windows"),
        }

        let linux = UpdateChecker::new(current)
            .with_target_os(TargetOs::Linux)
            .check_from_json(RELEASES_FIXTURE)
            .unwrap();
        match linux {
            UpdateStatus::UpdateAvailable(info) => {
                assert_eq!(info.tag_name, "v0.2.0-beta.1");
                assert_eq!(info.asset_name, "Cue-v0.2.0-beta.1-linux-x64.tar.gz");
                assert!(info.asset_download_url.ends_with("linux-x64.tar.gz"));
            }
            UpdateStatus::UpToDate => panic!("expected update for Linux"),
        }
    }

    #[test]
    fn matches_architecture_specific_assets_for_every_supported_target() {
        let releases = vec![arm64_release("v0.2.0", false)];
        let current = AppVersion::parse("0.1.0").unwrap();
        let base = || UpdateChecker::new(current.clone());

        // macOS: arm64 only.
        assert_eq!(
            selected_asset(&base().with_target_os(TargetOs::MacOs), &releases),
            "Cue-v0.2.0-macos-arm64.dmg"
        );
        assert_eq!(
            selected_asset(
                &base()
                    .with_target_os(TargetOs::MacOs)
                    .with_target_arch(TargetArch::Arm64),
                &releases
            ),
            "Cue-v0.2.0-macos-arm64.dmg"
        );
        let mac_x64 = base()
            .with_target_os(TargetOs::MacOs)
            .with_target_arch(TargetArch::X64);
        assert!(matches!(
            mac_x64.select_update(
                &serde_json::from_value::<Vec<GitHubRelease>>(serde_json::Value::Array(
                    releases.clone()
                ))
                .unwrap()
            ),
            Err(UpdateError::UnsupportedPlatform)
        ));

        // Windows: x64 default, arm64 explicit.
        assert_eq!(
            selected_asset(&base().with_target_os(TargetOs::Windows), &releases),
            "Cue-v0.2.0-windows-x64.zip"
        );
        assert_eq!(
            selected_asset(
                &base()
                    .with_target_os(TargetOs::Windows)
                    .with_target_arch(TargetArch::Arm64),
                &releases
            ),
            "Cue-v0.2.0-windows-arm64.zip"
        );

        // Linux: x64 default, arm64 explicit.
        assert_eq!(
            selected_asset(&base().with_target_os(TargetOs::Linux), &releases),
            "Cue-v0.2.0-linux-x64.tar.gz"
        );
        assert_eq!(
            selected_asset(
                &base()
                    .with_target_os(TargetOs::Linux)
                    .with_target_arch(TargetArch::Arm64),
                &releases
            ),
            "Cue-v0.2.0-linux-arm64.tar.gz"
        );

        // Every supported (os, arch) pair maps to its own asset name; macOS x64 is not published.
        for os in [TargetOs::MacOs, TargetOs::Windows, TargetOs::Linux] {
            for arch in [TargetArch::X64, TargetArch::Arm64] {
                let expected = os.expected_asset_name_for("v9.9.9", arch);
                if os == TargetOs::MacOs && arch == TargetArch::X64 {
                    assert_eq!(expected, None);
                } else {
                    let name = expected.unwrap();
                    assert!(name.starts_with("Cue-v9.9.9-"));
                    assert!(os.supported_architectures().contains(&arch));
                }
            }
        }
        assert_eq!(
            TargetOs::Windows.expected_asset_name("v0.2.0"),
            "Cue-v0.2.0-windows-x64.zip"
        );
        assert_eq!(
            TargetOs::MacOs.expected_asset_name("v0.2.0"),
            "Cue-v0.2.0-macos-arm64.dmg"
        );
        assert_eq!(TargetOs::MacOs.default_arch(), TargetArch::Arm64);
        assert_eq!(TargetOs::Windows.default_arch(), TargetArch::X64);
        assert_eq!(TargetOs::Linux.default_arch(), TargetArch::X64);
    }

    #[test]
    fn new_targets_host_os_and_arch_then_overrides_apply() {
        if let (Some(os), Some(arch)) = (TargetOs::current(), TargetArch::current()) {
            let checker = UpdateChecker::new(AppVersion::parse("0.1.0").unwrap());
            assert_eq!(checker.target_os(), Some(os));
            assert_eq!(checker.target_arch(), Some(arch));
            assert_eq!(
                checker.expected_asset_name("v0.2.0"),
                os.expected_asset_name_for("v0.2.0", arch)
            );
        }

        let checker = UpdateChecker::new(AppVersion::parse("0.1.0").unwrap())
            .with_target_os(TargetOs::Linux)
            .with_target_arch(TargetArch::Arm64);
        assert_eq!(checker.target_os(), Some(TargetOs::Linux));
        assert_eq!(checker.target_arch(), Some(TargetArch::Arm64));
        assert_eq!(
            checker.expected_asset_name("v0.2.0").as_deref(),
            Some("Cue-v0.2.0-linux-arm64.tar.gz")
        );
    }

    #[test]
    fn filters_prereleases_when_running_stable_version() {
        let stable_checker =
            UpdateChecker::new(AppVersion::parse("0.1.0").unwrap()).with_target_os(TargetOs::MacOs);

        let status = stable_checker.check_from_json(RELEASES_FIXTURE).unwrap();
        match status {
            UpdateStatus::UpdateAvailable(info) => {
                assert_eq!(info.tag_name, "v0.1.5");
                assert_eq!(info.version, AppVersion::new(0, 1, 5, None));
                assert!(!info.prerelease);
            }
            UpdateStatus::UpToDate => panic!("expected stable 0.1.5 update"),
        }

        let opted_in = stable_checker
            .with_include_prereleases(true)
            .check_from_json(RELEASES_FIXTURE)
            .unwrap();
        match opted_in {
            UpdateStatus::UpdateAvailable(info) => {
                assert_eq!(info.tag_name, "v0.2.0-beta.1");
                assert!(info.prerelease);
            }
            UpdateStatus::UpToDate => panic!("expected prerelease 0.2.0-beta.1 when opted in"),
        }
    }

    #[test]
    fn prerelease_channel_rules_handle_flags_and_stable_upgrades() {
        let current_stable = AppVersion::parse("0.1.0").unwrap();
        let current_alpha = AppVersion::parse("0.1.0-alpha.1").unwrap();

        // Stable clients never receive pre-release-tagged versions, even if GitHub's
        // prerelease flag is false (the tag suffix is authoritative).
        let releases = vec![arm64_release("v0.2.0-alpha.1", false)];
        let parsed: Vec<GitHubRelease> =
            serde_json::from_value(serde_json::Value::Array(releases)).unwrap();
        let stable = UpdateChecker::new(current_stable.clone()).with_target_os(TargetOs::Linux);
        assert_eq!(
            stable.select_update(&parsed).unwrap(),
            UpdateStatus::UpToDate
        );

        // A stable tag flagged as GitHub prerelease is likewise hidden from stable clients
        // but visible (and marked prerelease) to opted-in clients.
        let flagged = vec![arm64_release("v0.2.0", true)];
        let flagged_parsed: Vec<GitHubRelease> =
            serde_json::from_value(serde_json::Value::Array(flagged)).unwrap();
        assert_eq!(
            stable.select_update(&flagged_parsed).unwrap(),
            UpdateStatus::UpToDate
        );
        match UpdateChecker::new(current_alpha.clone())
            .with_target_os(TargetOs::Linux)
            .select_update(&flagged_parsed)
            .unwrap()
        {
            UpdateStatus::UpdateAvailable(info) => {
                assert!(info.prerelease);
                assert_eq!(info.tag_name, "v0.2.0");
            }
            UpdateStatus::UpToDate => panic!("expected prerelease-channel update"),
        }

        // When a stable release and a newer pre-release coexist, the stable channel picks
        // the stable release; an opted-in prerelease client may take the newer pre-release.
        let mixed = vec![
            arm64_release("v0.3.0-beta.1", true),
            arm64_release("v0.2.0", false),
        ];
        let mixed_parsed: Vec<GitHubRelease> =
            serde_json::from_value(serde_json::Value::Array(mixed)).unwrap();
        match stable.select_update(&mixed_parsed).unwrap() {
            UpdateStatus::UpdateAvailable(info) => {
                assert_eq!(info.tag_name, "v0.2.0");
                assert!(!info.prerelease);
            }
            UpdateStatus::UpToDate => panic!("expected stable 0.2.0"),
        }
        match UpdateChecker::new(current_alpha.clone())
            .with_target_os(TargetOs::Linux)
            .select_update(&mixed_parsed)
            .unwrap()
        {
            UpdateStatus::UpdateAvailable(info) => {
                assert_eq!(info.tag_name, "v0.3.0-beta.1");
                assert!(info.prerelease);
            }
            UpdateStatus::UpToDate => panic!("expected 0.3.0-beta.1"),
        }

        // A pre-release current version upgrades to the corresponding stable release when
        // available; a stable current version never downgrades to an older/newer pre-release.
        let rc_to_stable = vec![arm64_release("v0.2.0", false)];
        let rc_to_stable: Vec<GitHubRelease> =
            serde_json::from_value(serde_json::Value::Array(rc_to_stable)).unwrap();
        match UpdateChecker::new(AppVersion::parse("0.2.0-rc.1").unwrap())
            .with_target_os(TargetOs::Linux)
            .with_include_prereleases(false)
            .select_update(&rc_to_stable)
            .unwrap()
        {
            UpdateStatus::UpdateAvailable(info) => {
                assert_eq!(info.version, AppVersion::parse("0.2.0").unwrap());
                assert!(!info.prerelease);
            }
            UpdateStatus::UpToDate => panic!("expected 0.2.0 stable"),
        }
        let stable_latest = AppVersion::parse("0.2.0").unwrap();
        let newer_prerelease = vec![arm64_release("v0.3.0-alpha.1", true)];
        let newer_prerelease: Vec<GitHubRelease> =
            serde_json::from_value(serde_json::Value::Array(newer_prerelease)).unwrap();
        assert_eq!(
            UpdateChecker::new(stable_latest)
                .with_target_os(TargetOs::Linux)
                .select_update(&newer_prerelease)
                .unwrap(),
            UpdateStatus::UpToDate
        );
    }

    #[test]
    fn returns_up_to_date_when_on_latest_version() {
        let checker = UpdateChecker::new(AppVersion::parse("v0.2.0-beta.1").unwrap())
            .with_target_os(TargetOs::Linux);
        assert_eq!(
            checker.check_from_json(RELEASES_FIXTURE).unwrap(),
            UpdateStatus::UpToDate
        );

        let stable_latest = UpdateChecker::new(AppVersion::parse("0.1.5").unwrap())
            .with_target_os(TargetOs::Windows);
        assert_eq!(
            stable_latest.check_from_json(RELEASES_FIXTURE).unwrap(),
            UpdateStatus::UpToDate
        );
    }

    #[test]
    fn skips_releases_missing_asset_for_target_os() {
        let json = r#"[
          {
            "tag_name": "v0.5.0",
            "draft": false,
            "prerelease": false,
            "assets": [
              {
                "name": "Cue-v0.5.0-macos-arm64.dmg",
                "browser_download_url": "https://example.com/macos.dmg",
                "size": 123
              }
            ]
          },
          {
            "tag_name": "v0.4.0",
            "draft": false,
            "prerelease": false,
            "assets": [
              {
                "name": "Cue-v0.4.0-windows-x64.zip",
                "browser_download_url": "https://example.com/windows.zip",
                "size": 456
              }
            ]
          }
        ]"#;

        let win = UpdateChecker::new(AppVersion::parse("0.1.0").unwrap())
            .with_target_os(TargetOs::Windows)
            .check_from_json(json)
            .unwrap();
        match win {
            UpdateStatus::UpdateAvailable(info) => {
                assert_eq!(info.tag_name, "v0.4.0");
                assert_eq!(info.asset_name, "Cue-v0.4.0-windows-x64.zip");
                assert_eq!(info.sha256sums_download_url, None);
            }
            UpdateStatus::UpToDate => panic!("expected fallback to v0.4.0 for Windows"),
        }

        // arm64 Windows does not fall back to the x64 zip.
        let win_arm = UpdateChecker::new(AppVersion::parse("0.1.0").unwrap())
            .with_target_os(TargetOs::Windows)
            .with_target_arch(TargetArch::Arm64)
            .check_from_json(json)
            .unwrap();
        assert_eq!(win_arm, UpdateStatus::UpToDate);
    }

    #[test]
    fn skips_assets_with_empty_download_url() {
        let releases = vec![json!({
            "tag_name": "v0.2.0",
            "draft": false,
            "prerelease": false,
            "assets": [{
                "name": "Cue-v0.2.0-linux-x64.tar.gz",
                "browser_download_url": "   ",
                "size": 1
            }]
        })];
        let parsed: Vec<GitHubRelease> =
            serde_json::from_value(serde_json::Value::Array(releases)).unwrap();
        let checker =
            UpdateChecker::new(AppVersion::parse("0.1.0").unwrap()).with_target_os(TargetOs::Linux);
        assert_eq!(
            checker.select_update(&parsed).unwrap(),
            UpdateStatus::UpToDate
        );
    }

    #[test]
    fn parses_sha256sums_manifest_formats() {
        let mac_hash = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90";
        let win_hash = "ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789";
        let linux_hash = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";

        let manifest = format!(
            "\
\u{feff}# Release checksums\r
{mac_hash}  Cue-v0.2.0-macos-arm64.dmg\r
{win_hash} *Cue-v0.2.0-windows-x64.zip\r
{linux_hash}  ./Cue-v0.2.0-linux-x64.tar.gz\r
{linux_hash}\tCue-v0.2.0-linux-arm64.tar.gz\r
{mac_hash}\t*./Cue-v0.2.0-windows-arm64.zip\r
{mac_hash}  * Cue-v0.2.0-spaced.zip\r
\r
not-a-valid-hash  ignored.bin
zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz  badhex.bin
{mac_hash}
"
        );

        let sums = parse_sha256sums(&manifest);
        assert_eq!(sums.len(), 6);
        assert_eq!(
            sums.get("Cue-v0.2.0-macos-arm64.dmg").map(String::as_str),
            Some(mac_hash)
        );
        assert_eq!(
            sums.get("Cue-v0.2.0-windows-x64.zip").map(String::as_str),
            Some(win_hash.to_ascii_lowercase().as_str())
        );
        assert_eq!(
            sums.get("Cue-v0.2.0-linux-x64.tar.gz").map(String::as_str),
            Some(linux_hash)
        );
        assert_eq!(
            sums.get("Cue-v0.2.0-linux-arm64.tar.gz")
                .map(String::as_str),
            Some(linux_hash)
        );
        assert_eq!(
            sums.get("Cue-v0.2.0-windows-arm64.zip").map(String::as_str),
            Some(mac_hash)
        );
        assert_eq!(
            sums.get("Cue-v0.2.0-spaced.zip").map(String::as_str),
            Some(mac_hash)
        );
        assert!(!sums.contains_key("ignored.bin"));
        assert!(!sums.contains_key("badhex.bin"));
        assert_eq!(
            lookup_sha256sum(&manifest, "Cue-v0.2.0-macos-arm64.dmg").as_deref(),
            Some(mac_hash)
        );
        assert_eq!(lookup_sha256sum(&manifest, "missing.dmg"), None);
    }

    #[test]
    fn current_crate_version_parses_cleanly() {
        let current = AppVersion::current();
        assert_eq!(current.to_string(), env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn sha256_matches_fips_180_4_test_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            sha256_hex(b"The quick brown fox jumps over the lazy dog"),
            "d7a8fbb307d7809469ca9abcb0082e4f8d5651e46d3cdb762d02d0bf37c9e592"
        );
        // Padding boundary cases: 55, 56, 63, and 64 byte messages.
        assert_eq!(
            sha256_hex(&[b'a'; 55]),
            "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"
        );
        assert_eq!(
            sha256_hex(&[b'a'; 56]),
            "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a"
        );
        assert_eq!(
            sha256_hex(&[b'a'; 63]),
            "7d3e74a05d7db15bce4ad9ec0658ea98e3f06eeecf16b4c6fff2da457ddc2f34"
        );
        assert_eq!(
            sha256_hex(&[b'a'; 64]),
            "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"
        );
        // One million 'a' characters (multi-block streaming path).
        assert_eq!(
            sha256_hex(&vec![b'a'; 1_000_000]),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn verify_sha256_and_asset_checksum_paths() {
        let data = b"release binary bytes";
        let digest = sha256_hex(data);

        assert!(verify_sha256(data, &digest).is_ok());
        assert!(verify_sha256(data, &digest.to_ascii_uppercase()).is_ok());
        assert!(verify_sha256(data, &format!("  {digest}\n")).is_ok());

        let wrong = sha256_hex(b"different bytes");
        let err = verify_sha256(data, &wrong).unwrap_err();
        assert!(matches!(
            err,
            UpdateError::ChecksumMismatch { expected, actual }
                if expected == wrong && actual == digest
        ));

        for bad in ["", "abc", &"z".repeat(64), &"a".repeat(63)] {
            assert!(matches!(
                verify_sha256(data, bad),
                Err(UpdateError::InvalidChecksum(_))
            ));
        }

        let manifest = format!("{digest}  Cue-v0.2.0-macos-arm64.dmg\n");
        assert!(verify_asset_checksum("Cue-v0.2.0-macos-arm64.dmg", data, &manifest).is_ok());
        let err = verify_asset_checksum("Cue-v0.2.0-windows-x64.zip", data, &manifest).unwrap_err();
        assert!(
            matches!(err, UpdateError::MissingChecksum(name) if name == "Cue-v0.2.0-windows-x64.zip")
        );
        let err = verify_asset_checksum("Cue-v0.2.0-macos-arm64.dmg", b"tampered", &manifest)
            .unwrap_err();
        assert!(matches!(err, UpdateError::ChecksumMismatch { .. }));
    }

    #[test]
    fn parses_link_header_next_relations() {
        assert_eq!(
            parse_next_link(
                r#"<https://api.github.com/repositories/1/releases?per_page=100&page=2>; rel="next", <https://api.github.com/repositories/1/releases?per_page=100&page=5>; rel="last""#
            )
            .as_deref(),
            Some("https://api.github.com/repositories/1/releases?per_page=100&page=2")
        );
        assert_eq!(
            parse_next_link(r#"<https://example.test/page/3>; rel=next"#).as_deref(),
            Some("https://example.test/page/3")
        );
        assert_eq!(
            parse_next_link(
                r#"<https://example.test/page/1>; rel="prev", <https://example.test/page/1>; rel="first""#
            ),
            None
        );
        assert_eq!(parse_next_link("not a link header"), None);
    }

    struct FakeResponse {
        status: u16,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
        declared_len: Option<u64>,
    }

    impl FakeResponse {
        fn new(status: u16, body: impl AsRef<[u8]>) -> Self {
            Self {
                status,
                headers: Vec::new(),
                body: body.as_ref().to_vec(),
                declared_len: None,
            }
        }

        fn json(value: &serde_json::Value) -> Self {
            Self::new(200, serde_json::to_vec(value).unwrap())
                .with_header("Content-Type", "application/json")
        }

        fn text(body: &str) -> Self {
            Self::new(200, body)
        }

        fn with_header(mut self, name: &str, value: impl Into<String>) -> Self {
            self.headers.push((name.to_string(), value.into()));
            self
        }

        fn with_declared_len(mut self, len: u64) -> Self {
            self.declared_len = Some(len);
            self
        }
    }

    struct FakeHttpServer {
        addr: SocketAddr,
        requests: Arc<Mutex<Vec<String>>>,
    }

    impl FakeHttpServer {
        fn start<F: FnOnce(SocketAddr) -> Vec<FakeResponse>>(build: F) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let responses = build(addr);
            let requests = Arc::new(Mutex::new(Vec::new()));
            let requests_thread = Arc::clone(&requests);
            thread::spawn(move || {
                for response in responses {
                    let Ok((mut stream, _)) = listener.accept() else {
                        break;
                    };
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 1024];
                    loop {
                        match stream.read(&mut chunk) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => {
                                buf.extend_from_slice(&chunk[..n]);
                                if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                                    break;
                                }
                            }
                        }
                    }
                    let line = buf
                        .split(|&b| b == b'\r' || b == b'\n')
                        .next()
                        .unwrap_or(&[]);
                    requests_thread
                        .lock()
                        .unwrap()
                        .push(String::from_utf8_lossy(line).to_string());

                    let reason = match response.status {
                        200 => "OK",
                        403 => "Forbidden",
                        404 => "Not Found",
                        500 => "Internal Server Error",
                        _ => "Status",
                    };
                    let mut head = format!("HTTP/1.1 {} {reason}\r\n", response.status);
                    for (name, value) in &response.headers {
                        head.push_str(&format!("{name}: {value}\r\n"));
                    }
                    let declared = response.declared_len.unwrap_or(response.body.len() as u64);
                    head.push_str(&format!(
                        "Content-Length: {declared}\r\nConnection: close\r\n\r\n"
                    ));
                    let _ = stream.write_all(head.as_bytes());
                    let _ = stream.write_all(&response.body);
                    let _ = stream.flush();
                }
            });
            Self { addr, requests }
        }

        fn url(&self, path: &str) -> String {
            format!("http://{}{path}", self.addr)
        }

        fn request_lines(&self) -> Vec<String> {
            self.requests.lock().unwrap().clone()
        }
    }

    fn local_client() -> reqwest::Client {
        reqwest::Client::builder().no_proxy().build().unwrap()
    }

    fn release_info(server: &FakeHttpServer, tag: &str, asset_name: &str) -> ReleaseInfo {
        ReleaseInfo {
            version: AppVersion::parse(tag).unwrap(),
            tag_name: tag.to_string(),
            name: format!("Aere Cue {tag}"),
            notes: String::new(),
            html_url: format!("https://example.test/tag/{tag}"),
            published_at: None,
            prerelease: false,
            asset_name: asset_name.to_string(),
            asset_download_url: server.url(&format!("/download/{tag}/{asset_name}")),
            asset_size: 0,
            sha256sums_download_url: Some(server.url(&format!("/download/{tag}/SHA256SUMS.txt"))),
        }
    }

    #[tokio::test]
    async fn fetch_releases_follows_link_pagination_and_requests_max_page_size() {
        let server = FakeHttpServer::start(|addr| {
            let link = format!(
                "<http://{addr}/releases?page=2>; rel=\"next\", <http://{addr}/releases?page=2>; rel=\"last\""
            );
            vec![
                FakeResponse::json(&json!([
                    {"tag_name": "v0.1.5", "draft": false, "prerelease": false, "assets": []}
                ]))
                .with_header("Link", link),
                FakeResponse::json(&json!([
                    {"tag_name": "v0.1.0", "draft": false, "prerelease": false, "assets": []}
                ])),
            ]
        });

        let checker = UpdateChecker::new(AppVersion::parse("0.1.0").unwrap())
            .with_client(local_client())
            .with_releases_url(server.url("/releases"))
            .with_target_os(TargetOs::Linux);
        let releases = checker.fetch_releases().await.unwrap();
        assert_eq!(releases.len(), 2);
        assert_eq!(releases[0].tag_name, "v0.1.5");
        assert_eq!(releases[1].tag_name, "v0.1.0");

        let requests = server.request_lines();
        assert_eq!(requests.len(), 2);
        assert!(
            requests[0].starts_with("GET /releases?per_page=100 "),
            "unexpected first request: {}",
            requests[0]
        );
        assert!(
            requests[1].starts_with("GET /releases?page=2 "),
            "unexpected second request: {}",
            requests[1]
        );
    }

    #[tokio::test]
    async fn fetch_releases_preserves_explicit_per_page_and_stops_without_next_link() {
        let server = FakeHttpServer::start(|_| {
            vec![FakeResponse::json(&json!([
                {"tag_name": "v0.1.5", "draft": false, "prerelease": false, "assets": []}
            ]))]
        });
        let checker = UpdateChecker::new(AppVersion::parse("0.1.0").unwrap())
            .with_client(local_client())
            .with_releases_url(server.url("/releases?per_page=30"));
        let releases = checker.fetch_releases().await.unwrap();
        assert_eq!(releases.len(), 1);
        let requests = server.request_lines();
        assert_eq!(requests.len(), 1);
        assert!(
            requests[0].starts_with("GET /releases?per_page=30 "),
            "unexpected request: {}",
            requests[0]
        );
    }

    #[tokio::test]
    async fn fetch_releases_surfaces_github_api_errors_with_truncated_body() {
        let long_body = "x".repeat(MAX_ERROR_BODY_BYTES + 100);
        let server = FakeHttpServer::start(|_| vec![FakeResponse::new(403, long_body)]);
        let checker = UpdateChecker::new(AppVersion::parse("0.1.0").unwrap())
            .with_client(local_client())
            .with_releases_url(server.url("/releases"));
        let err = checker.fetch_releases().await.unwrap_err();
        match err {
            UpdateError::ApiError { status, message } => {
                assert_eq!(status, 403);
                assert_eq!(message.chars().count(), MAX_ERROR_BODY_BYTES + 1);
                assert!(message.ends_with('…'));
            }
            other => panic!("expected ApiError, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn fetch_sha256sums_downloads_and_parses_manifest() {
        let digest = "a".repeat(64);
        let manifest = format!("{digest}  Cue-v0.2.0-linux-arm64.tar.gz\n");
        let server = FakeHttpServer::start(|_| vec![FakeResponse::text(&manifest)]);
        let checker = UpdateChecker::new(AppVersion::parse("0.1.0").unwrap())
            .with_client(local_client())
            .with_target_os(TargetOs::Linux);
        let sums = checker
            .fetch_sha256sums(&server.url("/download/SHA256SUMS.txt"))
            .await
            .unwrap();
        assert_eq!(
            sums.get("Cue-v0.2.0-linux-arm64.tar.gz")
                .map(String::as_str),
            Some(digest.as_str())
        );
    }

    #[tokio::test]
    async fn download_and_verify_asset_accepts_matching_sha256() {
        let asset_bytes = b"fake dmg payload with some bytes".to_vec();
        let digest = sha256_hex(&asset_bytes);
        let manifest = format!("{digest}  Cue-v0.2.0-macos-arm64.dmg\n");
        let server = FakeHttpServer::start(|_| {
            vec![
                FakeResponse::text(&manifest),
                FakeResponse::new(200, asset_bytes.clone()),
            ]
        });
        let checker = UpdateChecker::new(AppVersion::parse("0.1.0").unwrap())
            .with_client(local_client())
            .with_target_os(TargetOs::MacOs);
        let info = release_info(&server, "v0.2.0", "Cue-v0.2.0-macos-arm64.dmg");
        let downloaded = checker.download_and_verify_asset(&info).await.unwrap();
        assert_eq!(downloaded, asset_bytes);

        let requests = server.request_lines();
        assert_eq!(requests.len(), 2);
        assert!(requests[0].contains("SHA256SUMS.txt"));
        assert!(requests[1].contains("Cue-v0.2.0-macos-arm64.dmg"));
    }

    #[tokio::test]
    async fn download_and_verify_asset_rejects_tampered_download() {
        let expected_bytes = b"authentic payload".to_vec();
        let tampered_bytes = b"tampered payload!".to_vec();
        let digest = sha256_hex(&expected_bytes);
        let manifest = format!("{digest}  Cue-v0.2.0-macos-arm64.dmg\n");
        let server = FakeHttpServer::start(|_| {
            vec![
                FakeResponse::text(&manifest),
                FakeResponse::new(200, tampered_bytes.clone()),
            ]
        });
        let checker = UpdateChecker::new(AppVersion::parse("0.1.0").unwrap())
            .with_client(local_client())
            .with_target_os(TargetOs::MacOs);
        let info = release_info(&server, "v0.2.0", "Cue-v0.2.0-macos-arm64.dmg");
        let err = checker.download_and_verify_asset(&info).await.unwrap_err();
        match err {
            UpdateError::ChecksumMismatch { expected, actual } => {
                assert_eq!(expected, digest);
                assert_eq!(actual, sha256_hex(&tampered_bytes));
            }
            other => panic!("expected ChecksumMismatch, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn download_and_verify_asset_aborts_when_manifest_lacks_asset_or_is_missing() {
        let manifest = format!("{}  some-other-file.bin\n", "b".repeat(64));
        let server = FakeHttpServer::start(|_| vec![FakeResponse::text(&manifest)]);
        let checker = UpdateChecker::new(AppVersion::parse("0.1.0").unwrap())
            .with_client(local_client())
            .with_target_os(TargetOs::MacOs);

        let info = release_info(&server, "v0.2.0", "Cue-v0.2.0-macos-arm64.dmg");
        let err = checker.download_and_verify_asset(&info).await.unwrap_err();
        assert!(matches!(
            err,
            UpdateError::MissingChecksum(name) if name == "Cue-v0.2.0-macos-arm64.dmg"
        ));
        // Only the manifest was requested; the asset download was skipped.
        assert_eq!(server.request_lines().len(), 1);

        let mut info_without_manifest = info;
        info_without_manifest.sha256sums_download_url = None;
        let err = checker
            .download_and_verify_asset(&info_without_manifest)
            .await
            .unwrap_err();
        assert!(matches!(err, UpdateError::MissingChecksumManifest(tag) if tag == "v0.2.0"));
    }

    #[tokio::test]
    async fn download_asset_rejects_oversized_content_length() {
        let server = FakeHttpServer::start(|_| {
            vec![
                FakeResponse::new(200, Vec::<u8>::new())
                    .with_declared_len(MAX_RELEASE_ASSET_BYTES as u64 + 1),
            ]
        });
        let checker = UpdateChecker::new(AppVersion::parse("0.1.0").unwrap())
            .with_client(local_client())
            .with_target_os(TargetOs::Linux);
        let info = release_info(&server, "v0.2.0", "Cue-v0.2.0-linux-x64.tar.gz");
        let err = checker.download_asset(&info).await.unwrap_err();
        assert!(matches!(
            err,
            UpdateError::AssetTooLarge { asset, max }
                if asset == "Cue-v0.2.0-linux-x64.tar.gz" && max == MAX_RELEASE_ASSET_BYTES
        ));
    }

    #[tokio::test]
    async fn download_asset_surfaces_http_errors() {
        let server = FakeHttpServer::start(|_| vec![FakeResponse::new(404, "missing asset")]);
        let checker = UpdateChecker::new(AppVersion::parse("0.1.0").unwrap())
            .with_client(local_client())
            .with_target_os(TargetOs::Linux);
        let info = release_info(&server, "v0.2.0", "Cue-v0.2.0-linux-x64.tar.gz");
        let err = checker.download_asset(&info).await.unwrap_err();
        assert!(matches!(
            err,
            UpdateError::ApiError { status: 404, message } if message == "missing asset"
        ));
    }
}
