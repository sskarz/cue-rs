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
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::str::FromStr;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use futures::StreamExt;
use reqwest::header::{ACCEPT, HeaderMap, HeaderValue, LINK, USER_AGENT};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::AsyncWriteExt as _;
use tracing::debug;

/// Default GitHub Releases API endpoint for Aere Cue.
pub const DEFAULT_GITHUB_RELEASES_URL: &str = "https://api.github.com/repos/sskarz/cue-rs/releases";

/// Canonical checksum manifest filename attached to GitHub Releases.
pub const SHA256SUMS_ASSET_NAME: &str = "SHA256SUMS.txt";

/// Upper bound on a downloaded release asset (512 MiB).
pub const MAX_RELEASE_ASSET_BYTES: usize = 512 * 1024 * 1024;

/// Upper bound on a downloaded `SHA256SUMS.txt` manifest (1 MiB).
pub const MAX_CHECKSUM_MANIFEST_BYTES: usize = 1024 * 1024;

/// Upper bound on total uncompressed bytes allowed when extracting an update archive (1 GiB).
pub const MAX_EXTRACTED_ARCHIVE_BYTES: u64 = 1024 * 1024 * 1024;

/// Upper bound on the number of entries allowed inside an update archive.
pub const MAX_ARCHIVE_ENTRIES: usize = 4096;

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
    #[error("update URL must use HTTPS: '{0}'")]
    InsecureUrl(String),
    #[error("update staged file '{0}' is missing")]
    StagedFileMissing(String),
    #[error("{0}")]
    DevelopmentBuild(String),
    #[error("update installer step '{step}' failed: {detail}")]
    InstallerStep { step: String, detail: String },
    #[error("could not determine where to install the update")]
    InstallLocationUnknown,
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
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

/// Incremental SHA-256 hasher (FIPS 180-4), used to hash streamed downloads in one pass.
#[derive(Debug, Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffer_len: usize,
    total_len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    /// Creates a new hasher initialized to the FIPS 180-4 IV.
    pub const fn new() -> Self {
        Self {
            state: SHA256_INITIAL_STATE,
            buffer: [0u8; 64],
            buffer_len: 0,
            total_len: 0,
        }
    }

    /// Feeds `data` into the hash.
    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);

        if self.buffer_len > 0 {
            let needed = 64 - self.buffer_len;
            let take = needed.min(data.len());
            self.buffer[self.buffer_len..self.buffer_len + take].copy_from_slice(&data[..take]);
            self.buffer_len += take;
            data = &data[take..];
            if self.buffer_len == 64 {
                let block = self.buffer;
                sha256_compress(&mut self.state, &block);
                self.buffer_len = 0;
            }
        }

        let (blocks, remainder) = data.as_chunks::<64>();
        for block in blocks {
            sha256_compress(&mut self.state, block);
        }
        if !remainder.is_empty() {
            self.buffer[..remainder.len()].copy_from_slice(remainder);
            self.buffer_len = remainder.len();
        }
    }

    /// Pads the message and returns the lowercase hexadecimal digest.
    pub fn finalize_hex(mut self) -> String {
        use std::fmt::Write as _;

        let bit_len = self.total_len.wrapping_mul(8);
        let mut tail = [0u8; 128];
        tail[..self.buffer_len].copy_from_slice(&self.buffer[..self.buffer_len]);
        tail[self.buffer_len] = 0x80;
        let tail_len = if self.buffer_len < 56 { 64 } else { 128 };
        tail[tail_len - 8..tail_len].copy_from_slice(&bit_len.to_be_bytes());
        for block in tail[..tail_len].as_chunks::<64>().0 {
            sha256_compress(&mut self.state, block);
        }

        let mut out = String::with_capacity(64);
        for word in self.state {
            let _ = write!(&mut out, "{word:08x}");
        }
        out
    }
}

/// Computes the lowercase hexadecimal SHA-256 digest of `data` (FIPS 180-4).
pub fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize_hex()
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

/// Byte progress of a streamed release-asset download.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DownloadProgress {
    /// Bytes written so far.
    pub received: u64,
    /// Total size from `Content-Length` (or the GitHub asset metadata), if known.
    pub total: Option<u64>,
}

impl DownloadProgress {
    /// Completion in `0.0..=1.0`, or `None` while the total size is unknown.
    pub fn fraction(&self) -> Option<f32> {
        let total = self.total.filter(|total| *total > 0)?;
        Some(((self.received as f64 / total as f64).clamp(0.0, 1.0)) as f32)
    }
}

/// A release asset that was streamed to disk and matched `SHA256SUMS.txt`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedDownload {
    /// Where the verified archive was written.
    pub path: PathBuf,
    /// Number of bytes written.
    pub bytes: u64,
    /// Lowercase hex SHA-256 digest that matched the manifest.
    pub sha256: String,
}

fn is_loopback_host(url: &reqwest::Url) -> bool {
    match url.host() {
        Some(url::Host::Domain(host)) => host.eq_ignore_ascii_case("localhost"),
        Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
        Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
        None => false,
    }
}

fn is_allowed_update_url(url: &reqwest::Url, allow_insecure_loopback: bool) -> bool {
    if url.scheme().eq_ignore_ascii_case("https") && url.host().is_some() {
        return true;
    }
    allow_insecure_loopback && url.scheme().eq_ignore_ascii_case("http") && is_loopback_host(url)
}

fn validate_update_url(
    raw: &str,
    allow_insecure_loopback: bool,
) -> Result<reqwest::Url, UpdateError> {
    let trimmed = raw.trim();
    let parsed =
        reqwest::Url::parse(trimmed).map_err(|_| UpdateError::InsecureUrl(raw.to_string()))?;
    if !is_allowed_update_url(&parsed, allow_insecure_loopback) {
        return Err(UpdateError::InsecureUrl(raw.to_string()));
    }
    Ok(parsed)
}

fn build_update_client(user_agent: &str, allow_insecure_loopback: bool) -> reqwest::Client {
    let redirect = reqwest::redirect::Policy::custom(move |attempt| {
        if attempt.previous().len() >= 10 {
            return attempt.error("too many redirects");
        }
        if !is_allowed_update_url(attempt.url(), allow_insecure_loopback) {
            return attempt.error(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "redirect to insecure update URL blocked",
            ));
        }
        attempt.follow()
    });
    reqwest::Client::builder()
        .timeout(DEFAULT_HTTP_TIMEOUT)
        .connect_timeout(DEFAULT_CONNECT_TIMEOUT)
        .user_agent(user_agent.to_string())
        .redirect(redirect)
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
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
    allow_insecure_loopback: bool,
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
        let client = build_update_client(&user_agent, false);
        Self {
            client,
            releases_url: DEFAULT_GITHUB_RELEASES_URL.to_string(),
            current_version,
            include_prereleases,
            target_os: TargetOs::current(),
            target_arch: TargetArch::current(),
            user_agent,
            allow_insecure_loopback: false,
        }
    }

    /// Test-only opt-in allowing `http://127.0.0.1` / `http://localhost` mock servers.
    #[cfg(test)]
    pub(crate) fn with_allow_insecure_loopback(mut self, allow: bool) -> Self {
        self.allow_insecure_loopback = allow;
        self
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
            let Some(asset) = release.assets.iter().find(|a| {
                a.name == expected_asset
                    && validate_update_url(&a.browser_download_url, self.allow_insecure_loopback)
                        .is_ok()
            }) else {
                debug!(
                    tag = %release.tag_name,
                    expected_asset = %expected_asset,
                    "Skipping release without matching HTTPS platform asset"
                );
                continue;
            };

            let sha256sums_download_url = release
                .assets
                .iter()
                .find(|a| {
                    a.name == SHA256SUMS_ASSET_NAME
                        && validate_update_url(
                            &a.browser_download_url,
                            self.allow_insecure_loopback,
                        )
                        .is_ok()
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
            validate_update_url(&url, self.allow_insecure_loopback)?;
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
        validate_update_url(url, self.allow_insecure_loopback)?;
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
        validate_update_url(&info.asset_download_url, self.allow_insecure_loopback)?;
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

    /// Streams `info`'s release asset to `dest`, hashing every chunk as it arrives, and fails
    /// closed unless the finished file matches the digest listed for `info.asset_name` in the
    /// release's `SHA256SUMS.txt` manifest.
    ///
    /// The manifest is fetched and checked first, so a release that does not publish
    /// `SHA256SUMS.txt` (or does not list this asset) is rejected before any binary bytes are
    /// downloaded. `on_progress` is called at the start, at most once per whole percent, and once
    /// with the final size. On any failure the partial file at `dest` is removed.
    pub async fn download_and_verify_asset_to_file<F>(
        &self,
        info: &ReleaseInfo,
        dest: &Path,
        mut on_progress: F,
    ) -> Result<VerifiedDownload, UpdateError>
    where
        F: FnMut(DownloadProgress),
    {
        validate_update_url(&info.asset_download_url, self.allow_insecure_loopback)?;
        let manifest_url = info
            .sha256sums_download_url
            .as_deref()
            .ok_or_else(|| UpdateError::MissingChecksumManifest(info.tag_name.clone()))?;
        let manifest = self.fetch_sha256sums_text(manifest_url).await?;
        let expected = lookup_sha256sum(&manifest, &info.asset_name)
            .ok_or_else(|| UpdateError::MissingChecksum(info.asset_name.clone()))?;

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
        let total = response
            .content_length()
            .or_else(|| (info.asset_size > 0).then_some(info.asset_size));

        if let Some(parent) = dest.parent()
            && !parent.as_os_str().is_empty()
        {
            tokio::fs::create_dir_all(parent).await?;
        }
        let _ = tokio::fs::remove_file(dest).await;
        let mut file = tokio::fs::File::create(dest).await?;

        on_progress(DownloadProgress { received: 0, total });
        let mut hasher = Sha256::new();
        let mut received: u64 = 0;
        let mut last_reported: Option<f32> = None;
        let mut failure: Option<UpdateError> = None;
        let mut stream = response.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = match chunk {
                Ok(chunk) => chunk,
                Err(err) => {
                    failure = Some(UpdateError::Http(err));
                    break;
                }
            };
            let next_len = received.saturating_add(chunk.len() as u64);
            if next_len > MAX_RELEASE_ASSET_BYTES as u64 {
                failure = Some(UpdateError::AssetTooLarge {
                    asset: info.asset_name.clone(),
                    max: MAX_RELEASE_ASSET_BYTES,
                });
                break;
            }
            if let Err(err) = file.write_all(&chunk).await {
                failure = Some(UpdateError::Io(err));
                break;
            }
            hasher.update(&chunk);
            received = next_len;

            let progress = DownloadProgress { received, total };
            if let Some(fraction) = progress.fraction() {
                let due = match last_reported {
                    None => true,
                    Some(last) => fraction - last >= 0.01 || received >= total.unwrap_or(u64::MAX),
                };
                if due {
                    last_reported = Some(fraction);
                    on_progress(progress);
                }
            }
        }

        if let Some(err) = failure {
            drop(file);
            let _ = tokio::fs::remove_file(dest).await;
            return Err(err);
        }
        if let Err(err) = file.flush().await {
            drop(file);
            let _ = tokio::fs::remove_file(dest).await;
            return Err(UpdateError::Io(err));
        }
        drop(file);

        let actual = hasher.finalize_hex();
        if !constant_time_eq(expected.as_bytes(), actual.as_bytes()) {
            let _ = tokio::fs::remove_file(dest).await;
            return Err(UpdateError::ChecksumMismatch { expected, actual });
        }

        on_progress(DownloadProgress {
            received,
            total: Some(total.unwrap_or(received).max(received)),
        });
        Ok(VerifiedDownload {
            path: dest.to_path_buf(),
            bytes: received,
            sha256: actual,
        })
    }
}

// ===========================================================================
// Update state machine (mirrors Aere Browser's `AereUpdateCenter.Phase`)
// ===========================================================================

/// Minimum time between automatic background update checks (one hour).
pub const AUTO_CHECK_INTERVAL_SECS: u64 = 60 * 60;

/// Grace period after launch before the first automatic background check.
pub const AUTO_CHECK_STARTUP_DELAY_SECS: u64 = 15;

/// How long a "You're up to date" card stays before hiding itself.
pub const UP_TO_DATE_AUTO_HIDE_SECS: u64 = 4;

/// Maximum characters kept in a one-line update status message.
pub const MAX_UPDATE_MESSAGE_CHARS: usize = 140;

/// Seconds since the Unix epoch (0 if the clock is before 1970).
pub fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0)
}

/// Collapses whitespace, strips control characters, and truncates `message` to one short line.
pub fn truncate_message(message: &str) -> String {
    let collapsed: String = message
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if collapsed.chars().count() <= MAX_UPDATE_MESSAGE_CHARS {
        return collapsed;
    }
    let mut out: String = collapsed
        .chars()
        .take(MAX_UPDATE_MESSAGE_CHARS.saturating_sub(1))
        .collect();
    out.push('…');
    out
}

/// One-line, user-facing message for an [`UpdateError`] (mirrors Aere Browser's network copy).
pub fn friendly_update_error(error: &UpdateError) -> String {
    match error {
        UpdateError::Http(http) if http.is_connect() || http.is_timeout() || http.is_request() => {
            "Cue couldn't reach the update server. Check your connection.".to_string()
        }
        other => truncate_message(&other.to_string()),
    }
}

/// Lifecycle phase of the updater, mirroring Aere Browser's `AereUpdateCenter.Phase`.
#[derive(Debug, Clone, PartialEq)]
pub enum UpdatePhase {
    /// Nothing to show; the app is idle.
    Idle,
    /// A GitHub Releases check is in flight.
    Checking,
    /// The check found nothing newer; `checked_at` is Unix seconds.
    UpToDate { checked_at: u64 },
    /// A newer release is on offer and can be downloaded.
    Available { release: ReleaseInfo },
    /// The verified archive is streaming to disk; `progress` is `None` while the size is unknown.
    Downloading {
        release: ReleaseInfo,
        progress: Option<f32>,
    },
    /// The download finished and its checksum, signature and contents are being checked.
    Verifying { release: ReleaseInfo },
    /// The update is staged and verified, waiting for the user to restart.
    ReadyToInstall {
        release: ReleaseInfo,
        staged_path: PathBuf,
    },
    /// The installer helper has been launched and Cue is about to restart.
    Installing,
    /// The last check, download, or install failed with a one-line message.
    Error(String),
}

impl UpdatePhase {
    /// Stable identifier for logs, accessibility values and tests (mirrors `Phase.id`).
    pub const fn id(&self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Checking => "checking",
            Self::UpToDate { .. } => "up_to_date",
            Self::Available { .. } => "available",
            Self::Downloading { .. } => "downloading",
            Self::Verifying { .. } => "verifying",
            Self::ReadyToInstall { .. } => "ready_to_install",
            Self::Installing => "installing",
            Self::Error(_) => "error",
        }
    }

    /// The release this phase refers to, when there is one.
    pub fn release(&self) -> Option<&ReleaseInfo> {
        match self {
            Self::Available { release }
            | Self::Downloading { release, .. }
            | Self::Verifying { release }
            | Self::ReadyToInstall { release, .. } => Some(release),
            _ => None,
        }
    }

    /// Whether the updater is doing work the user must not interrupt (a new check is refused).
    pub const fn is_busy(&self) -> bool {
        matches!(
            self,
            Self::Checking | Self::Downloading { .. } | Self::Verifying { .. } | Self::Installing
        )
    }

    /// Phases that invite the user to update (they play the card's celebration).
    pub const fn celebrates(&self) -> bool {
        matches!(self, Self::Available { .. } | Self::ReadyToInstall { .. })
    }
}

/// Immutable snapshot of the updater state shipped from the runtime to the UI.
#[derive(Debug, Clone, PartialEq)]
pub struct UpdateSnapshot {
    pub phase: UpdatePhase,
    /// Persisted "Check for updates automatically" preference.
    pub auto_check_updates: bool,
    /// Persisted Unix timestamp of the last completed check attempt.
    pub last_checked_at: Option<u64>,
    /// Whether the current cycle began from an explicit "Check for Updates…".
    pub user_initiated: bool,
    /// Bumped whenever a new offer arrives or becomes ready (drives the celebration).
    pub celebration_request: u64,
    /// Most recent release the updater saw, kept for "Open release page" actions after errors.
    pub last_release: Option<ReleaseInfo>,
}

impl Default for UpdateSnapshot {
    fn default() -> Self {
        Self {
            phase: UpdatePhase::Idle,
            auto_check_updates: true,
            last_checked_at: None,
            user_initiated: false,
            celebration_request: 0,
            last_release: None,
        }
    }
}

/// Pure update state machine shared by the background runtime and the UI.
///
/// All transitions take the caller's `now` (Unix seconds) instead of reading the clock so the
/// full lifecycle is deterministic and unit-testable without network or timers.
#[derive(Debug, Clone, PartialEq)]
pub struct UpdateCenter {
    phase: UpdatePhase,
    auto_check_updates: bool,
    last_checked_at: Option<u64>,
    user_initiated: bool,
    celebration_request: u64,
    last_release: Option<ReleaseInfo>,
}

impl Default for UpdateCenter {
    fn default() -> Self {
        Self::new(true, None)
    }
}

impl UpdateCenter {
    /// Creates a center with the persisted preference and last-check timestamp.
    pub fn new(auto_check_updates: bool, last_checked_at: Option<u64>) -> Self {
        Self {
            phase: UpdatePhase::Idle,
            auto_check_updates,
            last_checked_at,
            user_initiated: false,
            celebration_request: 0,
            last_release: None,
        }
    }

    /// Rebuilds a center from a [`UpdateSnapshot`] (used by the UI to replay a click locally).
    pub fn from_snapshot(snapshot: &UpdateSnapshot) -> Self {
        Self {
            phase: snapshot.phase.clone(),
            auto_check_updates: snapshot.auto_check_updates,
            last_checked_at: snapshot.last_checked_at,
            user_initiated: snapshot.user_initiated,
            celebration_request: snapshot.celebration_request,
            last_release: snapshot.last_release.clone(),
        }
    }

    /// Captures the current state as an immutable [`UpdateSnapshot`].
    pub fn snapshot(&self) -> UpdateSnapshot {
        UpdateSnapshot {
            phase: self.phase.clone(),
            auto_check_updates: self.auto_check_updates,
            last_checked_at: self.last_checked_at,
            user_initiated: self.user_initiated,
            celebration_request: self.celebration_request,
            last_release: self.last_release.clone(),
        }
    }

    pub fn phase(&self) -> &UpdatePhase {
        &self.phase
    }

    pub fn auto_check_updates(&self) -> bool {
        self.auto_check_updates
    }

    pub fn last_checked_at(&self) -> Option<u64> {
        self.last_checked_at
    }

    pub fn user_initiated(&self) -> bool {
        self.user_initiated
    }

    pub fn is_busy(&self) -> bool {
        self.phase.is_busy()
    }

    /// Updates the persisted "check automatically" preference.
    pub fn set_auto_check_updates(&mut self, enabled: bool) {
        self.auto_check_updates = enabled;
    }

    /// Restores the persisted last-check timestamp (e.g. after loading preferences).
    pub fn set_last_checked_at(&mut self, checked_at: Option<u64>) {
        self.last_checked_at = checked_at;
    }

    /// Starts a check. Returns `false` (and changes nothing) while another operation is busy,
    /// while a verified update is staged and waiting for a restart, or when a **scheduled**
    /// (`user_initiated == false`) check would clobber an offer the user has not acted on yet.
    pub fn begin_check(&mut self, user_initiated: bool) -> bool {
        if self.phase.is_busy() || matches!(self.phase, UpdatePhase::ReadyToInstall { .. }) {
            return false;
        }
        if !user_initiated
            && !matches!(
                self.phase,
                UpdatePhase::Idle | UpdatePhase::UpToDate { .. } | UpdatePhase::Error(_)
            )
        {
            return false;
        }
        self.user_initiated = user_initiated;
        self.phase = UpdatePhase::Checking;
        true
    }

    /// Applies the result of a GitHub Releases check (mirrors the driver's show* callbacks).
    ///
    /// A failed scheduled check stays quiet (returns to `Idle`), while a check the user asked
    /// for surfaces the one-line error. Every attempt records `last_checked_at`.
    pub fn apply_check_outcome(&mut self, outcome: Result<UpdateStatus, String>, now: u64) {
        self.last_checked_at = Some(now);
        match outcome {
            Ok(UpdateStatus::UpToDate) => {
                if self.user_initiated {
                    self.phase = UpdatePhase::UpToDate { checked_at: now };
                } else {
                    // A scheduled check that finds nothing stays quiet (mirrors Aere Browser).
                    self.phase = UpdatePhase::Idle;
                    self.user_initiated = false;
                }
            }
            Ok(UpdateStatus::UpdateAvailable(release)) => {
                self.last_release = Some(release.clone());
                self.phase = UpdatePhase::Available { release };
                self.celebration_request = self.celebration_request.wrapping_add(1);
            }
            Err(message) => {
                if self.user_initiated {
                    self.phase = UpdatePhase::Error(truncate_message(&message));
                } else {
                    self.phase = UpdatePhase::Idle;
                    self.user_initiated = false;
                }
            }
        }
    }

    /// Convenience wrapper around [`UpdateCenter::apply_check_outcome`] for typed errors.
    pub fn apply_check_result(&mut self, result: Result<UpdateStatus, UpdateError>, now: u64) {
        self.apply_check_outcome(result.map_err(|err| friendly_update_error(&err)), now);
    }

    /// Moves `Available` → `Downloading` (starting at unknown progress).
    pub fn begin_download(&mut self) -> bool {
        let UpdatePhase::Available { release } = &self.phase else {
            return false;
        };
        let release = release.clone();
        self.last_release = Some(release.clone());
        self.phase = UpdatePhase::Downloading {
            release,
            progress: None,
        };
        true
    }

    /// Records streamed download progress (`0.0..=1.0`). Redraws are throttled to whole percent
    /// steps, mirroring Aere Browser's "a redraw per percent is plenty". Returns `true` when the
    /// snapshot changed and should be published.
    pub fn download_progress(&mut self, fraction: Option<f32>) -> bool {
        let UpdatePhase::Downloading { progress, .. } = &mut self.phase else {
            return false;
        };
        let Some(new) = fraction
            .filter(|f| f.is_finite())
            .map(|f| f.clamp(0.0, 1.0))
        else {
            return false;
        };
        if let Some(old) = *progress {
            if new <= old && new < 1.0 {
                return false;
            }
            if new < 1.0 && new - old < 0.01 {
                return false;
            }
        }
        *progress = Some(new);
        true
    }

    /// Moves `Downloading` → `Verifying`.
    pub fn begin_verifying(&mut self) -> bool {
        let UpdatePhase::Downloading { release, .. } = &self.phase else {
            return false;
        };
        let release = release.clone();
        self.phase = UpdatePhase::Verifying { release };
        true
    }

    /// Moves `Verifying` → `ReadyToInstall` and bumps the celebration request.
    pub fn mark_ready(&mut self, staged_path: PathBuf) -> bool {
        let UpdatePhase::Verifying { release } = &self.phase else {
            return false;
        };
        self.phase = UpdatePhase::ReadyToInstall {
            release: release.clone(),
            staged_path,
        };
        self.celebration_request = self.celebration_request.wrapping_add(1);
        true
    }

    /// Moves `ReadyToInstall` → `Installing`.
    pub fn begin_installing(&mut self) -> bool {
        if !matches!(self.phase, UpdatePhase::ReadyToInstall { .. }) {
            return false;
        }
        self.phase = UpdatePhase::Installing;
        true
    }

    /// Records a failure as a one-line message. Ignored once `Installing` has started.
    pub fn fail(&mut self, message: impl AsRef<str>) -> bool {
        if matches!(self.phase, UpdatePhase::Installing) {
            return false;
        }
        self.phase = UpdatePhase::Error(truncate_message(message.as_ref()));
        true
    }

    /// "×" while checking, downloading or verifying: stop the in-flight work and return to `Idle`.
    ///
    /// A check result that arrives after cancelling is ignored by the caller, which only applies
    /// results while the phase is still `Checking`.
    pub fn cancel(&mut self) -> bool {
        if matches!(
            self.phase,
            UpdatePhase::Checking | UpdatePhase::Downloading { .. } | UpdatePhase::Verifying { .. }
        ) {
            self.phase = UpdatePhase::Idle;
            self.user_initiated = false;
            return true;
        }
        false
    }

    /// Cancels an in-flight download only (the card's × on downloading / verifying).
    pub fn cancel_download(&mut self) -> bool {
        if matches!(
            self.phase,
            UpdatePhase::Downloading { .. } | UpdatePhase::Verifying { .. }
        ) {
            self.phase = UpdatePhase::Idle;
            self.user_initiated = false;
            return true;
        }
        false
    }

    /// "Later" / "×": hides any non-busy state and returns to `Idle`. A no-op while already `Idle`.
    pub fn dismiss(&mut self) -> bool {
        if self.phase.is_busy() || matches!(self.phase, UpdatePhase::Idle) {
            return false;
        }
        self.phase = UpdatePhase::Idle;
        self.user_initiated = false;
        true
    }

    /// Hides "You're up to date" once its 4 second timer elapsed, unless a new check replaced it.
    pub fn auto_hide_up_to_date(&mut self, checked_at: u64) -> bool {
        match self.phase {
            UpdatePhase::UpToDate {
                checked_at: shown_at,
            } if shown_at == checked_at => {
                self.phase = UpdatePhase::Idle;
                self.user_initiated = false;
                true
            }
            _ => false,
        }
    }

    /// Whether the background service may start an automatic check at `now`.
    pub fn auto_check_due(&self, now: u64) -> bool {
        self.auto_check_updates
            && self
                .last_checked_at
                .is_none_or(|last| now.saturating_sub(last) >= AUTO_CHECK_INTERVAL_SECS)
    }
}

// ===========================================================================
// Cross-platform installer: plans, command generation and execution
// ===========================================================================

/// Bundle name of the macOS app inside the `.dmg`.
pub const MACOS_APP_BUNDLE_NAME: &str = "Cue.app";
/// Executable path of Cue inside `Cue.app`.
pub const MACOS_BUNDLE_EXECUTABLE: &str = "Contents/MacOS/Cue";
/// Executable name of the Windows build inside its `.zip`.
pub const WINDOWS_EXECUTABLE_NAME: &str = "Cue.exe";
/// Executable name of the Linux build inside its `.tar.gz`.
pub const LINUX_EXECUTABLE_NAME: &str = "cue";

/// A single external command as data, so every platform's installer steps can be unit-tested
/// on any host without running them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandSpec {
    pub program: String,
    pub args: Vec<String>,
}

impl CommandSpec {
    /// Builds a command from a program and string-like arguments.
    pub fn new<I, S>(program: impl Into<String>, args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            program: program.into(),
            args: args.into_iter().map(Into::into).collect(),
        }
    }

    /// Single-line rendering for logs and diagnostics.
    pub fn display(&self) -> String {
        let mut parts = vec![posix_shell_quote(&self.program)];
        parts.extend(self.args.iter().map(|arg| posix_shell_quote(arg)));
        parts.join(" ")
    }
}

/// Quotes `value` for POSIX `sh` (safe bare words stay readable, everything else is single-quoted).
pub fn posix_shell_quote(value: &str) -> String {
    let safe = !value.is_empty()
        && value.bytes().all(|byte| {
            byte.is_ascii_alphanumeric()
                || matches!(
                    byte,
                    b'/' | b'.' | b'_' | b'-' | b':' | b'=' | b'@' | b'%' | b'+' | b','
                )
        });
    if safe {
        return value.to_string();
    }
    format!("'{}'", value.replace('\'', "'\\''"))
}

/// Quotes `value` as a PowerShell single-quoted literal.
///
/// PowerShell treats ASCII `'` and Unicode smart single quotes (`\u{2018}`, `\u{2019}`,
/// `\u{201A}`, `\u{201B}`) as single-quote string delimiters; doubling each prevents
/// string breakout and command injection.
pub fn powershell_single_quote(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('\'');
    for ch in value.chars() {
        match ch {
            '\'' | '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}' => {
                out.push(ch);
                out.push(ch);
            }
            _ => out.push(ch),
        }
    }
    out.push('\'');
    out
}

/// Returns the trimmed path with its last component removed, understanding both `/` and `\`.
fn path_parent_str(path: &str) -> Option<&str> {
    let trimmed = path.trim_end_matches(['/', '\\']);
    let index = trimmed.rfind(['/', '\\'])?;
    if index == 0 {
        return Some(&trimmed[..1]);
    }
    Some(trimmed[..index].trim_end_matches(['/', '\\']))
}

/// Returns the final component of a path that may use either `/` or `\`.
fn path_file_name_str(path: &str) -> &str {
    let trimmed = path.trim_end_matches(['/', '\\']);
    match trimmed.rfind(['/', '\\']) {
        Some(index) => &trimmed[index + 1..],
        None => trimmed,
    }
}

/// Joins `child` onto `base` using the separator style of `base` (`\` for Windows-style paths,
/// `/` otherwise), so generated plans and helpers look native on every host and in tests.
fn join_path_like(base: &str, child: &str) -> String {
    let trimmed = base.trim_end_matches(['/', '\\']);
    let separator = if trimmed.contains('\\') && !trimmed.contains('/') {
        '\\'
    } else {
        '/'
    };
    let child = child.trim_start_matches(['/', '\\']);
    if trimmed.is_empty() || trimmed == "." {
        return child.to_string();
    }
    if trimmed.ends_with(':') {
        return format!("{trimmed}{separator}{child}");
    }
    format!("{trimmed}{separator}{child}")
}

/// Splits a path (in either separator style) into `(segment, start, end)` byte ranges.
fn path_segments(path: &str) -> Vec<(&str, usize, usize)> {
    let bytes = path.as_bytes();
    let mut segments = Vec::new();
    let mut start = 0usize;
    for index in 0..=bytes.len() {
        let at_end = index == bytes.len();
        let is_separator = !at_end && (bytes[index] == b'/' || bytes[index] == b'\\');
        if at_end || is_separator {
            if index > start {
                let segment = &path[start..index];
                if segment != "." {
                    segments.push((segment, start, index));
                }
            }
            start = index + 1;
        }
    }
    segments
}

/// Shortens a long path from the left so the informative tail stays visible.
fn shorten_path(path: &str, max_chars: usize) -> String {
    if path.chars().count() <= max_chars {
        return path.to_string();
    }
    let tail: String = path
        .chars()
        .rev()
        .take(max_chars.saturating_sub(1))
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    format!("…{tail}")
}

/// Returns a clear reason when `exe` lives inside a Cargo build tree (`target/...`), which the
/// updater must never overwrite. Purely path-based so it works for any target OS in tests.
pub fn dev_build_reason(exe: &Path) -> Option<String> {
    let text = exe.to_string_lossy();
    let segments = path_segments(&text);
    let names: Vec<&str> = segments.iter().map(|(name, _, _)| *name).collect();
    for (index, name) in names.iter().enumerate() {
        if !name.eq_ignore_ascii_case("target") || index + 1 >= names.len() {
            continue;
        }
        let rest = &names[index + 1..];
        let in_profile_dir = |segment: &str| {
            matches!(
                segment.to_ascii_lowercase().as_str(),
                "debug" | "release" | "deps" | "examples"
            )
        };
        let profile_dir = in_profile_dir(rest[0]) || (rest.len() >= 2 && in_profile_dir(rest[1]));
        let cargo_manifest_beside_target = index > 0 && {
            let prefix_end = segments[index].1;
            let parent = text[..prefix_end].trim_end_matches(['/', '\\']);
            Path::new(parent).join("Cargo.toml").is_file()
        };
        if profile_dir || cargo_manifest_beside_target {
            return Some(format!(
                "Cue is running from a development build ({}) and won't replace itself. Download the release from GitHub instead.",
                shorten_path(&text, 40)
            ));
        }
    }
    None
}

/// Where this copy of Cue lives, and therefore how (or whether) it can update itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InstallContext {
    /// macOS: running inside an installed `.app` bundle.
    MacOsBundle { bundle_path: PathBuf },
    /// Windows: running from a packaged `Cue.exe` outside any Cargo build tree.
    WindowsExe { exe_path: PathBuf },
    /// Linux: running from a packaged `cue` binary outside any Cargo build tree.
    LinuxExe { exe_path: PathBuf },
    /// Development / unsupported layout: never self-install; show `reason` and offer the release page.
    Development { reason: String },
}

impl InstallContext {
    /// Classifies `exe` for `target_os` (pure; `target_os` may differ from the host in tests).
    pub fn detect(exe: &Path, target_os: TargetOs) -> Self {
        if let Some(reason) = dev_build_reason(exe) {
            return Self::Development { reason };
        }
        let text = exe.to_string_lossy();
        let segments = path_segments(&text);
        match target_os {
            TargetOs::MacOs => {
                let bundle = segments
                    .iter()
                    .rev()
                    .find(|(name, _, _)| name.to_ascii_lowercase().ends_with(".app"));
                match bundle {
                    Some((_, _, end)) => Self::MacOsBundle {
                        bundle_path: PathBuf::from(&text[..*end]),
                    },
                    None => Self::Development {
                        reason: "Cue is not running from a Cue.app bundle, so it won't replace itself. Download the release from GitHub instead.".to_string(),
                    },
                }
            }
            TargetOs::Windows => {
                let name = path_file_name_str(&text).to_ascii_lowercase();
                if name.ends_with(".exe") {
                    Self::WindowsExe {
                        exe_path: exe.to_path_buf(),
                    }
                } else {
                    Self::Development {
                        reason: "Cue is not running from a packaged Cue.exe, so it won't replace itself. Download the release from GitHub instead.".to_string(),
                    }
                }
            }
            TargetOs::Linux => {
                let name = path_file_name_str(&text);
                if name == LINUX_EXECUTABLE_NAME || name == "cue-gpui" {
                    Self::LinuxExe {
                        exe_path: exe.to_path_buf(),
                    }
                } else {
                    Self::Development {
                        reason: "Cue is not running from a packaged cue binary, so it won't replace itself. Download the release from GitHub instead.".to_string(),
                    }
                }
            }
        }
    }

    /// `true` when this process runs from a Cargo build or other non-installed layout.
    pub const fn is_development(&self) -> bool {
        matches!(self, Self::Development { .. })
    }

    /// The development-guard explanation, if this is a development layout.
    pub fn development_reason(&self) -> Option<&str> {
        match self {
            Self::Development { reason } => Some(reason),
            _ => None,
        }
    }
}

/// Classifies the running executable on the current host.
pub fn current_install_context() -> InstallContext {
    let Ok(exe) = std::env::current_exe() else {
        return InstallContext::Development {
            reason: "Cue could not locate its own executable, so it won't replace itself. Download the release from GitHub instead.".to_string(),
        };
    };
    match TargetOs::current() {
        Some(target_os) => InstallContext::detect(&exe, target_os),
        None => InstallContext::Development {
            reason: "Automatic updates aren't supported on this platform. Download the release from GitHub instead.".to_string(),
        },
    }
}

// ---- macOS -----------------------------------------------------------------

/// Everything the macOS updater helper needs to swap `Cue.app` after Cue quits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MacOsInstallPlan {
    /// Verified `.dmg` staged by the updater.
    pub dmg_path: PathBuf,
    /// Private read-only mount point inside `staging_dir`.
    pub mount_point: PathBuf,
    /// `.app` bundle that will be replaced (`/Applications/Cue.app`, `~/Applications/Cue.app`, or the current bundle).
    pub destination_app: PathBuf,
    /// Hidden working directory beside `destination_app` (same filesystem, so `mv` is atomic).
    pub staging_dir: PathBuf,
    /// Fully verified copy of the new bundle, ready to move into place.
    pub staged_app: PathBuf,
    /// Where the previous bundle is parked during the swap (restored if the swap fails).
    pub backup_app: PathBuf,
    /// Detached `/bin/sh` helper script written into `staging_dir`.
    pub helper_script: PathBuf,
    /// Executable inside the destination bundle that will be relaunched.
    pub relaunch_binary: PathBuf,
    /// PID of the Cue process the helper waits for.
    pub current_pid: u32,
}

/// Chooses which `Cue.app` a macOS self-update replaces.
///
/// Bundles already in `/Applications` or `~/Applications` update in place. Copies launched from
/// Downloads, the Desktop, Documents, a mounted disk image, or an App Translocation path move into
/// `/Applications/Cue.app`, the canonical install location. Custom locations update in place.
pub fn macos_destination_app(current_bundle: &Path, home: Option<&Path>) -> PathBuf {
    let text = current_bundle.to_string_lossy().replace('\\', "/");
    let lower = text.to_ascii_lowercase();
    let trimmed = lower.trim_end_matches('/');
    let in_system_applications =
        trimmed == "/applications" || trimmed.starts_with("/applications/");
    let in_user_applications = home.is_some_and(|home| {
        let home = home
            .to_string_lossy()
            .replace('\\', "/")
            .to_ascii_lowercase();
        let home = home.trim_end_matches('/').to_string();
        trimmed.starts_with(&format!("{home}/applications/"))
    });
    if in_system_applications || in_user_applications {
        return current_bundle.to_path_buf();
    }
    let relocated = lower.contains("/apptranslocation/")
        || ["/downloads/", "/desktop/", "/documents/", "/volumes/"]
            .iter()
            .any(|needle| lower.contains(needle));
    if relocated {
        return PathBuf::from("/Applications").join(MACOS_APP_BUNDLE_NAME);
    }
    current_bundle.to_path_buf()
}

/// Builds the macOS install plan for `dmg_path` replacing `current_bundle`.
pub fn macos_install_plan(
    dmg_path: &Path,
    current_bundle: &Path,
    home: Option<&Path>,
    current_pid: u32,
) -> MacOsInstallPlan {
    let destination_app = macos_destination_app(current_bundle, home);
    let destination_text = destination_app.to_string_lossy().into_owned();
    let parent_text = path_parent_str(&destination_text).unwrap_or(".");
    let staging_text = join_path_like(parent_text, &format!(".cue-update-{current_pid}"));
    let mount_point = PathBuf::from(join_path_like(&staging_text, "mnt"));
    let staged_app = PathBuf::from(join_path_like(&staging_text, MACOS_APP_BUNDLE_NAME));
    let backup_app = PathBuf::from(join_path_like(&staging_text, "Cue.app.backup"));
    let helper_script = PathBuf::from(join_path_like(&staging_text, "finish-update.sh"));
    let staging_dir = PathBuf::from(&staging_text);
    let relaunch_binary = PathBuf::from(join_path_like(&destination_text, MACOS_BUNDLE_EXECUTABLE));
    MacOsInstallPlan {
        dmg_path: dmg_path.to_path_buf(),
        mount_point,
        destination_app,
        staging_dir,
        staged_app,
        backup_app,
        helper_script,
        relaunch_binary,
        current_pid,
    }
}

/// `hdiutil attach -nobrowse -readonly -mountpoint <mount> <dmg>`.
pub fn macos_attach_command(plan: &MacOsInstallPlan) -> CommandSpec {
    CommandSpec::new(
        "hdiutil",
        [
            "attach".to_string(),
            "-nobrowse".to_string(),
            "-readonly".to_string(),
            "-mountpoint".to_string(),
            plan.mount_point.to_string_lossy().into_owned(),
            plan.dmg_path.to_string_lossy().into_owned(),
        ],
    )
}

/// `hdiutil detach <mount> -quiet`.
pub fn macos_detach_command(plan: &MacOsInstallPlan) -> CommandSpec {
    CommandSpec::new(
        "hdiutil",
        [
            "detach".to_string(),
            plan.mount_point.to_string_lossy().into_owned(),
            "-quiet".to_string(),
        ],
    )
}

/// `codesign --verify --deep --strict <app>`.
pub fn macos_codesign_verify_command(mounted_app: &Path) -> CommandSpec {
    CommandSpec::new(
        "codesign",
        [
            "--verify".to_string(),
            "--deep".to_string(),
            "--strict".to_string(),
            mounted_app.to_string_lossy().into_owned(),
        ],
    )
}

/// `ditto <from> <to>` (preserves signatures, symlinks and resource forks).
pub fn macos_ditto_command(from: &Path, to: &Path) -> CommandSpec {
    CommandSpec::new(
        "ditto",
        [
            from.to_string_lossy().into_owned(),
            to.to_string_lossy().into_owned(),
        ],
    )
}

/// `open -n <app>` (launches a fresh instance of the replaced bundle).
pub fn macos_open_command(app: &Path) -> CommandSpec {
    CommandSpec::new(
        "open",
        ["-n".to_string(), app.to_string_lossy().into_owned()],
    )
}

/// Mounts the verified `.dmg` privately, checks `Cue.app` + its signature, copies it into
/// `plan.staged_app` with `ditto`, and always detaches the image again.
///
/// Takes the command runner as a parameter so tests can drive the full sequence (including the
/// detach on failure) without mounting a real image.
pub fn prepare_macos_staging(
    plan: &MacOsInstallPlan,
    runner: &mut dyn FnMut(&CommandSpec) -> Result<(), UpdateError>,
) -> Result<(), UpdateError> {
    if !plan.dmg_path.is_file() {
        return Err(UpdateError::StagedFileMissing(
            plan.dmg_path.display().to_string(),
        ));
    }
    if plan.staging_dir.exists() {
        std::fs::remove_dir_all(&plan.staging_dir)?;
    }
    std::fs::create_dir_all(&plan.mount_point)?;

    runner(&macos_attach_command(plan))?;

    let mounted_app = plan.mount_point.join(MACOS_APP_BUNDLE_NAME);
    let mounted_binary = mounted_app.join(MACOS_BUNDLE_EXECUTABLE);
    let staged = (|| -> Result<(), UpdateError> {
        let app_meta =
            std::fs::symlink_metadata(&mounted_app).map_err(|_| UpdateError::InstallerStep {
                step: "verify bundle".to_string(),
                detail: format!("{} is missing from the disk image", mounted_app.display()),
            })?;
        if app_meta.file_type().is_symlink() || !app_meta.file_type().is_dir() {
            return Err(UpdateError::InstallerStep {
                step: "verify bundle".to_string(),
                detail: format!(
                    "{} must be a regular app bundle directory (not a symlink)",
                    mounted_app.display()
                ),
            });
        }
        let bin_meta =
            std::fs::symlink_metadata(&mounted_binary).map_err(|_| UpdateError::InstallerStep {
                step: "verify bundle".to_string(),
                detail: format!(
                    "{} is missing from the disk image",
                    mounted_binary.display()
                ),
            })?;
        if bin_meta.file_type().is_symlink() || !bin_meta.file_type().is_file() {
            return Err(UpdateError::InstallerStep {
                step: "verify bundle".to_string(),
                detail: format!(
                    "{} must be a regular file inside the disk image",
                    mounted_binary.display()
                ),
            });
        }
        let canonical_app = std::fs::canonicalize(&mounted_app)?;
        let canonical_bin = std::fs::canonicalize(&mounted_binary)?;
        if !canonical_bin.starts_with(&canonical_app) {
            return Err(UpdateError::InstallerStep {
                step: "verify bundle".to_string(),
                detail: "mounted executable escapes Cue.app bundle".to_string(),
            });
        }
        runner(&macos_codesign_verify_command(&mounted_app))?;
        runner(&macos_ditto_command(&mounted_app, &plan.staged_app))?;
        let staged_binary = plan.staged_app.join(MACOS_BUNDLE_EXECUTABLE);
        let staged_meta =
            std::fs::symlink_metadata(&staged_binary).map_err(|_| UpdateError::InstallerStep {
                step: "stage app".to_string(),
                detail: format!(
                    "{} was not copied out of the disk image",
                    plan.staged_app.display()
                ),
            })?;
        if staged_meta.file_type().is_symlink() || !staged_meta.file_type().is_file() {
            return Err(UpdateError::InstallerStep {
                step: "stage app".to_string(),
                detail: format!(
                    "{} is not a regular executable file",
                    staged_binary.display()
                ),
            });
        }
        Ok(())
    })();

    // Always unmount, even when verification failed, so no image is left attached.
    let detach = runner(&macos_detach_command(plan));
    let _ = std::fs::remove_dir(&plan.mount_point);
    staged.and(detach)
}

/// Generates the detached POSIX `/bin/sh` helper that waits for Cue to exit, moves the staged
/// bundle into place (restoring the backup if the move fails), reopens Cue, and removes staging.
pub fn macos_swap_script(plan: &MacOsInstallPlan) -> String {
    let quote_path = |path: &Path| posix_shell_quote(&path.to_string_lossy());
    format!(
        "#!/bin/sh\n\
# Aere Cue update helper (macOS): waits for Cue to quit, swaps in the verified bundle, reopens Cue.\n\
set -u\n\
CUE_PID={pid}\n\
CUE_DEST={dest}\n\
CUE_STAGED={staged}\n\
CUE_BACKUP={backup}\n\
CUE_STAGE_DIR={stage_dir}\n\
i=0\n\
while kill -0 \"$CUE_PID\" 2>/dev/null && [ \"$i\" -lt 600 ]; do\n\
  sleep 0.1\n\
  i=$((i + 1))\n\
done\n\
if [ -e \"$CUE_BACKUP\" ]; then rm -rf \"$CUE_BACKUP\"; fi\n\
if [ -e \"$CUE_DEST\" ]; then\n\
  mv \"$CUE_DEST\" \"$CUE_BACKUP\" || exit 1\n\
fi\n\
if ! mv \"$CUE_STAGED\" \"$CUE_DEST\"; then\n\
  if [ -e \"$CUE_BACKUP\" ]; then mv \"$CUE_BACKUP\" \"$CUE_DEST\"; fi\n\
  exit 1\n\
fi\n\
rm -rf \"$CUE_BACKUP\"\n\
open -n \"$CUE_DEST\"\n\
rm -rf \"$CUE_STAGE_DIR\"\n\
exit 0\n",
        pid = plan.current_pid,
        dest = quote_path(&plan.destination_app),
        staged = quote_path(&plan.staged_app),
        backup = quote_path(&plan.backup_app),
        stage_dir = quote_path(&plan.staging_dir),
    )
}

// ---- Windows ---------------------------------------------------------------

/// Everything the Windows helper needs to swap the extracted bundle after Cue exits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowsInstallPlan {
    /// Verified `.zip` staged by the updater (already extracted before the helper launches).
    pub zip_path: PathBuf,
    /// Directory holding the extracted bundle and the generated `apply-update.ps1`.
    pub staging_dir: PathBuf,
    /// Extracted new `Cue.exe` inside `staging_dir`.
    pub extracted_exe: PathBuf,
    /// Install directory containing the running `Cue.exe`.
    pub destination_dir: PathBuf,
    /// Running `Cue.exe` that will be replaced.
    pub destination_exe: PathBuf,
    /// Backup name for the previous executable (restored if the swap fails).
    pub backup_exe: PathBuf,
    /// Generated PowerShell helper script.
    pub helper_script: PathBuf,
    /// Executable relaunched once the swap finishes.
    pub relaunch_exe: PathBuf,
    /// PID of the Cue process the helper waits for.
    pub current_pid: u32,
}

/// Builds the Windows install plan for `current_exe` using files extracted into `staging_dir`.
pub fn windows_install_plan(
    zip_path: &Path,
    current_exe: &Path,
    staging_dir: &Path,
    extracted_exe: &Path,
    current_pid: u32,
) -> WindowsInstallPlan {
    let exe_text = current_exe.to_string_lossy();
    let destination_dir_text = path_parent_str(&exe_text).unwrap_or(".");
    let backup_text = join_path_like(
        destination_dir_text,
        &format!("{WINDOWS_EXECUTABLE_NAME}.old"),
    );
    let helper_text = join_path_like(&staging_dir.to_string_lossy(), "apply-update.ps1");
    WindowsInstallPlan {
        zip_path: zip_path.to_path_buf(),
        staging_dir: staging_dir.to_path_buf(),
        extracted_exe: extracted_exe.to_path_buf(),
        destination_dir: PathBuf::from(destination_dir_text),
        destination_exe: current_exe.to_path_buf(),
        backup_exe: PathBuf::from(backup_text),
        helper_script: PathBuf::from(helper_text),
        relaunch_exe: current_exe.to_path_buf(),
        current_pid,
    }
}

/// `powershell.exe … Expand-Archive -LiteralPath <zip> -DestinationPath <staging> -Force`.
pub fn windows_extract_command(zip_path: &Path, staging_dir: &Path) -> CommandSpec {
    let script = format!(
        "Expand-Archive -LiteralPath {} -DestinationPath {} -Force",
        powershell_single_quote(&zip_path.to_string_lossy()),
        powershell_single_quote(&staging_dir.to_string_lossy()),
    );
    CommandSpec::new(
        "powershell.exe",
        [
            "-NoProfile".to_string(),
            "-NonInteractive".to_string(),
            "-ExecutionPolicy".to_string(),
            "Bypass".to_string(),
            "-WindowStyle".to_string(),
            "Hidden".to_string(),
            "-Command".to_string(),
            script,
        ],
    )
}

/// Command that launches the generated PowerShell helper detached from the dying app.
pub fn windows_helper_command(plan: &WindowsInstallPlan) -> CommandSpec {
    CommandSpec::new(
        "powershell.exe",
        [
            "-NoProfile".to_string(),
            "-NonInteractive".to_string(),
            "-ExecutionPolicy".to_string(),
            "Bypass".to_string(),
            "-WindowStyle".to_string(),
            "Hidden".to_string(),
            "-File".to_string(),
            plan.helper_script.to_string_lossy().into_owned(),
        ],
    )
}

/// Generates the PowerShell helper that waits for Cue to exit, swaps `Cue.exe` (renaming the old
/// one aside first and restoring it if anything fails), copies the rest of the bundle beside it,
/// removes staging, and relaunches `Cue.exe`.
pub fn windows_update_script(plan: &WindowsInstallPlan) -> String {
    let quote = |path: &Path| powershell_single_quote(&path.to_string_lossy());
    let staged_exe = quote(&plan.extracted_exe);
    let staging_dir = quote(&plan.staging_dir);
    let destination_dir = quote(&plan.destination_dir);
    let destination_exe = quote(&plan.destination_exe);
    let backup_exe = quote(&plan.backup_exe);
    let relaunch_exe = quote(&plan.relaunch_exe);
    let helper_name = path_file_name_str(&plan.helper_script.to_string_lossy()).to_string();
    let helper_name = powershell_single_quote(&helper_name);
    format!(
        "# Aere Cue update helper (Windows): waits for Cue to quit, swaps in the extracted bundle, relaunches Cue.\n\
$ErrorActionPreference = 'Stop'\n\
$cuePid = {pid}\n\
$cueStaging = {staging_dir}\n\
$cueDestDir = {destination_dir}\n\
$cueExe = {destination_exe}\n\
$cueNewExe = {staged_exe}\n\
$cueBackup = {backup_exe}\n\
$cueDeadline = (Get-Date).AddSeconds(45)\n\
while ((Get-Process -Id $cuePid -ErrorAction SilentlyContinue) -and ((Get-Date) -lt $cueDeadline)) {{ Start-Sleep -Milliseconds 150 }}\n\
if (Test-Path -LiteralPath $cueBackup) {{ Remove-Item -LiteralPath $cueBackup -Force -ErrorAction SilentlyContinue }}\n\
if (Test-Path -LiteralPath $cueExe) {{ Move-Item -LiteralPath $cueExe -Destination $cueBackup -Force }}\n\
try {{\n\
    if (-not (Test-Path -LiteralPath $cueNewExe)) {{ throw 'staged Cue.exe is missing' }}\n\
    Move-Item -LiteralPath $cueNewExe -Destination $cueExe -Force\n\
    Get-ChildItem -LiteralPath $cueStaging -Force | Where-Object {{ $_.Name -ne 'Cue.exe' -and $_.Name -ne {helper_name} }} | ForEach-Object {{\n\
        if ($_.FullName -ne $cueNewExe) {{ Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $cueDestDir $_.Name) -Recurse -Force }}\n\
    }}\n\
}} catch {{\n\
    if ((Test-Path -LiteralPath $cueBackup) -and -not (Test-Path -LiteralPath $cueExe)) {{ Move-Item -LiteralPath $cueBackup -Destination $cueExe -Force }}\n\
    exit 1\n\
}}\n\
if (Test-Path -LiteralPath $cueBackup) {{ Remove-Item -LiteralPath $cueBackup -Force -ErrorAction SilentlyContinue }}\n\
Remove-Item -LiteralPath $cueStaging -Recurse -Force -ErrorAction SilentlyContinue\n\
Start-Process -FilePath {relaunch_exe}\n",
        pid = plan.current_pid,
    )
}

// ---- Linux -----------------------------------------------------------------

/// Everything the Linux helper needs to replace and relaunch the `cue` binary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinuxInstallPlan {
    /// Verified `.tar.gz` staged by the updater.
    pub tar_path: PathBuf,
    /// Directory holding the extracted archive and the generated helper script.
    pub staging_dir: PathBuf,
    /// New `cue` binary (already moved into place when `already_swapped` is true).
    pub staged_binary: PathBuf,
    /// Installed binary being replaced.
    pub destination_binary: PathBuf,
    /// Detached `/bin/sh` helper script.
    pub helper_script: PathBuf,
    /// PID of the Cue process the helper waits for.
    pub current_pid: u32,
    /// `true` when the running binary was already replaced atomically with `rename(2)`.
    pub already_swapped: bool,
}

/// Builds the Linux install plan for replacing `destination_binary`.
pub fn linux_install_plan(
    tar_path: &Path,
    destination_binary: &Path,
    staging_dir: &Path,
    staged_binary: &Path,
    current_pid: u32,
) -> LinuxInstallPlan {
    LinuxInstallPlan {
        tar_path: tar_path.to_path_buf(),
        staging_dir: staging_dir.to_path_buf(),
        staged_binary: staged_binary.to_path_buf(),
        destination_binary: destination_binary.to_path_buf(),
        helper_script: PathBuf::from(join_path_like(
            &staging_dir.to_string_lossy(),
            "finish-update.sh",
        )),
        current_pid,
        already_swapped: false,
    }
}

/// `tar -xzf <archive> -C <staging_dir>`.
pub fn linux_extract_command(tar_path: &Path, staging_dir: &Path) -> CommandSpec {
    CommandSpec::new(
        "tar",
        [
            "-xzf".to_string(),
            tar_path.to_string_lossy().into_owned(),
            "-C".to_string(),
            staging_dir.to_string_lossy().into_owned(),
        ],
    )
}

/// Helper for the fast path: the binary was already replaced via `rename(2)`, so the helper only
/// waits for the old process to exit and `exec`s the new binary.
pub fn linux_relaunch_script(plan: &LinuxInstallPlan) -> String {
    format!(
        "#!/bin/sh\n\
# Aere Cue update helper (Linux): waits for Cue to quit, then relaunches the new binary.\n\
set -u\n\
CUE_PID={pid}\n\
CUE_BIN={bin}\n\
CUE_STAGE_DIR={stage_dir}\n\
i=0\n\
while kill -0 \"$CUE_PID\" 2>/dev/null && [ \"$i\" -lt 600 ]; do\n\
  sleep 0.1\n\
  i=$((i + 1))\n\
done\n\
rm -rf \"$CUE_STAGE_DIR\"\n\
exec \"$CUE_BIN\" \"$@\"\n",
        pid = plan.current_pid,
        bin = posix_shell_quote(&plan.destination_binary.to_string_lossy()),
        stage_dir = posix_shell_quote(&plan.staging_dir.to_string_lossy()),
    )
}

/// Helper for the fallback path: waits for Cue to exit, atomically renames the staged binary over
/// the installed one (`mv -f`), and relaunches it.
pub fn linux_swap_script(plan: &LinuxInstallPlan) -> String {
    format!(
        "#!/bin/sh\n\
# Aere Cue update helper (Linux): waits for Cue to quit, swaps in the verified binary, relaunches Cue.\n\
set -u\n\
CUE_PID={pid}\n\
CUE_BIN={bin}\n\
CUE_STAGED={staged}\n\
CUE_STAGE_DIR={stage_dir}\n\
i=0\n\
while kill -0 \"$CUE_PID\" 2>/dev/null && [ \"$i\" -lt 600 ]; do\n\
  sleep 0.1\n\
  i=$((i + 1))\n\
done\n\
chmod +x \"$CUE_STAGED\" || exit 1\n\
mv -f \"$CUE_STAGED\" \"$CUE_BIN\" || exit 1\n\
rm -rf \"$CUE_STAGE_DIR\"\n\
exec \"$CUE_BIN\" \"$@\"\n",
        pid = plan.current_pid,
        bin = posix_shell_quote(&plan.destination_binary.to_string_lossy()),
        staged = posix_shell_quote(&plan.staged_binary.to_string_lossy()),
        stage_dir = posix_shell_quote(&plan.staging_dir.to_string_lossy()),
    )
}

/// Picks the relaunch or swap helper script for `plan`.
pub fn linux_helper_script(plan: &LinuxInstallPlan) -> String {
    if plan.already_swapped {
        linux_relaunch_script(plan)
    } else {
        linux_swap_script(plan)
    }
}

/// Result of a successful [`install_and_relaunch`] call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstallOutcome {
    /// The detached helper script now waiting for this process to exit.
    pub helper_script: PathBuf,
    /// The app/binary the helper will relaunch.
    pub relaunch_target: PathBuf,
}

/// Runs an external command to completion, folding a non-zero exit into a short error.
pub fn run_command_spec(command: &CommandSpec) -> Result<(), UpdateError> {
    let output = Command::new(&command.program)
        .args(&command.args)
        .output()
        .map_err(|err| UpdateError::InstallerStep {
            step: command.program.clone(),
            detail: err.to_string(),
        })?;
    if output.status.success() {
        return Ok(());
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let detail = if stderr.trim().is_empty() {
        stdout
    } else {
        stderr
    };
    Err(UpdateError::InstallerStep {
        step: command.program.clone(),
        detail: truncate_message(detail.trim()),
    })
}

/// Finds the first file named in `names` (case-insensitive on Windows-style names) under `root`.
fn find_file_named(root: &Path, names: &[&str], max_depth: usize) -> Option<PathBuf> {
    if max_depth == 0 {
        return None;
    }
    let entries = std::fs::read_dir(root).ok()?;
    let mut directories = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let file_name = entry.file_name().to_string_lossy().into_owned();
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_file()
            && names
                .iter()
                .any(|name| name.eq_ignore_ascii_case(&file_name))
        {
            return Some(path);
        }
        if file_type.is_dir() {
            directories.push(path);
        }
    }
    directories
        .into_iter()
        .find_map(|directory| find_file_named(&directory, names, max_depth - 1))
}

/// Staging directory for one update attempt under `staging_root`.
pub fn update_staging_dir(staging_root: &Path, target_os: TargetOs, current_pid: u32) -> PathBuf {
    let os = match target_os {
        TargetOs::MacOs => "macos",
        TargetOs::Windows => "windows",
        TargetOs::Linux => "linux",
    };
    staging_root.join(format!("cue-update-{os}-{current_pid}"))
}

/// The verified archive unpacked (or checked) for the current platform, before install.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreparedUpdate {
    /// macOS: the staged `.dmg` is ready to mount during install.
    MacOsDmg { dmg_path: PathBuf },
    /// Windows: the `.zip` was extracted into `staging_dir` and `exe_path` is the new `Cue.exe`.
    WindowsBundle {
        staging_dir: PathBuf,
        exe_path: PathBuf,
    },
    /// Linux: the `.tar.gz` was extracted into `staging_dir` and `binary_path` is the new `cue`.
    LinuxBinary {
        staging_dir: PathBuf,
        binary_path: PathBuf,
    },
}

/// Validates that an archive entry path is relative, normalized, and cannot escape staging.
fn validate_archive_entry_path(raw: &str, step: &str) -> Result<(), UpdateError> {
    if raw.is_empty() || raw.contains('\0') || raw.chars().any(char::is_control) {
        return Err(UpdateError::InstallerStep {
            step: step.to_string(),
            detail: "archive contains an invalid or control-character entry path".to_string(),
        });
    }
    if raw.starts_with('/') || raw.starts_with('\\') {
        return Err(UpdateError::InstallerStep {
            step: step.to_string(),
            detail: format!("archive contains an absolute path entry: '{raw}'"),
        });
    }
    for segment in raw.split(['/', '\\']) {
        if segment == ".." {
            return Err(UpdateError::InstallerStep {
                step: step.to_string(),
                detail: format!("archive contains a path traversal entry: '{raw}'"),
            });
        }
        if segment.contains(':') {
            return Err(UpdateError::InstallerStep {
                step: step.to_string(),
                detail: format!("archive contains a drive or stream path entry: '{raw}'"),
            });
        }
    }
    Ok(())
}

/// Validates a `.zip` archive's Central Directory before invoking `Expand-Archive`:
/// blocks zip-slip (`..`, absolute/drive paths), Unix symlink entries, excessive entry counts,
/// and decompression bombs exceeding [`MAX_EXTRACTED_ARCHIVE_BYTES`].
fn validate_zip_archive(archive: &Path) -> Result<(), UpdateError> {
    use std::io::{Read as _, Seek as _, SeekFrom};

    const EOCD_SIG: [u8; 4] = [0x50, 0x4b, 0x05, 0x06];
    const CD_SIG: [u8; 4] = [0x50, 0x4b, 0x01, 0x02];
    const MAX_EOCD_SEARCH: usize = 65_557;

    let step = "validate zip";
    let mut file = std::fs::File::open(archive)?;
    let file_len = file.metadata()?.len();
    if file_len > MAX_RELEASE_ASSET_BYTES as u64 {
        return Err(UpdateError::AssetTooLarge {
            asset: archive.display().to_string(),
            max: MAX_RELEASE_ASSET_BYTES,
        });
    }
    if file_len < 22 {
        return Err(UpdateError::InstallerStep {
            step: step.to_string(),
            detail: "zip archive is truncated".to_string(),
        });
    }

    let search_len = (file_len as usize).min(MAX_EOCD_SEARCH);
    file.seek(SeekFrom::End(-(search_len as i64)))?;
    let mut tail = vec![0u8; search_len];
    file.read_exact(&mut tail)?;

    let eocd_pos = (0..=tail.len().saturating_sub(22))
        .rev()
        .find(|&i| tail[i..i + 4] == EOCD_SIG)
        .ok_or_else(|| UpdateError::InstallerStep {
            step: step.to_string(),
            detail: "zip archive is missing end-of-central-directory record".to_string(),
        })?;
    let eocd = &tail[eocd_pos..];
    let entry_count = u16::from_le_bytes([eocd[10], eocd[11]]);
    let cd_size = u32::from_le_bytes([eocd[12], eocd[13], eocd[14], eocd[15]]);
    let cd_offset = u32::from_le_bytes([eocd[16], eocd[17], eocd[18], eocd[19]]);

    if entry_count == u16::MAX || cd_size == u32::MAX || cd_offset == u32::MAX {
        return Err(UpdateError::InstallerStep {
            step: step.to_string(),
            detail: "unsupported ZIP64 archive".to_string(),
        });
    }
    if usize::from(entry_count) > MAX_ARCHIVE_ENTRIES {
        return Err(UpdateError::InstallerStep {
            step: step.to_string(),
            detail: format!("zip archive exceeds {MAX_ARCHIVE_ENTRIES} entry limit"),
        });
    }
    let cd_end = u64::from(cd_offset)
        .checked_add(u64::from(cd_size))
        .ok_or_else(|| UpdateError::InstallerStep {
            step: step.to_string(),
            detail: "zip central directory offset overflow".to_string(),
        })?;
    if cd_end > file_len || (cd_size as usize) > MAX_RELEASE_ASSET_BYTES {
        return Err(UpdateError::InstallerStep {
            step: step.to_string(),
            detail: "zip central directory is out of bounds".to_string(),
        });
    }

    file.seek(SeekFrom::Start(u64::from(cd_offset)))?;
    let mut cd = vec![0u8; cd_size as usize];
    file.read_exact(&mut cd)?;

    let mut pos = 0usize;
    let mut total_uncompressed = 0u64;
    for _ in 0..entry_count {
        if pos + 46 > cd.len() || cd[pos..pos + 4] != CD_SIG {
            return Err(UpdateError::InstallerStep {
                step: step.to_string(),
                detail: "malformed zip central directory entry".to_string(),
            });
        }
        let version_made_by = u16::from_le_bytes([cd[pos + 4], cd[pos + 5]]);
        let uncompressed =
            u32::from_le_bytes([cd[pos + 24], cd[pos + 25], cd[pos + 26], cd[pos + 27]]);
        let name_len = usize::from(u16::from_le_bytes([cd[pos + 28], cd[pos + 29]]));
        let extra_len = usize::from(u16::from_le_bytes([cd[pos + 30], cd[pos + 31]]));
        let comment_len = usize::from(u16::from_le_bytes([cd[pos + 32], cd[pos + 33]]));
        let external_attrs =
            u32::from_le_bytes([cd[pos + 38], cd[pos + 39], cd[pos + 40], cd[pos + 41]]);

        let name_start = pos + 46;
        let name_end = name_start.saturating_add(name_len);
        let next_pos = name_end
            .saturating_add(extra_len)
            .saturating_add(comment_len);
        if next_pos > cd.len() {
            return Err(UpdateError::InstallerStep {
                step: step.to_string(),
                detail: "zip entry header extends past central directory".to_string(),
            });
        }

        // Reject Unix symlink entries (creator OS == 3 and S_IFLNK == 0o120000).
        let unix_mode = (external_attrs >> 16) & 0o170000;
        if (version_made_by >> 8) == 3 && unix_mode == 0o120000 {
            return Err(UpdateError::InstallerStep {
                step: step.to_string(),
                detail: "zip archive contains a symlink entry".to_string(),
            });
        }

        let name = std::str::from_utf8(&cd[name_start..name_end]).map_err(|_| {
            UpdateError::InstallerStep {
                step: step.to_string(),
                detail: "zip archive contains a non-UTF-8 entry path".to_string(),
            }
        })?;
        validate_archive_entry_path(name, step)?;

        total_uncompressed = total_uncompressed.saturating_add(u64::from(uncompressed));
        if total_uncompressed > MAX_EXTRACTED_ARCHIVE_BYTES {
            return Err(UpdateError::InstallerStep {
                step: step.to_string(),
                detail: format!(
                    "zip archive uncompressed size exceeds {MAX_EXTRACTED_ARCHIVE_BYTES} byte limit"
                ),
            });
        }

        pos = next_pos;
    }

    Ok(())
}

/// Validates a `.tar.gz` archive before extraction: blocks tar-slip (`..`, absolute paths),
/// symlinks, hardlinks, device nodes, excessive entry counts, and oversized declared entries.
fn validate_tar_gz_archive(archive: &Path) -> Result<(), UpdateError> {
    let step = "validate tar.gz";
    let file_len = std::fs::metadata(archive)?.len();
    if file_len > MAX_RELEASE_ASSET_BYTES as u64 {
        return Err(UpdateError::AssetTooLarge {
            asset: archive.display().to_string(),
            max: MAX_RELEASE_ASSET_BYTES,
        });
    }

    let list_output = Command::new("tar")
        .arg("-tzf")
        .arg(archive)
        .output()
        .map_err(|err| UpdateError::InstallerStep {
            step: step.to_string(),
            detail: err.to_string(),
        })?;
    if !list_output.status.success() {
        return Err(UpdateError::InstallerStep {
            step: step.to_string(),
            detail: truncate_message(String::from_utf8_lossy(&list_output.stderr).trim()),
        });
    }
    let names_text =
        std::str::from_utf8(&list_output.stdout).map_err(|_| UpdateError::InstallerStep {
            step: step.to_string(),
            detail: "tar.gz archive contains a non-UTF-8 entry path".to_string(),
        })?;
    let mut entry_count = 0usize;
    for line in names_text.lines() {
        if line.is_empty() {
            continue;
        }
        entry_count += 1;
        if entry_count > MAX_ARCHIVE_ENTRIES {
            return Err(UpdateError::InstallerStep {
                step: step.to_string(),
                detail: format!("tar.gz archive exceeds {MAX_ARCHIVE_ENTRIES} entry limit"),
            });
        }
        validate_archive_entry_path(line, step)?;
    }

    let verbose_output = Command::new("tar")
        .arg("-tvzf")
        .arg(archive)
        .output()
        .map_err(|err| UpdateError::InstallerStep {
            step: step.to_string(),
            detail: err.to_string(),
        })?;
    if !verbose_output.status.success() {
        return Err(UpdateError::InstallerStep {
            step: step.to_string(),
            detail: truncate_message(String::from_utf8_lossy(&verbose_output.stderr).trim()),
        });
    }
    let verbose_text = String::from_utf8_lossy(&verbose_output.stdout);
    let mut total_bytes = 0u64;
    for line in verbose_text.lines() {
        let trimmed = line.trim_start();
        if trimmed.is_empty() {
            continue;
        }
        let kind = trimmed.as_bytes()[0];
        if kind != b'-' && kind != b'd' {
            return Err(UpdateError::InstallerStep {
                step: step.to_string(),
                detail: format!(
                    "tar.gz archive contains disallowed non-regular entry type '{}'",
                    kind as char
                ),
            });
        }
        // GNU tar (`-rw-r--r-- user/group 1234 ...`) puts size at token 2;
        // BSD tar (`-rw-r--r--  0 user group 1234 ...`) puts size at token 4.
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        let size = tokens
            .get(4)
            .and_then(|s| s.parse::<u64>().ok())
            .or_else(|| tokens.get(2).and_then(|s| s.parse::<u64>().ok()))
            .unwrap_or(0);
        total_bytes = total_bytes.saturating_add(size);
        if total_bytes > MAX_EXTRACTED_ARCHIVE_BYTES {
            return Err(UpdateError::InstallerStep {
                step: step.to_string(),
                detail: format!(
                    "tar.gz archive uncompressed size exceeds {MAX_EXTRACTED_ARCHIVE_BYTES} byte limit"
                ),
            });
        }
    }

    Ok(())
}

/// Post-extraction verification ensuring no symlinks, escaping paths, excessive entry counts,
/// or oversized trees exist inside `staging_dir`.
fn verify_staging_tree_confined(staging_dir: &Path, step: &str) -> Result<(), UpdateError> {
    let canonical_root = std::fs::canonicalize(staging_dir)?;
    let mut stack = vec![canonical_root.clone()];
    let mut entries = 0usize;
    let mut total_bytes = 0u64;

    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir)? {
            let entry = entry?;
            entries += 1;
            if entries > MAX_ARCHIVE_ENTRIES {
                return Err(UpdateError::InstallerStep {
                    step: step.to_string(),
                    detail: format!("extracted archive exceeds {MAX_ARCHIVE_ENTRIES} entry limit"),
                });
            }
            let file_type = entry.file_type()?;
            let path = entry.path();
            if file_type.is_symlink() {
                return Err(UpdateError::InstallerStep {
                    step: step.to_string(),
                    detail: format!("extracted archive contains a symlink: {}", path.display()),
                });
            }
            let canonical = std::fs::canonicalize(&path)?;
            if !canonical.starts_with(&canonical_root) {
                return Err(UpdateError::InstallerStep {
                    step: step.to_string(),
                    detail: format!(
                        "extracted path escapes staging directory: {}",
                        path.display()
                    ),
                });
            }
            if file_type.is_dir() {
                stack.push(canonical);
            } else if file_type.is_file() {
                let len = std::fs::symlink_metadata(&path)?.len();
                total_bytes = total_bytes.saturating_add(len);
                if total_bytes > MAX_EXTRACTED_ARCHIVE_BYTES {
                    return Err(UpdateError::InstallerStep {
                        step: step.to_string(),
                        detail: format!(
                            "extracted archive exceeds {MAX_EXTRACTED_ARCHIVE_BYTES} byte limit"
                        ),
                    });
                }
            }
        }
    }

    Ok(())
}

/// Verifies the archive is present and unpacks it into `staging_dir` for `target_os` (macOS needs
/// no unpacking step: the `.dmg` is mounted at install time).
pub fn extract_staged_update(
    archive: &Path,
    target_os: TargetOs,
    staging_dir: &Path,
) -> Result<PreparedUpdate, UpdateError> {
    if !archive.is_file() {
        return Err(UpdateError::StagedFileMissing(
            archive.display().to_string(),
        ));
    }
    if staging_dir.exists() {
        std::fs::remove_dir_all(staging_dir)?;
    }
    std::fs::create_dir_all(staging_dir)?;
    let result = (|| -> Result<PreparedUpdate, UpdateError> {
        match target_os {
            TargetOs::MacOs => Ok(PreparedUpdate::MacOsDmg {
                dmg_path: archive.to_path_buf(),
            }),
            TargetOs::Windows => {
                validate_zip_archive(archive)?;
                run_command_spec(&windows_extract_command(archive, staging_dir))?;
                verify_staging_tree_confined(staging_dir, "extract zip")?;
                let exe_path = find_file_named(
                    staging_dir,
                    &[WINDOWS_EXECUTABLE_NAME, "cue.exe", "cue-gpui.exe"],
                    3,
                )
                .ok_or_else(|| UpdateError::InstallerStep {
                    step: "extract zip".to_string(),
                    detail: format!("{WINDOWS_EXECUTABLE_NAME} was not found inside the archive"),
                })?;
                Ok(PreparedUpdate::WindowsBundle {
                    staging_dir: staging_dir.to_path_buf(),
                    exe_path,
                })
            }
            TargetOs::Linux => {
                validate_tar_gz_archive(archive)?;
                run_command_spec(&linux_extract_command(archive, staging_dir))?;
                verify_staging_tree_confined(staging_dir, "extract tar.gz")?;
                let binary_path =
                    find_file_named(staging_dir, &[LINUX_EXECUTABLE_NAME, "cue-gpui"], 3)
                        .ok_or_else(|| UpdateError::InstallerStep {
                            step: "extract tar.gz".to_string(),
                            detail: format!(
                                "{LINUX_EXECUTABLE_NAME} was not found inside the archive"
                            ),
                        })?;
                Ok(PreparedUpdate::LinuxBinary {
                    staging_dir: staging_dir.to_path_buf(),
                    binary_path,
                })
            }
        }
    })();
    if result.is_err() && target_os != TargetOs::MacOs {
        let _ = std::fs::remove_dir_all(staging_dir);
    }
    result
}

/// Installs the verified, staged update and arranges for Cue to relaunch into the new version.
///
/// * macOS: mounts the `.dmg` privately (`hdiutil attach -nobrowse -readonly -mountpoint …`),
///   verifies `Cue.app` and `codesign --verify --deep --strict`, copies the bundle out with
///   `ditto`, detaches the image, then launches a detached helper that waits for this process to
///   exit and swaps the bundle into place.
/// * Windows: extracts the `.zip` with `Expand-Archive`, writes `apply-update.ps1`, and launches
///   it detached; the helper waits for this PID, swaps `Cue.exe`, copies the remaining bundle
///   files, and starts `Cue.exe`.
/// * Linux: extracts the `.tar.gz`, tries an atomic `rename(2)` of the new binary over the running
///   one, and launches a detached helper that waits for exit and either just `exec`s the new
///   binary or swaps it in first when the rename was not possible.
/// * Development builds (anything under a Cargo `target/` directory) refuse with
///   [`UpdateError::DevelopmentBuild`] and never touch the build tree.
pub fn install_and_relaunch(
    staged_path: &Path,
    context: &InstallContext,
    current_pid: u32,
) -> Result<InstallOutcome, UpdateError> {
    match context {
        InstallContext::Development { reason } => {
            Err(UpdateError::DevelopmentBuild(reason.clone()))
        }
        InstallContext::MacOsBundle { bundle_path } => {
            #[cfg(target_os = "macos")]
            {
                macos_install::install(staged_path, bundle_path, current_pid)
            }
            #[cfg(not(target_os = "macos"))]
            {
                let _ = (staged_path, bundle_path, current_pid);
                Err(UpdateError::UnsupportedPlatform)
            }
        }
        InstallContext::WindowsExe { exe_path } => {
            #[cfg(target_os = "windows")]
            {
                windows_install::install(staged_path, exe_path, current_pid)
            }
            #[cfg(not(target_os = "windows"))]
            {
                let _ = (staged_path, exe_path, current_pid);
                Err(UpdateError::UnsupportedPlatform)
            }
        }
        InstallContext::LinuxExe { exe_path } => {
            #[cfg(target_os = "linux")]
            {
                linux_install::install(staged_path, exe_path, current_pid)
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = (staged_path, exe_path, current_pid);
                Err(UpdateError::UnsupportedPlatform)
            }
        }
    }
}

#[cfg(target_os = "macos")]
mod macos_install {
    use super::*;

    pub(super) fn install(
        staged_dmg: &Path,
        current_bundle: &Path,
        current_pid: u32,
    ) -> Result<InstallOutcome, UpdateError> {
        let home = std::env::var_os("HOME").map(PathBuf::from);
        let plan = macos_install_plan(staged_dmg, current_bundle, home.as_deref(), current_pid);
        let result = (|| -> Result<InstallOutcome, UpdateError> {
            prepare_macos_staging(&plan, &mut |command| {
                let output = Command::new(&command.program)
                    .args(&command.args)
                    .stdin(Stdio::null())
                    .output()
                    .map_err(|err| UpdateError::InstallerStep {
                        step: command.program.clone(),
                        detail: err.to_string(),
                    })?;
                if output.status.success() {
                    return Ok(());
                }
                let stderr = String::from_utf8_lossy(&output.stderr);
                let stdout = String::from_utf8_lossy(&output.stdout);
                let detail = if stderr.trim().is_empty() {
                    stdout
                } else {
                    stderr
                };
                Err(UpdateError::InstallerStep {
                    step: command.program.clone(),
                    detail: truncate_message(detail.trim()),
                })
            })?;
            std::fs::write(&plan.helper_script, macos_swap_script(&plan))?;
            spawn_detached_shell(&plan.helper_script)?;
            Ok(InstallOutcome {
                helper_script: plan.helper_script.clone(),
                relaunch_target: plan.relaunch_binary.clone(),
            })
        })();
        if result.is_err() {
            let _ = std::fs::remove_dir_all(&plan.staging_dir);
        }
        result
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn spawn_detached_shell(script: &Path) -> Result<(), UpdateError> {
    use std::os::unix::process::CommandExt as _;

    Command::new("/bin/sh")
        .arg(script)
        .current_dir("/")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .process_group(0)
        .spawn()
        .map(|_| ())
        .map_err(|err| UpdateError::InstallerStep {
            step: "launch update helper".to_string(),
            detail: err.to_string(),
        })
}

#[cfg(target_os = "windows")]
mod windows_install {
    use super::*;
    use std::os::windows::process::CommandExt as _;

    const DETACHED_PROCESS: u32 = 0x0000_0008;
    const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    pub(super) fn install(
        staged_zip: &Path,
        current_exe: &Path,
        current_pid: u32,
    ) -> Result<InstallOutcome, UpdateError> {
        let staging_root = std::env::temp_dir().join("aere-cue-updates");
        let staging_dir = update_staging_dir(&staging_root, TargetOs::Windows, current_pid);
        let prepared = extract_staged_update(staged_zip, TargetOs::Windows, &staging_dir)?;
        let PreparedUpdate::WindowsBundle {
            staging_dir,
            exe_path,
        } = prepared
        else {
            return Err(UpdateError::InstallLocationUnknown);
        };
        let plan = windows_install_plan(
            staged_zip,
            current_exe,
            &staging_dir,
            &exe_path,
            current_pid,
        );
        std::fs::write(&plan.helper_script, windows_update_script(&plan))?;
        let command = windows_helper_command(&plan);
        Command::new(&command.program)
            .args(&command.args)
            .current_dir(std::env::temp_dir())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW)
            .spawn()
            .map_err(|err| UpdateError::InstallerStep {
                step: "launch update helper".to_string(),
                detail: err.to_string(),
            })?;
        Ok(InstallOutcome {
            helper_script: plan.helper_script.clone(),
            relaunch_target: plan.relaunch_exe.clone(),
        })
    }
}

#[cfg(target_os = "linux")]
mod linux_install {
    use super::*;
    use std::os::unix::fs::PermissionsExt as _;

    pub(super) fn install(
        staged_tar: &Path,
        current_exe: &Path,
        current_pid: u32,
    ) -> Result<InstallOutcome, UpdateError> {
        let staging_root = std::env::temp_dir();
        let extract_dir = update_staging_dir(&staging_root, TargetOs::Linux, current_pid);
        let prepared = extract_staged_update(staged_tar, TargetOs::Linux, &extract_dir)?;
        let PreparedUpdate::LinuxBinary {
            binary_path: extracted_binary,
            ..
        } = prepared
        else {
            return Err(UpdateError::InstallLocationUnknown);
        };

        // Prefer a copy beside the installed binary so `rename(2)` stays on one filesystem and
        // is atomic; fall back to the temp extraction directory when that directory is read-only.
        let exe_text = current_exe.to_string_lossy();
        let exe_parent = path_parent_str(&exe_text)
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        let binary_name = path_file_name_str(&exe_text).to_string();
        let local_stage_dir = exe_parent.join(format!(".cue-update-{current_pid}"));
        let local_copy = local_stage_dir.join(&binary_name);
        let (staged_binary, stage_dir) = match std::fs::create_dir_all(&local_stage_dir)
            .and_then(|_| std::fs::copy(&extracted_binary, &local_copy))
            .and_then(|_| {
                std::fs::set_permissions(&local_copy, std::fs::Permissions::from_mode(0o755))
            }) {
            Ok(()) => (local_copy, local_stage_dir),
            // A read-only install directory still gets the detached swap fallback from temp.
            Err(_) => (extracted_binary, extract_dir),
        };

        let mut plan = linux_install_plan(
            staged_tar,
            current_exe,
            &stage_dir,
            &staged_binary,
            current_pid,
        );
        if std::fs::rename(&staged_binary, &plan.destination_binary).is_ok() {
            plan.already_swapped = true;
        }
        std::fs::write(&plan.helper_script, linux_helper_script(&plan))?;
        spawn_detached_shell(&plan.helper_script)?;
        Ok(InstallOutcome {
            helper_script: plan.helper_script.clone(),
            relaunch_target: plan.destination_binary.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    #[test]
    fn update_search_does_not_follow_symlinks() {
        use std::os::unix::fs::symlink;
        let root = std::env::temp_dir().join(format!("cue-update-links-{}", uuid::Uuid::new_v4()));
        let outside = root.join("outside");
        let stage = root.join("stage");
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::create_dir_all(&stage).unwrap();
        std::fs::write(outside.join("cue"), b"outside").unwrap();
        symlink(outside.join("cue"), stage.join("cue")).unwrap();
        symlink(&outside, stage.join("nested")).unwrap();
        assert!(super::find_file_named(&stage, &["cue"], 3).is_none());
        std::fs::write(stage.join("cue-real"), b"inside").unwrap();
        assert_eq!(
            super::find_file_named(&stage, &["cue-real"], 3),
            Some(stage.join("cue-real"))
        );
        std::fs::remove_dir_all(root).unwrap();
    }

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
            .with_allow_insecure_loopback(true)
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
            .with_allow_insecure_loopback(true)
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
            .with_allow_insecure_loopback(true)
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
            .with_allow_insecure_loopback(true)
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
            .with_allow_insecure_loopback(true)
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
            .with_allow_insecure_loopback(true)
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
            .with_allow_insecure_loopback(true)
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
            .with_allow_insecure_loopback(true)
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
            .with_allow_insecure_loopback(true)
            .with_target_os(TargetOs::Linux);
        let info = release_info(&server, "v0.2.0", "Cue-v0.2.0-linux-x64.tar.gz");
        let err = checker.download_asset(&info).await.unwrap_err();
        assert!(matches!(
            err,
            UpdateError::ApiError { status: 404, message } if message == "missing asset"
        ));
    }

    // ---- helpers for the updater-service / installer tests --------------------------------

    fn sample_release(tag: &str) -> ReleaseInfo {
        ReleaseInfo {
            version: AppVersion::parse(tag).unwrap(),
            tag_name: tag.to_string(),
            name: format!("Aere Cue {tag}"),
            notes: "Faster ink, calmer cards.".to_string(),
            html_url: format!("https://github.com/sskarz/cue-rs/releases/tag/{tag}"),
            published_at: None,
            prerelease: tag.contains('-'),
            asset_name: format!("Cue-{tag}-macos-arm64.dmg"),
            asset_download_url: format!(
                "https://github.com/sskarz/cue-rs/releases/download/{tag}/Cue-{tag}-macos-arm64.dmg"
            ),
            asset_size: 1024,
            sha256sums_download_url: Some(format!(
                "https://github.com/sskarz/cue-rs/releases/download/{tag}/SHA256SUMS.txt"
            )),
        }
    }

    fn fresh_temp_dir(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "cue-updater-test-{name}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    // ---- state machine --------------------------------------------------------------------

    #[test]
    fn update_center_runs_the_full_happy_path() {
        let release = sample_release("v0.2.0");
        let mut center = UpdateCenter::new(true, None);
        assert_eq!(center.phase().id(), "idle");
        assert!(center.auto_check_due(1_000));

        // A manual check moves Idle -> Checking with user_initiated set.
        assert!(center.begin_check(true));
        assert_eq!(center.phase(), &UpdatePhase::Checking);
        assert!(center.is_busy());
        assert!(center.user_initiated());
        // A second check while busy is refused and changes nothing.
        assert!(!center.begin_check(false));

        // Found an update -> Available + first celebration + recorded timestamp.
        center.apply_check_outcome(Ok(UpdateStatus::UpdateAvailable(release.clone())), 1_100);
        assert_eq!(
            center.phase(),
            &UpdatePhase::Available {
                release: release.clone()
            }
        );
        assert_eq!(center.last_checked_at(), Some(1_100));
        assert_eq!(center.snapshot().celebration_request, 1);
        assert_eq!(center.snapshot().last_release, Some(release.clone()));
        assert!(center.phase().celebrates());

        // Available -> Downloading starts with unknown progress.
        assert!(center.begin_download());
        assert_eq!(
            center.phase(),
            &UpdatePhase::Downloading {
                release: release.clone(),
                progress: None
            }
        );
        assert!(!center.begin_download(), "cannot start a second download");

        // Progress is clamped, monotonic and throttled to whole-percent steps.
        assert!(!center.download_progress(None));
        assert!(center.download_progress(Some(0.0)));
        assert!(center.download_progress(Some(0.25)));
        assert!(
            !center.download_progress(Some(0.255)),
            "sub-1% step is ignored"
        );
        assert!(
            !center.download_progress(Some(0.20)),
            "regressions are ignored"
        );
        assert!(center.download_progress(Some(0.505)));
        assert!(center.download_progress(Some(7.5)), "clamped to 1.0");
        assert_eq!(
            center.phase(),
            &UpdatePhase::Downloading {
                release: release.clone(),
                progress: Some(1.0)
            }
        );

        // Downloading -> Verifying -> ReadyToInstall (second celebration) -> Installing.
        assert!(center.begin_verifying());
        assert_eq!(
            center.phase(),
            &UpdatePhase::Verifying {
                release: release.clone()
            }
        );
        let staged = PathBuf::from("/tmp/cue-updates/Cue-v0.2.0-macos-arm64.dmg");
        assert!(center.mark_ready(staged.clone()));
        assert_eq!(
            center.phase(),
            &UpdatePhase::ReadyToInstall {
                release: release.clone(),
                staged_path: staged
            }
        );
        assert_eq!(center.snapshot().celebration_request, 2);
        assert!(center.begin_installing());
        assert_eq!(center.phase(), &UpdatePhase::Installing);
        // Installing ignores failures and dismissals so the helper can finish the swap.
        assert!(!center.fail("too late"));
        assert!(!center.dismiss());
        assert_eq!(center.phase(), &UpdatePhase::Installing);
    }

    #[test]
    fn update_center_keeps_scheduled_failures_quiet_and_surfaces_manual_errors() {
        let mut center = UpdateCenter::new(true, None);

        // Scheduled check fails -> back to Idle, no error card, timestamp still recorded.
        assert!(center.begin_check(false));
        center.apply_check_outcome(Err("offline".to_string()), 2_000);
        assert_eq!(center.phase(), &UpdatePhase::Idle);
        assert_eq!(center.last_checked_at(), Some(2_000));
        assert!(!center.auto_check_due(2_000 + AUTO_CHECK_INTERVAL_SECS - 1));
        assert!(center.auto_check_due(2_000 + AUTO_CHECK_INTERVAL_SECS));

        // Scheduled check finds nothing → quiet Idle (no "You're up to date" card), timestamp set.
        assert!(center.begin_check(false));
        center.apply_check_outcome(Ok(UpdateStatus::UpToDate), 2_050);
        assert_eq!(center.phase(), &UpdatePhase::Idle);
        assert_eq!(center.last_checked_at(), Some(2_050));
        // A scheduled check that finds an update still offers it.
        let release = sample_release("v0.2.0");
        assert!(center.begin_check(false));
        center.apply_check_outcome(Ok(UpdateStatus::UpdateAvailable(release.clone())), 2_060);
        assert_eq!(
            center.phase(),
            &UpdatePhase::Available {
                release: release.clone()
            }
        );
        assert_eq!(center.snapshot().celebration_request, 1);
        assert!(center.dismiss());
        // Manual checks do show "You're up to date".
        assert!(center.begin_check(true));
        center.apply_check_outcome(Ok(UpdateStatus::UpToDate), 2_070);
        assert_eq!(center.phase(), &UpdatePhase::UpToDate { checked_at: 2_070 });
        assert!(center.dismiss());

        // Manual check fails -> Error with the message kept to one short line.
        assert!(center.begin_check(true));
        center.apply_check_outcome(
            Err("offline\n\n  check  your\tconnection".to_string()),
            2_100,
        );
        assert_eq!(
            center.phase(),
            &UpdatePhase::Error("offline check your connection".to_string())
        );
        assert_eq!(
            center.snapshot().phase,
            UpdatePhase::Error("offline check your connection".to_string())
        );
        // Dismissing the error returns to Idle.
        assert!(center.dismiss());
        assert_eq!(center.phase(), &UpdatePhase::Idle);
        assert!(!center.user_initiated());
    }

    #[test]
    fn update_center_up_to_date_auto_hides_only_for_the_same_check() {
        let mut center = UpdateCenter::new(true, None);
        assert!(center.begin_check(true));
        center.apply_check_outcome(Ok(UpdateStatus::UpToDate), 3_000);
        assert_eq!(center.phase(), &UpdatePhase::UpToDate { checked_at: 3_000 });
        assert!(!center.phase().is_busy());
        // A stale timer from an older check does nothing.
        assert!(!center.auto_hide_up_to_date(2_999));
        assert_eq!(center.phase(), &UpdatePhase::UpToDate { checked_at: 3_000 });
        // The matching timer hides the card and clears user_initiated.
        assert!(center.auto_hide_up_to_date(3_000));
        assert_eq!(center.phase(), &UpdatePhase::Idle);
        assert!(!center.user_initiated());
    }

    #[test]
    fn update_center_cancels_downloads_and_rejects_invalid_transitions() {
        let release = sample_release("v0.2.0");
        let mut center = UpdateCenter::new(true, None);
        // Invalid transitions from Idle are no-ops.
        assert!(!center.begin_download());
        assert!(!center.begin_verifying());
        assert!(!center.mark_ready(PathBuf::from("/tmp/x")));
        assert!(!center.begin_installing());
        assert!(!center.cancel_download());
        assert!(!center.auto_hide_up_to_date(0));
        assert!(!center.cancel());

        // Cancelling a check in flight returns to Idle (the runtime drops the late result).
        assert!(center.begin_check(true));
        assert!(center.cancel());
        assert_eq!(center.phase(), &UpdatePhase::Idle);
        assert!(!center.user_initiated());

        assert!(center.begin_check(true));
        center.apply_check_outcome(Ok(UpdateStatus::UpdateAvailable(release.clone())), 10);
        assert!(center.begin_download());
        assert!(center.cancel_download());
        assert_eq!(center.phase(), &UpdatePhase::Idle);
        assert!(!center.user_initiated());

        // A failure returns the phase to Error and release lookups still work meanwhile.
        assert!(center.begin_check(true));
        center.apply_check_outcome(Ok(UpdateStatus::UpdateAvailable(release.clone())), 20);
        assert_eq!(center.phase().release(), Some(&release));
        assert!(center.fail("disk full"));
        assert_eq!(center.phase(), &UpdatePhase::Error("disk full".to_string()));
        assert!(center.fail("still failing"));
        assert!(center.dismiss());
        assert_eq!(center.phase(), &UpdatePhase::Idle);
    }

    #[test]
    fn scheduled_checks_never_clobber_an_offer_or_a_staged_install() {
        let release = sample_release("v0.2.0");
        let mut center = UpdateCenter::new(true, None);
        assert!(center.begin_check(false));
        center.apply_check_outcome(Ok(UpdateStatus::UpdateAvailable(release.clone())), 100);

        // Automatic checks leave an untouched offer alone; an explicit check may refresh it.
        assert!(!center.begin_check(false));
        assert!(center.begin_check(true));
        assert_eq!(center.phase(), &UpdatePhase::Checking);
        center.apply_check_outcome(Ok(UpdateStatus::UpdateAvailable(release.clone())), 200);

        // Once staged, even manual checks wait until the update is installed or dismissed.
        assert!(center.begin_download());
        assert!(center.begin_verifying());
        assert!(center.mark_ready(PathBuf::from("/tmp/Cue.dmg")));
        assert!(!center.begin_check(false));
        assert!(!center.begin_check(true));
        assert_eq!(center.phase().id(), "ready_to_install");
        assert!(
            !center.cancel_download(),
            "a staged install is not a cancellation"
        );
        // "Later" hides the staged card; the next explicit check offers the update again.
        assert!(center.dismiss());
        assert_eq!(center.phase(), &UpdatePhase::Idle);
        assert!(center.begin_check(true));
    }

    #[test]
    fn auto_check_respects_preference_interval_and_persisted_timestamp() {
        let mut center = UpdateCenter::new(true, Some(10_000));
        assert!(!center.auto_check_due(10_000));
        assert!(!center.auto_check_due(10_000 + AUTO_CHECK_INTERVAL_SECS - 1));
        assert!(center.auto_check_due(10_000 + AUTO_CHECK_INTERVAL_SECS));
        // Clock skew (timestamp in the future) simply waits for the interval to pass.
        assert!(!center.auto_check_due(5_000));

        center.set_auto_check_updates(false);
        assert!(!center.auto_check_due(99_999_999));
        let mut fresh = UpdateCenter::new(false, None);
        assert!(!fresh.auto_check_due(unix_now()));
        fresh.set_auto_check_updates(true);
        assert!(fresh.auto_check_due(unix_now()));
        fresh.set_last_checked_at(Some(500));
        assert!(!fresh.auto_check_due(600));
        assert_eq!(fresh.snapshot().last_checked_at, Some(500));
    }

    #[test]
    fn snapshot_round_trips_through_from_snapshot_for_ui_replay() {
        let release = sample_release("v0.3.0");
        let mut center = UpdateCenter::new(false, Some(77));
        assert!(center.begin_check(false));
        center.apply_check_outcome(Ok(UpdateStatus::UpdateAvailable(release.clone())), 77);
        let snapshot = center.snapshot();
        assert_eq!(snapshot.phase.id(), "available");
        assert!(!snapshot.auto_check_updates);
        assert_eq!(snapshot.last_checked_at, Some(77));
        assert_eq!(snapshot.celebration_request, 1);
        assert_eq!(snapshot.last_release.as_ref(), Some(&release));

        // The UI replays the "Download & Install" click on a copy of the snapshot.
        let mut replay = UpdateCenter::from_snapshot(&snapshot);
        assert!(replay.begin_download());
        assert_eq!(replay.phase().id(), "downloading");
        assert!(!replay.snapshot().auto_check_updates);
        assert_eq!(replay.snapshot().last_checked_at, Some(77));
        assert_eq!(replay.snapshot().celebration_request, 1);
        // The original snapshot is untouched.
        assert_eq!(center.phase().id(), "available");
    }

    #[tokio::test]
    async fn friendly_errors_and_truncation_are_one_short_line() {
        let long = format!("line one\nline two\t{}", "x".repeat(400));
        let truncated = truncate_message(&long);
        assert!(truncated.starts_with("line one line two "));
        assert_eq!(truncated.chars().count(), MAX_UPDATE_MESSAGE_CHARS);
        assert!(truncated.ends_with('…'));
        assert!(!truncated.contains('\n'));
        assert_eq!(truncate_message("  short \n message "), "short message");
        assert_eq!(truncate_message(""), "");

        let network_error = UpdateError::Http(
            reqwest::Client::builder()
                .timeout(Duration::from_millis(200))
                .build()
                .unwrap()
                .get("http://127.0.0.1:1/never")
                .send()
                .await
                .unwrap_err(),
        );
        // The error kind is connect/request/timeout; the friendly copy covers all three.
        assert_eq!(
            friendly_update_error(&network_error),
            "Cue couldn't reach the update server. Check your connection."
        );
        assert_eq!(
            friendly_update_error(&UpdateError::MissingChecksum("a.dmg".to_string())),
            "release asset 'a.dmg' is not listed in SHA256SUMS.txt"
        );
    }

    // ---- incremental SHA-256 + streaming download ---------------------------------------

    #[test]
    fn incremental_sha256_matches_one_shot_across_chunk_boundaries() {
        let cases: Vec<Vec<u8>> = vec![
            Vec::new(),
            b"abc".to_vec(),
            vec![b'a'; 55],
            vec![b'a'; 56],
            vec![b'a'; 63],
            vec![b'a'; 64],
            vec![b'a'; 65],
            vec![b'a'; 119],
            vec![b'a'; 128],
            (0..2000u32).map(|i| (i % 251) as u8).collect(),
        ];
        for data in cases {
            let expected = sha256_hex(&data);
            for chunk_size in [1usize, 2, 7, 55, 56, 63, 64, 65, 128, 1000] {
                let mut hasher = Sha256::new();
                for chunk in data.chunks(chunk_size) {
                    hasher.update(chunk);
                }
                assert_eq!(
                    hasher.finalize_hex(),
                    expected,
                    "chunk size {chunk_size} over {} bytes",
                    data.len()
                );
            }
        }
        // Interleaved updates of unequal sizes and alternating zero-length writes.
        let mut hasher = Sha256::new();
        hasher.update(b"");
        hasher.update(b" ab");
        hasher.update(b"");
        hasher.update(b"c ");
        hasher.update(b"def");
        assert_eq!(hasher.finalize_hex(), sha256_hex(b" abc def"));
    }

    #[test]
    fn download_progress_fraction_handles_known_and_unknown_totals() {
        assert_eq!(
            DownloadProgress {
                received: 50,
                total: Some(200)
            }
            .fraction(),
            Some(0.25)
        );
        assert_eq!(
            DownloadProgress {
                received: 300,
                total: Some(200)
            }
            .fraction(),
            Some(1.0)
        );
        assert_eq!(
            DownloadProgress {
                received: 5,
                total: None
            }
            .fraction(),
            None
        );
        assert_eq!(
            DownloadProgress {
                received: 5,
                total: Some(0)
            }
            .fraction(),
            None
        );
    }

    #[tokio::test]
    async fn streaming_download_reports_progress_and_writes_verified_file() {
        let asset_bytes: Vec<u8> = (0..300_000u32).map(|i| (i % 253) as u8).collect();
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
            .with_allow_insecure_loopback(true)
            .with_target_os(TargetOs::MacOs);
        let info = release_info(&server, "v0.2.0", "Cue-v0.2.0-macos-arm64.dmg");
        let dir = fresh_temp_dir("stream-ok");
        let dest = dir.join("nested").join("Cue-v0.2.0-macos-arm64.dmg");
        let mut events: Vec<DownloadProgress> = Vec::new();
        let verified = checker
            .download_and_verify_asset_to_file(&info, &dest, |progress| events.push(progress))
            .await
            .unwrap();

        assert_eq!(verified.path, dest);
        assert_eq!(verified.bytes, asset_bytes.len() as u64);
        assert_eq!(verified.sha256, digest);
        assert_eq!(std::fs::read(&dest).unwrap(), asset_bytes);

        // Progress: starts at 0, stays monotonic, reports whole-percent steps, ends at 100%.
        assert_eq!(events.first().unwrap().received, 0);
        assert!(
            events.len() >= 2,
            "expected progress callbacks, got {events:?}"
        );
        let mut last_percent = -1i32;
        for event in &events {
            assert_eq!(event.total, Some(asset_bytes.len() as u64));
            let percent = (event.fraction().unwrap() * 100.0).round() as i32;
            assert!(
                percent >= last_percent,
                "progress went backwards: {events:?}"
            );
            if last_percent >= 0 && percent < 100 {
                assert!(
                    percent - last_percent >= 1,
                    "progress callbacks were not throttled to whole percent: {events:?}"
                );
            }
            last_percent = percent;
        }
        let last = events.last().unwrap();
        assert_eq!(last.received, asset_bytes.len() as u64);
        assert_eq!(last.fraction(), Some(1.0));
        let requests = server.request_lines();
        assert_eq!(requests.len(), 2);
        assert!(requests[0].contains("SHA256SUMS.txt"));
        assert!(requests[1].contains("Cue-v0.2.0-macos-arm64.dmg"));
    }

    #[tokio::test]
    async fn streaming_download_fails_closed_on_tampering_and_removes_partial_file() {
        let expected = b"authentic payload".to_vec();
        let tampered = b"tampered payload!".to_vec();
        let digest = sha256_hex(&expected);
        let manifest = format!("{digest}  Cue-v0.2.0-macos-arm64.dmg\n");
        let server = FakeHttpServer::start(|_| {
            vec![
                FakeResponse::text(&manifest),
                FakeResponse::new(200, tampered.clone()),
            ]
        });
        let checker = UpdateChecker::new(AppVersion::parse("0.1.0").unwrap())
            .with_client(local_client())
            .with_allow_insecure_loopback(true)
            .with_target_os(TargetOs::MacOs);
        let info = release_info(&server, "v0.2.0", "Cue-v0.2.0-macos-arm64.dmg");
        let dir = fresh_temp_dir("stream-tamper");
        let dest = dir.join("Cue.dmg");
        let err = checker
            .download_and_verify_asset_to_file(&info, &dest, |_| {})
            .await
            .unwrap_err();
        match err {
            UpdateError::ChecksumMismatch {
                expected: expected_hex,
                actual,
            } => {
                assert_eq!(expected_hex, digest);
                assert_eq!(actual, sha256_hex(&tampered));
            }
            other => panic!("expected ChecksumMismatch, got {other:?}"),
        }
        assert!(!dest.exists(), "tampered download must be deleted");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn streaming_download_fails_closed_without_manifest_or_matching_entry() {
        // Manifest missing the asset: no asset download is attempted at all.
        let manifest = format!("{}  other.bin\n", "c".repeat(64));
        let server = FakeHttpServer::start(|_| vec![FakeResponse::text(&manifest)]);
        let checker = UpdateChecker::new(AppVersion::parse("0.1.0").unwrap())
            .with_client(local_client())
            .with_allow_insecure_loopback(true)
            .with_target_os(TargetOs::MacOs);
        let info = release_info(&server, "v0.2.0", "Cue-v0.2.0-macos-arm64.dmg");
        let dir = fresh_temp_dir("stream-missing");
        let dest = dir.join("Cue.dmg");
        let err = checker
            .download_and_verify_asset_to_file(&info, &dest, |_| {})
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            UpdateError::MissingChecksum(name) if name == "Cue-v0.2.0-macos-arm64.dmg"
        ));
        assert!(!dest.exists());
        assert_eq!(server.request_lines().len(), 1);

        // Release without SHA256SUMS.txt: rejected before any HTTP request.
        let mut no_manifest = info.clone();
        no_manifest.sha256sums_download_url = None;
        let err = checker
            .download_and_verify_asset_to_file(&no_manifest, &dest, |_| {})
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            UpdateError::MissingChecksumManifest(tag) if tag == "v0.2.0"
        ));
        assert!(!dest.exists());

        // Manifest fetch failing with 404: also fails closed.
        let server = FakeHttpServer::start(|_| vec![FakeResponse::new(404, "no such manifest")]);
        let info = release_info(&server, "v0.2.0", "Cue-v0.2.0-macos-arm64.dmg");
        let err = checker
            .download_and_verify_asset_to_file(&info, &dest, |_| {})
            .await
            .unwrap_err();
        assert!(matches!(err, UpdateError::ApiError { status: 404, .. }));
        assert!(!dest.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn streaming_download_rejects_oversized_declared_length_before_writing() {
        let server = FakeHttpServer::start(|_| {
            vec![
                FakeResponse::text(&format!("{}  big.dmg\n", "d".repeat(64))),
                FakeResponse::new(200, Vec::<u8>::new())
                    .with_declared_len(MAX_RELEASE_ASSET_BYTES as u64 + 1),
            ]
        });
        let checker = UpdateChecker::new(AppVersion::parse("0.1.0").unwrap())
            .with_client(local_client())
            .with_allow_insecure_loopback(true)
            .with_target_os(TargetOs::MacOs);
        let info = release_info(&server, "v0.2.0", "big.dmg");
        let dir = fresh_temp_dir("stream-oversize");
        let dest = dir.join("big.dmg");
        let err = checker
            .download_and_verify_asset_to_file(&info, &dest, |_| {})
            .await
            .unwrap_err();
        assert!(matches!(err, UpdateError::AssetTooLarge { .. }));
        assert!(!dest.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ---- install context + development guard --------------------------------------------

    #[test]
    fn dev_build_paths_are_detected_for_every_platform_layout() {
        for path in [
            "/Users/me/cue-rs/target/release/cue-gpui",
            "/Users/me/cue-rs/target/debug/cue-gpui",
            "/Users/me/cue-rs/target/aarch64-apple-darwin/release/cue-gpui",
            "C:\\Users\\me\\cue-rs\\target\\release\\Cue.exe",
            "C:\\Users\\me\\cue-rs\\target\\x86_64-pc-windows-msvc\\debug\\Cue.exe",
            "/home/me/cue-rs/target/release/cue",
            "/home/me/cue-rs/target/aarch64-unknown-linux-gnu/release/cue",
            "target/release/cue",
            "/Users/me/cue-rs/target/debug/deps/cue_gpui-abcdef",
        ] {
            let reason = dev_build_reason(Path::new(path)).unwrap_or_else(|| {
                panic!("expected development build guard for {path}");
            });
            assert!(reason.contains("won't replace itself"), "{reason}");
            assert!(reason.contains("GitHub"), "{reason}");
        }

        for path in [
            "/Applications/Cue.app/Contents/MacOS/Cue",
            "/Users/me/Applications/Cue.app/Contents/MacOS/Cue",
            "C:\\Users\\me\\AppData\\Local\\Programs\\Cue\\Cue.exe",
            "/home/me/.local/bin/cue",
            "/usr/bin/cue",
            "/opt/cue/targets/cue",
        ] {
            assert_eq!(dev_build_reason(Path::new(path)), None, "{path}");
        }
    }

    #[test]
    fn dev_build_guard_also_flags_a_cargo_workspace_target_dir_with_custom_profile() {
        let workspace = fresh_temp_dir("dev-guard");
        std::fs::write(workspace.join("Cargo.toml"), "[workspace]\n").unwrap();
        let custom_profile = workspace.join("target").join("custom-profile");
        std::fs::create_dir_all(&custom_profile).unwrap();
        let exe = custom_profile.join("cue");
        std::fs::write(&exe, b"binary").unwrap();

        assert!(dev_build_reason(&exe).is_some());
        assert!(matches!(
            InstallContext::detect(&exe, TargetOs::Linux),
            InstallContext::Development { .. }
        ));
        let _ = std::fs::remove_dir_all(&workspace);
    }

    #[test]
    fn install_context_detects_installed_layouts_per_platform() {
        assert_eq!(
            InstallContext::detect(
                Path::new("/Applications/Cue.app/Contents/MacOS/Cue"),
                TargetOs::MacOs
            ),
            InstallContext::MacOsBundle {
                bundle_path: PathBuf::from("/Applications/Cue.app")
            }
        );
        assert_eq!(
            InstallContext::detect(
                Path::new("/Users/me/Applications/Cue.app/Contents/MacOS/Cue"),
                TargetOs::MacOs
            ),
            InstallContext::MacOsBundle {
                bundle_path: PathBuf::from("/Users/me/Applications/Cue.app")
            }
        );
        assert_eq!(
            InstallContext::detect(
                Path::new("C:\\Users\\me\\AppData\\Local\\Programs\\Cue\\Cue.exe"),
                TargetOs::Windows
            ),
            InstallContext::WindowsExe {
                exe_path: PathBuf::from("C:\\Users\\me\\AppData\\Local\\Programs\\Cue\\Cue.exe")
            }
        );
        assert_eq!(
            InstallContext::detect(Path::new("/home/me/.local/bin/cue"), TargetOs::Linux),
            InstallContext::LinuxExe {
                exe_path: PathBuf::from("/home/me/.local/bin/cue")
            }
        );

        // Cargo builds are always classified as Development, never as installable layout.
        for (path, os) in [
            ("/Users/me/cue-rs/target/release/cue-gpui", TargetOs::MacOs),
            (
                "C:\\Users\\me\\cue-rs\\target\\release\\Cue.exe",
                TargetOs::Windows,
            ),
            ("/home/me/cue-rs/target/release/cue", TargetOs::Linux),
        ] {
            let context = InstallContext::detect(Path::new(path), os);
            assert!(context.is_development(), "{path}");
            assert!(context.development_reason().is_some());
            assert!(matches!(
                install_and_relaunch(Path::new("/tmp/whatever"), &context, 42),
                Err(UpdateError::DevelopmentBuild(_))
            ));
        }

        // Bare binaries outside an .app bundle / with non-executable names are not installed layouts.
        assert!(
            InstallContext::detect(Path::new("/tmp/cue-gpui"), TargetOs::MacOs).is_development()
        );
        assert!(
            InstallContext::detect(Path::new("/tmp/README.md"), TargetOs::Windows).is_development()
        );
        assert!(
            InstallContext::detect(Path::new("/tmp/installer.sh"), TargetOs::Linux)
                .is_development()
        );
        assert!(
            !InstallContext::detect(Path::new("/tmp/cue-gpui"), TargetOs::Linux).is_development()
        );
    }

    // ---- macOS installer ----------------------------------------------------------------

    #[test]
    fn macos_destination_updates_in_place_or_moves_relocated_copies_to_applications() {
        let home = Path::new("/Users/me");
        for (current, expected) in [
            ("/Applications/Cue.app", "/Applications/Cue.app"),
            (
                "/Users/me/Applications/Cue.app",
                "/Users/me/Applications/Cue.app",
            ),
            ("/Users/me/Downloads/Cue.app", "/Applications/Cue.app"),
            ("/Users/me/Desktop/Cue.app", "/Applications/Cue.app"),
            ("/Users/Volumes/Cue/Cue.app", "/Applications/Cue.app"),
            (
                "/private/var/folders/x/AppTranslocation/ABC/d/Cue.app",
                "/Applications/Cue.app",
            ),
            ("/opt/custom/Cue.app", "/opt/custom/Cue.app"),
        ] {
            assert_eq!(
                macos_destination_app(Path::new(current), Some(home)),
                PathBuf::from(expected),
                "{current}"
            );
        }
        // Without a home directory the user-level Applications folder cannot be recognised,
        // so the bundle updates in place rather than being guessed into /Applications.
        assert_eq!(
            macos_destination_app(Path::new("/Users/me/Applications/Cue.app"), None),
            PathBuf::from("/Users/me/Applications/Cue.app")
        );
    }

    #[test]
    fn macos_plan_and_commands_match_the_documented_installer_sequence() {
        let plan = macos_install_plan(
            Path::new("/tmp/updates/Cue-v0.2.0-macos-arm64.dmg"),
            Path::new("/Applications/Cue.app"),
            Some(Path::new("/Users/me")),
            4321,
        );
        assert_eq!(plan.destination_app, Path::new("/Applications/Cue.app"));
        assert_eq!(
            plan.staging_dir,
            Path::new("/Applications/.cue-update-4321")
        );
        assert_eq!(
            plan.mount_point,
            Path::new("/Applications/.cue-update-4321/mnt")
        );
        assert_eq!(
            plan.staged_app,
            Path::new("/Applications/.cue-update-4321/Cue.app")
        );
        assert_eq!(
            plan.backup_app,
            Path::new("/Applications/.cue-update-4321/Cue.app.backup")
        );
        assert_eq!(
            plan.relaunch_binary,
            Path::new("/Applications/Cue.app/Contents/MacOS/Cue")
        );
        assert_eq!(plan.current_pid, 4321);

        let attach = macos_attach_command(&plan);
        assert_eq!(attach.program, "hdiutil");
        assert_eq!(
            attach.args,
            vec![
                "attach",
                "-nobrowse",
                "-readonly",
                "-mountpoint",
                "/Applications/.cue-update-4321/mnt",
                "/tmp/updates/Cue-v0.2.0-macos-arm64.dmg",
            ]
        );
        let detach = macos_detach_command(&plan);
        assert_eq!(
            detach.args,
            vec!["detach", "/Applications/.cue-update-4321/mnt", "-quiet"]
        );
        let verify = macos_codesign_verify_command(Path::new("/mnt/Cue.app"));
        assert_eq!(verify.program, "codesign");
        assert_eq!(
            verify.args,
            vec!["--verify", "--deep", "--strict", "/mnt/Cue.app"]
        );
        assert_eq!(
            macos_ditto_command(Path::new("/mnt/Cue.app"), Path::new("/stage/Cue.app")).args,
            vec!["/mnt/Cue.app", "/stage/Cue.app"]
        );
        assert_eq!(
            macos_open_command(Path::new("/Applications/Cue.app")).args,
            vec!["-n", "/Applications/Cue.app"]
        );
        assert!(
            attach
                .display()
                .contains("hdiutil attach -nobrowse -readonly")
        );

        // Paths with spaces and quotes are single-quoted for sh.
        assert_eq!(
            posix_shell_quote("/Users/me/My Apps/Cue.app"),
            "'/Users/me/My Apps/Cue.app'"
        );
        assert_eq!(posix_shell_quote("/tmp/it's"), "'/tmp/it'\\''s'");
        assert_eq!(
            posix_shell_quote("/Applications/Cue.app"),
            "/Applications/Cue.app"
        );
    }

    #[test]
    fn macos_swap_script_waits_for_exit_swaps_with_rollback_and_reopens() {
        let plan = macos_install_plan(
            Path::new("/tmp/Cue v0.2.0.dmg"),
            Path::new("/Applications/Cue.app"),
            None,
            987,
        );
        let script = macos_swap_script(&plan);
        assert!(script.starts_with("#!/bin/sh\n"));
        assert!(script.contains("CUE_PID=987"));
        assert!(script.contains("CUE_DEST=/Applications/Cue.app"));
        assert!(script.contains("CUE_STAGED=/Applications/.cue-update-987/Cue.app"));
        assert!(script.contains("CUE_BACKUP=/Applications/.cue-update-987/Cue.app.backup"));
        assert!(script.contains("while kill -0 \"$CUE_PID\" 2>/dev/null"));
        assert!(script.contains("mv \"$CUE_DEST\" \"$CUE_BACKUP\" || exit 1"));
        assert!(script.contains("if ! mv \"$CUE_STAGED\" \"$CUE_DEST\"; then"));
        assert!(
            script.contains("if [ -e \"$CUE_BACKUP\" ]; then mv \"$CUE_BACKUP\" \"$CUE_DEST\"; fi")
        );
        assert!(script.contains("open -n \"$CUE_DEST\""));
        assert!(script.contains("rm -rf \"$CUE_STAGE_DIR\""));
        // The staged disk image path never leaks into the swap script (already detached).
        assert!(!script.contains("Cue v0.2.0.dmg"));

        #[cfg(unix)]
        {
            let dir = fresh_temp_dir("mac-sh-syntax");
            let path = dir.join("swap.sh");
            std::fs::write(&path, &script).unwrap();
            let status = Command::new("/bin/sh")
                .arg("-n")
                .arg(&path)
                .status()
                .unwrap();
            assert!(
                status.success(),
                "generated macOS swap script has a syntax error"
            );
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[cfg(unix)]
    #[test]
    fn prepare_macos_staging_verifies_bundle_stages_it_and_detaches() {
        let dir = fresh_temp_dir("mac-stage");
        let dmg = dir.join("Cue-v0.2.0-macos-arm64.dmg");
        std::fs::write(&dmg, b"dmg bytes").unwrap();
        let plan = macos_install_plan(
            &dmg,
            Path::new(&dir.join("Applications").join("Cue.app")),
            None,
            55,
        );

        let mut calls: Vec<String> = Vec::new();
        let mut runner = |command: &CommandSpec| -> Result<(), UpdateError> {
            calls.push(if command.program == "hdiutil" {
                format!("hdiutil {}", command.args[0])
            } else if command.program == "codesign" {
                format!(
                    "codesign {}",
                    command
                        .args
                        .iter()
                        .find(|a| a.starts_with("--"))
                        .map(String::as_str)
                        .unwrap_or("")
                )
            } else {
                command.program.clone()
            });
            if command.program == "hdiutil" && command.args[0] == "attach" {
                // Simulate the mounted image containing a complete Cue.app bundle.
                let binary = plan
                    .mount_point
                    .join(MACOS_APP_BUNDLE_NAME)
                    .join(MACOS_BUNDLE_EXECUTABLE);
                std::fs::create_dir_all(binary.parent().unwrap()).unwrap();
                std::fs::write(&binary, b"new binary").unwrap();
            } else if command.program == "ditto" {
                let staged_binary = plan.staged_app.join(MACOS_BUNDLE_EXECUTABLE);
                std::fs::create_dir_all(staged_binary.parent().unwrap()).unwrap();
                std::fs::write(&staged_binary, b"new binary").unwrap();
            } else if command.program == "hdiutil" && command.args[0] == "detach" {
                // Simulate `hdiutil detach` emptying the mount point.
                let _ = std::fs::remove_dir_all(&plan.mount_point);
                std::fs::create_dir_all(&plan.mount_point).unwrap();
            }
            Ok(())
        };
        prepare_macos_staging(&plan, &mut runner).unwrap();
        assert_eq!(
            calls,
            vec![
                "hdiutil attach",
                "codesign --verify",
                "ditto",
                "hdiutil detach"
            ]
        );
        // Staged app is in place and the private mount point was cleaned up.
        assert!(plan.staged_app.join(MACOS_BUNDLE_EXECUTABLE).is_file());
        assert!(!plan.mount_point.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn prepare_macos_staging_still_detaches_when_codesign_fails() {
        let dir = fresh_temp_dir("mac-stage-badsig");
        let dmg = dir.join("Cue.dmg");
        std::fs::write(&dmg, b"dmg bytes").unwrap();
        let plan = macos_install_plan(&dmg, Path::new(&dir.join("Cue.app")), None, 56);

        let mut calls: Vec<String> = Vec::new();
        let mut runner = |command: &CommandSpec| -> Result<(), UpdateError> {
            calls.push(format!("{} {}", command.program, command.args[0]));
            if command.program == "hdiutil" && command.args[0] == "attach" {
                let binary = plan
                    .mount_point
                    .join(MACOS_APP_BUNDLE_NAME)
                    .join(MACOS_BUNDLE_EXECUTABLE);
                std::fs::create_dir_all(binary.parent().unwrap()).unwrap();
                std::fs::write(&binary, b"unsigned binary").unwrap();
            }
            if command.program == "hdiutil" && command.args[0] == "detach" {
                // Simulate `hdiutil detach` emptying the mount point.
                let _ = std::fs::remove_dir_all(&plan.mount_point);
                std::fs::create_dir_all(&plan.mount_point).unwrap();
            }
            if command.program == "codesign" {
                return Err(UpdateError::InstallerStep {
                    step: "codesign".to_string(),
                    detail: "code object is not signed at all".to_string(),
                });
            }
            Ok(())
        };
        let err = prepare_macos_staging(&plan, &mut runner).unwrap_err();
        assert!(matches!(
            err,
            UpdateError::InstallerStep { ref step, ref detail }
                if step == "codesign" && detail.contains("not signed")
        ));
        assert_eq!(
            calls,
            vec!["hdiutil attach", "codesign --verify", "hdiutil detach"],
            "the image must be detached and ditto skipped when signature verification fails"
        );
        assert!(!plan.staged_app.exists());
        assert!(!plan.mount_point.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn prepare_macos_staging_rejects_images_without_cue_app_or_missing_dmg() {
        let dir = fresh_temp_dir("mac-stage-empty");
        // Missing dmg: no command is run at all.
        let missing = macos_install_plan(
            &dir.join("missing.dmg"),
            Path::new(&dir.join("Cue.app")),
            None,
            57,
        );
        let mut calls = 0usize;
        let err = prepare_macos_staging(&missing, &mut |_| {
            calls += 1;
            Ok(())
        })
        .unwrap_err();
        assert!(matches!(err, UpdateError::StagedFileMissing(_)));
        assert_eq!(calls, 0);

        // Image mounts but has no Cue.app: fails at "verify bundle" and still detaches.
        let dmg = dir.join("Cue.dmg");
        std::fs::write(&dmg, b"dmg").unwrap();
        let plan = macos_install_plan(&dmg, Path::new(&dir.join("Cue.app")), None, 58);
        let mut seen: Vec<String> = Vec::new();
        let err = prepare_macos_staging(&plan, &mut |command| {
            seen.push(command.args[0].clone());
            Ok(())
        })
        .unwrap_err();
        match err {
            UpdateError::InstallerStep { step, detail } => {
                assert_eq!(step, "verify bundle");
                assert!(detail.contains("Cue.app"), "{detail}");
            }
            other => panic!("expected InstallerStep, got {other:?}"),
        }
        assert_eq!(seen, vec!["attach", "detach"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ---- Windows installer --------------------------------------------------------------

    #[test]
    fn windows_plan_commands_and_powershell_helper_hold_together() {
        let zip = Path::new("C:\\Users\\O'Brien\\AppData\\Local\\Cue\\updates\\Cue.zip");
        let exe = Path::new("C:\\Users\\O'Brien\\AppData\\Local\\Programs\\Cue\\Cue.exe");
        let staging = Path::new("C:\\Users\\O'Brien\\AppData\\Local\\Temp\\cue-update-windows-777");
        let extracted = PathBuf::from(
            "C:\\Users\\O'Brien\\AppData\\Local\\Temp\\cue-update-windows-777\\Cue.exe",
        );
        let plan = windows_install_plan(zip, exe, staging, &extracted, 777);

        assert_eq!(
            plan.destination_dir,
            Path::new("C:\\Users\\O'Brien\\AppData\\Local\\Programs\\Cue")
        );
        assert_eq!(plan.destination_exe, exe);
        assert_eq!(
            plan.backup_exe,
            Path::new("C:\\Users\\O'Brien\\AppData\\Local\\Programs\\Cue\\Cue.exe.old")
        );
        assert_eq!(
            plan.helper_script,
            Path::new(
                "C:\\Users\\O'Brien\\AppData\\Local\\Temp\\cue-update-windows-777\\apply-update.ps1"
            )
        );
        assert_eq!(plan.relaunch_exe, exe);
        assert_eq!(plan.current_pid, 777);

        assert_eq!(powershell_single_quote("O'Brien"), "'O''Brien'");

        let extract = windows_extract_command(zip, staging);
        assert_eq!(extract.program, "powershell.exe");
        assert_eq!(
            &extract.args[..6],
            &[
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-WindowStyle",
                "Hidden"
            ]
        );
        let command_text = extract.args.last().unwrap();
        assert!(command_text.starts_with("Expand-Archive -LiteralPath 'C:\\Users\\O''Brien\\AppData\\Local\\Cue\\updates\\Cue.zip'"));
        assert!(command_text.contains("-DestinationPath 'C:\\Users\\O''Brien\\AppData\\Local\\Temp\\cue-update-windows-777' -Force"));

        let helper = windows_helper_command(&plan);
        assert_eq!(
            &helper.args[..6],
            extract.args[..6]
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>()
                .as_slice()
        );
        assert_eq!(helper.args[6], "-File");
        assert!(helper.args[7].ends_with("apply-update.ps1"));

        let script = windows_update_script(&plan);
        assert!(script.contains("$ErrorActionPreference = 'Stop'"));
        assert!(
            script.contains("$cuePid = 777"),
            "PID must not collide with PowerShell's read-only $PID"
        );
        assert!(!script.contains("$pid ="));
        assert!(script.contains(
            "$cueStaging = 'C:\\Users\\O''Brien\\AppData\\Local\\Temp\\cue-update-windows-777'"
        ));
        assert!(
            script.contains("$cueDestDir = 'C:\\Users\\O''Brien\\AppData\\Local\\Programs\\Cue'")
        );
        assert!(
            script.contains(
                "$cueExe = 'C:\\Users\\O''Brien\\AppData\\Local\\Programs\\Cue\\Cue.exe'"
            )
        );
        assert!(script.contains("$cueNewExe = 'C:\\Users\\O''Brien\\AppData\\Local\\Temp\\cue-update-windows-777\\Cue.exe'"));
        assert!(script.contains(
            "$cueBackup = 'C:\\Users\\O''Brien\\AppData\\Local\\Programs\\Cue\\Cue.exe.old'"
        ));
        assert!(script.contains("Get-Process -Id $cuePid -ErrorAction SilentlyContinue"));
        assert!(script.contains("Move-Item -LiteralPath $cueExe -Destination $cueBackup -Force"));
        assert!(script.contains("Move-Item -LiteralPath $cueNewExe -Destination $cueExe -Force"));
        assert!(script.contains("Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $cueDestDir $_.Name) -Recurse -Force"));
        assert!(script.contains("Move-Item -LiteralPath $cueBackup -Destination $cueExe -Force"));
        assert!(script.contains("Remove-Item -LiteralPath $cueStaging -Recurse -Force"));
        assert!(script.contains(
            "Start-Process -FilePath 'C:\\Users\\O''Brien\\AppData\\Local\\Programs\\Cue\\Cue.exe'"
        ));
        assert!(script.contains("$_.Name -ne 'apply-update.ps1'"));
        // Balanced braces (the generator doubles literal braces).
        assert_eq!(script.matches('{').count(), script.matches('}').count());
    }

    // ---- Linux installer ----------------------------------------------------------------

    #[test]
    fn linux_plan_commands_and_helper_scripts_cover_rename_and_swap_paths() {
        // Literal POSIX paths (never host `Path::join`) so the Linux plan renders identically
        // when this test runs on a Windows runner.
        let exe = Path::new("/home/me/.local/bin/cue");
        let tar = Path::new("/tmp/updates/Cue-v0.2.0-linux-x64.tar.gz");
        let staging = Path::new("/home/me/.local/bin/.cue-update-321");
        let staged = Path::new("/home/me/.local/bin/.cue-update-321/cue");
        let mut plan = linux_install_plan(tar, exe, staging, staged, 321);
        assert_eq!(
            plan.helper_script,
            Path::new("/home/me/.local/bin/.cue-update-321/finish-update.sh")
        );
        assert!(!plan.already_swapped);

        let extract = linux_extract_command(tar, Path::new("/tmp/cue-update-linux-321"));
        assert_eq!(extract.program, "tar");
        assert_eq!(
            extract.args,
            vec![
                "-xzf",
                "/tmp/updates/Cue-v0.2.0-linux-x64.tar.gz",
                "-C",
                "/tmp/cue-update-linux-321"
            ]
        );

        // Fallback: swap after the process exits.
        let swap = linux_swap_script(&plan);
        assert!(swap.starts_with("#!/bin/sh\n"));
        assert!(swap.contains("CUE_PID=321"));
        assert!(swap.contains("CUE_BIN=/home/me/.local/bin/cue"));
        assert!(swap.contains("CUE_STAGED=/home/me/.local/bin/.cue-update-321/cue"));
        assert!(swap.contains("while kill -0 \"$CUE_PID\" 2>/dev/null"));
        assert!(swap.contains("chmod +x \"$CUE_STAGED\" || exit 1"));
        assert!(swap.contains("mv -f \"$CUE_STAGED\" \"$CUE_BIN\" || exit 1"));
        assert!(swap.contains("exec \"$CUE_BIN\" \"$@\""));
        assert_eq!(linux_helper_script(&plan), swap);

        // Fast path: the binary was already replaced atomically with rename(2).
        plan.already_swapped = true;
        let relaunch = linux_helper_script(&plan);
        assert_eq!(relaunch, linux_relaunch_script(&plan));
        assert!(relaunch.contains("exec \"$CUE_BIN\" \"$@\""));
        assert!(!relaunch.contains("mv -f"));
        assert!(!relaunch.contains("CUE_STAGED"));

        #[cfg(unix)]
        for (name, script) in [("swap.sh", swap), ("relaunch.sh", relaunch)] {
            let dir = fresh_temp_dir("linux-sh-syntax");
            let path = dir.join(name);
            std::fs::write(&path, &script).unwrap();
            let status = Command::new("/bin/sh")
                .arg("-n")
                .arg(&path)
                .status()
                .unwrap();
            assert!(
                status.success(),
                "generated Linux helper {name} has a syntax error"
            );
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[cfg(unix)]
    #[test]
    fn extract_staged_update_unpacks_a_linux_tarball_and_checks_for_the_binary() {
        let dir = fresh_temp_dir("linux-extract");
        let src = dir.join("src");
        let package = src.join("cue-linux-x64");
        std::fs::create_dir_all(package.join("assets")).unwrap();
        std::fs::write(package.join("cue"), b"#!/bin/sh\necho cue\n").unwrap();
        std::fs::write(package.join("assets").join("dmg-bg.png"), b"png").unwrap();
        let archive = dir.join("Cue-v0.2.0-linux-x64.tar.gz");
        let status = Command::new("tar")
            .arg("-czf")
            .arg(&archive)
            .arg("-C")
            .arg(&src)
            .arg("cue-linux-x64")
            .status()
            .unwrap();
        assert!(status.success());

        let staging = dir.join("extract");
        let prepared = extract_staged_update(&archive, TargetOs::Linux, &staging).unwrap();
        match prepared {
            PreparedUpdate::LinuxBinary {
                staging_dir,
                binary_path,
            } => {
                assert_eq!(staging_dir, staging);
                assert_eq!(binary_path, staging.join("cue-linux-x64").join("cue"));
                assert_eq!(
                    std::fs::read(&binary_path).unwrap(),
                    b"#!/bin/sh\necho cue\n"
                );
                assert!(
                    staging
                        .join("cue-linux-x64")
                        .join("assets")
                        .join("dmg-bg.png")
                        .is_file()
                );
            }
            other => panic!("expected LinuxBinary, got {other:?}"),
        }

        // A tarball without a cue binary is rejected with a clear installer error.
        let empty_src = dir.join("empty-src");
        std::fs::create_dir_all(empty_src.join("cue-linux-x64")).unwrap();
        std::fs::write(empty_src.join("cue-linux-x64").join("README"), b"nothing").unwrap();
        let bad_archive = dir.join("bad.tar.gz");
        let status = Command::new("tar")
            .arg("-czf")
            .arg(&bad_archive)
            .arg("-C")
            .arg(&empty_src)
            .arg("cue-linux-x64")
            .status()
            .unwrap();
        assert!(status.success());
        let err = extract_staged_update(&bad_archive, TargetOs::Linux, &dir.join("extract-bad"))
            .unwrap_err();
        assert!(
            matches!(err, UpdateError::InstallerStep { ref step, .. } if step == "extract tar.gz")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn extract_staged_update_for_macos_requires_the_dmg_and_returns_it_for_mounting() {
        let dir = fresh_temp_dir("mac-extract");
        let dmg = dir.join("Cue-v0.2.0-macos-arm64.dmg");
        let err = extract_staged_update(&dmg, TargetOs::MacOs, &dir.join("staging")).unwrap_err();
        assert!(matches!(err, UpdateError::StagedFileMissing(_)));

        std::fs::write(&dmg, b"dmg").unwrap();
        assert_eq!(
            extract_staged_update(&dmg, TargetOs::MacOs, &dir.join("staging")).unwrap(),
            PreparedUpdate::MacOsDmg {
                dmg_path: dmg.clone()
            }
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn update_staging_dir_is_scoped_by_os_and_pid() {
        let root = Path::new("/tmp/cue-updates");
        assert_eq!(
            update_staging_dir(root, TargetOs::MacOs, 12),
            Path::new("/tmp/cue-updates/cue-update-macos-12")
        );
        assert_eq!(
            update_staging_dir(root, TargetOs::Windows, 12),
            Path::new("/tmp/cue-updates/cue-update-windows-12")
        );
        assert_eq!(
            update_staging_dir(root, TargetOs::Linux, 12),
            Path::new("/tmp/cue-updates/cue-update-linux-12")
        );
    }

    #[cfg(not(target_os = "windows"))]
    #[test]
    fn install_and_relaunch_rejects_a_context_for_another_platform() {
        let context = InstallContext::WindowsExe {
            exe_path: PathBuf::from("C:\\Cue\\Cue.exe"),
        };
        let err = install_and_relaunch(Path::new("/tmp/whatever.zip"), &context, 1).unwrap_err();
        assert!(matches!(err, UpdateError::UnsupportedPlatform));
    }

    #[tokio::test]
    async fn https_is_strictly_enforced_for_releases_manifests_and_assets_by_default() {
        let checker =
            UpdateChecker::new(AppVersion::parse("0.1.0").unwrap()).with_target_os(TargetOs::Linux);

        for bad_url in [
            "http://127.0.0.1:8080/releases",
            "http://localhost:8080/releases",
            "http://example.com/releases",
            "file:///etc/passwd",
            "ftp://example.com/releases",
        ] {
            let err = checker
                .clone()
                .with_releases_url(bad_url)
                .fetch_releases()
                .await
                .unwrap_err();
            assert!(
                matches!(err, UpdateError::InsecureUrl(_)),
                "expected InsecureUrl for releases URL {bad_url}, got {err:?}"
            );

            let err = checker.fetch_sha256sums(bad_url).await.unwrap_err();
            assert!(
                matches!(err, UpdateError::InsecureUrl(_)),
                "expected InsecureUrl for manifest URL {bad_url}, got {err:?}"
            );

            let mut info = sample_release("v0.2.0");
            info.asset_download_url = bad_url.to_string();
            let err = checker.download_asset(&info).await.unwrap_err();
            assert!(
                matches!(err, UpdateError::InsecureUrl(_)),
                "expected InsecureUrl for asset URL {bad_url}, got {err:?}"
            );
        }

        // Even with test loopback opt-in, non-loopback HTTP Link pagination is rejected.
        let server = FakeHttpServer::start(|_| {
            vec![
                FakeResponse::json(&json!([
                    {"tag_name": "v0.1.5", "draft": false, "prerelease": false, "assets": []}
                ]))
                .with_header("Link", "<http://example.com/releases?page=2>; rel=\"next\""),
            ]
        });
        let loopback_checker = UpdateChecker::new(AppVersion::parse("0.1.0").unwrap())
            .with_client(local_client())
            .with_allow_insecure_loopback(true)
            .with_releases_url(server.url("/releases"));
        let err = loopback_checker.fetch_releases().await.unwrap_err();
        assert!(matches!(err, UpdateError::InsecureUrl(_)));

        // select_update ignores releases whose assets use plaintext HTTP.
        let insecure_releases = json!([
            {
                "tag_name": "v0.9.0",
                "draft": false,
                "prerelease": false,
                "assets": [
                    {
                        "name": "Cue-v0.9.0-linux-x64.tar.gz",
                        "browser_download_url": "http://example.com/Cue-v0.9.0-linux-x64.tar.gz",
                        "size": 100
                    }
                ]
            }
        ]);
        let parsed: Vec<GitHubRelease> = serde_json::from_value(insecure_releases).unwrap();
        assert_eq!(
            checker.select_update(&parsed).unwrap(),
            UpdateStatus::UpToDate
        );
    }

    #[test]
    fn powershell_single_quote_escapes_unicode_smart_quotes() {
        let injected = "C:\\Users\\a\u{2019};calc.exe;\u{2018}b\u{201A}c\u{201B}";
        let quoted = powershell_single_quote(injected);
        assert!(quoted.starts_with('\'') && quoted.ends_with('\''));
        assert!(quoted.contains("\u{2019}\u{2019}"));
        assert!(quoted.contains("\u{2018}\u{2018}"));
        assert!(quoted.contains("\u{201A}\u{201A}"));
        assert!(quoted.contains("\u{201B}\u{201B}"));
    }

    fn build_minimal_zip(entries: &[(&str, u32, u16, u32)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for &(name, uncompressed_size, version_made_by, external_attrs) in entries {
            let local_offset = out.len() as u32;
            let name_bytes = name.as_bytes();
            // Minimal Local File Header (30 bytes + name)
            out.extend_from_slice(&[0x50, 0x4b, 0x03, 0x04]);
            out.extend_from_slice(&20u16.to_le_bytes()); // version needed
            out.extend_from_slice(&0u16.to_le_bytes()); // flags
            out.extend_from_slice(&0u16.to_le_bytes()); // compression (store)
            out.extend_from_slice(&0u16.to_le_bytes()); // mod time
            out.extend_from_slice(&0u16.to_le_bytes()); // mod date
            out.extend_from_slice(&0u32.to_le_bytes()); // crc32
            out.extend_from_slice(&0u32.to_le_bytes()); // compressed size
            out.extend_from_slice(&uncompressed_size.to_le_bytes());
            out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // extra len
            out.extend_from_slice(name_bytes);

            // Central Directory File Header (46 bytes + name)
            cd.extend_from_slice(&[0x50, 0x4b, 0x01, 0x02]);
            cd.extend_from_slice(&version_made_by.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes()); // version needed
            cd.extend_from_slice(&0u16.to_le_bytes()); // flags
            cd.extend_from_slice(&0u16.to_le_bytes()); // compression
            cd.extend_from_slice(&0u16.to_le_bytes()); // mod time
            cd.extend_from_slice(&0u16.to_le_bytes()); // mod date
            cd.extend_from_slice(&0u32.to_le_bytes()); // crc32
            cd.extend_from_slice(&0u32.to_le_bytes()); // compressed size
            cd.extend_from_slice(&uncompressed_size.to_le_bytes());
            cd.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes()); // extra len
            cd.extend_from_slice(&0u16.to_le_bytes()); // comment len
            cd.extend_from_slice(&0u16.to_le_bytes()); // disk start
            cd.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
            cd.extend_from_slice(&external_attrs.to_le_bytes());
            cd.extend_from_slice(&local_offset.to_le_bytes());
            cd.extend_from_slice(name_bytes);
        }
        let cd_offset = out.len() as u32;
        let cd_size = cd.len() as u32;
        out.extend_from_slice(&cd);
        // End of Central Directory (22 bytes)
        out.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06]);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    #[test]
    fn validate_zip_archive_blocks_zip_slip_symlinks_and_bombs() {
        let dir = fresh_temp_dir("zip-validate");

        let ok_zip = dir.join("ok.zip");
        std::fs::write(&ok_zip, build_minimal_zip(&[("Cue/Cue.exe", 1024, 0, 0)])).unwrap();
        validate_zip_archive(&ok_zip).unwrap();

        for (label, entries) in [
            ("dotdot", vec![("../evil.exe", 10, 0, 0)]),
            ("abs", vec![("/etc/passwd", 10, 0, 0)]),
            ("drive", vec![("C:\\evil.exe", 10, 0, 0)]),
            ("symlink", vec![("Cue/link", 10, 3 << 8, 0o120777u32 << 16)]),
            ("bomb", vec![("Cue/big.bin", u32::MAX - 1, 0, 0)]),
        ] {
            let p = dir.join(format!("{label}.zip"));
            std::fs::write(&p, build_minimal_zip(&entries)).unwrap();
            assert!(
                validate_zip_archive(&p).is_err(),
                "expected validate_zip_archive to reject {label}"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn extract_staged_update_blocks_tar_symlinks() {
        use std::os::unix::fs::symlink;

        let dir = fresh_temp_dir("tar-symlink");
        let src = dir.join("src");
        std::fs::create_dir_all(&src).unwrap();
        symlink("/etc/passwd", src.join("cue")).unwrap();
        let archive = dir.join("evil.tar.gz");
        let status = Command::new("tar")
            .arg("-czf")
            .arg(&archive)
            .arg("-C")
            .arg(&src)
            .arg("cue")
            .status()
            .unwrap();
        assert!(status.success());

        let staging = dir.join("staging");
        let err = extract_staged_update(&archive, TargetOs::Linux, &staging).unwrap_err();
        assert!(
            matches!(err, UpdateError::InstallerStep { ref step, .. } if step == "validate tar.gz"),
            "expected validate tar.gz failure, got {err:?}"
        );
        assert!(!staging.exists(), "failed extraction must clean up staging");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn prepare_macos_staging_rejects_symlinked_bundle_or_binary() {
        use std::os::unix::fs::symlink;

        let dir = fresh_temp_dir("mac-stage-symlink");
        let outside = dir.join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("Cue"), b"outside").unwrap();
        let dmg = dir.join("Cue.dmg");
        std::fs::write(&dmg, b"dmg").unwrap();
        let plan = macos_install_plan(&dmg, &dir.join("Cue.app"), None, 59);

        let mut detached = false;
        let err = prepare_macos_staging(&plan, &mut |command| {
            if command.program == "hdiutil" && command.args[0] == "attach" {
                let binary = plan
                    .mount_point
                    .join(MACOS_APP_BUNDLE_NAME)
                    .join(MACOS_BUNDLE_EXECUTABLE);
                std::fs::create_dir_all(binary.parent().unwrap()).unwrap();
                symlink(outside.join("Cue"), &binary).unwrap();
            } else if command.program == "hdiutil" && command.args[0] == "detach" {
                detached = true;
                let _ = std::fs::remove_dir_all(&plan.mount_point);
                std::fs::create_dir_all(&plan.mount_point).unwrap();
            }
            Ok(())
        })
        .unwrap_err();
        assert!(
            matches!(err, UpdateError::InstallerStep { ref step, .. } if step == "verify bundle")
        );
        assert!(
            detached,
            "disk image must be detached even on symlink rejection"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
