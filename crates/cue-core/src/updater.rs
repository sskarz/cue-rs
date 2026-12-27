//! Cross-platform GitHub Releases auto-updater (`UpdateChecker`).
//!
//! Provides pure-Rust semantic version parsing and comparison with pre-release
//! ordering (`alpha < beta < rc < stable`), GitHub Releases discovery via
//! `reqwest`, per-OS release asset resolution (`macos-arm64.dmg`,
//! `windows-x64.zip`, `linux-x64.tar.gz`), and `SHA256SUMS.txt` parsing.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

use reqwest::header::{ACCEPT, HeaderMap, HeaderValue, USER_AGENT};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tracing::debug;

/// Default GitHub Releases API endpoint for Aere Cue.
pub const DEFAULT_GITHUB_RELEASES_URL: &str = "https://api.github.com/repos/sskarz/cue-rs/releases";

/// Canonical checksum manifest filename attached to GitHub Releases.
pub const SHA256SUMS_ASSET_NAME: &str = "SHA256SUMS.txt";

const GITHUB_API_VERSION_HEADER: &str = "X-GitHub-Api-Version";
const GITHUB_API_VERSION: &str = "2022-11-28";

/// Errors returned by [`AppVersion::parse`] and [`UpdateChecker`].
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
    #[error("unsupported target operating system for release assets")]
    UnsupportedPlatform,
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

    /// Returns the expected GitHub Release asset filename for a given release tag.
    pub fn expected_asset_name(self, tag: &str) -> String {
        match self {
            Self::MacOs => format!("Cue-{tag}-macos-arm64.dmg"),
            Self::Windows => format!("Cue-{tag}-windows-x64.zip"),
            Self::Linux => format!("Cue-{tag}-linux-x64.tar.gz"),
        }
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
/// `*` or `./` prefixes on filenames, and ignores blank lines, `#` comments, and
/// malformed entries.
pub fn parse_sha256sums(text: &str) -> BTreeMap<String, String> {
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

        let filename = rest
            .trim_start()
            .strip_prefix('*')
            .unwrap_or_else(|| rest.trim_start());
        let filename = filename.strip_prefix("./").unwrap_or(filename).trim();

        if filename.is_empty() {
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

/// Checks GitHub Releases for newer versions of Aere Cue and resolves the
/// matching OS release artifact and `SHA256SUMS.txt` URL.
#[derive(Debug, Clone)]
pub struct UpdateChecker {
    client: reqwest::Client,
    releases_url: String,
    current_version: AppVersion,
    include_prereleases: bool,
    target_os: Option<TargetOs>,
    user_agent: String,
}

impl UpdateChecker {
    /// Creates an [`UpdateChecker`] for `current_version`.
    ///
    /// Automatically enables `include_prereleases` when `current_version` is a
    /// pre-release (such as `-alpha` or `-beta`).
    pub fn new(current_version: AppVersion) -> Self {
        let include_prereleases = current_version.is_prerelease();
        let user_agent = format!("AereCue/{current_version}");
        Self {
            client: reqwest::Client::new(),
            releases_url: DEFAULT_GITHUB_RELEASES_URL.to_string(),
            current_version,
            include_prereleases,
            target_os: TargetOs::current(),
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
    pub fn with_target_os(mut self, target_os: TargetOs) -> Self {
        self.target_os = Some(target_os);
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

    /// Returns the configured GitHub Releases API URL.
    pub fn releases_url(&self) -> &str {
        &self.releases_url
    }

    /// Parses a raw GitHub Releases API JSON payload.
    pub fn parse_releases_json(json: &str) -> Result<Vec<GitHubRelease>, UpdateError> {
        Ok(serde_json::from_str(json)?)
    }

    /// Evaluates a list of [`GitHubRelease`] entries offline and selects the
    /// highest eligible release for the configured OS.
    pub fn select_update(&self, releases: &[GitHubRelease]) -> Result<UpdateStatus, UpdateError> {
        let target_os = self.target_os.ok_or(UpdateError::UnsupportedPlatform)?;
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

            let expected_asset = target_os.expected_asset_name(&release.tag_name);
            let Some(asset) = release.assets.iter().find(|a| a.name == expected_asset) else {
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
                .find(|a| a.name == SHA256SUMS_ASSET_NAME)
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

    /// Fetches releases from the configured GitHub Releases API endpoint.
    pub async fn fetch_releases(&self) -> Result<Vec<GitHubRelease>, UpdateError> {
        let response = self
            .client
            .get(&self.releases_url)
            .headers(self.github_headers())
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let message = response.text().await.unwrap_or_default();
            return Err(UpdateError::ApiError {
                status: status.as_u16(),
                message,
            });
        }

        let releases = response.json::<Vec<GitHubRelease>>().await?;
        Ok(releases)
    }

    /// Queries GitHub Releases and returns whether an update is available.
    pub async fn check_for_updates(&self) -> Result<UpdateStatus, UpdateError> {
        let releases = self.fetch_releases().await?;
        self.select_update(&releases)
    }

    /// Downloads and parses a `SHA256SUMS.txt` file from the given URL.
    pub async fn fetch_sha256sums(
        &self,
        url: &str,
    ) -> Result<BTreeMap<String, String>, UpdateError> {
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
                message,
            });
        }

        let text = response.text().await?;
        Ok(parse_sha256sums(&text))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    }

    #[test]
    fn auto_enables_prereleases_for_alpha_and_beta_current_versions() {
        let alpha_checker = UpdateChecker::new(AppVersion::parse("v0.1.0-alpha").unwrap());
        assert!(alpha_checker.include_prereleases());

        let beta_checker = UpdateChecker::new(AppVersion::parse("0.1.0-beta.1").unwrap());
        assert!(beta_checker.include_prereleases());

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
    }

    #[test]
    fn parses_sha256sums_manifest_formats() {
        let mac_hash = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90";
        let win_hash = "ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789";
        let linux_hash = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";

        let manifest = format!(
            "\
# Release checksums
{mac_hash}  Cue-v0.2.0-macos-arm64.dmg
{win_hash} *Cue-v0.2.0-windows-x64.zip
{linux_hash}  ./Cue-v0.2.0-linux-x64.tar.gz

not-a-valid-hash  ignored.bin
zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz  badhex.bin
"
        );

        let sums = parse_sha256sums(&manifest);
        assert_eq!(sums.len(), 3);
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
}
