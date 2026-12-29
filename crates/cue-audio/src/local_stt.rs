//! Local on-device offline Speech-to-Text (`LocalWhisperStt`) using `whisper.cpp`
//! (`whisper-cli` / `whisper-cpp`) and automatic cloud-fallback [`HybridSttProvider`].

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use tokio::process::Command;
use tracing::{debug, warn};
use uuid::Uuid;

use crate::stt::{SttConfig, SttError, SttFuture, SttProvider, TranscriptChunk, WhisperApiStt};

/// Candidate binary names searched when discovering a local `whisper.cpp` installation.
pub const WHISPER_BINARY_NAMES: &[&str] = &["whisper-cli", "whisper-cpp"];

/// Preferred GGML model filenames in priority order (best balance of speed and accuracy first).
pub const PREFERRED_MODEL_FILES: &[&str] = &[
    "ggml-base.en.bin",
    "ggml-small.en.bin",
    "ggml-tiny.en.bin",
    "ggml-base.bin",
    "ggml-small.bin",
    "ggml-tiny.bin",
    "ggml-medium.en.bin",
    "ggml-medium.bin",
];

/// macOS default model directory: `~/Library/Application Support/Aere Cue/models/`.
pub fn models_dir_for_macos(home: &Path) -> PathBuf {
    home.join("Library")
        .join("Application Support")
        .join("Aere Cue")
        .join("models")
}

/// Linux default model directory: `$XDG_DATA_HOME/aere-cue/models/` or `~/.local/share/aere-cue/models/`.
pub fn models_dir_for_linux(xdg_data_home: Option<&Path>, home: Option<&Path>) -> Option<PathBuf> {
    if let Some(xdg) = xdg_data_home
        && !xdg.as_os_str().is_empty()
    {
        return Some(xdg.join("aere-cue").join("models"));
    }
    home.filter(|h| !h.as_os_str().is_empty()).map(|h| {
        h.join(".local")
            .join("share")
            .join("aere-cue")
            .join("models")
    })
}

/// Windows default model directory: `%APPDATA%/Aere Cue/models/`.
pub fn models_dir_for_windows(appdata: &Path) -> PathBuf {
    appdata.join("Aere Cue").join("models")
}

/// Resolve the OS-specific default directory for Aere Cue GGML Whisper models.
pub fn default_models_dir() -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        std::env::var_os("HOME")
            .map(PathBuf::from)
            .filter(|p| !p.as_os_str().is_empty())
            .map(|home| models_dir_for_macos(&home))
    }
    #[cfg(target_os = "windows")]
    {
        std::env::var_os("APPDATA")
            .map(PathBuf::from)
            .filter(|p| !p.as_os_str().is_empty())
            .map(|appdata| models_dir_for_windows(&appdata))
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let xdg = std::env::var_os("XDG_DATA_HOME").map(PathBuf::from);
        let home = std::env::var_os("HOME").map(PathBuf::from);
        models_dir_for_linux(xdg.as_deref(), home.as_deref())
    }
}

/// Default maximum runtime for a local `whisper-cli` invocation before it is killed.
const DEFAULT_WHISPER_TIMEOUT: Duration = Duration::from_secs(60);

/// Returns `true` if `path` is a regular file that can be executed on this platform.
#[cfg(unix)]
fn is_executable_file(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    path.is_file()
        && path
            .metadata()
            .map(|meta| meta.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
}

/// Returns `true` if `path` is a regular file (Windows has no executable permission bit).
#[cfg(not(unix))]
fn is_executable_file(path: &Path) -> bool {
    path.is_file()
}

/// Candidate executable filenames for a base binary name on the current platform.
fn candidate_binary_filenames(base_name: &str) -> Vec<String> {
    if cfg!(windows) {
        vec![format!("{base_name}.exe"), base_name.to_string()]
    } else {
        vec![base_name.to_string()]
    }
}

/// Discover `whisper-cli` or `whisper-cpp` inside the provided list of directories.
pub fn discover_whisper_binary_in(search_dirs: &[PathBuf]) -> Option<PathBuf> {
    for dir in search_dirs {
        for base in WHISPER_BINARY_NAMES {
            for filename in candidate_binary_filenames(base) {
                let candidate = dir.join(filename);
                if is_executable_file(&candidate) {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

/// Auto-discover an installed `whisper-cli` or `whisper-cpp` binary from `PATH`
/// and standard platform installation paths (`/opt/homebrew/bin`, `/usr/local/bin`, etc.).
pub fn discover_whisper_binary() -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = std::env::var_os("PATH")
        .map(|raw| std::env::split_paths(&raw).collect())
        .unwrap_or_default();

    #[cfg(not(windows))]
    let extra_dirs: Vec<PathBuf> = {
        let mut dirs = vec![
            PathBuf::from("/opt/homebrew/bin"),
            PathBuf::from("/usr/local/bin"),
        ];
        if let Some(home) = std::env::var_os("HOME") {
            dirs.push(PathBuf::from(home).join(".local").join("bin"));
        }
        dirs
    };
    #[cfg(windows)]
    let extra_dirs: Vec<PathBuf> = vec![
        PathBuf::from("/opt/homebrew/bin"),
        PathBuf::from("/usr/local/bin"),
    ];
    for extra in extra_dirs {
        if !dirs.contains(&extra) {
            dirs.push(extra);
        }
    }

    discover_whisper_binary_in(&dirs)
}

/// Discover the best available GGML Whisper model file inside `dir`.
///
/// Checks [`PREFERRED_MODEL_FILES`] in priority order first, then falls back to any
/// `ggml-*.bin` file found in `dir` (sorted lexicographically for determinism).
pub fn discover_model_in_dir(dir: &Path) -> Option<PathBuf> {
    if !dir.is_dir() {
        return None;
    }

    for preferred in PREFERRED_MODEL_FILES {
        let candidate = dir.join(preferred);
        if candidate.is_file() {
            return Some(candidate);
        }
    }

    let mut fallback: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| {
            path.is_file()
                && path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|name| name.starts_with("ggml-") && name.ends_with(".bin"))
        })
        .collect();
    fallback.sort();
    fallback.into_iter().next()
}

/// Auto-discover a GGML model file in [`default_models_dir`].
pub fn discover_default_model() -> Option<PathBuf> {
    default_models_dir().and_then(|dir| discover_model_in_dir(&dir))
}

/// Build CLI arguments for invoking `whisper-cli` / `whisper-cpp`.
///
/// Always includes `-m <model> -f <wav> --no-timestamps -nt`, plus optional
/// language (`-l`), prompt (`--prompt`), and temperature (`-tp`) flags from [`SttConfig`].
pub fn build_whisper_cli_args(
    model_path: &Path,
    wav_path: &Path,
    config: &SttConfig,
) -> Vec<String> {
    let mut args = vec![
        "-m".to_string(),
        model_path.to_string_lossy().into_owned(),
        "-f".to_string(),
        wav_path.to_string_lossy().into_owned(),
        "--no-timestamps".to_string(),
        "-nt".to_string(),
    ];

    if let Some(ref lang) = config.language {
        let trimmed = lang.trim();
        if !trimmed.is_empty() {
            args.push("-l".to_string());
            args.push(trimmed.to_string());
        }
    }

    if let Some(ref prompt) = config.prompt {
        let trimmed = prompt.trim();
        if !trimmed.is_empty() {
            args.push("--prompt".to_string());
            args.push(trimmed.to_string());
        }
    }

    if let Some(temp) = config.temperature {
        args.push("-tp".to_string());
        args.push(format!("{temp}"));
    }

    args
}

/// Strip an optional leading timestamp bracket such as `[00:00:00.000 --> 00:00:02.500]` from a line.
fn strip_leading_timestamp(line: &str) -> &str {
    let trimmed = line.trim();
    if let Some(rest) = trimmed.strip_prefix('[')
        && let Some(end_idx) = rest.find(']')
    {
        let inside = &rest[..end_idx];
        if inside.contains("-->") {
            return rest[end_idx + 1..].trim();
        }
    }
    trimmed
}

/// Returns `true` if a token/line is a known `whisper.cpp` non-speech placeholder.
fn is_blank_audio_marker(text: &str) -> bool {
    let normalized = text.trim().to_ascii_lowercase();
    matches!(
        normalized.as_str(),
        "[blank_audio]"
            | "(blank audio)"
            | "(blank_audio)"
            | "[blank audio]"
            | "*blank_audio*"
            | "[silence]"
            | "(silence)"
            | "[no_speech]"
            | "[no speech]"
            | "(no speech)"
    )
}

/// Parse clean transcript text from `whisper-cli` stdout.
///
/// Strips any residual timestamp prefixes, drops blank-audio placeholders, and joins
/// non-empty lines with single spaces.
pub fn parse_whisper_transcript(stdout: &str) -> String {
    let mut segments = Vec::new();
    for raw_line in stdout.lines() {
        let cleaned = strip_leading_timestamp(raw_line).trim();
        if cleaned.is_empty() || is_blank_audio_marker(cleaned) {
            continue;
        }
        segments.push(cleaned);
    }
    segments
        .join(" ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// RAII guard that removes a temporary WAV file when dropped.
struct TempFileGuard {
    path: PathBuf,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Err(err) = std::fs::remove_file(&self.path)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            debug!(
                path = %self.path.display(),
                error = %err,
                "failed to remove temporary STT WAV file"
            );
        }
    }
}

/// On-device offline [`SttProvider`] powered by a local `whisper-cli` / `whisper-cpp` binary
/// and a GGML Whisper model file.
#[derive(Debug, Clone)]
pub struct LocalWhisperStt {
    binary_path: Option<PathBuf>,
    model_path: Option<PathBuf>,
    timeout: Duration,
}

impl LocalWhisperStt {
    /// Create a [`LocalWhisperStt`] with explicit binary and GGML model paths.
    pub fn new(binary_path: impl Into<PathBuf>, model_path: impl Into<PathBuf>) -> Self {
        Self {
            binary_path: Some(binary_path.into()),
            model_path: Some(model_path.into()),
            timeout: DEFAULT_WHISPER_TIMEOUT,
        }
    }

    /// Create a [`LocalWhisperStt`] from optional pre-discovered paths.
    pub fn from_paths(binary_path: Option<PathBuf>, model_path: Option<PathBuf>) -> Self {
        Self {
            binary_path,
            model_path,
            timeout: DEFAULT_WHISPER_TIMEOUT,
        }
    }

    /// Auto-discover both the local `whisper-cli` / `whisper-cpp` binary and a GGML model file.
    pub fn auto_discover() -> Self {
        Self {
            binary_path: discover_whisper_binary(),
            model_path: discover_default_model(),
            timeout: DEFAULT_WHISPER_TIMEOUT,
        }
    }

    /// Create an explicitly unavailable [`LocalWhisperStt`] instance (useful in tests or
    /// when local transcription is disabled).
    pub fn unavailable() -> Self {
        Self {
            binary_path: None,
            model_path: None,
            timeout: DEFAULT_WHISPER_TIMEOUT,
        }
    }

    /// Override the maximum runtime before an in-flight `whisper-cli` child is killed.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Returns `true` when both the local Whisper binary and GGML model file exist on disk.
    pub fn is_available(&self) -> bool {
        self.binary_path.as_deref().is_some_and(Path::is_file)
            && self.model_path.as_deref().is_some_and(Path::is_file)
    }

    /// Configured or discovered Whisper binary path, if any.
    pub fn binary_path(&self) -> Option<&Path> {
        self.binary_path.as_deref()
    }

    /// Configured or discovered GGML model path, if any.
    pub fn model_path(&self) -> Option<&Path> {
        self.model_path.as_deref()
    }
}

impl SttProvider for LocalWhisperStt {
    fn name(&self) -> &str {
        "local-whisper"
    }

    fn transcribe_wav<'a>(
        &'a self,
        wav_bytes: &'a [u8],
        config: &'a SttConfig,
    ) -> SttFuture<'a, TranscriptChunk> {
        Box::pin(async move {
            if wav_bytes.is_empty() {
                return Err(SttError::InvalidAudio("WAV payload is empty".into()));
            }

            let binary = self
                .binary_path
                .as_deref()
                .filter(|p| is_executable_file(p))
                .ok_or_else(|| {
                    SttError::Unavailable(
                        "local whisper-cli/whisper-cpp binary not found or not executable".into(),
                    )
                })?;

            let model = self
                .model_path
                .as_deref()
                .filter(|p| p.is_file())
                .ok_or_else(|| {
                    SttError::Unavailable("local GGML whisper model file not found".into())
                })?;

            let temp_wav_path = std::env::temp_dir().join(format!(
                "aere-cue-local-stt-{}.wav",
                Uuid::new_v4().simple()
            ));
            // Construct the guard before writing so a failed/partial write is cleaned up too.
            let guard = TempFileGuard::new(temp_wav_path);
            crate::write_private_file(guard.path(), wav_bytes).await?;

            let args = build_whisper_cli_args(model, guard.path(), config);
            let output = match tokio::time::timeout(
                self.timeout,
                Command::new(binary)
                    .args(&args)
                    .stdin(Stdio::null())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .kill_on_drop(true)
                    .output(),
            )
            .await
            {
                Ok(result) => result?,
                Err(_) => {
                    return Err(SttError::ProcessFailed(format!(
                        "whisper-cli timed out after {} ms",
                        self.timeout.as_millis()
                    )));
                }
            };

            // Drop temp file immediately after whisper-cli finishes.
            drop(guard);

            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
                return Err(SttError::ProcessFailed(format!(
                    "whisper-cli exited with {}: {}",
                    output.status, stderr
                )));
            }

            let stdout = String::from_utf8_lossy(&output.stdout);
            let text = parse_whisper_transcript(&stdout);

            Ok(TranscriptChunk {
                text,
                is_final: true,
                language: config.language.clone(),
                confidence: None,
                duration_ms: None,
            })
        })
    }
}

/// Hybrid [`SttProvider`] that prefers zero-cost on-device [`LocalWhisperStt`] and
/// automatically falls back to a cloud provider (defaulting to [`WhisperApiStt`])
/// when the local binary/model is not installed or fails at runtime.
#[derive(Debug, Clone)]
pub struct HybridSttProvider<C = WhisperApiStt> {
    local: LocalWhisperStt,
    cloud: C,
}

impl HybridSttProvider<WhisperApiStt> {
    /// Auto-discover local Whisper and fall back to OpenAI [`WhisperApiStt`] with `api_key`.
    pub fn auto_with_api_key(api_key: impl Into<String>) -> Self {
        Self {
            local: LocalWhisperStt::auto_discover(),
            cloud: WhisperApiStt::new(api_key),
        }
    }
}

impl<C> HybridSttProvider<C> {
    /// Construct a [`HybridSttProvider`] with explicit local and cloud providers.
    pub fn new(local: LocalWhisperStt, cloud: C) -> Self {
        Self { local, cloud }
    }

    /// Borrow the local on-device STT provider.
    pub fn local(&self) -> &LocalWhisperStt {
        &self.local
    }

    /// Borrow the cloud fallback STT provider.
    pub fn cloud(&self) -> &C {
        &self.cloud
    }

    /// Returns `true` if local on-device transcription is currently available.
    pub fn is_local_available(&self) -> bool {
        self.local.is_available()
    }
}

impl<C> SttProvider for HybridSttProvider<C>
where
    C: SttProvider,
{
    fn name(&self) -> &str {
        "hybrid-stt"
    }

    fn transcribe_wav<'a>(
        &'a self,
        wav_bytes: &'a [u8],
        config: &'a SttConfig,
    ) -> SttFuture<'a, TranscriptChunk> {
        Box::pin(async move {
            if self.local.is_available() {
                match self.local.transcribe_wav(wav_bytes, config).await {
                    Ok(chunk) if !chunk.text.trim().is_empty() => return Ok(chunk),
                    Ok(empty_local) => {
                        // Local Whisper produced no text (e.g. a short/noisy utterance). Give the
                        // cloud provider a chance, but never turn a usable empty local result
                        // into a hard error if the cloud is unconfigured or unreachable.
                        match self.cloud.transcribe_wav(wav_bytes, config).await {
                            Ok(cloud_chunk) if !cloud_chunk.text.trim().is_empty() => {
                                return Ok(cloud_chunk);
                            }
                            Ok(_) => return Ok(empty_local),
                            Err(err) => {
                                warn!(
                                    error = %err,
                                    fallback = self.cloud.name(),
                                    "cloud fallback failed after empty local transcript; returning empty result"
                                );
                                return Ok(empty_local);
                            }
                        }
                    }
                    Err(err) => {
                        warn!(
                            error = %err,
                            fallback = self.cloud.name(),
                            "local whisper transcription failed; falling back to cloud STT"
                        );
                    }
                }
            }
            self.cloud.transcribe_wav(wav_bytes, config).await
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stt::MockSttProvider;
    #[cfg(unix)]
    use crate::stt::encode_pcm16_to_wav;

    fn unique_temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "aere-cue-local-stt-test-{}-{}",
            label,
            Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_dummy_binary(path: &Path) {
        std::fs::write(path, b"bin").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = std::fs::metadata(path).unwrap().permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(path, perms).unwrap();
        }
    }

    #[test]
    fn os_models_dir_helpers_produce_expected_paths() {
        let mac = models_dir_for_macos(Path::new("/Users/alice"));
        assert_eq!(
            mac,
            PathBuf::from("/Users/alice/Library/Application Support/Aere Cue/models")
        );

        let linux_xdg = models_dir_for_linux(
            Some(Path::new("/home/alice/.data")),
            Some(Path::new("/home/alice")),
        );
        assert_eq!(
            linux_xdg,
            Some(PathBuf::from("/home/alice/.data/aere-cue/models"))
        );

        let linux_home = models_dir_for_linux(None, Some(Path::new("/home/alice")));
        assert_eq!(
            linux_home,
            Some(PathBuf::from("/home/alice/.local/share/aere-cue/models"))
        );

        let win = models_dir_for_windows(Path::new("C:\\Users\\alice\\AppData\\Roaming"));
        assert_eq!(
            win,
            PathBuf::from("C:\\Users\\alice\\AppData\\Roaming")
                .join("Aere Cue")
                .join("models")
        );
    }

    #[test]
    fn model_discovery_respects_preference_order_and_fallback() {
        let dir = unique_temp_dir("models");

        // Empty directory yields None.
        assert_eq!(discover_model_in_dir(&dir), None);

        // Non-GGML file is ignored.
        std::fs::write(dir.join("readme.txt"), b"hello").unwrap();
        assert_eq!(discover_model_in_dir(&dir), None);

        // Custom ggml-*.bin fallback works when no preferred model is present.
        let custom = dir.join("ggml-custom-v3.bin");
        std::fs::write(&custom, b"fake").unwrap();
        assert_eq!(discover_model_in_dir(&dir), Some(custom));

        // Preferred tiny.en beats custom fallback.
        let tiny = dir.join("ggml-tiny.en.bin");
        std::fs::write(&tiny, b"fake").unwrap();
        assert_eq!(discover_model_in_dir(&dir), Some(tiny));

        // Preferred base.en beats tiny.en.
        let base = dir.join("ggml-base.en.bin");
        std::fs::write(&base, b"fake").unwrap();
        assert_eq!(discover_model_in_dir(&dir), Some(base));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn binary_discovery_finds_whisper_cli_and_whisper_cpp() {
        let dir = unique_temp_dir("bins");
        assert_eq!(discover_whisper_binary_in(std::slice::from_ref(&dir)), None);

        let cpp_name = if cfg!(windows) {
            "whisper-cpp.exe"
        } else {
            "whisper-cpp"
        };
        let cpp_path = dir.join(cpp_name);
        write_dummy_binary(&cpp_path);
        assert_eq!(
            discover_whisper_binary_in(std::slice::from_ref(&dir)),
            Some(cpp_path)
        );

        let cli_name = if cfg!(windows) {
            "whisper-cli.exe"
        } else {
            "whisper-cli"
        };
        let cli_path = dir.join(cli_name);
        write_dummy_binary(&cli_path);
        // whisper-cli has higher priority than whisper-cpp.
        assert_eq!(
            discover_whisper_binary_in(std::slice::from_ref(&dir)),
            Some(cli_path)
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_whisper_cli_args_includes_required_and_optional_flags() {
        let model = Path::new("/models/ggml-base.en.bin");
        let wav = Path::new("/tmp/utterance.wav");

        let default_args = build_whisper_cli_args(model, wav, &SttConfig::default());
        assert_eq!(
            default_args,
            vec![
                "-m",
                "/models/ggml-base.en.bin",
                "-f",
                "/tmp/utterance.wav",
                "--no-timestamps",
                "-nt",
            ]
        );

        let full_cfg = SttConfig {
            model: "base.en".into(),
            language: Some("en".into()),
            prompt: Some("Aere Cue".into()),
            temperature: Some(0.0),
        };
        let full_args = build_whisper_cli_args(model, wav, &full_cfg);
        assert_eq!(
            full_args,
            vec![
                "-m",
                "/models/ggml-base.en.bin",
                "-f",
                "/tmp/utterance.wav",
                "--no-timestamps",
                "-nt",
                "-l",
                "en",
                "--prompt",
                "Aere Cue",
                "-tp",
                "0",
            ]
        );
    }

    #[test]
    fn parse_whisper_transcript_cleans_timestamps_and_blank_markers() {
        let raw = "\n  [00:00:00.000 --> 00:00:01.200]   Cue, open calendar  \n\
                   [BLANK_AUDIO]\n\
                   [00:00:01.200 --> 00:00:02.500] and check   my inbox \n\
                   (blank audio)\n";
        assert_eq!(
            parse_whisper_transcript(raw),
            "Cue, open calendar and check my inbox"
        );
        assert_eq!(parse_whisper_transcript("  [BLANK_AUDIO]  \n"), "");
        assert_eq!(parse_whisper_transcript("  plain text  "), "plain text");
        assert_eq!(
            parse_whisper_transcript(" (blank_audio)\n[blank audio]\n[no speech]\n"),
            ""
        );
    }

    #[test]
    fn local_whisper_is_available_reflects_disk_presence() {
        let dir = unique_temp_dir("avail");
        let bin = dir.join("whisper-cli");
        let model = dir.join("ggml-base.en.bin");

        let stt = LocalWhisperStt::new(&bin, &model);
        assert!(!stt.is_available());

        write_dummy_binary(&bin);
        assert!(!stt.is_available());

        std::fs::write(&model, b"model").unwrap();
        assert!(stt.is_available());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn hybrid_stt_falls_back_to_cloud_when_local_unavailable() {
        let local = LocalWhisperStt::unavailable();
        assert!(!local.is_available());

        let cloud = MockSttProvider::with_responses(vec![TranscriptChunk {
            text: "cloud fallback transcript".into(),
            is_final: true,
            language: Some("en".into()),
            confidence: Some(0.95),
            duration_ms: Some(100),
        }]);

        let hybrid = HybridSttProvider::new(local, cloud);
        assert!(!hybrid.is_local_available());
        assert_eq!(hybrid.name(), "hybrid-stt");

        let pcm = vec![0i16; 1600];
        let chunk = hybrid
            .transcribe_pcm(&pcm, 16_000, 1, &SttConfig::default())
            .await
            .unwrap();
        assert_eq!(chunk.text, "cloud fallback transcript");
        assert_eq!(hybrid.cloud().recorded_wav_sizes().len(), 1);
    }

    #[cfg(all(test, unix))]
    mod unix_tests {
        use std::os::unix::fs::PermissionsExt;

        use super::*;

        fn write_executable_script(path: &Path, body: &str) {
            std::fs::write(path, body).unwrap();
            let mut perms = std::fs::metadata(path).unwrap().permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(path, perms).unwrap();
        }

        #[tokio::test]
        async fn local_whisper_executes_cli_parses_output_and_cleans_up_temp_wav() {
            let dir = unique_temp_dir("exec-ok");
            let bin = dir.join("whisper-cli");
            let model = dir.join("ggml-base.en.bin");
            let wav_log = dir.join("seen-wav.txt");
            std::fs::write(&model, b"fake-ggml").unwrap();

            let script = format!(
                "#!/bin/sh\n\
                 while [ $# -gt 0 ]; do\n\
                   if [ \"$1\" = \"-f\" ]; then\n\
                     shift\n\
                     printf '%s' \"$1\" > \"{}\"\n\
                   fi\n\
                   shift\n\
                 done\n\
                 printf '[00:00:00.000 --> 00:00:01.000] Cue, open notes\\n'\n",
                wav_log.display()
            );
            write_executable_script(&bin, &script);

            let stt = LocalWhisperStt::new(&bin, &model);
            assert!(stt.is_available());

            let pcm = vec![120i16; 1600];
            let chunk = stt
                .transcribe_pcm(&pcm, 16_000, 1, &SttConfig::default())
                .await
                .unwrap();

            assert_eq!(chunk.text, "Cue, open notes");
            assert!(chunk.is_final);

            // Confirm the temporary WAV file was passed to whisper-cli and cleaned up afterward.
            let seen_wav = std::fs::read_to_string(&wav_log).unwrap();
            assert!(!seen_wav.is_empty());
            assert!(!Path::new(&seen_wav).exists());

            let _ = std::fs::remove_dir_all(&dir);
        }

        #[tokio::test]
        async fn hybrid_stt_prefers_local_and_falls_back_on_local_failure() {
            let dir = unique_temp_dir("hybrid-unix");
            let ok_bin = dir.join("whisper-cli-ok");
            let fail_bin = dir.join("whisper-cli-fail");
            let model = dir.join("ggml-base.en.bin");
            std::fs::write(&model, b"fake-ggml").unwrap();

            write_executable_script(&ok_bin, "#!/bin/sh\nprintf 'local offline result\\n'\n");
            write_executable_script(&fail_bin, "#!/bin/sh\necho 'boom' >&2\nexit 1\n");

            // Case 1: Local succeeds -> cloud is NOT invoked.
            let cloud_unused = MockSttProvider::with_responses(vec![TranscriptChunk {
                text: "should not be used".into(),
                is_final: true,
                language: None,
                confidence: None,
                duration_ms: None,
            }]);
            let hybrid_ok =
                HybridSttProvider::new(LocalWhisperStt::new(&ok_bin, &model), cloud_unused);
            let wav = encode_pcm16_to_wav(&[42i16; 320], 16_000, 1).unwrap();
            let res = hybrid_ok
                .transcribe_wav(&wav, &SttConfig::default())
                .await
                .unwrap();
            assert_eq!(res.text, "local offline result");
            assert!(hybrid_ok.cloud().recorded_wav_sizes().is_empty());

            // Case 2: Local binary exits non-zero -> automatically falls back to cloud.
            let cloud_fallback = MockSttProvider::with_responses(vec![TranscriptChunk {
                text: "recovered via cloud".into(),
                is_final: true,
                language: Some("en".into()),
                confidence: Some(0.99),
                duration_ms: Some(20),
            }]);
            let hybrid_fail =
                HybridSttProvider::new(LocalWhisperStt::new(&fail_bin, &model), cloud_fallback);
            let res2 = hybrid_fail
                .transcribe_wav(&wav, &SttConfig::default())
                .await
                .unwrap();
            assert_eq!(res2.text, "recovered via cloud");
            assert_eq!(hybrid_fail.cloud().recorded_wav_sizes().len(), 1);

            let _ = std::fs::remove_dir_all(&dir);
        }

        #[tokio::test]
        async fn local_whisper_timeout_kills_child_and_cleans_temp_wav() {
            let dir = unique_temp_dir("timeout");
            let bin = dir.join("whisper-cli");
            let model = dir.join("ggml-base.en.bin");
            let wav_log = dir.join("timeout-wav.txt");
            std::fs::write(&model, b"fake-ggml").unwrap();

            let script = format!(
                "#!/bin/sh\n\
                 while [ $# -gt 0 ]; do\n\
                   if [ \"$1\" = \"-f\" ]; then\n\
                     shift\n\
                     printf '%s' \"$1\" > \"{}\"\n\
                   fi\n\
                   shift\n\
                 done\n\
                 sleep 5\n\
                 printf 'too late\\n'\n",
                wav_log.display()
            );
            write_executable_script(&bin, &script);

            let stt = LocalWhisperStt::new(&bin, &model).with_timeout(Duration::from_millis(800));
            assert!(stt.is_available());

            let started = std::time::Instant::now();
            let err = stt
                .transcribe_pcm(&[10i16; 320], 16_000, 1, &SttConfig::default())
                .await
                .unwrap_err();
            assert!(
                started.elapsed() < Duration::from_secs(3),
                "timed out transcription should abort promptly"
            );
            assert!(matches!(err, SttError::ProcessFailed(ref msg) if msg.contains("timed out")));

            let seen_wav = std::fs::read_to_string(&wav_log).unwrap();
            assert!(!seen_wav.is_empty());
            assert!(
                !Path::new(&seen_wav).exists(),
                "temp WAV should be removed after timeout"
            );

            let _ = std::fs::remove_dir_all(&dir);
        }

        #[tokio::test]
        async fn hybrid_falls_back_to_cloud_on_empty_local_transcript() {
            let dir = unique_temp_dir("hybrid-empty");
            let blank_bin = dir.join("whisper-cli-blank");
            let model = dir.join("ggml-base.en.bin");
            std::fs::write(&model, b"fake-ggml").unwrap();
            write_executable_script(&blank_bin, "#!/bin/sh\nprintf '[BLANK_AUDIO]\\n'\n");

            let cloud = MockSttProvider::with_responses(vec![TranscriptChunk {
                text: "recovered from cloud".into(),
                is_final: true,
                language: None,
                confidence: None,
                duration_ms: None,
            }]);
            let hybrid = HybridSttProvider::new(LocalWhisperStt::new(&blank_bin, &model), cloud);
            let wav = encode_pcm16_to_wav(&[42i16; 320], 16_000, 1).unwrap();
            let chunk = hybrid
                .transcribe_wav(&wav, &SttConfig::default())
                .await
                .unwrap();
            assert_eq!(chunk.text, "recovered from cloud");
            assert_eq!(hybrid.cloud().recorded_wav_sizes().len(), 1);

            // If the cloud is unconfigured/unavailable, an empty local transcript still
            // succeeds cleanly rather than surfacing the cloud error.
            let hybrid_no_cloud = HybridSttProvider::new(
                LocalWhisperStt::new(&blank_bin, &model),
                WhisperApiStt::new(""),
            );
            let chunk = hybrid_no_cloud
                .transcribe_wav(&wav, &SttConfig::default())
                .await
                .unwrap();
            assert_eq!(chunk.text, "");

            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn binary_discovery_ignores_non_executable_file_on_unix() {
            let dir = unique_temp_dir("non-exec");
            let other = unique_temp_dir("non-exec-good");
            let bad = dir.join("whisper-cli");
            std::fs::write(&bad, b"bin").unwrap();
            assert_eq!(discover_whisper_binary_in(std::slice::from_ref(&dir)), None);

            let good = other.join("whisper-cpp");
            write_dummy_binary(&good);
            assert_eq!(
                discover_whisper_binary_in(&[dir.clone(), other.clone()]),
                Some(good)
            );

            let _ = std::fs::remove_dir_all(&dir);
            let _ = std::fs::remove_dir_all(&other);
        }
    }
}
