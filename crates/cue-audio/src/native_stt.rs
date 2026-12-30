//! Zero-config native OS Speech-to-Text (`NativeOsStt` / `AppleSpeechStt` on macOS)
//! and generic fallback combinator [`FallbackSttProvider`].

#[cfg(any(target_os = "macos", target_os = "windows"))]
use std::path::{Path, PathBuf};
use std::time::Duration;

use tracing::{debug, warn};
#[cfg(any(target_os = "macos", target_os = "windows"))]
use uuid::Uuid;

use crate::stt::{SttConfig, SttError, SttFuture, SttProvider, TranscriptChunk};

/// Default timeout for native OS speech recognition requests.
const DEFAULT_NATIVE_STT_TIMEOUT: Duration = Duration::from_secs(30);

/// OS-reported microphone authorization status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MicPermissionStatus {
    /// User has not yet been prompted for microphone access.
    NotDetermined,
    /// Access is restricted by system policy (e.g. MDM / Screen Time).
    Restricted,
    /// User explicitly denied microphone access.
    Denied,
    /// Microphone access is granted.
    Authorized,
}

impl MicPermissionStatus {
    /// Returns `true` when access is explicitly blocked by the user or system policy.
    pub fn is_denied(self) -> bool {
        matches!(self, Self::Denied | Self::Restricted)
    }
}

#[cfg(target_os = "macos")]
mod macos_ffi {
    use std::ffi::{CStr, CString, c_char, c_int};

    unsafe extern "C" {
        pub(super) fn cue_apple_mic_auth_status() -> c_int;
        pub(super) fn cue_apple_speech_auth_status() -> c_int;
        pub(super) fn cue_apple_speech_is_available(locale_id: *const c_char) -> c_int;
        pub(super) fn cue_apple_speech_transcribe_wav(
            wav_path: *const c_char,
            locale_id: *const c_char,
            timeout_ms: c_int,
            out_text: *mut *mut c_char,
            out_err: *mut *mut c_char,
        ) -> c_int;
        pub(super) fn cue_apple_speech_free_string(ptr: *mut c_char);
    }

    pub(super) fn take_c_string(ptr: *mut c_char) -> Option<String> {
        if ptr.is_null() {
            return None;
        }
        // SAFETY: `ptr` was allocated by `strdup` in `macos_speech.m` and is freed below.
        let s = unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned();
        unsafe { cue_apple_speech_free_string(ptr) };
        Some(s)
    }

    pub(super) fn to_cstring(s: &str) -> Option<CString> {
        CString::new(s).ok()
    }
}

/// Query the OS microphone authorization status without triggering a permission prompt.
pub fn current_mic_permission_status() -> MicPermissionStatus {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: Pure Objective-C query to AVCaptureDevice authorizationStatusForMediaType.
        match unsafe { macos_ffi::cue_apple_mic_auth_status() } {
            1 => MicPermissionStatus::Restricted,
            2 => MicPermissionStatus::Denied,
            3 => MicPermissionStatus::Authorized,
            _ => MicPermissionStatus::NotDetermined,
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        MicPermissionStatus::Authorized
    }
}

/// RAII guard that removes a temporary WAV file when dropped.
#[cfg(any(target_os = "macos", target_os = "windows"))]
struct TempWavGuard {
    path: PathBuf,
}

#[cfg(any(target_os = "macos", target_os = "windows"))]
impl TempWavGuard {
    fn new(path: PathBuf) -> Self {
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

#[cfg(any(target_os = "macos", target_os = "windows"))]
impl Drop for TempWavGuard {
    fn drop(&mut self) {
        if let Err(err) = std::fs::remove_file(&self.path)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            debug!(
                path = %self.path.display(),
                error = %err,
                "failed to remove temporary native STT WAV file"
            );
        }
    }
}

/// Zero-config native OS Speech-to-Text provider.
///
/// - **macOS**: uses Apple's built-in `Speech.framework` (`SFSpeechRecognizer` with on-device
///   recognition enabled whenever supported by the locale).
/// - **Windows**: invokes built-in `.NET` `System.Speech.Recognition.SpeechRecognitionEngine`
///   via PowerShell.
/// - **Linux**: reports unavailable so callers fall through to local Parakeet/Whisper or cloud STT.
#[derive(Debug, Clone)]
pub struct NativeOsStt {
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    default_locale: Option<String>,
    #[cfg_attr(not(any(target_os = "macos", target_os = "windows")), allow(dead_code))]
    timeout: Duration,
}

/// Platform-specific alias for [`NativeOsStt`] on macOS.
pub type AppleSpeechStt = NativeOsStt;

impl Default for NativeOsStt {
    fn default() -> Self {
        Self::new()
    }
}

impl NativeOsStt {
    /// Create a native OS STT provider using the system default locale.
    pub fn new() -> Self {
        Self {
            default_locale: None,
            timeout: DEFAULT_NATIVE_STT_TIMEOUT,
        }
    }

    /// Create a native OS STT provider pinned to a specific BCP-47 locale (e.g. `"en-US"`).
    pub fn with_locale(locale: impl Into<String>) -> Self {
        let locale = locale.into();
        Self {
            default_locale: (!locale.trim().is_empty()).then_some(locale),
            timeout: DEFAULT_NATIVE_STT_TIMEOUT,
        }
    }

    /// Override the maximum time allowed for a single recognition request.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Returns `true` when native OS speech recognition is available on this machine.
    pub fn is_available(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            let locale_cstr = self
                .default_locale
                .as_deref()
                .and_then(macos_ffi::to_cstring);
            let locale_ptr = locale_cstr
                .as_ref()
                .map_or(std::ptr::null(), |c| c.as_ptr());
            // SAFETY: `locale_ptr` is either null or a valid NUL-terminated C string.
            unsafe { macos_ffi::cue_apple_speech_is_available(locale_ptr) != 0 }
        }
        #[cfg(target_os = "windows")]
        {
            true
        }
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        {
            false
        }
    }

    /// Returns `true` on macOS when Speech Recognition permission has been explicitly denied.
    pub fn is_permission_denied(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            // SAFETY: Pure Objective-C query to SFSpeechRecognizer authorizationStatus.
            matches!(unsafe { macos_ffi::cue_apple_speech_auth_status() }, 1 | 2)
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    #[cfg(target_os = "macos")]
    async fn transcribe_wav_macos(
        &self,
        wav_bytes: &[u8],
        config: &SttConfig,
    ) -> Result<TranscriptChunk, SttError> {
        let temp_path = std::env::temp_dir().join(format!(
            "aere-cue-apple-stt-{}.wav",
            Uuid::new_v4().simple()
        ));
        let guard = TempWavGuard::new(temp_path);
        crate::write_private_file(guard.path(), wav_bytes).await?;

        let path_str = guard.path().to_string_lossy().into_owned();
        let locale = config
            .language
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| self.default_locale.clone());
        let timeout_ms = self.timeout.as_millis().min(i32::MAX as u128) as i32;

        let result = tokio::task::spawn_blocking(move || {
            let c_path = macos_ffi::to_cstring(&path_str)
                .ok_or_else(|| SttError::InvalidAudio("WAV path contains NUL byte".into()))?;
            let c_locale = locale.as_deref().and_then(macos_ffi::to_cstring);
            let locale_ptr = c_locale.as_ref().map_or(std::ptr::null(), |c| c.as_ptr());

            let mut out_text: *mut std::ffi::c_char = std::ptr::null_mut();
            let mut out_err: *mut std::ffi::c_char = std::ptr::null_mut();

            // SAFETY: Pointers are valid for the duration of the synchronous FFI call;
            // returned strings are owned and freed via `take_c_string`.
            let rc = unsafe {
                macos_ffi::cue_apple_speech_transcribe_wav(
                    c_path.as_ptr(),
                    locale_ptr,
                    timeout_ms,
                    &mut out_text,
                    &mut out_err,
                )
            };

            let text = macos_ffi::take_c_string(out_text).unwrap_or_default();
            let err_msg = macos_ffi::take_c_string(out_err);

            match rc {
                0 => Ok(text.trim().to_string()),
                1 | 2 => {
                    Err(SttError::Unavailable(err_msg.unwrap_or_else(|| {
                        "Apple Speech Recognition unavailable".into()
                    })))
                }
                3 => {
                    Err(SttError::ProcessFailed(err_msg.unwrap_or_else(|| {
                        "Apple Speech Recognition timed out".into()
                    })))
                }
                _ => {
                    Err(SttError::ProcessFailed(err_msg.unwrap_or_else(|| {
                        "Apple Speech Recognition failed".into()
                    })))
                }
            }
        })
        .await
        .map_err(|err| SttError::ProcessFailed(format!("Apple Speech worker panicked: {err}")))??;

        drop(guard);

        Ok(TranscriptChunk {
            text: result,
            is_final: true,
            language: config
                .language
                .clone()
                .or_else(|| self.default_locale.clone()),
            confidence: None,
            duration_ms: None,
        })
    }

    #[cfg(target_os = "windows")]
    async fn transcribe_wav_windows(
        &self,
        wav_bytes: &[u8],
        config: &SttConfig,
    ) -> Result<TranscriptChunk, SttError> {
        use std::process::Stdio;
        use tokio::process::Command;

        let temp_path =
            std::env::temp_dir().join(format!("aere-cue-win-stt-{}.wav", Uuid::new_v4().simple()));
        let guard = TempWavGuard::new(temp_path);
        crate::write_private_file(guard.path(), wav_bytes).await?;

        let wav_path_str = guard.path().to_string_lossy().replace('\'', "''");
        let script = format!(
            "Add-Type -AssemblyName System.Speech; \
             $r = New-Object System.Speech.Recognition.SpeechRecognitionEngine; \
             $r.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar)); \
             $r.SetInputToWaveFile('{wav_path_str}'); \
             $res = $r.Recognize(); \
             if ($res) {{ [Console]::Out.Write($res.Text) }}"
        );

        let output = tokio::time::timeout(
            self.timeout,
            Command::new("powershell")
                .args(["-NoProfile", "-NonInteractive", "-Command", &script])
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true)
                .output(),
        )
        .await
        .map_err(|_| SttError::ProcessFailed("Windows Speech Recognition timed out".into()))?
        .map_err(|err| {
            SttError::Unavailable(format!("Windows Speech Recognition unavailable: {err}"))
        })?;

        drop(guard);

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            return Err(SttError::Unavailable(if stderr.is_empty() {
                "Windows Speech Recognition failed".into()
            } else {
                stderr
            }));
        }

        let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
        Ok(TranscriptChunk {
            text,
            is_final: true,
            language: config.language.clone(),
            confidence: None,
            duration_ms: None,
        })
    }
}

impl SttProvider for NativeOsStt {
    fn name(&self) -> &str {
        #[cfg(target_os = "macos")]
        {
            "apple-speech"
        }
        #[cfg(target_os = "windows")]
        {
            "windows-speech"
        }
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        {
            "native-os-stt"
        }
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
            #[cfg(target_os = "macos")]
            {
                self.transcribe_wav_macos(wav_bytes, config).await
            }
            #[cfg(target_os = "windows")]
            {
                self.transcribe_wav_windows(wav_bytes, config).await
            }
            #[cfg(not(any(target_os = "macos", target_os = "windows")))]
            {
                let _ = config;
                Err(SttError::Unavailable(
                    "No native OS speech recognizer available on Linux; install Parakeet, Whisper, or configure an OpenAI API key."
                        .into(),
                ))
            }
        })
    }
}

/// Generic two-stage [`SttProvider`] that tries `primary` first and falls back to `fallback`
/// when `primary` returns an error or an empty transcript.
///
/// If `primary` succeeds with an empty transcript (for example, silence) and `fallback` fails
/// (for example, no cloud API key configured), the empty transcript is returned cleanly rather
/// than surfacing a spurious fallback error.
#[derive(Debug, Clone)]
pub struct FallbackSttProvider<P, F> {
    primary: P,
    fallback: F,
}

impl<P, F> FallbackSttProvider<P, F> {
    /// Create a fallback chain trying `primary` before `fallback`.
    pub fn new(primary: P, fallback: F) -> Self {
        Self { primary, fallback }
    }

    /// Borrow the primary provider.
    pub fn primary(&self) -> &P {
        &self.primary
    }

    /// Borrow the fallback provider.
    pub fn fallback(&self) -> &F {
        &self.fallback
    }
}

impl<P: SttProvider, F: SttProvider> SttProvider for FallbackSttProvider<P, F> {
    fn name(&self) -> &str {
        self.primary.name()
    }

    fn transcribe_wav<'a>(
        &'a self,
        wav_bytes: &'a [u8],
        config: &'a SttConfig,
    ) -> SttFuture<'a, TranscriptChunk> {
        Box::pin(async move {
            match self.primary.transcribe_wav(wav_bytes, config).await {
                Ok(chunk) if !chunk.text.trim().is_empty() => Ok(chunk),
                Ok(empty_primary) => match self.fallback.transcribe_wav(wav_bytes, config).await {
                    Ok(fallback_chunk) if !fallback_chunk.text.trim().is_empty() => {
                        Ok(fallback_chunk)
                    }
                    Ok(_) => Ok(empty_primary),
                    Err(err) => {
                        debug!(
                            error = %err,
                            fallback = self.fallback.name(),
                            "fallback STT unavailable after empty primary transcript; returning empty result"
                        );
                        Ok(empty_primary)
                    }
                },
                Err(primary_err) => {
                    warn!(
                        error = %primary_err,
                        primary = self.primary.name(),
                        fallback = self.fallback.name(),
                        "primary STT failed; falling back"
                    );
                    match self.fallback.transcribe_wav(wav_bytes, config).await {
                        Ok(chunk) => Ok(chunk),
                        Err(SttError::MissingApiKey) => Err(primary_err),
                        Err(fallback_err) => Err(fallback_err),
                    }
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stt::{MockSttProvider, WhisperApiStt, encode_pcm16_to_wav};

    #[tokio::test]
    async fn fallback_stt_uses_primary_when_non_empty() {
        let primary = MockSttProvider::with_responses(vec![TranscriptChunk {
            text: "open calculator".into(),
            is_final: true,
            language: Some("en".into()),
            confidence: None,
            duration_ms: None,
        }]);
        let fallback = MockSttProvider::with_responses(vec![TranscriptChunk {
            text: "should not be used".into(),
            is_final: true,
            language: None,
            confidence: None,
            duration_ms: None,
        }]);
        let chain = FallbackSttProvider::new(primary, fallback);
        let wav = encode_pcm16_to_wav(&[0; 320], 16_000, 1).unwrap();
        let chunk = chain
            .transcribe_wav(&wav, &SttConfig::default())
            .await
            .unwrap();
        assert_eq!(chunk.text, "open calculator");
        assert!(chain.fallback().recorded_wav_sizes().is_empty());
    }

    #[tokio::test]
    async fn fallback_stt_returns_empty_primary_when_cloud_has_no_api_key() {
        let primary = MockSttProvider::with_responses(vec![TranscriptChunk {
            text: String::new(),
            is_final: true,
            language: Some("en".into()),
            confidence: None,
            duration_ms: None,
        }]);
        let fallback = WhisperApiStt::new("");
        let chain = FallbackSttProvider::new(primary, fallback);
        let wav = encode_pcm16_to_wav(&[0; 320], 16_000, 1).unwrap();
        let chunk = chain
            .transcribe_wav(&wav, &SttConfig::default())
            .await
            .unwrap();
        assert_eq!(chunk.text, "");
    }

    #[tokio::test]
    async fn native_os_stt_rejects_empty_wav() {
        let stt = NativeOsStt::new();
        let err = stt
            .transcribe_wav(&[], &SttConfig::default())
            .await
            .unwrap_err();
        assert!(matches!(err, SttError::InvalidAudio(_)));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_native_stt_reports_available() {
        let stt = AppleSpeechStt::with_locale("en-US");
        assert_eq!(stt.name(), "apple-speech");
        // Unless explicitly denied in System Settings, SFSpeechRecognizer is available on macOS.
        if !stt.is_permission_denied() {
            assert!(stt.is_available());
        }
    }

    #[cfg(target_os = "macos")]
    #[tokio::test]
    #[ignore = "live macOS microphone + Apple Speech end-to-end verification"]
    async fn live_macos_cpal_and_full_stt_chain_e2e() {
        use crate::capture::{AudioCaptureSource, CpalAudioCapture};
        use crate::local_stt::{HybridSttProvider, LocalWhisperStt};
        use crate::parakeet::{ParakeetHybridStt, ParakeetLocalStt, ParakeetModelChoice};
        use std::process::Command;

        // 1. Live microphone capture via cpal (e.g. 96 kHz MacBook Pro mic -> 16 kHz mono).
        let mut capture = CpalAudioCapture::new();
        capture
            .start()
            .expect("CpalAudioCapture::start() must succeed on live Mac");
        let start = std::time::Instant::now();
        let mut frames_captured = 0usize;
        while start.elapsed() < Duration::from_millis(400) {
            if let Ok(Some(frame)) = capture.next_frame() {
                assert_eq!(frame.sample_rate, 16_000);
                assert_eq!(frame.channels, 1);
                frames_captured += 1;
            } else {
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        capture
            .stop()
            .expect("CpalAudioCapture::stop() must succeed");
        println!("LIVE_CPAL_FRAMES={frames_captured}");
        assert!(
            frames_captured >= 5,
            "expected at least 5 resampled 16 kHz mono frames from live mic, got {frames_captured}"
        );

        // 2. Full 4-tier STT chain with NO Parakeet, NO LocalWhisper, NO OpenAI key.
        let chain = ParakeetHybridStt::new(
            ParakeetLocalStt::unavailable(ParakeetModelChoice::EnglishV2),
            HybridSttProvider::new(
                LocalWhisperStt::unavailable(),
                FallbackSttProvider::new(NativeOsStt::with_locale("en-US"), WhisperApiStt::new("")),
            ),
        );

        for (phrase, expected_tokens) in [
            ("open calculator", vec!["open", "calculator"]),
            ("what is 2 plus 2", vec!["what", "2", "2"]),
        ] {
            let aiff = std::env::temp_dir()
                .join(format!("cue_voice_live_{}.aiff", Uuid::new_v4().simple()));
            let wav = std::env::temp_dir()
                .join(format!("cue_voice_live_{}.wav", Uuid::new_v4().simple()));
            let status = Command::new("say")
                .args(["-o", aiff.to_str().unwrap(), phrase])
                .status()
                .expect("failed to run macOS say");
            assert!(status.success(), "say failed for {phrase}");

            let status = Command::new("afconvert")
                .args([
                    "-f",
                    "WAVE",
                    "-d",
                    "LEI16@16000",
                    "-c",
                    "1",
                    aiff.to_str().unwrap(),
                    wav.to_str().unwrap(),
                ])
                .status()
                .expect("failed to run afconvert");
            assert!(status.success(), "afconvert failed for {phrase}");

            let wav_bytes = std::fs::read(&wav).expect("failed to read generated wav");
            let _ = std::fs::remove_file(&aiff);
            let _ = std::fs::remove_file(&wav);

            let chunk = chain
                .transcribe_wav(&wav_bytes, &SttConfig::default())
                .await
                .expect("full 4-tier STT chain must succeed via AppleSpeechStt");
            println!("LIVE_STT[{phrase}] => {:?}", chunk.text);
            let lower = chunk.text.to_ascii_lowercase();
            for token in expected_tokens {
                assert!(
                    lower.contains(token),
                    "expected transcript {:?} to contain {:?}",
                    chunk.text,
                    token
                );
            }
        }
    }
}
