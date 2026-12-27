use cue_audio::{
    AudioCaptureSource, CpalAudioCapture, LocalWhisperStt, SttConfig, SttProvider, VadEvent,
    VoiceActivityDetector, WhisperApiStt,
};
use std::time::{Duration, Instant};

#[tokio::main]
async fn main() {
    let mut capture = CpalAudioCapture::new();
    if let Err(e) = capture.start() {
        eprintln!("Microphone unavailable: {e}");
        return;
    }
    println!("Listening for five seconds; speak now.");
    let mut vad = VoiceActivityDetector::with_default_config();
    let mut pcm = Vec::new();
    let mut speech = false;
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(5) {
        match capture.next_frame() {
            Ok(Some(frame)) => {
                pcm.extend(frame.mono_samples());
                if matches!(vad.process_frame(&frame), VadEvent::SpeechStart { .. }) {
                    speech = true;
                }
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(10)),
            Err(e) => {
                eprintln!("Capture error: {e}");
                break;
            }
        }
    }
    if let Err(e) = capture.stop() {
        eprintln!("Capture stop error: {e}");
    }
    println!("Speech detected: {speech}");
    if !speech {
        return;
    }
    let local = LocalWhisperStt::auto_discover();
    let transcript = if local.is_available() {
        local
            .transcribe_pcm(&pcm, capture.sample_rate(), 1, &SttConfig::default())
            .await
    } else {
        #[cfg(target_os = "macos")]
        let key = std::process::Command::new("/usr/bin/security")
            .args([
                "find-generic-password",
                "-s",
                "com.aere.cue",
                "-a",
                "openai_api_key",
                "-w",
            ])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        #[cfg(not(target_os = "macos"))]
        let key: Option<String> = None;
        let Some(key) = key else {
            println!("Transcript unavailable: no local Whisper or Keychain API key.");
            return;
        };
        WhisperApiStt::new(key)
            .transcribe_pcm(&pcm, capture.sample_rate(), 1, &SttConfig::default())
            .await
    };
    match transcript {
        Ok(t) => println!("Transcript: {}", t.text),
        Err(e) => eprintln!("Transcription failed: {e}"),
    }
}
