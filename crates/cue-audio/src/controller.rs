//! Poll-driven voice controller. The owner drives `step` while capture is active.
use std::time::{Duration, Instant};

use crate::{
    AudioCaptureSource, AudioFrame, SttConfig, SttProvider, VadEvent, VoiceActivityDetector,
    strip_wake_word,
};

/// Duration after a bare wake word during which the next spoken turn is treated as a command.
pub const WAKE_FOLLOW_UP_WINDOW: Duration = Duration::from_secs(8);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ControllerEvent {
    Listening,
    PartialTranscript(String),
    FinalTranscript { text: String, via_wake_word: bool },
    Stopped,
    Error(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ListeningMode {
    PushToTalk,
    WakeWord,
}

pub struct VoiceController<C, S> {
    capture: C,
    vad: VoiceActivityDetector,
    stt: S,
    mode: Option<ListeningMode>,
    pcm: Vec<i16>,
    speech: bool,
    wake_deadline: Option<Instant>,
    turn_started: Option<Instant>,
}

impl<C: AudioCaptureSource, S: SttProvider> VoiceController<C, S> {
    pub fn new(capture: C, vad: VoiceActivityDetector, stt: S) -> Self {
        Self {
            capture,
            vad,
            stt,
            mode: None,
            pcm: Vec::new(),
            speech: false,
            wake_deadline: None,
            turn_started: None,
        }
    }
    pub fn start(&mut self, mode: ListeningMode) -> ControllerEvent {
        if self.mode.is_some() {
            return ControllerEvent::Error("already listening".into());
        }
        self.vad.reset();
        self.pcm.clear();
        self.speech = false;
        self.wake_deadline = None;
        self.turn_started = None;
        match self.capture.start() {
            Ok(()) => {
                self.mode = Some(mode);
                ControllerEvent::Listening
            }
            Err(e) => ControllerEvent::Error(e.to_string()),
        }
    }
    pub fn is_listening(&self) -> bool {
        self.mode.is_some()
    }
    async fn transcribe(
        &mut self,
        pcm: &[i16],
        mode: ListeningMode,
        started: Option<Instant>,
    ) -> Option<ControllerEvent> {
        match self
            .stt
            .transcribe_pcm(pcm, self.capture.sample_rate(), 1, &SttConfig::default())
            .await
        {
            Err(e) => Some(ControllerEvent::Error(e.to_string())),
            Ok(chunk) => {
                if mode == ListeningMode::WakeWord {
                    let (text, matched) =
                        strip_wake_word(&chunk.text, &["hey cue".into(), "cue".into()]);
                    // Every transcription here corresponds to a completed VAD turn, so the
                    // result is final even if a provider flags its chunk as non-final.
                    return self.handle_wake_transcript(
                        text,
                        matched,
                        true,
                        started.unwrap_or_else(Instant::now),
                    );
                }
                let text = chunk.text.trim().to_owned();
                if text.is_empty() {
                    None
                } else {
                    Some(ControllerEvent::FinalTranscript {
                        text,
                        via_wake_word: false,
                    })
                }
            }
        }
    }
    fn handle_wake_transcript(
        &mut self,
        text: String,
        matched: bool,
        is_final: bool,
        now: Instant,
    ) -> Option<ControllerEvent> {
        let armed = match self.wake_deadline {
            Some(deadline) if now <= deadline => true,
            Some(_) => {
                // Expired follow-up window is disarmed on the next transcript.
                self.wake_deadline = None;
                false
            }
            None => false,
        };
        if text.is_empty() {
            if matched && is_final {
                self.wake_deadline = Some(now + WAKE_FOLLOW_UP_WINDOW);
                return Some(ControllerEvent::Listening);
            }
            // An empty/noise transcription must not consume an active follow-up window.
            return None;
        }
        if !matched && !armed {
            return None;
        }
        if is_final {
            self.wake_deadline = None;
            Some(ControllerEvent::FinalTranscript {
                text,
                via_wake_word: true,
            })
        } else {
            Some(ControllerEvent::PartialTranscript(text))
        }
    }
    async fn consume_frame(
        &mut self,
        frame: AudioFrame,
        mode: ListeningMode,
    ) -> Option<ControllerEvent> {
        if mode == ListeningMode::PushToTalk {
            self.pcm.extend(frame.mono_samples());
        }
        match self.vad.process_frame(&frame) {
            VadEvent::SpeechStart { .. } => {
                self.speech = true;
                self.turn_started = Some(Instant::now());
                None
            }
            VadEvent::TurnEnded { utterance_pcm, .. } if mode == ListeningMode::WakeWord => {
                self.speech = false;
                let started = self.turn_started.take();
                self.transcribe(&utterance_pcm, mode, started).await
            }
            _ => None,
        }
    }
    pub async fn step(&mut self) -> Option<ControllerEvent> {
        let mode = self.mode?;
        let frame = match self.capture.next_frame() {
            Ok(Some(f)) => f,
            Ok(None) => return None,
            Err(e) => return Some(ControllerEvent::Error(e.to_string())),
        };
        self.consume_frame(frame, mode).await
    }
    /// Abort without dispatching a transcript.
    pub fn cancel(&mut self) -> Vec<ControllerEvent> {
        if self.mode.take().is_none() {
            return vec![];
        }
        let mut events = Vec::new();
        if let Err(e) = self.capture.stop() {
            events.push(ControllerEvent::Error(e.to_string()));
        }
        self.pcm.clear();
        self.speech = false;
        self.wake_deadline = None;
        self.turn_started = None;
        self.vad.reset();
        events.push(ControllerEvent::Stopped);
        events
    }
    /// Stop capture and return the final transcript followed by Stopped.
    pub async fn stop(&mut self) -> Vec<ControllerEvent> {
        let Some(mode) = self.mode.take() else {
            return vec![];
        };
        let mut events = Vec::new();

        // Snapshot queued frames first, then stop capture and collect any final frame the
        // backend flushed during shutdown (e.g. a partial final audio buffer).
        let mut frames = Vec::new();
        while let Ok(Some(frame)) = self.capture.next_frame() {
            frames.push(frame);
        }
        if let Err(e) = self.capture.stop() {
            events.push(ControllerEvent::Error(e.to_string()));
        }
        while let Ok(Some(frame)) = self.capture.next_frame() {
            frames.push(frame);
        }

        for frame in frames {
            if let Some(event) = self.consume_frame(frame, mode).await {
                events.push(event);
            }
        }

        // End the in-progress VAD turn so short commands shorter than `min_speech_frames`
        // or still inside the hangover window are not clipped.
        if let Some(VadEvent::TurnEnded { utterance_pcm, .. }) = self.vad.flush() {
            if mode == ListeningMode::PushToTalk {
                self.speech = true;
            } else {
                self.speech = false;
                let started = self.turn_started.take();
                if let Some(event) = self.transcribe(&utterance_pcm, mode, started).await {
                    events.push(event);
                }
            }
        }

        let pcm = std::mem::take(&mut self.pcm);
        if mode == ListeningMode::PushToTalk
            && self.speech
            && !pcm.is_empty()
            && let Some(event) = self.transcribe(&pcm, mode, None).await
        {
            events.push(event);
        }
        self.pcm.clear();
        self.speech = false;
        self.wake_deadline = None;
        self.turn_started = None;
        self.vad.reset();
        events.push(ControllerEvent::Stopped);
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AudioFrame, MockAudioCapture, MockSttProvider, TranscriptChunk, VadConfig};
    fn controller(text: &str) -> VoiceController<MockAudioCapture, MockSttProvider> {
        let mut frames = Vec::new();
        for i in 0..4 {
            frames.push(AudioFrame::sine_wave(16_000, 20, 380.0, 0.35, i * 20));
        }
        for i in 4..10 {
            frames.push(AudioFrame::silence(16_000, 20, i * 20));
        }
        let capture = MockAudioCapture::from_frames(16_000, 1, frames);
        let stt = MockSttProvider::with_responses(vec![TranscriptChunk {
            text: text.into(),
            is_final: true,
            language: None,
            confidence: None,
            duration_ms: None,
        }]);
        VoiceController::new(
            capture,
            VoiceActivityDetector::new(VadConfig {
                hangover_ms: 100,
                ..VadConfig::default()
            }),
            stt,
        )
    }
    #[tokio::test]
    async fn push_to_talk_finalizes_and_stops() {
        let mut c = controller("open calendar");
        assert_eq!(
            c.start(ListeningMode::PushToTalk),
            ControllerEvent::Listening
        );
        assert!(matches!(
            c.start(ListeningMode::PushToTalk),
            ControllerEvent::Error(_)
        ));
        while c.capture.remaining_frames() > 0 {
            c.step().await;
        }
        assert_eq!(
            c.stop().await,
            vec![
                ControllerEvent::FinalTranscript {
                    text: "open calendar".into(),
                    via_wake_word: false
                },
                ControllerEvent::Stopped
            ]
        );
        assert!(!c.is_listening());
    }
    #[tokio::test]
    async fn wake_word_filters_and_cancel_discards() {
        let mut c = controller("Cue, open calendar");
        c.start(ListeningMode::WakeWord);
        let mut event = None;
        while c.capture.remaining_frames() > 0 {
            if let Some(e) = c.step().await {
                event = Some(e);
            }
        }
        assert_eq!(
            event,
            Some(ControllerEvent::FinalTranscript {
                text: "open calendar".into(),
                via_wake_word: true
            })
        );
        assert_eq!(c.cancel(), vec![ControllerEvent::Stopped]);
        assert!(c.cancel().is_empty());
    }
    #[test]
    fn bare_wake_arms_one_followup_and_expires() {
        let mut c = controller("unused");
        let now = Instant::now();
        assert_eq!(
            c.handle_wake_transcript(String::new(), true, true, now),
            Some(ControllerEvent::Listening)
        );
        assert_eq!(
            c.handle_wake_transcript(
                "open calendar".into(),
                false,
                true,
                now + Duration::from_secs(7)
            ),
            Some(ControllerEvent::FinalTranscript {
                text: "open calendar".into(),
                via_wake_word: true
            })
        );
        assert_eq!(
            c.handle_wake_transcript("another".into(), false, true, now + Duration::from_secs(7)),
            None
        );
        c.handle_wake_transcript(String::new(), true, true, now);
        c.wake_deadline = Some(now + Duration::from_secs(8));
        assert_eq!(
            c.handle_wake_transcript("too late".into(), false, true, now + Duration::from_secs(9)),
            None
        );
    }
    #[tokio::test]
    async fn separate_wake_and_command_are_transcribed_as_two_turns() {
        let mut c = controller("Cue");
        c.stt = MockSttProvider::with_responses(vec![
            TranscriptChunk {
                text: "Cue".into(),
                is_final: true,
                language: None,
                confidence: None,
                duration_ms: None,
            },
            TranscriptChunk {
                text: "open calendar".into(),
                is_final: true,
                language: None,
                confidence: None,
                duration_ms: None,
            },
        ]);
        let extra: Vec<_> = (0..10)
            .map(|i| {
                if i < 4 {
                    AudioFrame::sine_wave(16_000, 20, 380.0, 0.35, 200 + i * 20)
                } else {
                    AudioFrame::silence(16_000, 20, 200 + i * 20)
                }
            })
            .collect();
        for frame in extra {
            c.capture.push_frame(frame);
        }
        c.start(ListeningMode::WakeWord);
        let mut events = Vec::new();
        while c.capture.remaining_frames() > 0 {
            if let Some(event) = c.step().await {
                events.push(event);
            }
        }
        assert_eq!(
            events,
            vec![
                ControllerEvent::Listening,
                ControllerEvent::FinalTranscript {
                    text: "open calendar".into(),
                    via_wake_word: true
                }
            ]
        );
    }

    fn chunk(text: &str, is_final: bool) -> TranscriptChunk {
        TranscriptChunk {
            text: text.into(),
            is_final,
            language: None,
            confidence: None,
            duration_ms: None,
        }
    }

    fn speech_only_controller(
        text: &str,
        is_final: bool,
        speech_frames: usize,
    ) -> VoiceController<MockAudioCapture, MockSttProvider> {
        let frames: Vec<_> = (0..speech_frames)
            .map(|i| AudioFrame::sine_wave(16_000, 20, 380.0, 0.35, i as u64 * 20))
            .collect();
        let capture = MockAudioCapture::from_frames(16_000, 1, frames);
        let stt = MockSttProvider::with_responses(vec![chunk(text, is_final)]);
        VoiceController::new(
            capture,
            VoiceActivityDetector::new(VadConfig {
                hangover_ms: 100,
                ..VadConfig::default()
            }),
            stt,
        )
    }

    #[test]
    fn empty_transcript_keeps_follow_up_window_armed() {
        let mut c = controller("unused");
        let now = Instant::now();
        assert_eq!(
            c.handle_wake_transcript(String::new(), true, true, now),
            Some(ControllerEvent::Listening)
        );
        // Silence/noise transcription during the follow-up window must not disarm it.
        assert_eq!(
            c.handle_wake_transcript(String::new(), false, true, now + Duration::from_secs(1)),
            None
        );
        assert!(c.wake_deadline.is_some());
        assert_eq!(
            c.handle_wake_transcript(
                "turn off the lights".into(),
                false,
                true,
                now + Duration::from_secs(2)
            ),
            Some(ControllerEvent::FinalTranscript {
                text: "turn off the lights".into(),
                via_wake_word: true
            })
        );
        assert!(c.wake_deadline.is_none());
    }

    #[test]
    fn expired_follow_up_window_is_cleared_and_ignores_commands() {
        let mut c = controller("unused");
        let now = Instant::now();
        assert_eq!(
            c.handle_wake_transcript(String::new(), true, true, now),
            Some(ControllerEvent::Listening)
        );
        let expired = now + WAKE_FOLLOW_UP_WINDOW + Duration::from_millis(1);
        assert_eq!(
            c.handle_wake_transcript("too late".into(), false, true, expired),
            None
        );
        assert!(c.wake_deadline.is_none());

        // A new bare wake word re-arms cleanly after expiry.
        assert_eq!(
            c.handle_wake_transcript(String::new(), true, true, expired),
            Some(ControllerEvent::Listening)
        );
        assert!(c.wake_deadline.is_some());
    }

    #[tokio::test]
    async fn ptt_short_single_frame_command_is_flushed_on_stop() {
        let mut c = speech_only_controller("go", true, 1);
        assert_eq!(
            c.start(ListeningMode::PushToTalk),
            ControllerEvent::Listening
        );
        // One speech frame stays pending in VAD because min_speech_frames defaults to 2.
        while c.capture.remaining_frames() > 0 {
            assert_eq!(c.step().await, None);
        }
        assert!(!c.speech);
        assert_eq!(
            c.stop().await,
            vec![
                ControllerEvent::FinalTranscript {
                    text: "go".into(),
                    via_wake_word: false
                },
                ControllerEvent::Stopped
            ]
        );
        assert!(!c.is_listening());
    }

    #[tokio::test]
    async fn completed_turn_is_final_even_if_provider_marks_chunk_non_final() {
        let mut c = speech_only_controller("open calendar", false, 4);
        c.start(ListeningMode::PushToTalk);
        while c.capture.remaining_frames() > 0 {
            c.step().await;
        }
        assert_eq!(
            c.stop().await,
            vec![
                ControllerEvent::FinalTranscript {
                    text: "open calendar".into(),
                    via_wake_word: false
                },
                ControllerEvent::Stopped
            ]
        );
    }

    #[tokio::test]
    async fn wake_mode_stop_flushes_and_transcribes_mid_turn_speech() {
        let mut c = speech_only_controller("Cue, open notes", true, 3);
        c.start(ListeningMode::WakeWord);
        while c.capture.remaining_frames() > 0 {
            c.step().await;
        }
        assert_eq!(
            c.stop().await,
            vec![
                ControllerEvent::FinalTranscript {
                    text: "open notes".into(),
                    via_wake_word: true
                },
                ControllerEvent::Stopped
            ]
        );
        assert!(!c.is_listening());
    }

    #[tokio::test]
    async fn stop_without_start_returns_no_events_and_cancel_clears_state() {
        let mut c = controller("unused");
        assert!(c.stop().await.is_empty());
        assert!(c.cancel().is_empty());

        c.start(ListeningMode::PushToTalk);
        while c.capture.remaining_frames() > 0 {
            c.step().await;
        }
        assert_eq!(c.cancel(), vec![ControllerEvent::Stopped]);
        assert!(!c.is_listening());
        assert!(!c.speech);
        assert!(c.pcm.is_empty());
    }
}
