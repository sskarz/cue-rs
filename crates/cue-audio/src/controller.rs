//! Poll-driven voice controller. The owner drives `step` while capture is active.
use crate::{
    AudioCaptureSource, SttConfig, SttProvider, VadEvent, VoiceActivityDetector, strip_wake_word,
};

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
        }
    }
    pub fn start(&mut self, mode: ListeningMode) -> ControllerEvent {
        if self.mode.is_some() {
            return ControllerEvent::Error("already listening".into());
        }
        self.vad.reset();
        self.pcm.clear();
        self.speech = false;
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
    async fn transcribe(&self, pcm: &[i16], mode: ListeningMode) -> Option<ControllerEvent> {
        match self
            .stt
            .transcribe_pcm(pcm, self.capture.sample_rate(), 1, &SttConfig::default())
            .await
        {
            Err(e) => Some(ControllerEvent::Error(e.to_string())),
            Ok(chunk) => {
                let (text, matched) = if mode == ListeningMode::WakeWord {
                    strip_wake_word(&chunk.text, &["hey cue".into(), "cue".into()])
                } else {
                    (chunk.text.trim().to_owned(), false)
                };
                if text.is_empty() || (mode == ListeningMode::WakeWord && !matched) {
                    None
                } else if chunk.is_final {
                    Some(ControllerEvent::FinalTranscript {
                        text,
                        via_wake_word: mode == ListeningMode::WakeWord,
                    })
                } else {
                    Some(ControllerEvent::PartialTranscript(text))
                }
            }
        }
    }
    pub async fn step(&mut self) -> Option<ControllerEvent> {
        let mode = self.mode?;
        let frame = match self.capture.next_frame() {
            Ok(Some(f)) => f,
            Ok(None) => return None,
            Err(e) => return Some(ControllerEvent::Error(e.to_string())),
        };
        if mode == ListeningMode::PushToTalk {
            self.pcm.extend(frame.mono_samples());
        }
        match self.vad.process_frame(&frame) {
            VadEvent::SpeechStart { .. } => {
                self.speech = true;
                None
            }
            VadEvent::TurnEnded { utterance_pcm, .. } if mode == ListeningMode::WakeWord => {
                self.transcribe(&utterance_pcm, mode).await
            }
            _ => None,
        }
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
        while let Ok(Some(frame)) = self.capture.next_frame() {
            if mode == ListeningMode::PushToTalk {
                self.pcm.extend(frame.mono_samples());
            }
            if matches!(self.vad.process_frame(&frame), VadEvent::SpeechStart { .. }) {
                self.speech = true;
            }
        }
        if let Err(e) = self.capture.stop() {
            events.push(ControllerEvent::Error(e.to_string()));
        }
        if mode == ListeningMode::PushToTalk
            && self.speech
            && let Some(event) = self.transcribe(&self.pcm, mode).await
        {
            events.push(event);
        }
        self.pcm.clear();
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
}
