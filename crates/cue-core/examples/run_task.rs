//! Run a task with the same runtime as the GPUI application. Confirmations are denied.
mod app_state {
    use serde::{Deserialize, Serialize};
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    pub enum ModelProvider {
        OpenRouter,
        Anthropic,
        OpenAi,
        Google,
        LocalOllama,
        ClaudeCode,
        Codex,
        Antigravity,
        OpenCode,
    }
    impl ModelProvider {
        pub const fn acp_agent(self) -> Option<cue_core::AcpAgentKind> {
            match self {
                Self::ClaudeCode => Some(cue_core::AcpAgentKind::ClaudeCode),
                Self::Codex => Some(cue_core::AcpAgentKind::Codex),
                Self::Antigravity => Some(cue_core::AcpAgentKind::Antigravity),
                Self::OpenCode => Some(cue_core::AcpAgentKind::OpenCode),
                _ => None,
            }
        }
        pub const fn label(self) -> &'static str {
            match self {
                Self::OpenRouter => "OpenRouter",
                Self::Anthropic => "Anthropic",
                Self::OpenAi => "OpenAI",
                Self::Google => "Google Gemini",
                Self::LocalOllama => "Local (Ollama)",
                Self::ClaudeCode => "Claude Code",
                Self::Codex => "Codex",
                Self::Antigravity => "Antigravity",
                Self::OpenCode => "OpenCode",
            }
        }
        pub const fn models(self) -> &'static [&'static str] {
            match self {
                Self::OpenRouter => &["deepseek/deepseek-v4.1-flash-1214"],
                Self::Anthropic => &["claude-sonnet-5-6"],
                Self::OpenAi => &["gpt-6.3-astra"],
                Self::Google => &["gemini-4-neon"],
                Self::LocalOllama => &["qwen3.6-vl:8b"],
                Self::ClaudeCode => &["acp/claude-code"],
                Self::Codex => &["acp/codex"],
                Self::Antigravity => &["acp/antigravity"],
                Self::OpenCode => &["acp/opencode"],
            }
        }
    }
}
#[allow(dead_code)]
#[path = "../../cue-gpui/src/runtime.rs"]
mod runtime;

fn main() {
    use cue_core::{AppSettings, ConfigStore};
    use runtime::{RuntimeBridge, RuntimeCommand, RuntimeEvent, UiPreferences};
    use std::{
        sync::Arc,
        time::{Duration, Instant},
    };
    let Some(prompt) = std::env::args().nth(1) else {
        eprintln!("Usage: cargo run -p cue-core --example run_task -- 'task'");
        std::process::exit(2)
    };
    let mut prefs = UiPreferences {
        tactile_cues_enabled: false,
        ..UiPreferences::default()
    };
    if let Ok(model) = std::env::var("CUE_MODEL") {
        prefs.selected_model = model;
    }
    if let Ok(provider) = std::env::var("CUE_PROVIDER") {
        prefs.provider = match provider.as_str() {
            "openrouter" => app_state::ModelProvider::OpenRouter,
            "openai" => app_state::ModelProvider::OpenAi,
            "google" => app_state::ModelProvider::Google,
            "ollama" => app_state::ModelProvider::LocalOllama,
            "claude_code" | "claude-code" | "claude" => app_state::ModelProvider::ClaudeCode,
            "codex" => app_state::ModelProvider::Codex,
            "antigravity" | "agy" => app_state::ModelProvider::Antigravity,
            "opencode" => app_state::ModelProvider::OpenCode,
            _ => app_state::ModelProvider::Anthropic,
        };
        if std::env::var("CUE_MODEL").is_err() {
            prefs.selected_model = prefs.provider.models()[0].into();
        }
    }
    let (state_dir, cleanup_state_dir) = match std::env::var_os("CUE_STATE_DIR") {
        Some(dir) if !dir.is_empty() => {
            let path = std::path::PathBuf::from(dir);
            let _ = std::fs::create_dir_all(&path);
            (path, false)
        }
        _ => (
            std::env::temp_dir().join(format!("cue-run-task-{}", std::process::id())),
            true,
        ),
    };
    let bridge = RuntimeBridge::spawn_with(
        ConfigStore::new(state_dir.join("settings.json")),
        Arc::from(cue_platform::default_backend()),
        cue_audio::cues::CueAudioPlayer::with_cache_dir(state_dir.join("audio")),
    );
    let mut settings = AppSettings::default();
    if matches!(
        std::env::var("CUE_LIVE_DANGEROUSLY").as_deref(),
        Ok("1" | "true" | "TRUE" | "yes")
    ) {
        settings.live_dangerously = true;
    }
    bridge.send(RuntimeCommand::RunTask {
        prompt,
        settings,
        prefs,
    });
    let started = Instant::now();
    loop {
        for event in bridge.drain_events() {
            match event {
                RuntimeEvent::Log { message } => println!("{message}"),
                RuntimeEvent::ConfirmationRequired {
                    request_id, risk, ..
                } => {
                    println!(
                        "Confirmation required (automatically denied): {}",
                        risk.summary
                    );
                    bridge.send(RuntimeCommand::ResolveConfirmation {
                        request_id,
                        approved: false,
                        reason: Some("CLI does not approve actions".into()),
                    });
                }
                RuntimeEvent::TaskFinished { ok, summary } => {
                    println!(
                        "{} ({:.2}s): {summary}",
                        if ok { "PASS" } else { "FAIL" },
                        started.elapsed().as_secs_f64()
                    );
                    if cleanup_state_dir {
                        let _ = std::fs::remove_dir_all(&state_dir);
                    }
                    if !ok {
                        std::process::exit(1)
                    }
                    return;
                }
                _ => {}
            }
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}
