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

fn parse_provider(raw: &str) -> Result<app_state::ModelProvider, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "openrouter" => Ok(app_state::ModelProvider::OpenRouter),
        "anthropic" => Ok(app_state::ModelProvider::Anthropic),
        "openai" => Ok(app_state::ModelProvider::OpenAi),
        "google" | "gemini" => Ok(app_state::ModelProvider::Google),
        "ollama" | "local" | "local_ollama" | "local-ollama" => {
            Ok(app_state::ModelProvider::LocalOllama)
        }
        "claude_code" | "claude-code" | "claude" => Ok(app_state::ModelProvider::ClaudeCode),
        "codex" => Ok(app_state::ModelProvider::Codex),
        "antigravity" | "agy" => Ok(app_state::ModelProvider::Antigravity),
        "opencode" => Ok(app_state::ModelProvider::OpenCode),
        other => Err(format!(
            "Unsupported provider '{other}'. Expected one of: openrouter, anthropic, openai, google, ollama, claude-code, codex, antigravity, opencode."
        )),
    }
}

fn print_usage() {
    eprintln!(
        "Usage: cargo run -p cue-core --example run_task -- [--provider claude-code|codex|antigravity|opencode|openrouter|anthropic|openai|google|ollama] [--model <model>] [--live-dangerously] '<task>'"
    );
}

fn main() {
    use cue_core::{AppSettings, ConfigStore};
    use runtime::{RuntimeBridge, RuntimeCommand, RuntimeEvent, UiPreferences};
    use std::{
        sync::Arc,
        time::{Duration, Instant},
    };
    let mut cli_provider: Option<String> = None;
    let mut cli_model: Option<String> = None;
    let mut cli_live_dangerously = false;
    let mut prompt_parts: Vec<String> = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--" {
            prompt_parts.extend(args);
            break;
        } else if arg == "-h" || arg == "--help" {
            print_usage();
            return;
        } else if arg == "--provider" || arg == "-p" {
            let Some(val) = args.next() else {
                eprintln!("Missing value for {arg}");
                print_usage();
                std::process::exit(2);
            };
            cli_provider = Some(val);
        } else if let Some(val) = arg.strip_prefix("--provider=") {
            cli_provider = Some(val.to_string());
        } else if arg == "--model" || arg == "-m" {
            let Some(val) = args.next() else {
                eprintln!("Missing value for {arg}");
                print_usage();
                std::process::exit(2);
            };
            cli_model = Some(val);
        } else if let Some(val) = arg.strip_prefix("--model=") {
            cli_model = Some(val.to_string());
        } else if arg == "--live-dangerously" {
            cli_live_dangerously = true;
        } else {
            prompt_parts.push(arg);
        }
    }
    let prompt = prompt_parts.join(" ").trim().to_string();
    if prompt.is_empty() {
        print_usage();
        std::process::exit(2);
    }

    let mut prefs = UiPreferences {
        tactile_cues_enabled: false,
        ..UiPreferences::default()
    };
    let env_provider = std::env::var("CUE_PROVIDER")
        .ok()
        .filter(|v| !v.trim().is_empty());
    let env_model = std::env::var("CUE_MODEL")
        .ok()
        .filter(|v| !v.trim().is_empty());
    let selected_provider = cli_provider.or(env_provider);
    let selected_model = cli_model.or(env_model);

    if let Some(provider_raw) = selected_provider {
        match parse_provider(&provider_raw) {
            Ok(provider) => prefs.provider = provider,
            Err(err) => {
                eprintln!("{err}");
                std::process::exit(2);
            }
        }
        if selected_model.is_none() {
            prefs.selected_model = prefs.provider.models()[0].into();
        }
    }
    if let Some(model) = selected_model {
        prefs.selected_model = model;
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
    if cli_live_dangerously
        || matches!(
            std::env::var("CUE_LIVE_DANGEROUSLY").as_deref(),
            Ok("1" | "true" | "TRUE" | "yes")
        )
    {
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
