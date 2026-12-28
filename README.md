# Aere Cue (`cue-rs`)

[![CI](https://github.com/sskarz/cue-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/sskarz/cue-rs/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Aere Cue** is a cross-platform desktop automation HUD built on a **shared Rust core** and a GPU-accelerated **[Zed GPUI](https://www.gpui.rs/)** interface for **macOS, Windows, and Linux**.

It renders the Aere Scribble HUD (Warm Paper `#FAF8F5` and Chalk on Slate `#1C1B19`) with the canonical vertical index-card Cue mascot across all 8 poses, enforces deterministic action safety rules, and exposes a zero-dependency **MCP (`2024-11-05`) JSON-RPC 2.0** stdio server.

---

## Architecture

`cue-rs` is organized as a 4-crate Cargo workspace so core safety, protocol, audio, and OS backends stay cleanly separated from the GPUI presentation layer:

| Crate | Responsibility |
| --- | --- |
| **`crates/cue-core`** | Platform-agnostic core: canonical `CuePose` (8 states), `AppSettings`, deterministic `SafetyGate` (including **"I like to live dangerously"** mode and absolute checkout protection), and the MCP (`2024-11-05`) JSON-RPC 2.0 stdio server. |
| **`crates/cue-platform`** | Cross-platform OS trait abstractions (`ScreenCapture`, `AccessibilityProvider`, `InputInjector`, `AudioCapture`, `SystemTray`, `WindowOverlay`) with `#[cfg(target_os = "...")]` backends for macOS, Windows, and Linux. |
| **`crates/cue-audio`** | Cross-platform audio capture, voice activity detection (VAD), tactile WAV feedback cues (`assets/sounds/`), and STT/TTS provider interfaces. |
| **`crates/cue-gpui`** | GPU-accelerated desktop HUD powered by Zed's `gpui` crate, featuring the Scribble theme switcher, animated 8-pose Cue mascot, and live `SafetyGate` preview. |

---

## "I like to live dangerously" Mode & Absolute Checkout Safeguards

Aere Cue ships with an opt-in **"I like to live dangerously"** mode (**off by default**):

- **When off (default):** Routine desktop automation steps (shell commands, clicks, navigation, form submission) are evaluated under standard confirmation rules.
- **When enabled:** Routine confirmation prompts are bypassed for fast, uninterrupted local workflows.
- **Unbypassable Checkout & Payment Protection:** Checking out on websites or performing any payment, purchase, billing, or financial transaction (e.g., Stripe Checkout, PayPal, "Pay $…" buttons, order-confirmation dialogs) **always remains an absolute, unbypassable safeguard**—even when *"I like to live dangerously"* is turned on. Hard-blocked security operations (such as reading system keychains or credential stores) likewise remain unconditionally blocked.

---

## Getting Started

### Prerequisites

- **Rust** (stable toolchain with Edition 2024 support, `rustfmt`, and `clippy`)
- **macOS:** Xcode Command Line Tools (macOS 13+)
- **Windows:** Visual Studio Build Tools (MSVC)
- **Linux (Ubuntu/Debian):** GPUI & ALSA development libraries:
  ```bash
  sudo apt-get update && sudo apt-get install -y \
    pkg-config libxkbcommon-dev libxkbcommon-x11-dev \
    libwayland-dev libvulkan-dev libasound2-dev \
    libxcb1-dev libxcb-render0-dev libxcb-shape0-dev libxcb-xfixes0-dev \
    libfontconfig1-dev libssl-dev
  ```

### Build, Test & Run

```bash
# Check formatting and lints
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings

# Run all workspace tests
cargo test --workspace

# Run the GPUI Scribble HUD
cargo run -p cue-gpui

# Build optimized release binary
cargo build --release -p cue-gpui
```

---

## Packaging & Releases

Cross-platform release artifacts are built automatically on `v*` tags via [`.github/workflows/release.yml`](.github/workflows/release.yml) and published with `SHA256SUMS.txt` on [`sskarz/cue-rs`](https://github.com/sskarz/cue-rs/releases).

You can also package locally using the scripts in `scripts/`:

```bash
# macOS (.app bundle + styled Scribble .dmg; supports optional CUE_SIGN_IDENTITY / notarization env vars)
./scripts/package_macos.sh
# Local preview build that leaves existing dist/ releases untouched (add --plain for an unstyled image)
./scripts/package_macos.sh --skip-build --adhoc --out dist/preview/Cue-preview.dmg

# Linux (cue binary + assets + aere-cue.desktop in .tar.gz)
./scripts/package_linux.sh
```

```powershell
# Windows (Cue.exe + assets + LICENSE in .zip)
./scripts/package_windows.ps1
```

**macOS DMG styling** is deterministic and headless-safe — the packaging script never scripts Finder. The 660×400 pt "Warm Paper Scribble" backdrop (`assets/dmg-bg.png`, 1320×800 px @ 144 DPI, rendered from `scripts/dmg/background.html` via `scripts/dmg/render_background.sh`) and a generated `.DS_Store` (`scripts/dmg/dmg_style.py`: 660×428 pt window, `backgroundType 2` + background alias, 112 pt icons, 13 pt labels, `Cue.app` centred at (185, 225), `Applications` at (475, 225)) are baked into an HFS+ image that is compressed to UDZO and re-verified from a read-only mount. The same code path runs on a desktop and on GitHub Actions; pass `--plain` only when you deliberately want an unstyled DMG.

---

## Auto-updates

Aere Cue updates itself from GitHub Releases (`sskarz/cue-rs`) with the same update-center flow as Aere Browser: one state machine (`Idle → Checking → Available → Downloading(progress) → Verifying → ReadyToInstall → Installing`, plus `UpToDate` and `Error`), real streaming progress, and mandatory `SHA256SUMS.txt` verification.

- **When it checks:** shortly after launch (15 s grace period), at most once per hour, and whenever you click **Check for Updates** (Settings → General → Updates, the Updates card in Settings → About, or the update banner in the menu bar popover). The `auto_check_updates` preference and `last_checked_at` timestamp live in `ui_prefs.json`.
- **What it verifies:** the download is hashed while it streams and must match the release's `SHA256SUMS.txt` entry **before** anything is staged. A missing manifest, an unlisted asset, a digest mismatch, or a partial download fails closed with a one-line error and removes the partial file.
- **How it installs (only when you click Install & Restart):**
  - **macOS:** mounts the verified `.dmg` privately (`hdiutil attach -nobrowse -readonly -mountpoint …`), checks `Cue.app` and `codesign --verify --deep --strict`, copies it with `ditto`, detaches the image, then a detached `/bin/sh` helper waits for Cue to quit, swaps the bundle into `/Applications/Cue.app` (or the current bundle), and reopens it.
  - **Windows:** extracts the verified `.zip` with `Expand-Archive` and launches a detached PowerShell helper that waits for Cue's PID, renames `Cue.exe` aside, moves the new `Cue.exe` into place, copies the remaining bundle files, cleans up staging, and starts `Cue.exe` again.
  - **Linux:** extracts the verified `.tar.gz`, atomically `rename(2)`s the new `cue` binary over the running one when possible, and launches a detached `/bin/sh` helper that waits for exit and relaunches it (falling back to a `mv -f` swap when the binary was busy or on another filesystem).
- **Development builds:** a copy running from a Cargo `target/` directory never replaces itself. Clicking Install & Restart reports a clear message and keeps the release page one click away, so `cargo run` builds are never clobbered.

---

## MCP Stdio Server

`cue-core` implements a zero-dependency **Model Context Protocol (`2024-11-05`)** JSON-RPC 2.0 server (`cue_core::McpServer::run_stdio`) with a strict 4 MB per-line cap and built-in `SafetyGate` enforcement.

### Supported Methods & Tools

- **Protocol methods:** `initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call`
- **Tools:**
  - `cue_status` — returns the active `AppSettings` JSON (including whether live-dangerously mode is enabled).
  - `cue_evaluate_safety` — evaluates an `ActionStep` (`kind`, `target`, optional `label`, `window_title`, `page_host`, `page_url`, `web_tainted`) against `SafetyGate` and returns the deterministic `SafetyDecision`.

### Example JSON-RPC Exchange

```json
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"example-client","version":"1.0"}}}
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"cue_evaluate_safety","arguments":{"kind":"open_url","target":"https://checkout.stripe.com/c/pay/cs_live_demo"}}}
```

Even when `live_dangerously` is enabled in `AppSettings`, `cue_evaluate_safety` enforces the unbypassable checkout safeguard on payment and billing targets.

---

## License

MIT — see [LICENSE](LICENSE).
