# Aere Cue — Shared Rust Core + GPUI Workspace

This Cargo workspace implements the cross-platform Rust architecture for **Aere Cue** (macOS, Windows, Linux):

- **`crates/cue-core`**: Platform-agnostic core — canonical `CuePose` (8 states), `AppSettings`, `SafetyGate` (including **"I like to live dangerously"** mode and **absolute, unbypassable checkout/payment/billing/financial safeguards**), and an MCP (`2024-11-05`) JSON-RPC 2.0 stdio server.
- **`crates/cue-platform`**: Cross-platform OS trait abstractions (`ScreenCapture`, `AccessibilityProvider`, `InputInjector`, `AudioCapture`, `SystemTray`, `WindowOverlay`) with `#[cfg(target_os = "...")]` backends for macOS, Windows, and Linux.
- **`crates/cue-gpui`**: GPU-accelerated desktop UI powered by Zed's `gpui` crate, implementing the Aere Scribble HUD (Warm Paper `#FAF8F5` / Chalk on Slate `#1C1B19`), the canonical vertical index-card Cue mascot across all 8 poses, and a live **"I like to live dangerously"** toggle with the unbypassable checkout-safeguard badge.

## Commands

```bash
# Run all workspace unit tests
cargo test --workspace

# Type-check all crates
cargo check --workspace

# Build and launch the GPUI Scribble HUD prototype
cargo build -p cue-gpui
cargo run -p cue-gpui
```
