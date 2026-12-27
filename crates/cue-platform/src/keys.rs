//! Pure-Rust key-chord parsing and OS keycode translation helpers.

use crate::{PlatformError, PlatformResult};
use serde::{Deserialize, Serialize};

/// Canonical keyboard modifier keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Modifier {
    Command,
    Control,
    Alt,
    Shift,
}

/// Canonical non-modifier key codes supported across OS backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KeyCode {
    Char(char),
    Enter,
    Tab,
    Escape,
    Backspace,
    Delete,
    Space,
    Up,
    Down,
    Left,
    Right,
    Home,
    End,
    PageUp,
    PageDown,
    F(u8),
}

/// Parsed keyboard shortcut (zero or more modifiers + a primary key).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyChord {
    pub modifiers: Vec<Modifier>,
    pub key: KeyCode,
}

/// Parses a human-readable key chord such as `"Cmd+Shift+K"`, `"Ctrl+Alt+Delete"`, or `"Return"`.
pub fn parse_key_chord(input: &str) -> PlatformResult<KeyChord> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(PlatformError::InvalidInput("empty key chord".into()));
    }

    let mut modifiers: Vec<Modifier> = Vec::new();
    let mut primary_key: Option<KeyCode> = None;

    for raw_part in trimmed.split('+') {
        let token = raw_part.trim();
        if token.is_empty() {
            return Err(PlatformError::InvalidInput(format!(
                "invalid key chord '{input}': empty token"
            )));
        }

        let lower = token.to_ascii_lowercase();
        if let Some(m) = parse_modifier(&lower) {
            if !modifiers.contains(&m) {
                modifiers.push(m);
            }
            continue;
        }

        let key = parse_key(&lower)?;
        if primary_key.is_some() {
            return Err(PlatformError::InvalidInput(format!(
                "invalid key chord '{input}': multiple non-modifier keys"
            )));
        }
        primary_key = Some(key);
    }

    let key = primary_key.ok_or_else(|| {
        PlatformError::InvalidInput(format!("invalid key chord '{input}': missing primary key"))
    })?;

    modifiers.sort();
    Ok(KeyChord { modifiers, key })
}

fn parse_modifier(lower: &str) -> Option<Modifier> {
    match lower {
        "cmd" | "command" | "meta" | "super" | "win" | "windows" => Some(Modifier::Command),
        "ctrl" | "control" => Some(Modifier::Control),
        "alt" | "opt" | "option" => Some(Modifier::Alt),
        "shift" => Some(Modifier::Shift),
        _ => None,
    }
}

fn parse_key(lower: &str) -> PlatformResult<KeyCode> {
    match lower {
        "enter" | "return" | "ret" => Ok(KeyCode::Enter),
        "tab" => Ok(KeyCode::Tab),
        "esc" | "escape" => Ok(KeyCode::Escape),
        "backspace" | "bksp" | "bs" => Ok(KeyCode::Backspace),
        "del" | "delete" | "forwarddelete" => Ok(KeyCode::Delete),
        "space" | "spacebar" => Ok(KeyCode::Space),
        "up" | "arrowup" => Ok(KeyCode::Up),
        "down" | "arrowdown" => Ok(KeyCode::Down),
        "left" | "arrowleft" => Ok(KeyCode::Left),
        "right" | "arrowright" => Ok(KeyCode::Right),
        "home" => Ok(KeyCode::Home),
        "end" => Ok(KeyCode::End),
        "pageup" | "pgup" => Ok(KeyCode::PageUp),
        "pagedown" | "pgdn" => Ok(KeyCode::PageDown),
        _ => {
            if let Some(rest) = lower.strip_prefix('f')
                && let Ok(n) = rest.parse::<u8>()
                && (1..=12).contains(&n)
            {
                return Ok(KeyCode::F(n));
            }
            let mut chars = lower.chars();
            if let (Some(ch), None) = (chars.next(), chars.next())
                && ch.is_ascii_graphic()
            {
                return Ok(KeyCode::Char(ch));
            }
            Err(PlatformError::InvalidInput(format!(
                "unknown key '{lower}'"
            )))
        }
    }
}

impl KeyChord {
    /// Returns the macOS `CGKeyCode` (virtual keycode) for this chord's primary key.
    pub fn macos_virtual_keycode(&self) -> Option<u16> {
        match self.key {
            KeyCode::Char(c) => match c {
                'a' => Some(0x00),
                's' => Some(0x01),
                'd' => Some(0x02),
                'f' => Some(0x03),
                'h' => Some(0x04),
                'g' => Some(0x05),
                'z' => Some(0x06),
                'x' => Some(0x07),
                'c' => Some(0x08),
                'v' => Some(0x09),
                'b' => Some(0x0B),
                'q' => Some(0x0C),
                'w' => Some(0x0D),
                'e' => Some(0x0E),
                'r' => Some(0x0F),
                'y' => Some(0x10),
                't' => Some(0x11),
                '1' => Some(0x12),
                '2' => Some(0x13),
                '3' => Some(0x14),
                '4' => Some(0x15),
                '6' => Some(0x16),
                '5' => Some(0x17),
                '=' => Some(0x18),
                '9' => Some(0x19),
                '7' => Some(0x1A),
                '-' => Some(0x1B),
                '8' => Some(0x1C),
                '0' => Some(0x1D),
                ']' => Some(0x1E),
                'o' => Some(0x1F),
                'u' => Some(0x20),
                '[' => Some(0x21),
                'i' => Some(0x22),
                'p' => Some(0x23),
                'l' => Some(0x25),
                'j' => Some(0x26),
                '\'' => Some(0x27),
                'k' => Some(0x28),
                ';' => Some(0x29),
                '\\' => Some(0x2A),
                ',' => Some(0x2B),
                '/' => Some(0x2C),
                'n' => Some(0x2D),
                'm' => Some(0x2E),
                '.' => Some(0x2F),
                '`' => Some(0x32),
                _ => None,
            },
            KeyCode::Enter => Some(0x24),
            KeyCode::Tab => Some(0x30),
            KeyCode::Space => Some(0x31),
            KeyCode::Backspace => Some(0x33),
            KeyCode::Escape => Some(0x35),
            KeyCode::Delete => Some(0x75),
            KeyCode::Left => Some(0x7B),
            KeyCode::Right => Some(0x7C),
            KeyCode::Down => Some(0x7D),
            KeyCode::Up => Some(0x7E),
            KeyCode::Home => Some(0x73),
            KeyCode::End => Some(0x77),
            KeyCode::PageUp => Some(0x74),
            KeyCode::PageDown => Some(0x79),
            KeyCode::F(n) => match n {
                1 => Some(0x7A),
                2 => Some(0x78),
                3 => Some(0x63),
                4 => Some(0x76),
                5 => Some(0x60),
                6 => Some(0x61),
                7 => Some(0x62),
                8 => Some(0x64),
                9 => Some(0x65),
                10 => Some(0x6D),
                11 => Some(0x67),
                12 => Some(0x6F),
                _ => None,
            },
        }
    }

    /// Returns the macOS `CGEventFlags` bitmask for this chord's modifiers.
    pub fn macos_event_flags(&self) -> u64 {
        const MASK_SHIFT: u64 = 0x0002_0000;
        const MASK_CONTROL: u64 = 0x0004_0000;
        const MASK_ALTERNATE: u64 = 0x0008_0000;
        const MASK_COMMAND: u64 = 0x0010_0000;

        let mut flags = 0u64;
        for m in &self.modifiers {
            flags |= match m {
                Modifier::Shift => MASK_SHIFT,
                Modifier::Control => MASK_CONTROL,
                Modifier::Alt => MASK_ALTERNATE,
                Modifier::Command => MASK_COMMAND,
            };
        }
        flags
    }

    /// Formats the chord as a Windows `System.Windows.Forms.SendKeys` sequence.
    pub fn to_windows_sendkeys(&self) -> String {
        let mut out = String::new();
        for m in &self.modifiers {
            match m {
                Modifier::Control | Modifier::Command => out.push('^'),
                Modifier::Alt => out.push('%'),
                Modifier::Shift => out.push('+'),
            }
        }
        match self.key {
            KeyCode::Char(c) => match c {
                '+' | '^' | '%' | '~' | '(' | ')' | '{' | '}' | '[' | ']' => {
                    out.push('{');
                    out.push(c);
                    out.push('}');
                }
                _ => out.push(c),
            },
            KeyCode::Enter => out.push_str("{ENTER}"),
            KeyCode::Tab => out.push_str("{TAB}"),
            KeyCode::Escape => out.push_str("{ESC}"),
            KeyCode::Backspace => out.push_str("{BACKSPACE}"),
            KeyCode::Delete => out.push_str("{DELETE}"),
            KeyCode::Space => out.push(' '),
            KeyCode::Up => out.push_str("{UP}"),
            KeyCode::Down => out.push_str("{DOWN}"),
            KeyCode::Left => out.push_str("{LEFT}"),
            KeyCode::Right => out.push_str("{RIGHT}"),
            KeyCode::Home => out.push_str("{HOME}"),
            KeyCode::End => out.push_str("{END}"),
            KeyCode::PageUp => out.push_str("{PGUP}"),
            KeyCode::PageDown => out.push_str("{PGDN}"),
            KeyCode::F(n) => out.push_str(&format!("{{F{n}}}")),
        }
        out
    }

    /// Formats the chord for Linux `xdotool key <chord>`.
    pub fn to_xdotool_chord(&self) -> String {
        let mut parts: Vec<String> = Vec::with_capacity(self.modifiers.len() + 1);
        for m in &self.modifiers {
            parts.push(
                match m {
                    Modifier::Command => "super",
                    Modifier::Control => "ctrl",
                    Modifier::Alt => "alt",
                    Modifier::Shift => "shift",
                }
                .to_string(),
            );
        }
        let key_str = match self.key {
            KeyCode::Char(c) => c.to_string(),
            KeyCode::Enter => "Return".to_string(),
            KeyCode::Tab => "Tab".to_string(),
            KeyCode::Escape => "Escape".to_string(),
            KeyCode::Backspace => "BackSpace".to_string(),
            KeyCode::Delete => "Delete".to_string(),
            KeyCode::Space => "space".to_string(),
            KeyCode::Up => "Up".to_string(),
            KeyCode::Down => "Down".to_string(),
            KeyCode::Left => "Left".to_string(),
            KeyCode::Right => "Right".to_string(),
            KeyCode::Home => "Home".to_string(),
            KeyCode::End => "End".to_string(),
            KeyCode::PageUp => "Prior".to_string(),
            KeyCode::PageDown => "Next".to_string(),
            KeyCode::F(n) => format!("F{n}"),
        };
        parts.push(key_str);
        parts.join("+")
    }
}
