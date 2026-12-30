#!/usr/bin/env bash
# Generates the 35-file spoken QA corpus consumed by `voice_live_qa` and `voice_bench`.
# Requires macOS `say`, `ffmpeg`, and `python3`. Usage: voice_live_qa_corpus.sh [out_dir]
set -euo pipefail

OUT="${1:-/private/tmp/cue-voice-qa-corpus}"
mkdir -p "$OUT"
cd "$OUT"

say16() {
  local file="$1" rate="$2" text="$3" voice="${4:-Samantha}"
  say -v "$voice" -r "$rate" --data-format=LEI16@16000 -o "$file" "$text"
}

# 01-10: 10-command Cue benchmark corpus (also used by `voice_bench` via voice_live_qa layout).
say16 01_open_calculator.wav 175 "Open Calculator"
say16 02_calc_12_plus_34.wav 175 "Open Calculator and calculate 12 plus 34"
say16 03_discord_santics.wav 175 "Open Discord, go to san-tics, and say hello"
say16 04_scroll_down.wav 175 "Scroll down"
say16 05_close_tab.wav 175 "Close tab"
say16 06_open_downloads.wav 175 "Open Downloads"
say16 07_openrouter_safari.wav 175 "Open OpenRouter in Safari"
say16 08_scratch_that.wav 175 "Scratch that"
say16 09_make_it_rust.wav 175 "Actually make it about Rust"
say16 10_hey_cue_github.wav 175 "Hey Cue, open GitHub"

# 11-24: long, numeric, app-name, fast/slow, noisy, clipped, and edge-case commands.
say16 11_calc.wav 185 "Open Calculator and calculate 12 plus 34"
say16 12_long_20_words.wav 185 "Hey Cue, open Safari, go to github dot com, search for Rust audio libraries, and summarize the top three results"
say16 13_numbers.wav 185 "Set a timer for 12 minutes and 45 seconds"
say16 14_discord.wav 185 "Open Discord"
say16 15_safari.wav 185 "Open Safari"
say16 16_vscode.wav 185 "Open VS Code"
say16 17_calculator.wav 185 "Open Calculator"
say16 18_fast.wav 260 "Open Visual Studio Code and open the terminal"
say16 19_slow.wav 115 "Open System Settings and turn the volume down"
say16 20_hold_that_thought.wav 175 "Hold that thought"
say16 21_whats_on_my_screen.wav 185 "What's on my screen?"
say16 22_switch_to_slack.wav 185 "Switch to Slack and check my unread messages"
say16 23_punctuation.wav 175 "Search for the question, what is Rust?"
say16 24_noise_clean.wav 185 "Turn on dark mode"
ffmpeg -y -loglevel error -i 24_noise_clean.wav -f lavfi -i "anoisesrc=color=pink:amplitude=0.05:sample_rate=16000" \
  -filter_complex "[1:a]atrim=0:2.4,asetpts=PTS-STARTPTS[n];[0:a][n]amix=inputs=2:duration=first:normalize=0" \
  -ar 16000 -ac 1 -c:a pcm_s16le 24_noise_pink.wav

# 25-28: silence, hard-clipped, tiny 0.15 s, and >15 s multi-chunk utterance.
ffmpeg -y -loglevel error -f lavfi -i "anullsrc=r=16000:cl=mono" -t 2 -c:a pcm_s16le 25_silence_2s.wav
ffmpeg -y -loglevel error -i 04_scroll_down.wav -af "volume=20dB,alimiter=limit=0.999:attack=1:release=1" \
  -ar 16000 -ac 1 -c:a pcm_s16le 26_clipped_scroll_down.wav
ffmpeg -y -loglevel error -i 11_calc.wav -af "atrim=0:0.15,asetpts=PTS-STARTPTS" \
  -ar 16000 -ac 1 -c:a pcm_s16le 27_tiny_0.15s.wav
say16 28_over_15s.wav 165 "Hey Cue, open Safari and search for restaurants near me. [[slnc 1500]] Actually scratch that, open maps instead and search for coffee shops near me. [[slnc 2000]] And then read me the top three results and tell me which one is closest to my current location"

# 29-33: non-16 kHz inputs, empty data chunk, and 96 kHz WAVE_FORMAT_EXTENSIBLE stereo.
ffmpeg -y -loglevel error -i 11_calc.wav -ar 48000 -ac 2 -c:a pcm_s16le 29_48k_stereo.wav
ffmpeg -y -loglevel error -i 11_calc.wav -ar 44100 -ac 1 -c:a pcm_s16le 30_44k_mono.wav
ffmpeg -y -loglevel error -i 11_calc.wav -ar 8000 -ac 1 -c:a pcm_s16le 31_8k_mono.wav
python3 - <<'PY'
import struct
with open("32_empty.wav", "wb") as f:
    hdr = (
        b"RIFF"
        + struct.pack("<I", 36)
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16)
        + b"data"
        + struct.pack("<I", 0)
    )
    f.write(hdr)
PY
ffmpeg -y -loglevel error -i 18_fast.wav -ar 96000 -ac 2 -c:a pcm_s16le 33_96k_extensible.wav

# 34: 28 s utterance spanning two 15 s window boundaries.
say16 34_long_28s.wav 180 "Hey Cue, open Safari and search for restaurants near me. [[slnc 1000]] Actually scratch that, open maps instead and search for coffee shops near me. [[slnc 1500]] And then read me the top three results and tell me which one is closest to my current location. [[slnc 1500]] After that, open Discord and go to the general channel and say hello to everyone there. [[slnc 1500]] Finally, open Calculator and calculate twelve plus thirty four."

echo "Generated $(ls -1 *.wav | wc -l | tr -d ' ') WAV files in $OUT"
