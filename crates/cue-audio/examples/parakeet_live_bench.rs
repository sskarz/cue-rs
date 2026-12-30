use std::path::PathBuf;
use std::time::Instant;

use cue_audio::parakeet::{ParakeetLocalStt, ParakeetModelChoice};
use cue_audio::stt::{SttConfig, SttProvider};
use cue_audio::voice_policy::VoiceLexicon;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("Usage: parakeet_live_bench <wav1> [wav2 ...]");
        std::process::exit(2);
    }

    let stt = ParakeetLocalStt::auto_discover(ParakeetModelChoice::EnglishV2)
        .with_domain_normalization(false);
    let lexicon = VoiceLexicon::built_in();

    let cache = stt
        .resolved_cache()
        .expect("Parakeet model cache must be present");
    println!("model_path: {}", cache.root_dir.display());
    println!("backend: {}", stt.backend_label());
    println!("is_available: {}", stt.is_available());
    assert!(stt.is_available(), "ParakeetLocalStt must be available");

    let cold_start = Instant::now();
    stt.warm_load()?;
    let cold_ms = cold_start.elapsed().as_secs_f64() * 1000.0;
    println!("cold_load_ms: {cold_ms:.1}");

    for arg in args {
        let path = PathBuf::from(&arg);
        let wav_bytes = std::fs::read(&path)?;
        let started = Instant::now();
        let chunk = stt
            .transcribe_wav(&wav_bytes, &SttConfig::default())
            .await?;
        let latency_ms = started.elapsed().as_secs_f64() * 1000.0;
        let audio_ms = chunk.duration_ms.unwrap_or(0) as f64;
        let rtf = if audio_ms > 0.0 {
            latency_ms / audio_ms
        } else {
            0.0
        };
        let normalized = lexicon.normalize_domain_terms(&chunk.text);
        println!(
            "wav={} | audio_ms={:.0} | latency_ms={:.1} | rtf={:.3} | raw={:?} | normalized={:?}",
            path.file_name().and_then(|n| n.to_str()).unwrap_or(&arg),
            audio_ms,
            latency_ms,
            rtf,
            chunk.text,
            normalized
        );
    }

    ParakeetLocalStt::unload_cached_models();
    Ok(())
}
