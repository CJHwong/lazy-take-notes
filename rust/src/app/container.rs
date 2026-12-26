//! The composition root: config in, the concrete objects a session uses out.

use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};

use regex::Regex;
use serde_json::Value as JsonValue;
use yaml_serde::{Mapping, Value};

#[cfg(target_os = "macos")]
use crate::adapters::audio::coreaudio_tap::CoreAudioTapSource;
use crate::adapters::audio::microphone::MicrophoneSource;
#[cfg(any(target_os = "macos", target_os = "windows"))]
use crate::adapters::audio::microphone::play_test_tone;
use crate::adapters::audio::mixed::TestTone;
use crate::adapters::audio::mixed::{MAX_MIC_GAIN, MixTiming, MixedAudioSource};
#[cfg(target_os = "linux")]
use crate::adapters::audio::pulse_monitor::PulseMonitorSource;
#[cfg(target_os = "windows")]
use crate::adapters::audio::wasapi_loopback::WasapiLoopbackSource;
use crate::adapters::config_file::load_raw;
use crate::adapters::llm::ollama::OllamaLlmClient;
use crate::adapters::llm::openai::OpenAiCompatClient;
use crate::adapters::paths::Paths;
use crate::adapters::plugins::llm::PluginLlmClient;
use crate::adapters::plugins::manifest::Manifest;
use crate::adapters::pyrepr::py_repr_json;
use crate::config::{InfraConfig, build_app_config, build_infra_config};
use crate::domain::config::AppConfig;
use crate::ports::llm::LlmClient;

const LLM_PROVIDERS: [&str; 2] = ["ollama", "openai"];
const TRANSCRIPTION_PROVIDERS: [&str; 1] = ["whisper-cpp"];

pub struct Loaded {
    pub config: AppConfig,
    pub infra: InfraConfig,
    pub paths: Paths,
}

/// Read the config, with `--output-dir` merged on top. The error is the text after "Error: ".
pub fn load_config(config_path: Option<&Path>, output_dir: Option<&str>) -> Result<Loaded, String> {
    let paths = Paths::for_user().ok_or("cannot find the home folder")?;
    let overrides = output_dir.map(|dir| {
        let mut output = Mapping::new();
        output.insert("directory".into(), dir.into());
        let mut top = Mapping::new();
        top.insert("output".into(), Value::Mapping(output));
        Value::Mapping(top)
    });
    let raw = load_raw(&paths, config_path, overrides.as_ref()).map_err(|e| e.to_string())?;
    Ok(Loaded {
        config: build_app_config(&raw)?,
        infra: build_infra_config(&raw)?,
        paths,
    })
}

/// The base output folder, with `~` expanded.
pub fn resolve_base_dir(paths: &Paths, output_dir: Option<&str>, config: &AppConfig) -> PathBuf {
    as_python_path(&paths.expand_user(output_dir.unwrap_or(&config.output.directory)))
}

/// The path as Python's `Path` keeps it: no `.` parts and no trailing slash, so
/// `./output/` prints as `output`.
fn as_python_path(path: &Path) -> PathBuf {
    let kept: PathBuf = path
        .components()
        .filter(|part| *part != std::path::Component::CurDir)
        .collect();
    if kept.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        kept
    }
}

static UNSAFE_LABEL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[^\w\-]").expect("valid regex"));

/// `label` with every character but word characters and `-` turned into `_`.
pub fn safe_label(label: &str) -> String {
    UNSAFE_LABEL.replace_all(label, "_").into_owned()
}

/// Most file systems cap one name at 255 bytes; the timestamp prefix and the
/// separator use 18. CJK labels use 3 bytes per character.
const LABEL_MAX_BYTES: usize = 200;

/// Cut `label` to `LABEL_MAX_BYTES` without splitting a character.
pub fn fit_name(label: &str) -> String {
    let mut end = label.len().min(LABEL_MAX_BYTES);
    while !label.is_char_boundary(end) {
        end -= 1;
    }
    label[..end].to_string()
}

/// Create a timestamped session folder under `base_dir`.
pub fn make_session_dir(base_dir: &Path, label: Option<&str>) -> std::io::Result<PathBuf> {
    let stamp = chrono::Local::now().format("%Y-%m-%d_%H%M%S").to_string();
    claim_session_dir(base_dir, label, &stamp)
}

fn claim_session_dir(
    base_dir: &Path,
    label: Option<&str>,
    stamp: &str,
) -> std::io::Result<PathBuf> {
    let name = match label.filter(|label| !label.is_empty()) {
        Some(label) => format!("{stamp}_{}", fit_name(&safe_label(label))),
        None => stamp.to_owned(),
    };
    std::fs::create_dir_all(base_dir)?;
    // The mkdir itself claims the name, even when another process starts in this second.
    let mut path = base_dir.join(&name);
    let mut next = 2;
    loop {
        match std::fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                path = base_dir.join(format!("{name}_{next:06}"));
                next += 1;
            }
            Err(error) => return Err(error),
        }
    }
}

fn unknown(provider: &str, available: &[&str]) -> String {
    let quoted = py_repr_json(&JsonValue::String(provider.into()));
    format!(
        "Unknown provider {quoted}. Available: {}",
        available.join(", ")
    )
}

pub fn build_llm_client(infra: &InfraConfig) -> Result<Arc<dyn LlmClient>, String> {
    match infra.llm_provider.as_str() {
        "openai" => Ok(Arc::new(OpenAiCompatClient::new(
            infra.openai.api_key.clone(),
            &infra.openai.base_url,
        ))),
        "ollama" => Ok(Arc::new(OllamaLlmClient::new(&infra.ollama.host))),
        other => plugin_llm_client(other, infra),
    }
}

/// A provider no built-in client has: a plugin's, when plugins are installed.
/// The host checks the name on the first call, against what the plugins provide.
fn plugin_llm_client(provider: &str, infra: &InfraConfig) -> Result<Arc<dyn LlmClient>, String> {
    let specs = Paths::for_user()
        .map(|paths| Manifest::in_dir(&paths.config_dir).launch_specs())
        .unwrap_or_default();
    if specs.is_empty() {
        return Err(unknown(provider, &LLM_PROVIDERS));
    }
    let config = serde_json::to_value(infra).map_err(|e| e.to_string())?;
    let builtin = LLM_PROVIDERS.iter().map(|name| name.to_string()).collect();
    Ok(Arc::new(PluginLlmClient::new(
        provider, config, specs, builtin,
    )))
}

/// Only whisper.cpp is built in; provider plugins are not ported.
pub fn check_transcription_provider(infra: &InfraConfig) -> Result<(), String> {
    if TRANSCRIPTION_PROVIDERS.contains(&infra.transcription_provider.as_str()) {
        return Ok(());
    }
    Err(unknown(
        &infra.transcription_provider,
        &TRANSCRIPTION_PROVIDERS,
    ))
}

/// The system audio source for this platform.
pub fn system_audio_source(
    ensure_permission: bool,
) -> Arc<dyn crate::ports::audio_source::AudioSource> {
    #[cfg(target_os = "macos")]
    {
        Arc::new(CoreAudioTapSource::new(ensure_permission))
    }
    #[cfg(target_os = "linux")]
    {
        let _ = ensure_permission;
        Arc::new(PulseMonitorSource::new())
    }
    #[cfg(target_os = "windows")]
    {
        let _ = ensure_permission;
        Arc::new(WasapiLoopbackSource::new())
    }
}

fn platform_test_tone() -> Option<TestTone> {
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    {
        Some(Box::new(play_test_tone))
    }
    #[cfg(target_os = "linux")]
    {
        None
    }
}

/// The microphone and the system audio as two sources, for the Settings input test.
pub fn build_audio_sources(
    device: Option<String>,
    ensure_permission: bool,
) -> (
    Arc<dyn crate::ports::audio_source::AudioSource>,
    Arc<dyn crate::ports::audio_source::AudioSource>,
) {
    (
        Arc::new(MicrophoneSource::new(device)),
        system_audio_source(ensure_permission),
    )
}

/// The microphone and the system audio, mixed.
pub fn build_mixed_source(config: &AppConfig) -> Arc<MixedAudioSource> {
    let mic = Arc::new(MicrophoneSource::new(
        config.transcription.input_device.clone(),
    ));
    let system = system_audio_source(false);
    // The system source sends exact zeros when nothing plays. On macOS the tap
    // captures this tone even with the output muted; a PulseAudio monitor does
    // not, so Linux passes none.
    Arc::new(MixedAudioSource::new(
        mic,
        system,
        config.transcription.silence_threshold,
        MAX_MIC_GAIN,
        platform_test_tone(),
        MixTiming::default(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_base_dir_drops_dot_parts_as_python_path_does() {
        assert_eq!(
            as_python_path(Path::new("./output/")),
            PathBuf::from("output")
        );
        assert_eq!(as_python_path(Path::new("a/./b")), PathBuf::from("a/b"));
        assert_eq!(as_python_path(Path::new("./")), PathBuf::from("."));
        assert_eq!(as_python_path(Path::new("/tmp/x")), PathBuf::from("/tmp/x"));
    }

    #[test]
    fn a_label_keeps_word_characters_and_dashes() {
        let dir = tempfile::tempdir().unwrap();
        let made = make_session_dir(dir.path(), Some("sprint-review 週會/1")).unwrap();
        let name = made.file_name().unwrap().to_str().unwrap();
        assert!(name.ends_with("_sprint-review_週會_1"), "{name}");
        assert!(made.is_dir());
    }

    #[test]
    fn simultaneous_sessions_keep_their_own_transcripts_notes_and_history() {
        use crate::adapters::file_persistence::FilePersistence;
        use crate::adapters::session_reader::list_sessions;
        use crate::domain::transcript::TranscriptSegment;
        use crate::ports::persistence::Persistence;
        use std::sync::Barrier;

        let stamp = "2026-02-21_143052";
        for labels in [
            [None, None],
            [Some("team"), Some("team")],
            [Some("Q/A"), Some("Q A")],
        ] {
            let dir = tempfile::tempdir().unwrap();
            let base = &dir.path().join("sessions");
            let ready = &Barrier::new(2);
            let paths = std::thread::scope(|scope| {
                let jobs = [0, 1].map(|i| {
                    scope.spawn(move || {
                        ready.wait();
                        let path = claim_session_dir(base, labels[i], stamp).unwrap();
                        let mut store = FilePersistence::new(path.clone()).unwrap();
                        let body = format!("session {i}");
                        store
                            .save_transcript_lines(&[TranscriptSegment::new(&body, 0.0, 1.0)], true)
                            .unwrap();
                        store.save_digest_md(&body, 1).unwrap();
                        store.save_history(&body, 1, true).unwrap();
                        path
                    })
                });
                jobs.map(|job| job.join().unwrap())
            });
            assert_ne!(paths[0], paths[1]);
            assert_eq!(list_sessions(base).len(), 2);
            for (i, path) in paths.iter().enumerate() {
                assert!(
                    path.file_name()
                        .unwrap()
                        .to_str()
                        .unwrap()
                        .starts_with(stamp)
                );
                let read = |file: &str| std::fs::read_to_string(path.join(file)).unwrap();
                assert_eq!(read("transcript.txt"), format!("[00:00:00] session {i}\n"));
                assert_eq!(read("notes.md"), format!("# Digest #1\n\nsession {i}\n"));
                assert_eq!(read("history/notes_001_final.md"), read("notes.md"));
            }
        }
    }

    #[test]
    fn long_labels_leave_room_for_a_suffix_and_existing_files_are_untouched() {
        let dir = tempfile::tempdir().unwrap();
        let stamp = "2026-02-21_143052";
        let label = "週".repeat(100);
        let existing = dir.path().join(format!("{stamp}_{}", "週".repeat(66)));
        std::fs::write(&existing, "original").unwrap();
        let path = claim_session_dir(dir.path(), Some(&label), stamp).unwrap();
        assert!(path.is_dir());
        assert!(path.to_str().unwrap().ends_with("週_000002"));
        assert_eq!(std::fs::read_to_string(&existing).unwrap(), "original");
        assert!(claim_session_dir(&existing, None, stamp).is_err());
    }

    #[test]
    fn an_unknown_provider_lists_the_built_in_ones() {
        assert_eq!(
            unknown("claude", &LLM_PROVIDERS),
            "Unknown provider 'claude'. Available: ollama, openai"
        );
    }
}
