# Agent Context for lazy-take-notes

> For usage, installation, and configuration see [README.md](README.md).

## Operational Commands (Primary Instructions)

Use `uv` for all project management tasks.

- **Setup/Sync**:
```bash
uv sync
```

* **Run App**:
```bash
uv run lazy-take-notes
```


* **Run Tests**:
```bash
uv run pytest tests/ -v
```


* **Type Check** (`ty` is pinned in the dev group; keep it at the version of the `ty` hook in `.pre-commit-config.yaml`):
```bash
uv run ty check src tests
```

* **Verify Architecture (Import Contracts)**:
```bash
uv run lint-imports
```

* **Linux Smoke Test** (requires Docker):
```bash
docker build -f scripts/linux-smoke/Dockerfile -t ltn-linux-smoke .
docker run --rm ltn-linux-smoke
```
Runs the Rust binary on Linux (Debian bookworm) with PulseAudio. It records the null sink's monitor while a LibriVox sentence plays, then checks the transcript and the exit code. The build enables whisper.cpp's Vulkan backend, and the image installs Mesa's lavapipe, so the test runs without a GPU. An installed app needs `libvulkan1` and a Vulkan driver.

- **Windows** (CI: `Rust (Windows x86_64)`): `cargo test --locked` on `windows-2022` with ffmpeg installed. `rust/scripts/package.ps1` builds `rust/dist/lazy-take-notes-x86_64-windows.zip`. File transcription needs ffmpeg (`winget install Gyan.FFmpeg`). The Windows release builds whisper.cpp's Vulkan backend, so `package.ps1` needs the Vulkan SDK (`winget install KhronosGroup.VulkanSDK`) and the installed app needs a GPU driver with Vulkan support. A plain `cargo build --release` stays CPU only; the GPU build is `cargo build --release --features vulkan`. Plugins and the window app are not available on Windows. Known difference 91: a session folder cannot be renamed or removed while recording; rename it after the session.


## Code Style

* **`noqa` must include a reason**: Every `# noqa: XXXX` comment **MUST** have a `--` reason suffix explaining why the suppression is justified.
  * Good: `# noqa: S603 -- fixed arg list, not shell=True`
  * Bad: `# noqa: S603`


## Testing Guidelines

* **Coverage target**: Aim for **100% line coverage** whenever possible. Every new feature or fix must include tests. Use `# pragma: no cover` only for code that genuinely cannot be tested in isolation (e.g. hardware-dependent thread launchers, subprocess wiring).
* **Architecture**: The project follows **Clean Architecture** (L1 Entities -> L2 Use Cases -> L3 Adapters -> L4 Frameworks).
* **Test directory convention**: `tests/` mirrors the source tree one-to-one. Each source subdirectory has a corresponding test subdirectory (e.g. `l3_interface_adapters/gateways/` → `tests/l3_interface_adapters/gateways/`). New test files go in the matching subdir.
* **Mocking Strategy**:
* Do **NOT** use `@patch` on concrete libraries (e.g., `ollama`, `openai`, `sounddevice`) in L2 tests.
* **MUST** use the provided protocol-conforming fakes located in `tests/conftest.py` (e.g., `FakeLLMClient`, `FakeTranscriber`).
* Library mocking is only permitted at the L3 (Adapter) boundary.


## Rust Layers

The Rust app in `rust/` keeps the same four layers under role names:

| Python | Rust |
|---|---|
| `l1_entities` | `domain/` |
| `l2_use_cases` | `ports/`, `usecases/` |
| `l3_interface_adapters` | `adapters/`, `config.rs` |
| `l4_frameworks_and_drivers` | `app/` (no UI), then `tui/` and `gui/`, then `cli/` |

Each layer imports only the layers above it in the table. `app/` comes before `tui/`, `gui/` and `cli/`. `tui/` and `gui/` share a rank and never import each other. ratatui and crossterm stay in `tui/` and `cli/`. gpui and gpui_kit stay in `gui/`. `rust/scripts/check_layers.py` enforces these rules in prek. Every size, space, radius, type size, tint and weight in `gui/` comes from `gui/design.rs`; `rust/scripts/check_design.py` fails on a literal anywhere else in `gui/`, in prek and CI.

`gui/` is the native macOS window, built only with the Cargo feature `gui` (`lazy-take-notes-gui`, packaged by `rust/scripts/package_app.sh`). Each of its screens is a view over the same `app/` runtime that a TUI screen drives, so a fix to session, preflight, settings or builder behavior goes in `app/` and both front ends get it. The window is driven by the pointer first: every command is a labeled control on screen, and keyboard shortcuts show only in the menu bar and Help.

`app/session/` runs a session without a screen: digests, quick actions, the label, speakers, workers and the quit flow. A front end implements `SessionIo` (notices, tasks, exit), forwards input and worker events, shows each `Step` it gets back, and draws the runtime's `Status`. The TUI screens in `tui/screens/{session,record,transcribe}.rs` are such views.

## Concurrency Model

```
Audio Worker (thread)          Digest Task (async)          Query Task (async)
  AudioSource + whisper          LLM heavy model              LLM fast model
        │                              │                           │
        │ TranscriptChunk              │ DigestReady               │ QueryResult
        │ AudioWorkerStatus            │ DigestError               │
        │ AudioLevel                   │                           │
        ▼                              ▼                           ▼
  ┌─────────────────────── App (event loop) ───────────────────────┐
  │ on_transcript_chunk → update panel, buffer lines, trigger      │
  │ on_digest_ready → update panel, persist to disk                │
  │ on_query_result → show modal                                   │
  │ Digest trigger: buffer >= min_lines AND elapsed >= min_interval│
  │                 OR buffer >= max_lines (force-trigger)         │
  │ Mutual exclusion: digest + query tasks run exclusive=True      │
  └────────────────────────────────────────────────────────────────┘
```

Digest and query are on-demand async tasks (`self.run_worker(..., exclusive=True, group=...)`) — not persistent background workers. `_digest_running` / `_query_running` flags prevent double-firing.

## Audio Capture

Always uses `MixedAudioSource` (mic + system audio blended, 0.5 attenuation anti-clipping). No audio mode picker — the user presses `[m]` during recording to mute/unmute the microphone.

- macOS: `MixedAudioSource(SounddeviceAudioSource(), CoreAudioTapSource())`
- Linux/Windows: `MixedAudioSource(SounddeviceAudioSource(), SoundCardLoopbackSource())`

`MicBoost` (`gateways/mic_boost.py`) sets the mic gain before the mix. Whisper writes the louder voice, so a quiet built-in mic otherwise loses every turn to the call. The gain follows the level of speech chunks only (more than 3x a tracked noise floor, after 0.5 s of speech), up to `max_mic_gain`, so room noise is not raised. It drops to 1x within one block while the mic's loudness curve follows the system audio's (correlation 0.7 or more, lags up to 0.3 s): that is speaker bleed, and a boost would put the remote voice in the mix twice. The match uses only the current call turn (a 2 s call pause starts a new one), up to 4 s; a shorter window matched unrelated voices by chance. The first 1 s of a turn is too short to judge, so the gain holds at 1x then. No call sound for 0.25 s releases the hold. The Rust build's boost differs: see `rust/PLAN.md`, known difference 47.

`DependencyContainer._build_mixed_source()` selects the system audio backend by platform. `MixedAudioSource.mic_muted` flag (bool, GIL-atomic) controls mic muting at read time — reader threads always run. The peak limiter counts the blocks it scales down, and `close()` logs `limiter scaled N of M blocks`; a high share means a gain upstream is too hot.

The recording never stops on its own: the WAV is the record that the whole meeting can be recovered from. Only the user (`s` or `ctrl+q`), a closed window (SIGHUP), or SIGTERM stops it. A rename (`l`) moves the folder through `SessionFolder`, which holds the WAV writer's lock, so the writer and the diarizer follow the new path. A capture cut never ends the recording. `MixedAudioSource` retries a lost source with backoff (0.3, 1, 2, then every 5 s) until `close()`, so `exhausted` stays false in a live session. A source that fails to open at start goes through the same retry, and the other source records from the first second. `MixedAudioSource.health` reports each source:

- `lost`: a read failed, or a continuous source delivered nothing for `dead_audio_seconds` (3 s). Judged by delivery time too, so a reader stuck inside a source is still reported.
- `silent` (mic only): the raw mic sent exact zeros for 3 s. A real mic never does. It means a missing permission or input volume 0, so it is reported, not restarted. Mute does not trigger it.
- System audio: the Core Audio tap also sends exact zeros when nothing plays. After 30 s of that, `play_test_tone()` plays 0.2 s at -66 dBFS. The tap captures it before the volume stage, so mute and volume 0 do not hide it. A tap that misses the tone is restarted and stays `lost` until a real sample arrives. macOS only.

The audio worker posts `AudioHealth` on each change. `RecordApp` shows `MIC LOST`, `MIC SILENT`, `SYS LOST`, or `AUDIO ERROR` (the audio loop failing for 1 s straight) in red on the status bar until it clears, with one toast per change. A mic reopen re-initializes PortAudio, which otherwise keeps the device list from process start and cannot see a reconnected headset. The re-init and the tone share `_PORTAUDIO_LOCK`.

## Data Flow

0. **Preflight**: `preflight.run_preflight` checks the output folder, template, mic, system audio, speech model, speaker assets, and AI model before the session folder exists
1. **Audio capture**: AudioSource → numpy float32 buffer → VAD trigger → whisper transcribe (off-thread) → TranscriptSegment
2. **Transcript buffering**: App receives TranscriptChunk → updates panel, persists to disk, appends to DigestState.buffer. With the first lines, the controller writes the template name to `template.txt` in the session folder (once), so a viewer can show which template a session ran with. Older sessions have no such file
3. **Digest trigger**: When buffer >= min_lines AND elapsed >= min_interval, or buffer >= max_lines (force) → launch async digest task
4. **Digest cycle**: Template-driven prompt (with user session context) → LLMClient.chat → JSON parse → DigestData → persist + update panel
5. **Token compaction**: When prompt_tokens exceeds threshold, conversation history is compacted to 3 messages (system, compressed state, last response)
6. **Quick actions**: Positional keybinding (1–5) → format prompt from template with current digest + recent transcript → LLM fast model → modal display
7. **File transcription**: `lazy-take-notes transcribe <file>` → TemplatePicker → ffmpeg decode → chunked transcription via `FileTranscriptionWorker` (thread) → streaming TUI output + auto-trigger final digest on completion
8. **Session viewer**: `lazy-take-notes view` → SessionPicker (browse saved sessions) → ViewApp (read-only, standalone TextualApp — no controller/workers)
9. **Recording**: The WAV is always written alongside output, as processed 16 kHz int16. With `save_audio: false`, the worker deletes it at the end of a clean session. A failure (speech model, transcription, audio loop) keeps it with one notice, and a crash leaves it, because the audio is then the only full record (`_UnsavedAudio`). Disk notices for audio the user turned off stay in the log. A failed open or write (full disk, removed folder) keeps up to `WAV_BACKLOG_S` (10 min) of audio in memory and retries every `WAV_RETRY_S` (5 s) in the next file (`recording_2.wav`, ...), recreating the folder if needed. A file that was moved or removed (Move to Trash) counts as a failure. A speech model that fails to load records audio only, with a warning

## Design Decisions

- **Thread worker for audio**: sounddevice and whisper.cpp are blocking C libraries, cannot run in asyncio. Transcription runs in a `ThreadPoolExecutor` within the audio worker thread.
- **Async tasks for LLM**: LLMClient (Ollama or OpenAI-compatible) integrates with Textual's event loop via async methods. Digest and query are spawned on-demand with `exclusive=True` to prevent overlapping calls.
- **Single-threaded state**: DigestState lives on the controller, only mutated on event loop — no locks needed
- **Template-driven**: All prompts, labels, and quick actions are defined in YAML templates — core logic is locale-agnostic
- **Message passing**: Workers communicate with the App exclusively through Textual Messages — clean separation of concerns
- **Transcriber** and **LLMClient** are fully isolated behind L2 ports — `OllamaLLMClient` and `OpenAICompatLLMClient` are interchangeable; new implementations can be added with zero L2 changes
- **AudioSource** protocol: `SounddeviceAudioSource`, `CoreAudioTapSource`, `SoundCardLoopbackSource`, and `MixedAudioSource` are interchangeable behind a common interface; `DependencyContainer` always builds `MixedAudioSource` with platform-appropriate system backend
- **SessionController** (L3) owns all business state (DigestState, segments, latest_digest, user_context); App (L4) is thin compose + routing
- **DependencyContainer** (L4) is the composition root — inject fakes for testing
- **Template picker**: Screen pushed by the shell before a session; selects the template that configures the session
- **Template builder**: `TemplateBuilderApp` creates a template, or edits one when it gets `base_template` (picker key `a` returns `EditTemplateRequest`). Edit mode uses its own system prompt with the newest accepted version, asks before it changes anything, and drops accepted JSON from the history. `diff_templates` (L2) lists the changed fields after each version. It loads the `--config` file and builds its client with `DependencyContainer.resolve_llm_client`, so provider plugins work. LLM calls stop after `LLM_TIMEOUT_S`
- **Session picker**: Screen for `view`; lists saved session directories, including one that holds only its audio, and loops back after each ViewApp exit
- **Single shell**: The kiosk runs one `ShellApp`. The welcome picker, pickers, and mode UIs are Textual Screens, so switching modes does not tear down and rebuild the terminal app. `ShellScreen.run()` runs one Screen on a minimal host for standalone commands and tests
- **Session context**: User-editable text area in the digest column; included in digest prompts and persisted on final digest
- **Fault tolerance in a live session**: A Textual handler or worker that raises ends the whole app, including thread workers (`exit_on_error=True`). Session code catches at each boundary instead: disk writes go through `SessionController._persist` and warn once; digest workers turn any exception into a failed digest; the diarization worker skips a failed pass. Transcript text and speaker names are markup-escaped before rendering. `tests/l4_frameworks_and_drivers/apps/test_record_app_faults.py` drives each fault into a running `RecordApp`
- **Digest workers**: Periodic and final digests share the `digest` worker group, so a final digest replaces a running one. A generation counter lets only the newest worker clear `_digest_running`. Each digest removes its own prompt by identity on failure or cancellation
- **Whisper subprocess recovery**: A timeout or dead pipe kills the child, so a late reply can never be read as the next chunk's result. A chunk that hit a dead child is retried once on a fresh child; a timed-out chunk is not
- **What goes to whisper, and what comes back**: Whisper invents text for audio with no speech ("Thank you.", `*clap*`). A chunk is sent only when it holds at least `MIN_VOICED_S` (1 s) of frames above both the silence threshold and twice the chunk's own noise floor, so steady noise and a single click stay out. The gate measures loudness after a 100 Hz high-pass (2nd-order Butterworth), so rumble and mains hum neither pass as speech nor raise the floor under quiet speech; whisper still gets the unfiltered audio. The whole-chunk average is not used: a quiet lead pulls it down and loses the speech after it. On the way back, `_clean` drops annotation and punctuation-only lines, a line that only repeats the last one (prompt chaining can echo it), and collapses a phrase said 3 or more times in a row. A chunk cut at the 25 s limit holds back its last segment and sends that audio again at the front of the next chunk, so whisper never has to finish a cut word. `final=True` (stop, pause flush) sends everything. Whisper also starts a segment in the silence before it, back to the start of a quiet lead; `apply_result` moves a start that falls on an unvoiced frame to the segment's first voiced frame (the same measure as the gate)
- **Crash evidence and last-resort net**: `SessionHostApp` (base of `ShellApp` and the standalone host) logs any unexpected exception with its traceback to the session `debug.log`, shows a toast, and keeps running. `ShellScreen._dispatch_message` keeps a screen's message loop alive after a handler raises. More than `ERROR_BURST_LIMIT` errors in `ERROR_BURST_WINDOW_S` means an error loop: one sticky alert replaces the toasts, `debug.log` gets a count every 60 s instead of each traceback, and the recording continues until the user stops it. `faulthandler` writes native crashes into the same file
- **Shutdown signals**: SIGTERM, SIGHUP and `ctrl+q` stop audio, save the session context, and exit after the audio flush (at most `SHUTDOWN_GRACE_S`). The final LLM digest is skipped. The handler is a `signal.signal` handler, not an asyncio one: it arms the exit watchdog before the event loop runs, so a hung loop still exits. Headless mode treats SIGTERM like SIGINT: the last chunk and the final digest still run. It leaves SIGHUP alone, because `nohup` ignores it on purpose
- **Preflight**: Every record entry point (kiosk shell, `record`, `--headless`) runs `preflight.py` first. Checks use the objects the session then reuses: the same LLM client, and the same transcriber, so the model loaded by preflight carries into the session (`SubprocessWhisperTranscriber.load_model` is a no-op for a loaded path). The LLM check sends one tiny request, which catches auth errors and usage limits. A failed AI check or a mic sending exact zeros offers "Start anyway" (an AI failure starts transcript-only); every other failure blocks. Headless exits on a hard failure and keeps transcript-only for an AI failure: no periodic or final digest runs
- **Terminal output survives a brief EBADF**: sounddevice re-initializes PortAudio with `dup2()` onto fd 2. On macOS, a write to fd 2 from another thread during that `dup2()` fails with EBADF. Textual's writer thread dies on that error: the screen freezes, and exit blocks forever on the writer's full queue. On macOS and Linux, `SessionHostApp.get_driver_class` wraps the driver with `drivers/terminal_output.py`, which owns the bytes, writes them with `os.write`, and retries EBADF for up to 1 s. Any other write error drops the bytes with a warning in `debug.log` and keeps the thread alive
- **Threads never wait on the event loop**: Check threads update `PreflightScreen` with `post_message`, not `call_from_thread`. With `call_from_thread`, a real start hung with the loop thread waiting on a lock; a posted message never makes a worker wait for the loop
- **Plugin system**: External packages register CLI subcommands via Python `entry_points` (group `lazy_take_notes.plugins`). Plugins import shared helpers from `lazy_take_notes.plugin_api` — this is the stable public surface

## Model Assets

Models and the diarization runtime download on demand and are verified before use.

- `l3_interface_adapters/gateways/model_catalog.py` pins every asset: source URL, size, SHA-256, cache path, and platform. Versions never float at runtime.
- `cached_model_store.py` owns the cache. Root: `platformdirs.user_cache_path('lazy-take-notes')`. Layout: `assets/`, `downloads/`, `locks/`, `state.json`.
- `download_engine.py` streams with resume, reports progress, checks size and SHA-256, and extracts archives with path-traversal checks.
- `file_lock.py` holds one `flock` per asset (`locks/<id>.lock`) during a download, across processes and across stores in one process (the kiosk runs preflight and Settings in one process). The store's thread lock covers only `state.json`, so `status()` answers the UI during a download. `status()` reads READY from disk first, then tries the asset's lock without waiting: a held lock is `BUSY`, and a legacy copy is adopted only while `status()` holds the lock.
- `hf_model_resolver.py` is a thin adapter over the store. It keeps the `ModelResolver` interface for workers and plugins.
- `nemo_speech_diarizer.py` resolves paths in this order: explicit config path, `LTN_NEMO_*` env, then the managed cache. It never downloads during a session.
- The store adopts matching files from the old `pywhispercpp` and `~/.cache/nemotron-diarization` locations. It deletes an original only when `remove(delete_legacy=True)` asks (the Settings box), and a runtime tree only when its folder name matches the catalog. `remove()` writes `{"removed": true}` for the asset in `state.json`; without it the next `status()` adopts the original straight back. `install()` clears the mark. `removal()` counts hard links, so an adopted hard link frees nothing alone. The store tests point both legacy locations at temp folders (`tests/l3_interface_adapters/gateways/conftest.py`).
- A speech model name resolves to a catalog asset, an `hf://` URI, a file path, or a pywhispercpp name (pywhispercpp downloads those itself). Any other name raises `ModelResolutionError`: pywhispercpp would load no model and the whisper child would die on the first chunk.

## Settings

`apps/config/` contains the settings screen.

- `app.py`: `ConfigApp`, save, numeric validation, unsaved-changes prompt, AI model list. With `--config`, it reads, shows, saves and opens (`e`) that file instead of the default.
- `models_tab.py`: asset rows, install, cancel, remove, cache use.
- `audio_tab.py`: live input probe, microphone select, speaker labels, advanced audio settings.
- `fields.py`: shared form widgets.

Page order: Models, Digest, Audio, Sessions, Appearance. Esc inside a page focuses the page list; Esc on the list leaves. Save replaces the keys the form owns (`_FORM_OWNED`: language overrides, `digest.max_lines`) instead of merging them, so a removed entry leaves the file. The built-in `zh` and `zh-min-nan` overrides merge into every config, so Save writes a removed one as `null`, and `build_app_config` drops a null override; every other key merges, so plugin keys survive. The file is written with mode 0600. Test runs `preflight.check_ai` on a thread. The shell is a left `ListView` nav plus a `ContentSwitcher`. Each page is a `SettingsSection` with two full-height columns that stack below about 100 columns. The Models page holds text generation, speech models, language overrides, and speaker asset install. The Audio page holds the speaker enable switch, device, and interval. Downloads run in thread workers and report through messages. Speaker runtime and model paths are not exposed. Advanced settings are always visible; no page uses collapsibles.

## Plugin System

Plugins are external packages that add subcommands to the CLI (e.g. `lazy-take-notes my-source <input>`).

### Contract

1. Declare an entry point in group `lazy_take_notes.plugins`:
```toml
# plugin's pyproject.toml
[project.entry-points."lazy_take_notes.plugins"]
my-source = "ltn_my_source:my_command"
```

2. The entry point must resolve to a `click.BaseCommand` (typically `@click.command`).

3. The entry point name becomes the subcommand name (e.g. `my-source` → `lazy-take-notes my-source`).

### Plugin API

Import from `lazy_take_notes.plugin_api` — not from internal modules.

**Available exports:**
- `run_transcribe` — launch a file transcription session
- `run_record` — launch a live recording session
- `TranscriptSegment` — L1 entity for transcript data
- `LLMClient`, `Transcriber`, `AudioSource`, `ModelResolver` — L2 protocol types (implement these to swap backends)
- `ChatMessage`, `ChatResponse` — L2 types needed to implement `LLMClient`
- `TranscriptionBackend` — dataclass returned by transcription provider plugins
- `InfraConfig` — infrastructure config passed to provider factories

**Basic usage (subtitle replay):**
```python
from lazy_take_notes.plugin_api import run_transcribe, TranscriptSegment

@click.command('my-source')
@click.argument('input_path')
@click.pass_context
def my_command(ctx, input_path):
    segments = my_parser(input_path)  # plugin-specific logic
    run_transcribe(ctx, subtitle_segments=segments, label='my session')
```

**Custom LLM backend:**
```python
from lazy_take_notes.plugin_api import run_record, LLMClient

class MyLLMClient:
    """Implements the LLMClient protocol."""
    async def chat(self, model, messages): ...
    async def chat_single(self, model, prompt): ...
    def check_connectivity(self): ...
    def check_models(self, models): ...

@click.command('my-record')
@click.pass_context
def my_command(ctx):
    run_record(ctx, llm_client=MyLLMClient())
```

**Signatures:**
- `run_transcribe(ctx, *, audio_path=None, subtitle_segments=None, label=None, llm_client=None, transcriber=None)` — provide `audio_path` for whisper transcription or `subtitle_segments` for subtitle replay. Optional `llm_client`/`transcriber` override defaults.
- `run_record(ctx, *, label=None, llm_client=None, transcriber=None, audio_source=None)` — full live recording session. Optional overrides bypass `DependencyContainer` defaults.

### LLM Provider Plugins

Plugins can register LLM backends via the `lazy_take_notes.llm_providers` entry point group. The user selects the provider in `config.yaml` with `llm_provider: <name>`, and the standard `record`/`transcribe` commands use it automatically.

1. Declare an entry point:
```toml
[project.entry-points."lazy_take_notes.llm_providers"]
my-provider = "my_package:create_llm_client"
```

2. The entry point must resolve to a callable `(InfraConfig) -> LLMClient`:
```python
from lazy_take_notes.plugin_api import InfraConfig, LLMClient

def create_llm_client(infra: InfraConfig) -> LLMClient:
    extra = (infra.model_extra or {}).get('my_provider', {})
    return MyLLMClient(api_key=extra.get('api_key'))
```

3. Plugin-specific config goes under an arbitrary key in `config.yaml`:
```yaml
llm_provider: my-provider
my_provider:
  api_key: sk-...
```

`InfraConfig` uses `extra='allow'`, so plugin keys pass through without validation errors. Access them via `infra.model_extra`.

Resolution order: built-in (`ollama`, `openai`) checked first, then plugin entry points. Unknown provider raises `ValueError` with available options listed.

### Transcription Provider Plugins

Plugins can register transcription backends via the `lazy_take_notes.transcription_providers` entry point group. The user selects the provider in `config.yaml` with `transcription_provider: <name>`, and the standard `record`/`transcribe` commands use it automatically.

1. Declare an entry point:
```toml
[project.entry-points."lazy_take_notes.transcription_providers"]
my-whisper = "my_package:create_transcription_backend"
```

2. The entry point must resolve to a callable `(InfraConfig) -> TranscriptionBackend`:
```python
from lazy_take_notes.plugin_api import InfraConfig, TranscriptionBackend

def create_transcription_backend(infra: InfraConfig) -> TranscriptionBackend:
    extra = (infra.model_extra or {}).get('my_whisper', {})
    return TranscriptionBackend(
        create_transcriber=lambda: MyTranscriber(api_key=extra.get('api_key')),
        create_model_resolver=lambda on_progress: MyModelResolver(on_progress=on_progress),
    )
```

3. Plugin-specific config goes under an arbitrary key in `config.yaml`:
```yaml
transcription_provider: my-whisper
my_whisper:
  api_key: sk-...
```

`TranscriptionBackend` is a dataclass with two factory fields:
- `create_transcriber: Callable[[], Transcriber]`
- `create_model_resolver: Callable[[Callable[[int], None] | None], ModelResolver]`

Resolution order: built-in (`whisper-cpp`) checked first, then plugin entry points. Unknown provider raises `ValueError` with available options listed.

### Isolation

- Plugins that fail to load print a warning to stderr, never crash the CLI.
- Each plugin manages its own dependencies (add them to the plugin package, not to core).
