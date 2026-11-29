# Agent Context for lazy-take-notes

> For usage, installation, and configuration see [README.md](README.md).

## Layout

- `rust/`: the app. The terminal front end and the window front end drive the same runtime. The design decisions, the phases and the known differences are in [rust/PLAN.md](rust/PLAN.md).
- `src/lazy_take_notes/`: the kept Python package.
  - `launcher.py`: the `take-note` and `lazy-take-notes` commands. It downloads the release pinned in `rust_release.py`, checks its SHA-256, caches it, and replaces the process with the binary. A failure prints one line naming `setup.sh` and exits 1; there is no Python app to fall back to.
  - `plugin_host.py`: the child process that runs plugins for the app.
  - `plugin_api.py` and `_api_types.py`: the plugin surface. The old `l4_frameworks_and_drivers` import paths still work.
  - `rust_release.py`: the pinned tag and the per-platform asset hashes.
- `tests/`: the kept Python tests only: the launcher, the plugin host and the API types.

## Commands

Python package:

```bash
uv sync
uv run pytest tests/ -v
uv run ty check src tests
```

Rust app:

```bash
cd rust
cargo test --locked                 # the file worker tests need ffmpeg
cargo clippy --all-targets --locked -- -D warnings
cargo fmt --check
```

Packaging:

- `rust/scripts/package.sh` builds `rust/dist/lazy-take-notes-<arch>-<os>.tar.gz` for macOS and Linux.
- `rust/scripts/package_gui.sh` builds the Linux window tarball.
- `rust/scripts/package_app.sh` builds the macOS `.app`.
- `rust/scripts/package.ps1` builds the Windows zip. It enables whisper.cpp's Vulkan backend, so it needs the Vulkan SDK (`winget install KhronosGroup.VulkanSDK`), and the installed app needs a GPU driver with Vulkan support.
- `rust/scripts/build_native.sh` builds `coreaudio-tap` into `rust/target/native/`.

Linux smoke test (requires Docker):

```bash
docker build -f scripts/linux-smoke/Dockerfile -t ltn-linux-smoke .
docker run --rm ltn-linux-smoke
```

It builds the Rust binary with Vulkan, records the null sink's monitor while a LibriVox sentence plays, and checks the transcript. The image installs Mesa's lavapipe, so no GPU is needed. The Linux release links the Vulkan loader, so an installed app needs `libvulkan1` and a Vulkan driver.

## Rust architecture

The app in `rust/` keeps four layers under role names. Each layer imports only the layers above it in this table.

| Role | Path |
|---|---|
| Entities | `domain/` |
| Ports and use cases | `ports/`, `usecases/` |
| Adapters and config | `adapters/`, `config.rs` |
| Frameworks and front ends | `app/` (no UI), then `tui/`, `gui/`, `cli/` |

`app/` comes before `tui/`, `gui/` and `cli/`. `tui/` and `gui/` share a rank and never import each other. `rust/scripts/check_layers.py` enforces the rules in prek. Every size, space, radius, type size, tint and weight in `gui/` comes from `gui/design.rs`; `rust/scripts/check_design.py` fails on a literal elsewhere in `gui/`.

The built-in templates are `rust/templates/*.yaml`, compiled into the binary. The Core Audio tap source is `rust/native/coreaudio_tap`.

## Plugin system

A plugin is a Python package that registers entry points. The app starts `plugin_host.py` and talks JSON-RPC 2.0 to it. The plugin API is the stable surface:

- Import from `lazy_take_notes.plugin_api`. The host replaces `run_transcribe` and `run_record` at runtime.
- Entry point groups: `lazy_take_notes.plugins` (a `click` command) and `lazy_take_notes.llm_providers` (an AI provider). The transcription-provider group stopped at 0.7.0.
- Plugins need `uv` on the machine. The app reads `plugins.txt` itself.
- Plugins are not available on Windows yet.

[Plugin API](docs/ref_plugin_api.md) describes the surface.

## Testing

- The Python tests cover the launcher (`tests/test_launcher.py`), the plugin host and the API types. They have no audio or device dependency.
- Rust tests cover the runtime, the adapters, the TUI and the GUI; run `cargo test --locked`.
- A real run is the proof. Use the app, not only the tests.
