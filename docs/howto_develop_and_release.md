# Develop and release

The app is the Rust build in `rust/`. A small Python package in `src/` holds the launcher and the plugin host.

## Work on the kept Python package

```bash
uv sync                    # install the dependencies
uv run pytest tests/ -v    # run the tests
uv run ty check src tests  # check the types
```

## Work on the native app

The Rust toolchain is pinned in `rust/rust-toolchain.toml`. rustup installs it when you first build in `rust/`.

```bash
cd rust
cargo test                                  # the transcribe tests need ffmpeg
cargo clippy --all-targets -- -D warnings
cargo fmt --check
scripts/package.sh                          # macOS and Linux: dist/lazy-take-notes-<arch>-<os>.tar.gz
powershell scripts/package.ps1              # Windows: dist/lazy-take-notes-x86_64-windows.zip
```

[rust/PLAN.md](../rust/PLAN.md) lists the design decisions and the known differences. Add a line there for every new difference.

## Release

Follow the release procedure in [rust/PLAN.md](../rust/PLAN.md): bump `rust/Cargo.toml`, run the Release workflow as a dry run, tag, check the assets and the cask, and pin the release.

The release job signs the `.app` with a self-signed certificate from the `MACOS_SIGN_P12` and `MACOS_SIGN_P12_PASSWORD` secrets, and a tag fails without them. macOS keeps an app's privacy permissions (microphone, system audio, Documents) for its bundle id and certificate. Keep the same certificate: a new one makes every user grant the permissions again. A local build of `rust/scripts/package_app.sh` is signed ad hoc, unless `LTN_SIGN_IDENTITY` (and `LTN_SIGN_KEYCHAIN`) name an identity.

Never move a tag that a pin uses. The pin holds the package's SHA-256, so a rebuilt package fails the check. Release a new tag instead.
