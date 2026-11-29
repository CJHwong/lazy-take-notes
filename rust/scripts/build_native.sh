#!/usr/bin/env bash
# Build the coreaudio-tap Swift binary as a universal (arm64 + x86_64) macOS binary.
# Requires: Xcode Command Line Tools (xcode-select --install)
# Output: rust/target/native/coreaudio-tap

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SOURCE_DIR="$REPO_ROOT/native/coreaudio_tap"
BINARY="$REPO_ROOT/target/native/coreaudio-tap"

cd "$SOURCE_DIR"

# SwiftPM resolves its product directory itself. Newer toolchains share one
# output directory across --arch builds, so the old hardcoded
# .build/<arch>-apple-macosx/release paths either do not exist or hand lipo a
# stale binary twice (once per arch) and still exit 0.
STAGE=$(mktemp -d)
trap 'rm -r "$STAGE"' EXIT

for arch in arm64 x86_64; do
    echo "Building $arch..."
    swift build -c release --arch "$arch"
    product_dir=$(swift build -c release --arch "$arch" --show-bin-path)
    if [ ! -f "$product_dir/coreaudio-tap" ]; then
        echo "ERROR: $product_dir/coreaudio-tap was not produced" >&2
        exit 1
    fi
    # Copy now: the next arch build overwrites the shared product directory.
    cp "$product_dir/coreaudio-tap" "$STAGE/$arch"
done

echo "Creating universal binary..."
mkdir -p "$(dirname "$BINARY")"
lipo -create -output "$BINARY" "$STAGE/arm64" "$STAGE/x86_64"
# Xcode 16 takes the file first, then one arch per -verify_arch call.
lipo "$BINARY" -verify_arch arm64
lipo "$BINARY" -verify_arch x86_64

chmod +x "$BINARY"
echo "Built: $BINARY"
