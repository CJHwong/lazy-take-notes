#!/bin/bash
# Capture the window from a headless sway compositor. Sway composites the
# client surface, so grim reads what the app draws. Xvfb does not: its
# XGetImage returns an empty window for the Vulkan surface.
#
# Run as a normal user. Sway refuses to start as root. The image creates the
# capture user for this.
set -euo pipefail

cd /src/rust

export XDG_RUNTIME_DIR=/tmp/xdg
mkdir -p "$XDG_RUNTIME_DIR"
chmod 700 "$XDG_RUNTIME_DIR"

# The headless backend has no DRM device, so the GLES2 renderer cannot start.
# The pixman renderer composites in software and grim still reads the output.
export WLR_BACKENDS=headless
export WLR_RENDERER=pixman
export WLR_LIBINPUT_NO_DEVICES=1

sway --config /dev/null >/tmp/sway.log 2>&1 &
SWAY_PID=$!
trap 'kill "$SWAY_PID" 2>/dev/null || true' EXIT

for _ in $(seq 1 100); do
  socket=$(ls "$XDG_RUNTIME_DIR"/wayland-* 2>/dev/null | head -1 || true)
  [[ -n "${socket:-}" ]] && break
  sleep 0.1
done
if [[ -z "${socket:-}" ]]; then
  echo "FAIL: no wayland socket" >&2
  cat /tmp/sway.log >&2
  exit 1
fi
export WAYLAND_DISPLAY=$(basename "$socket")
unset DISPLAY

./target/release/lazy-take-notes-gui >/tmp/gui.log 2>&1 &
APP=$!
sleep 10

if ! kill -0 "$APP" 2>/dev/null; then
  echo "FAIL: the window exited early" >&2
  cat /tmp/gui.log >&2
  cat /tmp/sway.log >&2
  exit 1
fi

OUT="${1:-/tmp/lazy-take-notes-gui.png}"
grim "$OUT"
echo "captured $OUT"
identify "$OUT"
echo "unique colors: $(identify -format '%k' "$OUT")"
kill "$APP" 2>/dev/null || true
