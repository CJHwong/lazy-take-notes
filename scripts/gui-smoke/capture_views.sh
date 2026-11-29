#!/bin/bash
# Seed fake sessions, then capture the main views of the window. sway runs
# headless and the window stays on Wayland, so grim reads the composited
# surface. wlrctl drives the pointer over the virtual pointer protocol;
# Xwayland does not work here, because the compositor cannot sample the
# client buffer and the capture is black.
#
# Run as a normal user. Sway refuses to start as root.
set -euo pipefail

cd /src/rust

SESSIONS="$HOME/Documents/LazyTakeNotes"
mkdir -p "$SESSIONS"

standup="$SESSIONS/2026-11-29_093012_daily_standup"
mkdir -p "$standup"
printf 'Daily Standup\n' >"$standup/template.txt"
cat >"$standup/transcript_speakers.txt" <<'EOF'
[09:30:12] Alex Chen: Morning everyone. Let's start with the checkout service.
[09:30:24] Priya Nair: The latency spike from yesterday is gone. P95 is back to 180 ms after we rolled back the cache change.
[09:30:41] Alex Chen: Good. Any follow-up on the deploy script?
[09:30:52] Marco Ruiz: I split it into two steps. The rollback now takes one command.
[09:31:05] Priya Nair: I'll add the new alert rule for queue depth this afternoon.
[09:31:18] Alex Chen: Perfect. That's it for today.
EOF
# The sidebar lists a session by its plain transcript; the speaker version is
# only what the viewer shows.
cat >"$standup/transcript.txt" <<'EOF'
[09:30:12] Morning everyone. Let's start with the checkout service.
[09:30:24] The latency spike from yesterday is gone. P95 is back to 180 ms after we rolled back the cache change.
[09:30:41] Good. Any follow-up on the deploy script?
[09:30:52] I split it into two steps. The rollback now takes one command.
[09:31:05] I'll add the new alert rule for queue depth this afternoon.
[09:31:18] Perfect. That's it for today.
EOF
cat >"$standup/speakers.json" <<'EOF'
{
  "names": {"0": "Alex Chen", "1": "Priya Nair", "2": "Marco Ruiz"},
  "turns": [
    {"speaker": 0, "start": 0.0, "end": 12.0},
    {"speaker": 1, "start": 12.0, "end": 29.0},
    {"speaker": 0, "start": 29.0, "end": 40.0},
    {"speaker": 2, "start": 40.0, "end": 53.0},
    {"speaker": 1, "start": 53.0, "end": 66.0},
    {"speaker": 0, "start": 66.0, "end": 72.0}
  ]
}
EOF
cat >"$standup/notes.md" <<'EOF'
## Summary

The checkout latency spike is gone. P95 is back to 180 ms after the cache rollback.
The deploy script is now two steps, and a rollback takes one command.

## Decisions

- Add an alert rule for queue depth.

## Action Items

- [ ] Priya: add the queue depth alert this afternoon.
- [ ] Marco: document the new rollback command.
EOF

budget="$SESSIONS/2026-11-28_140500_q4_budget_review"
mkdir -p "$budget"
printf 'Q4 Budget Review\n' >"$budget/template.txt"
cat >"$budget/transcript.txt" <<'EOF'
[14:05:03] We start with the infrastructure line, which is twelve percent over plan.
[14:05:31] The overrun is mostly the staging cluster we kept for the migration.
[14:06:02] Finance asks whether the cluster can shrink in January.
[14:06:40] Yes, after the migration ends we can cut the node count in half.
[14:07:15] The hiring plan stays flat. Two backfills, no new roles this quarter.
[14:07:52] Marketing wants to move the conference budget to the spring.
EOF
cat >"$budget/notes.md" <<'EOF'
## Summary

Infrastructure runs twelve percent over plan, driven by the staging cluster for the migration.
The hiring plan stays flat: two backfills and no new roles.

## Decisions

- Shrink the staging cluster in January, after the migration.
- Move the conference budget to the spring.

## Action Items

- [ ] Finance: confirm the January cluster saving.
EOF

vendor="$SESSIONS/2026-11-26_101500_vendor_sync"
mkdir -p "$vendor"
printf 'Vendor Sync\n' >"$vendor/template.txt"
cat >"$vendor/transcript.txt" <<'EOF'
[10:15:09] The vendor ships the new pricing API on December ninth.
[10:15:44] Their sandbox is rate limited to sixty requests a minute.
[10:16:20] We need the fallback to the old endpoint until the cutover.
[10:16:55] Support will get a runbook before the release.
EOF
cat >"$vendor/notes.md" <<'EOF'
## Summary

The vendor ships the pricing API on December 9. The sandbox allows sixty requests a minute.
The old endpoint stays as the fallback until the cutover.

## Action Items

- [ ] Support: write the runbook before the release.
EOF

onboarding="$SESSIONS/2026-11-10_163000_onboarding_notes"
mkdir -p "$onboarding"
printf 'Onboarding Notes\n' >"$onboarding/template.txt"
cat >"$onboarding/transcript.txt" <<'EOF'
[16:30:12] Your first week is about the build pipeline and the review flow.
[16:30:48] Every pull request needs one review and a green CI run.
[16:31:20] The on-call rotation starts after your second month.
EOF
cat >"$onboarding/notes.md" <<'EOF'
## Summary

The first week covers the build pipeline and the review flow.
Every pull request needs one review and a green CI run.
On-call starts after the second month.
EOF

export XDG_RUNTIME_DIR=/tmp/xdg
mkdir -p "$XDG_RUNTIME_DIR"
chmod 700 "$XDG_RUNTIME_DIR"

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

./target/release/lazy-take-notes-gui >/tmp/gui.log 2>&1 &
APP=$!

for _ in $(seq 1 60); do
  if swaymsg -t get_tree 2>/dev/null | grep -q "Lazy Take Notes"; then
    break
  fi
  if ! kill -0 "$APP" 2>/dev/null; then
    echo "FAIL: the window exited early" >&2
    cat /tmp/gui.log >&2
    exit 1
  fi
  sleep 0.5
done
sleep 2

OUT=/tmp/shots
mkdir -p "$OUT"
shot() {
  grim "$OUT/$1.png"
  echo "$1: $(identify -format '%wx%h, %k colors' "$OUT/$1.png")"
}

# wlr_click keeps one virtual pointer for the move and the click. A separate
# click would create a new pointer, which never enters the surface. Park the
# pointer on inert space before a shot, so no hover state or tooltip shows.
click() {
  wlr_click "$1" "$2"
  sleep 2
  wlr_click move 700 500
  sleep 0.5
}

shot 01-welcome

click 44 694
shot 02-settings

click 44 665
# The first visit opens a built-in note types dialog. Close it before the
# next click; its backdrop swallows clicks.
click 922 257
shot 03-note-types

click 120 163
shot 04-saved-session

click 120 90
# The start picker shows the same dialog on its first open.
click 922 257
shot 05-new-session

# The first ZH-TW template, to show the CJK glyphs.
click 300 343
shot 06-chinese-template

kill "$APP" 2>/dev/null || true
