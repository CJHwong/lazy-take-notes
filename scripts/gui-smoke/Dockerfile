# wlr_click sends pointer events over sway's virtual pointer protocol, so the
# window stays on Wayland. Under Xwayland the compositor cannot sample the
# client buffer and the capture is black.
FROM debian:bookworm AS wlr-input-build
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates git libwayland-bin libwayland-dev
RUN git clone --depth 1 https://git.sr.ht/~brocellous/wlrctl /src/wlrctl
COPY scripts/gui-smoke/wlr_click.c /src/wlr_click.c
RUN wayland-scanner client-header \
        /src/wlrctl/protocol/wlr-virtual-pointer-unstable-v1.xml \
        /tmp/wlr-virtual-pointer-unstable-v1-client-protocol.h \
    && wayland-scanner private-code \
        /src/wlrctl/protocol/wlr-virtual-pointer-unstable-v1.xml /tmp/vp.c \
    && cc -O2 -Wall -Wextra /src/wlr_click.c /tmp/vp.c -I/tmp \
        -lwayland-client -o /usr/local/bin/wlr_click

FROM rust:1-bookworm

# The window packages line from the Phase 3 spike. The build asks for more
# packages; add them here.
RUN apt-get update && apt-get install -y --no-install-recommends \
    pulseaudio \
    pulseaudio-utils \
    libasound2-dev \
    cmake \
    clang \
    libclang-dev \
    ffmpeg \
    curl \
    python3 \
    libxkbcommon-dev \
    libxkbcommon-x11-dev \
    libwayland-dev \
    libx11-xcb-dev \
    libvulkan-dev \
    libfontconfig-dev \
    libssl-dev \
    mesa-vulkan-drivers \
    xvfb \
    fonts-dejavu-core \
    imagemagick \
    && rm -rf /var/lib/apt/lists/*

COPY . /src
WORKDIR /src/rust
RUN rustup toolchain install
# whisper.cpp defaults to -march=native, whose ARM FP16 flags GCC 12 rejects
# in this image. The release takes the same baseline.
ENV GGML_NATIVE=OFF
RUN cargo build --release --locked --features gui --bin lazy-take-notes-gui

# Installed after the build, so a test-only package does not invalidate the
# compile layer. sway and grim capture the window; sway refuses to run as
# root, so capture_wayland.sh runs as this user. DejaVu has no CJK glyphs, so
# the zh templates would render as boxes without Noto.
RUN apt-get update && apt-get install -y --no-install-recommends \
    xauth x11-utils sway grim fonts-noto-cjk \
    && useradd -m capture \
    && rm -rf /var/lib/apt/lists/*
COPY --from=wlr-input-build /usr/local/bin/wlr_click /usr/local/bin/wlr_click

CMD ["bash", "/src/scripts/gui-smoke/run_spike.sh"]
