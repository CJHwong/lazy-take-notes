FROM rust:1-bookworm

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
    glslc \
    libvulkan-dev \
    libvulkan1 \
    mesa-vulkan-drivers \
    && rm -rf /var/lib/apt/lists/*

# Debian bookworm ships Vulkan headers 1.3.239, and ggml-vulkan needs the layer
# settings API from 1.3.275. Install newer headers over the system ones.
RUN curl -fL https://github.com/KhronosGroup/Vulkan-Headers/archive/refs/tags/v1.3.296.tar.gz | tar -xz -C /tmp \
    && cmake -S /tmp/Vulkan-Headers-1.3.296 -B /tmp/vk-headers -DCMAKE_INSTALL_PREFIX=/usr \
    && cmake --build /tmp/vk-headers --target install

COPY . /src
WORKDIR /src/rust
RUN rustup toolchain install
# whisper.cpp defaults to -march=native, whose ARM FP16 flags GCC 12 rejects
# in this image. The release takes the same baseline.
ENV GGML_NATIVE=OFF
RUN cargo build --release --locked --features vulkan
RUN install -m755 /src/rust/target/release/lazy-take-notes /usr/local/bin/

RUN mkdir -p /models \
    && curl -fL -o /models/ggml-base.en.bin \
        https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin

RUN useradd -m testuser
COPY scripts/linux-smoke/run_smoke.sh /usr/local/bin/
USER testuser
CMD ["/usr/local/bin/run_smoke.sh"]
