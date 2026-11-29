"""The types ``plugin_api`` re-exports, kept after the Python app was removed.

The app itself is Rust. These copies stay so a plugin's imports keep working
and the plugin host can name the values it passes. They carry the same names
and fields as the layer modules they came from.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    import numpy as np

STUB_MESSAGE = 'runs only inside the plugin host'


class ChatMessage(BaseModel):
    """A single message in an LLM conversation."""

    role: Literal['system', 'user', 'assistant']
    content: str


@dataclass(frozen=True)
class SessionArtifacts:
    """What a completed session produced, handed back to plugin callers."""

    session_dir: Path
    notes_path: Path | None


class TranscriptSegment(BaseModel):
    """A single transcribed speech segment."""

    text: str
    wall_start: float = Field(description='Wall-clock offset in seconds from session start')
    wall_end: float = Field(description='Wall-clock offset in seconds from session start')


class AudioSource(Protocol):
    """Abstract audio input stream."""

    mic_muted: bool
    """When True, microphone contribution is silenced."""

    def open(self, sample_rate: int, channels: int) -> None:
        """Open the audio stream."""
        ...

    def read(self, timeout: float) -> np.ndarray | None:
        """Read a chunk of audio. Returns None on timeout."""
        ...

    def drain(self) -> None:
        """Discard any buffered audio."""
        ...

    def close(self) -> None:
        """Close the audio stream."""
        ...


@dataclass(frozen=True)
class ChatResponse:
    """Response from an LLM chat call."""

    content: str
    prompt_tokens: int = 0


class LLMClient(Protocol):
    """Abstract LLM client."""

    async def chat(self, model: str, messages: list[ChatMessage]) -> ChatResponse:
        """Multi-turn chat. Returns structured response."""
        ...

    async def chat_single(self, model: str, prompt: str) -> str:
        """Single-turn chat convenience. Returns raw text."""
        ...

    def check_connectivity(self) -> tuple[bool, str]:
        """Pre-flight connectivity check. Returns (ok, error_message)."""
        ...

    def check_models(self, models: list[str]) -> list[str]:
        """Return model names from the list that are not available locally."""
        ...


class ModelResolver(Protocol):
    """Abstract model resolver: maps a model name to a local file path."""

    def resolve(self, model_name: str) -> str:
        """Resolve a model name to a usable local path. Raises on failure."""
        ...


class Transcriber(Protocol):
    """Abstract transcription engine."""

    def load_model(self, model_path: str) -> None:
        """Load the transcription model from the given path."""
        ...

    def transcribe(
        self,
        audio: np.ndarray,
        language: str,
        hints: list[str] | None = None,
    ) -> list[TranscriptSegment]:
        """Transcribe audio buffer into transcript segments."""
        ...

    def close(self) -> None:
        """Release underlying resources."""
        ...


class OllamaProviderConfig(BaseModel):
    host: str = 'http://localhost:11434'


class OpenAIProviderConfig(BaseModel):
    api_key: str | None = None
    base_url: str = 'https://api.openai.com/v1'


class InfraConfig(BaseModel):
    """Groups provider settings. Plugin providers add their own keys."""

    model_config = ConfigDict(extra='allow')

    llm_provider: str = 'ollama'
    transcription_provider: str = 'whisper-cpp'
    theme: str = 'textual-dark'
    show_builtin_templates: bool = True
    ollama: OllamaProviderConfig = Field(default_factory=OllamaProviderConfig)
    openai: OpenAIProviderConfig = Field(default_factory=OpenAIProviderConfig)


@dataclass
class TranscriptionBackend:
    """Factories a plugin transcription provider returns to the app."""

    create_transcriber: Callable[[], Transcriber]
    create_model_resolver: Callable[[Callable[[int], None] | None], ModelResolver]


def run_transcribe(
    ctx: object | None = None,
    *,
    audio_path: object = None,
    subtitle_segments: list | None = None,
    label: str | None = None,
    llm_client: object | None = None,
    transcriber: object | None = None,
    template_name: str | None = None,
    language: str | None = None,
) -> SessionArtifacts | None:
    raise RuntimeError(STUB_MESSAGE)


def run_record(
    ctx: object | None = None,
    *,
    label: str | None = None,
    llm_client: object | None = None,
    transcriber: object | None = None,
    audio_source: object | None = None,
) -> None:
    raise RuntimeError(STUB_MESSAGE)
