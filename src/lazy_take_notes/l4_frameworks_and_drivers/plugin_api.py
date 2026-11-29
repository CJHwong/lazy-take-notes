"""The old plugin API path, kept for plugins and the plugin host.

It re-exports the same names as ``lazy_take_notes.plugin_api``.
"""

from lazy_take_notes._api_types import (
    AudioSource,
    ChatMessage,
    ChatResponse,
    InfraConfig,
    LLMClient,
    ModelResolver,
    SessionArtifacts,
    Transcriber,
    TranscriptionBackend,
    TranscriptSegment,
    run_record,
    run_transcribe,
)

__all__ = [
    'AudioSource',
    'ChatMessage',
    'ChatResponse',
    'InfraConfig',
    'LLMClient',
    'ModelResolver',
    'SessionArtifacts',
    'Transcriber',
    'TranscriptionBackend',
    'TranscriptSegment',
    'run_record',
    'run_transcribe',
]
