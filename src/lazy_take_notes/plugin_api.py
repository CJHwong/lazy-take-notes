"""Public plugin API -- convenience re-export from the top-level package.

Plugin authors import from here::

    from lazy_take_notes.plugin_api import run_record, run_transcribe, LLMClient

The types live in ``_api_types``. The plugin host replaces ``run_record`` and
``run_transcribe`` with calls back to the app before any plugin loads.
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
