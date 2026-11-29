"""The kept plugin API works without the Python app's dependencies."""

from __future__ import annotations

import subprocess
import sys


def test_every_public_name_resolves():
    import lazy_take_notes.plugin_api as api

    for name in api.__all__:
        assert getattr(api, name) is not None, name


def test_the_old_paths_keep_working():
    from lazy_take_notes.l4_frameworks_and_drivers import plugin_api as old_api
    from lazy_take_notes.l4_frameworks_and_drivers.config import (
        InfraConfig,
        OllamaProviderConfig,
        OpenAIProviderConfig,
    )

    assert old_api.TranscriptSegment is not None
    assert InfraConfig().llm_provider == 'ollama'
    assert OllamaProviderConfig().host == 'http://localhost:11434'
    assert OpenAIProviderConfig().base_url == 'https://api.openai.com/v1'


def test_the_api_imports_without_numpy():
    code = (
        "import sys\nsys.modules['numpy'] = None\nimport lazy_take_notes.plugin_api as api\nprint(len(api.__all__))\n"
    )
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert int(result.stdout.strip()) > 0
