"""Shared fixtures. Everything forced to offline mock backends."""

from __future__ import annotations

import pytest

from polymath.config import get_settings
from polymath.pipeline import Pipeline


@pytest.fixture
def settings():
    # Explicit mock config so a developer's .env can't affect the suite.
    return get_settings(
        backend="mock",
        embed_backend="mock",
        qdrant_url="",
        embed_dim=256,
        critic_max_iterations=2,
    )


@pytest.fixture
def pipeline(settings):
    return Pipeline.create("logistics", settings)
