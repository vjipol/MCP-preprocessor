"""Общие фикстуры для юнит-тестов (без сети и GPU)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for p in (str(REPO_ROOT), str(TESTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pytest

from bonsai_compressor.config import Config
from bonsai_compressor.state import StateManager

from fakes import FakeCounter


@pytest.fixture
def config(tmp_path: Path) -> Config:
    cfg = Config()
    cfg.state_dir = tmp_path / ".compressor"
    cfg.compression.min_input_tokens = 2000
    cfg.chunking.target_chunk_tokens = 16000
    cfg.chunking.overlap_tokens = 400
    cfg.ensure_dirs()
    return cfg


@pytest.fixture
def state(config: Config) -> StateManager:
    return StateManager(config)


@pytest.fixture
def counter() -> FakeCounter:
    return FakeCounter(chars_per_token=4)
