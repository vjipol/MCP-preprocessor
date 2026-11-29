"""Тесты конфигурации: значения по умолчанию, YAML, env-переопределения."""

from __future__ import annotations

from pathlib import Path

from bonsai_compressor.config import Config, load_config


def test_defaults() -> None:
    cfg = Config()
    assert cfg.model.context == 32768
    assert cfg.chunking.target_chunk_tokens == 16000
    assert cfg.chunking.overlap_tokens == 400
    assert cfg.compression.final_residue_target_tokens == 3000
    assert cfg.compression.min_input_tokens == 2000
    assert cfg.compression.temperature == 0.3
    assert cfg.compression.top_p == 0.9
    assert cfg.compression.repeat_penalty == 1.15
    assert cfg.server.base_url == "http://127.0.0.1:8080"
    assert cfg.tokenization.chars_per_token_fallback == 4.0


def test_load_yaml(tmp_path: Path) -> None:
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(
        "model:\n  context: 8192\nchunking:\n  target_chunk_tokens: 8000\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg.model.context == 8192
    assert cfg.chunking.target_chunk_tokens == 8000


def test_env_overrides(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("BCC_CONTEXT", "16384")
    monkeypatch.setenv("BCC_CHUNK_TOKENS", "12000")
    monkeypatch.setenv("BCC_OVERLAP_TOKENS", "200")
    monkeypatch.setenv("BCC_MIN_INPUT_TOKENS", "500")
    monkeypatch.setenv("BCC_STATE_DIR", str(tmp_path / "state"))
    cfg = load_config()
    assert cfg.model.context == 16384
    assert cfg.chunking.target_chunk_tokens == 12000
    assert cfg.chunking.overlap_tokens == 200
    assert cfg.compression.min_input_tokens == 500
    assert cfg.state_dir == tmp_path / "state"


def test_cache_fingerprint_reflects_params() -> None:
    a = Config()
    b = Config()
    assert a.cache_fingerprint() == b.cache_fingerprint()
    b.chunking.target_chunk_tokens += 100
    assert a.cache_fingerprint() != b.cache_fingerprint()
    c = Config()
    c.compression.top_p = 0.5
    assert a.cache_fingerprint() != c.cache_fingerprint()
    d = Config()
    d.compression.repeat_penalty = 1.2
    assert a.cache_fingerprint() != d.cache_fingerprint()
