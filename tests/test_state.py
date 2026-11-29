"""Тесты состояния: checkpoints, кэш результатов, журнал runs.jsonl."""

from __future__ import annotations

from bonsai_compressor.state import StateManager, sha256_text


def test_checkpoint_roundtrip(state: StateManager) -> None:
    doc_hash = sha256_text("doc")
    records = [
        {"index": 0, "chunk_hash": "h0", "residue": "r0"},
        {"index": 1, "chunk_hash": "h1", "residue": "r1"},
    ]
    state.save_checkpoint(doc_hash, records, "fp-v1")
    loaded = state.load_checkpoint(doc_hash, "fp-v1")
    assert loaded[0] == {"chunk_hash": "h0", "residue": "r0"}
    assert loaded[1] == {"chunk_hash": "h1", "residue": "r1"}


def test_checkpoint_missing(state: StateManager) -> None:
    assert state.load_checkpoint(sha256_text("absent"), "fp-v1") == {}


def test_checkpoint_wrong_fingerprint_not_reused(state: StateManager) -> None:
    doc_hash = sha256_text("doc")
    state.save_checkpoint(
        doc_hash, [{"index": 0, "chunk_hash": "h0", "residue": "r0"}], "fp-old"
    )
    # чужой fingerprint не переиспользуется
    assert state.load_checkpoint(doc_hash, "fp-new") == {}
    # совпавший fingerprint возвращает чанки
    assert state.load_checkpoint(doc_hash, "fp-old")[0]["residue"] == "r0"


def test_checkpoint_without_fingerprint_not_reused(tmp_path) -> None:
    import json as _json

    from bonsai_compressor.config import Config
    from bonsai_compressor.state import StateManager

    cfg = Config()
    cfg.state_dir = tmp_path / ".compressor"
    cfg.ensure_dirs()
    state = StateManager(cfg)
    doc_hash = sha256_text("doc")
    path = state.checkpoints_dir / f"{doc_hash[:32]}.json"
    path.write_text(
        _json.dumps({"chunks": [{"index": 0, "chunk_hash": "h0", "residue": "r0"}]}),
        encoding="utf-8",
    )
    # запись без fingerprint считается несовпавшей
    assert state.load_checkpoint(doc_hash, "fp-any") == {}


def test_cache_roundtrip(state: StateManager) -> None:
    state.save_cached_result("key1", {"a": 1, "content": "x"})
    assert state.get_cached_result("key1") == {"a": 1, "content": "x"}
    assert state.get_cached_result("missing") is None


def test_runs_log_append_and_read(state: StateManager) -> None:
    state.log_run({"path": "a.txt", "input_tokens": 100})
    state.log_run({"path": "b.txt", "input_tokens": 200})
    runs = state.read_runs()
    assert [r["path"] for r in runs] == ["a.txt", "b.txt"]
    assert all("timestamp" in r for r in runs)


def test_sha256_stable() -> None:
    assert sha256_text("abc") == sha256_text("abc")
    assert sha256_text("abc") != sha256_text("abd")
