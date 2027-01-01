"""Unit tests for low-memory startup and thread-safe ONNX embedder locking."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from app.core.config import Settings, settings
from app.core.exceptions import DocumentProcessingError
from app.ingestion import embedder

BACKEND_DIR = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _reset_embedder():
    embedder._model = None
    yield
    embedder._model = None


def _make_model_dir(tmp_path: Path) -> Path:
    (tmp_path / "model.onnx").write_bytes(b"fake-onnx")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    return tmp_path


def test_app_startup_does_not_import_heavy_ml_or_ragas_packages():
    code = (
        f"import sys; sys.path.insert(0, {str(BACKEND_DIR)!r}); "
        "import app.main; "
        "heavy = ('ragas', 'langchain_core', 'datasets', 'pyarrow', 'pandas', "
        "'torch', 'sentence_transformers', 'onnxruntime', 'tokenizers'); "
        "loaded = [m for m in heavy if m in sys.modules]; "
        "assert not loaded, f'Heavy modules loaded at startup: {loaded}'; "
        "print('OK')"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr or res.stdout
    assert "OK" in res.stdout


def test_embedding_batch_size_default_is_conservative():
    cfg = Settings(_env_file=None)
    assert cfg.embedding_batch_size == 2


def test_concurrent_get_embedding_model_loads_once(monkeypatch, tmp_path):
    load_count = 0
    count_lock = threading.Lock()
    monkeypatch.setattr(settings, "embedding_model_dir", _make_model_dir(tmp_path))

    class _Meta:
        def __init__(self, name: str, shape=None):
            self.name = name
            self.shape = shape

    class FakeSession:
        def __init__(self, path, *, sess_options=None, providers=None):
            nonlocal load_count
            time.sleep(0.05)
            with count_lock:
                load_count += 1

        def get_inputs(self):
            return [_Meta("input_ids"), _Meta("attention_mask")]

        def get_outputs(self):
            return [_Meta("last_hidden_state", ["batch", "seq", 384])]

    class FakeTokenizer:
        @classmethod
        def from_file(cls, path):
            return cls()

        def enable_truncation(self, *, max_length):
            pass

        def enable_padding(self, *, pad_id, pad_token):
            pass

    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        types.SimpleNamespace(
            SessionOptions=lambda: types.SimpleNamespace(),
            GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_ALL=99),
            InferenceSession=FakeSession,
        ),
    )
    monkeypatch.setitem(sys.modules, "tokenizers", types.SimpleNamespace(Tokenizer=FakeTokenizer))

    barrier = threading.Barrier(4)

    def fetch():
        barrier.wait()
        return embedder.get_embedding_model()

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: fetch(), range(4)))

    assert load_count == 1
    assert all(item is results[0] for item in results)


def test_failed_model_load_does_not_leave_lock_or_cache_broken(monkeypatch, tmp_path):
    attempts = {"count": 0}
    monkeypatch.setattr(settings, "embedding_model_dir", _make_model_dir(tmp_path))

    class _Meta:
        def __init__(self, name: str, shape=None):
            self.name = name
            self.shape = shape

    class FlakySession:
        def __init__(self, path, *, sess_options=None, providers=None):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError("boom")

        def get_inputs(self):
            return [_Meta("input_ids"), _Meta("attention_mask")]

        def get_outputs(self):
            return [_Meta("last_hidden_state", ["batch", "seq", 384])]

    class FakeTokenizer:
        @classmethod
        def from_file(cls, path):
            return cls()

        def enable_truncation(self, *, max_length):
            pass

        def enable_padding(self, *, pad_id, pad_token):
            pass

    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        types.SimpleNamespace(
            SessionOptions=lambda: types.SimpleNamespace(),
            GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_ALL=99),
            InferenceSession=FlakySession,
        ),
    )
    monkeypatch.setitem(sys.modules, "tokenizers", types.SimpleNamespace(Tokenizer=FakeTokenizer))

    with pytest.raises(DocumentProcessingError, match="boom"):
        embedder.get_embedding_model()
    assert embedder._model is None

    model = embedder.get_embedding_model()
    assert model.get_sentence_embedding_dimension() == 384
    assert attempts["count"] == 2


def test_concurrent_embed_texts_are_serialized():
    active = 0
    max_active = 0
    seen_kwargs: list[dict] = []
    guard = threading.Lock()

    class FakeModel:
        def get_sentence_embedding_dimension(self):
            return 384

        def encode(self, texts, **kwargs):
            nonlocal active, max_active
            with guard:
                active += 1
                max_active = max(max_active, active)
                seen_kwargs.append(dict(kwargs))
            try:
                time.sleep(0.05)
                if texts == ["fail"]:
                    raise RuntimeError("encode error")
                return np.ones((len(texts), 384), dtype=np.float32)
            finally:
                with guard:
                    active -= 1

    embedder._model = FakeModel()

    with ThreadPoolExecutor(max_workers=3) as pool:
        outputs = list(pool.map(embedder.embed_texts, [["a", "b"], ["c"], ["d"]]))

    assert max_active == 1
    assert all(len(v) == 384 for batch in outputs for v in batch)
    assert all(kw["normalize_embeddings"] is True for kw in seen_kwargs)
    assert all(kw["convert_to_numpy"] is True for kw in seen_kwargs)
    assert all(kw["batch_size"] == settings.embedding_batch_size for kw in seen_kwargs)

    with pytest.raises(RuntimeError, match="encode error"):
        embedder.embed_texts(["fail"])
    recovered = embedder.embed_texts(["ok"])
    assert len(recovered) == 1 and len(recovered[0]) == 384
