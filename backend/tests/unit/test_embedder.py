"""Unit tests for the FP32 ONNX Runtime embedder (no model downloads)."""

from __future__ import annotations

import sys
import types
import zlib
from pathlib import Path

import numpy as np
import pytest

from app.core.config import settings
from app.core.exceptions import DocumentProcessingError
from app.ingestion import embedder


@pytest.fixture(autouse=True)
def _reset_model_cache():
    """Isolate the module-level model cache between tests."""
    embedder._model = None
    yield
    embedder._model = None


def _make_model_dir(tmp_path: Path) -> Path:
    (tmp_path / "model.onnx").write_bytes(b"fake-onnx")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    return tmp_path


def _install_onnx_stubs(
    monkeypatch: pytest.MonkeyPatch,
    *,
    dimension: int = 384,
    input_names: tuple[str, ...] = ("input_ids", "attention_mask", "token_type_ids"),
    captured: dict | None = None,
    raw_output_fn=None,
) -> dict:
    state: dict = captured if captured is not None else {}
    state.setdefault("calls", [])
    state.setdefault("session_opts", None)
    state.setdefault("providers", None)
    state.setdefault("truncation", None)
    state.setdefault("padding", None)

    class _Encoded:
        def __init__(self, ids: list[int], mask: list[int]):
            self.ids = ids
            self.attention_mask = mask

    class FakeTokenizer:
        def __init__(self) -> None:
            self.max_length: int | None = 128  # mimic baked-in 128
            self.fixed_pad: int | None = 128

        @classmethod
        def from_file(cls, path: str) -> "FakeTokenizer":
            return cls()

        def enable_truncation(self, *, max_length: int) -> None:
            self.max_length = max_length
            state["truncation"] = max_length

        def enable_padding(self, *, pad_id: int = 0, pad_token: str = "[PAD]", length: int | None = None) -> None:
            self.fixed_pad = length
            state["padding"] = {"pad_id": pad_id, "pad_token": pad_token, "length": length}

        def encode_batch(self, texts: list[str]) -> list[_Encoded]:
            # One token per whitespace-separated word.
            rows = [t.split() or ["[CLS]"] for t in texts]
            if self.max_length is not None:
                rows = [r[: self.max_length] for r in rows]
            target = self.fixed_pad if self.fixed_pad is not None else max(len(r) for r in rows)
            out = []
            for r in rows:
                ids = [1 + (i % 99) for i in range(len(r))] + [0] * (target - len(r))
                mask = [1] * len(r) + [0] * (target - len(r))
                out.append(_Encoded(ids, mask))
            return out

    class _Meta:
        def __init__(self, name: str = "", shape=None):
            self.name = name
            self.shape = shape

    class FakeSessionOptions:
        def __init__(self) -> None:
            self.intra_op_num_threads = 0
            self.inter_op_num_threads = 0
            self.graph_optimization_level = None

    class FakeInferenceSession:
        def __init__(self, path: str, *, sess_options=None, providers=None) -> None:
            state["model_path"] = path
            state["session_opts"] = sess_options
            state["providers"] = providers

        def get_inputs(self):
            return [_Meta(name=n) for n in input_names]

        def get_outputs(self):
            return [_Meta(name="last_hidden_state", shape=["batch", "seq", dimension])]

        def run(self, _outputs, feeds: dict[str, np.ndarray]):
            state["calls"].append({k: v.copy() for k, v in feeds.items()})
            if raw_output_fn is not None:
                return [raw_output_fn(feeds)]
            batch, seq = feeds["input_ids"].shape
            arr = np.ones((batch, seq, dimension), dtype=np.float32)
            # Place distinct values on padded positions to prove mask excludes them.
            arr[feeds["attention_mask"] == 0] = 9999.0
            return [arr]

    fake_ort = types.SimpleNamespace(
        SessionOptions=FakeSessionOptions,
        GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_ALL="ORT_ENABLE_ALL"),
        InferenceSession=FakeInferenceSession,
    )
    fake_tokenizers = types.SimpleNamespace(Tokenizer=FakeTokenizer)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "tokenizers", fake_tokenizers)
    return state


class DeterministicModel:
    """Fake model returning a stable per-text vector (no real model)."""

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.calls: list[tuple[list[str], dict]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, texts, **kwargs):
        self.calls.append((list(texts), dict(kwargs)))
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            rng = np.random.RandomState(zlib.crc32(text.encode()))
            out[i] = rng.rand(self.dim)
        return out


def test_embeds_batch_with_expected_count_and_dimension():
    model = DeterministicModel(dim=384)
    embedder._model = model

    vectors = embedder.embed_texts(["alpha", "beta", "gamma"])

    assert len(vectors) == 3
    assert all(len(v) == 384 for v in vectors)
    assert isinstance(vectors, list) and isinstance(vectors[0], list)
    assert isinstance(vectors[0][0], float)
    assert len(model.calls) == 1
    assert model.calls[0][0] == ["alpha", "beta", "gamma"]


def test_embed_documents_delegates_to_batch_path():
    embedder._model = DeterministicModel(dim=384)

    vectors = embedder.embed_documents(["only one"])

    assert len(vectors) == 1
    assert len(vectors[0]) == 384


def test_empty_input_yields_no_vectors_without_loading_model(monkeypatch):
    monkeypatch.setattr(settings, "embedding_model_dir", Path("/nonexistent/dir"))
    assert embedder.embed_texts([]) == []
    assert embedder._model is None


def test_output_is_deterministic_for_same_input():
    embedder._model = DeterministicModel(dim=384)

    first = embedder.embed_texts(["same text", "same text"])
    second = embedder.embed_texts(["same text", "same text"])

    assert first == second


def test_embedding_dimension_matches_config():
    assert settings.embedding_dimension == 384


def test_load_model_rejects_dimension_mismatch(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "embedding_model_dir", _make_model_dir(tmp_path))
    _install_onnx_stubs(monkeypatch, dimension=768)

    with pytest.raises(DocumentProcessingError, match="768"):
        embedder.get_embedding_model()


def test_load_model_accepts_matching_dimension_and_configures_ort(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "embedding_model_dir", _make_model_dir(tmp_path))
    state = _install_onnx_stubs(monkeypatch, dimension=384)

    model = embedder.get_embedding_model()

    assert model.get_sentence_embedding_dimension() == 384
    assert state["providers"] == ["CPUExecutionProvider"]
    assert state["session_opts"].intra_op_num_threads == 1
    assert state["session_opts"].inter_op_num_threads == 1
    assert state["session_opts"].graph_optimization_level == "ORT_ENABLE_ALL"
    assert state["truncation"] == 256
    assert state["padding"] == {"pad_id": 0, "pad_token": "[PAD]", "length": None}


def test_load_model_requires_configured_model(monkeypatch):
    monkeypatch.setattr(settings, "embedding_model", "")

    with pytest.raises(DocumentProcessingError):
        embedder.get_embedding_model()


def test_load_model_fails_cleanly_when_artifacts_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "embedding_model_dir", tmp_path)
    with pytest.raises(DocumentProcessingError, match="model.onnx"):
        embedder.get_embedding_model()
    assert embedder._model is None


def test_onnx_inputs_dynamic_padding_mask_pooling_and_l2_norm(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "embedding_model_dir", _make_model_dir(tmp_path))
    state = _install_onnx_stubs(monkeypatch, dimension=384)

    vectors = embedder.embed_texts(["one two", "a b c d e"])

    assert len(state["calls"]) == 1
    feeds = state["calls"][0]
    assert set(feeds.keys()) == {"input_ids", "attention_mask", "token_type_ids"}
    # Dynamic padding: padded to 5 (longest in batch), NOT fixed 128.
    assert feeds["input_ids"].shape == (2, 5)
    assert feeds["input_ids"].dtype == np.int64
    assert feeds["attention_mask"].dtype == np.int64
    assert feeds["token_type_ids"].dtype == np.int64
    assert np.all(feeds["token_type_ids"] == 0)

    arr = np.asarray(vectors, dtype=np.float32)
    assert arr.shape == (2, 384)
    # Because padded tokens carried 9999.0 and valid tokens carried 1.0,
    # masked mean pooling produces uniform rows -> L2-normalized to 1/sqrt(384).
    expected = np.full((2, 384), 1.0 / np.sqrt(384), dtype=np.float32)
    assert np.allclose(arr, expected, atol=1e-6)
    assert np.allclose(np.linalg.norm(arr, axis=1), 1.0, atol=1e-6)


def test_onnx_omits_token_type_ids_when_not_in_graph(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "embedding_model_dir", _make_model_dir(tmp_path))
    state = _install_onnx_stubs(monkeypatch, input_names=("input_ids", "attention_mask"))

    embedder.embed_texts(["hello world"])
    assert set(state["calls"][0].keys()) == {"input_ids", "attention_mask"}


def test_long_text_over_128_tokens_is_truncated_at_256_not_128(monkeypatch, tmp_path):
    """Regression test: tokenizer.json bakes in 128; embedder must override to 256."""
    monkeypatch.setattr(settings, "embedding_model_dir", _make_model_dir(tmp_path))
    state = _install_onnx_stubs(monkeypatch, dimension=384)

    text_200 = " ".join(["tok"] * 200)
    text_320 = " ".join(["tok"] * 320)
    embedder.embed_texts([text_200])
    embedder.embed_texts([text_320])

    assert state["calls"][0]["input_ids"].shape == (1, 200)
    assert state["calls"][1]["input_ids"].shape == (1, 256)


def test_non_finite_and_wrong_shape_outputs_are_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "embedding_model_dir", _make_model_dir(tmp_path))
    _install_onnx_stubs(
        monkeypatch,
        dimension=384,
        raw_output_fn=lambda feeds: np.full((1, 2, 384), np.nan, dtype=np.float32),
    )
    with pytest.raises(DocumentProcessingError, match="non-finite"):
        embedder.embed_texts(["alpha beta"])

    embedder._model = type(
        "BadShape", (), {"encode": lambda self, texts, **kw: np.ones((len(texts), 12), dtype=np.float32)}
    )()
    with pytest.raises(DocumentProcessingError, match="shape"):
        embedder.embed_texts(["alpha"])
