"""Embedding generation with pinned FP32 ONNX Runtime + tokenizers.

The configured ``sentence-transformers/all-MiniLM-L6-v2`` model runs fully
on-device via ``onnxruntime`` (CPU) without PyTorch or runtime Hugging Face
downloads. Model artifacts (``model.onnx`` and ``tokenizer.json``) are loaded
lazily once from ``EMBEDDING_MODEL_DIR`` (``/data/models`` in Docker) and cached
for the process. Output dimensions are checked against ``EMBEDDING_DIMENSION``
(384) and non-finite vectors are rejected.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np

from app.core.config import settings
from app.core.exceptions import DocumentProcessingError
from app.core.logging import get_logger

logger = get_logger(__name__)

# Matches sentence_bert_config.json (overrides tokenizer.json's baked-in 128).
MAX_SEQ_LENGTH = 256
_PAD_TOKEN_ID = 0
_PAD_TOKEN = "[PAD]"

# Cached embedder instance, shared across requests. Tests may swap this with a
# lightweight fake implementing ``encode(texts, **kwargs)``.
_model: Any = None
_load_lock = threading.Lock()
_encode_lock = threading.Lock()


class _OnnxEmbedder:
    """Minimal CPU ONNX Runtime wrapper reproducing SentenceTransformer output."""

    def __init__(self, model_dir: Path) -> None:
        model_path = model_dir / "model.onnx"
        tokenizer_path = model_dir / "tokenizer.json"
        if not model_path.is_file() or not tokenizer_path.is_file():
            raise DocumentProcessingError(
                f"ONNX model artifacts not found in '{model_dir}'. "
                "Expected model.onnx and tokenizer.json."
            )

        import onnxruntime as ort
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        # tokenizer.json ships with baked-in max_length=128 and Fixed=128 padding.
        # Override both explicitly to match sentence_bert_config.json (256, dynamic).
        tokenizer.enable_truncation(max_length=MAX_SEQ_LENGTH)
        tokenizer.enable_padding(pad_id=_PAD_TOKEN_ID, pad_token=_PAD_TOKEN)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        input_names = {inp.name for inp in session.get_inputs()}
        required = {"input_ids", "attention_mask"}
        missing = required - input_names
        if missing:
            raise DocumentProcessingError(
                f"ONNX model is missing required inputs: {sorted(missing)}"
            )

        outputs = session.get_outputs()
        if not outputs:
            raise DocumentProcessingError("ONNX model exposes no outputs.")
        static_dim = outputs[0].shape[-1] if outputs[0].shape else None
        if isinstance(static_dim, int) and static_dim != settings.embedding_dimension:
            raise DocumentProcessingError(
                f"ONNX model outputs {static_dim} dimensions but "
                f"EMBEDDING_DIMENSION={settings.embedding_dimension}."
            )

        self._tokenizer = tokenizer
        self._session = session
        self._input_names = input_names
        self._dimension = (
            static_dim if isinstance(static_dim, int) else settings.embedding_dimension
        )

    def get_sentence_embedding_dimension(self) -> int:
        return self._dimension

    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int = 2,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        del convert_to_numpy, show_progress_bar
        step = max(1, int(batch_size))
        batches: list[np.ndarray] = []
        for start in range(0, len(texts), step):
            encoded = self._tokenizer.encode_batch(texts[start : start + step])
            input_ids = np.asarray([item.ids for item in encoded], dtype=np.int64)
            attention_mask = np.asarray(
                [item.attention_mask for item in encoded], dtype=np.int64
            )
            feeds: dict[str, np.ndarray] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "token_type_ids" in self._input_names:
                feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

            token_embeddings = np.asarray(
                self._session.run(None, feeds)[0], dtype=np.float32
            )
            mask = attention_mask[..., np.newaxis].astype(np.float32)
            summed = np.sum(token_embeddings * mask, axis=1)
            counts = np.clip(np.sum(mask, axis=1), 1e-9, None)
            pooled = summed / counts
            if normalize_embeddings:
                norms = np.clip(
                    np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None
                )
                pooled = pooled / norms
            batches.append(pooled.astype(np.float32, copy=False))
        return np.concatenate(batches, axis=0)


def _load_model() -> _OnnxEmbedder:
    """Load and validate the configured ONNX embedding model (called once)."""
    model_name = settings.embedding_model
    if not model_name:
        raise DocumentProcessingError(
            "EMBEDDING_MODEL is not configured. Set it in backend/.env."
        )
    try:
        model = _OnnxEmbedder(Path(settings.embedding_model_dir))
    except DocumentProcessingError:
        raise
    except Exception as exc:
        raise DocumentProcessingError(
            f"Failed to load embedding model '{model_name}': {exc}"
        ) from exc

    dimension = model.get_sentence_embedding_dimension()
    if dimension != settings.embedding_dimension:
        raise DocumentProcessingError(
            f"Embedding model '{model_name}' outputs {dimension} dimensions but "
            f"EMBEDDING_DIMENSION={settings.embedding_dimension}. Align the "
            "model and configuration before ingesting documents."
        )

    logger.info(
        "embedding model loaded runtime=onnx model=%s dimension=%s",
        model_name,
        dimension,
    )
    return model


def get_embedding_model() -> Any:
    """Return the cached embedding model, loading it safely on first use."""
    global _model
    if _model is None:
        with _load_lock:
            if _model is None:
                _model = _load_model()
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Encode ``texts`` into a list of normalized 384-dim vectors (batched)."""
    if not texts:
        return []
    with _encode_lock:
        model = get_embedding_model()
        raw = model.encode(
            texts,
            batch_size=settings.embedding_batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    vectors = np.asarray(raw, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape != (len(texts), settings.embedding_dimension):
        raise DocumentProcessingError(
            f"Unexpected embedding output shape {vectors.shape}; "
            f"expected {(len(texts), settings.embedding_dimension)}."
        )
    if not np.all(np.isfinite(vectors)):
        raise DocumentProcessingError("Embedding model returned non-finite values.")
    return vectors.tolist()


def embed_documents(texts: list[str]) -> list[list[float]]:
    """Alias kept for the ingestion pipeline; delegates to ``embed_texts``."""
    return embed_texts(texts)