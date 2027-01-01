# ReGenRAG Backend (production-hardened)
FROM python:3.11-slim AS backend-base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DEFAULT_TIMEOUT=180 \
    HF_HOME=/data/models \
    HF_HUB_OFFLINE=1 \
    EMBEDDING_MODEL_DIR=/data/models \
    RAGAS_DO_NOT_TRACK=true \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser \
    && mkdir -p /data/uploads /data/processed /data/models \
    && chown -R appuser:appuser /data /app

# Bake pinned FP32 ONNX model + tokenizer into /data/models/ and verify SHA-256.
ARG EMBEDDING_MODEL_REPO=sentence-transformers/all-MiniLM-L6-v2
ARG EMBEDDING_MODEL_REV=1110a243fdf4706b3f48f1d95db1a4f5529b4d41
ARG EMBEDDING_ONNX_SHA256=6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452
ARG EMBEDDING_TOKENIZER_SHA256=be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037
RUN python -c "import hashlib, pathlib, urllib.request; \
    base = 'https://huggingface.co/${EMBEDDING_MODEL_REPO}/resolve/${EMBEDDING_MODEL_REV}'; \
    out = pathlib.Path('/data/models'); \
    urllib.request.urlretrieve(f'{base}/onnx/model.onnx', out / 'model.onnx'); \
    urllib.request.urlretrieve(f'{base}/tokenizer.json', out / 'tokenizer.json'); \
    onnx_sha = hashlib.sha256((out / 'model.onnx').read_bytes()).hexdigest(); \
    assert onnx_sha == '${EMBEDDING_ONNX_SHA256}', f'ONNX SHA-256 mismatch: {onnx_sha}'; \
    tok_sha = hashlib.sha256((out / 'tokenizer.json').read_bytes()).hexdigest(); \
    assert tok_sha == '${EMBEDDING_TOKENIZER_SHA256}', f'tokenizer.json SHA-256 mismatch: {tok_sha}'" \
    && chown -R appuser:appuser /data/models

COPY --chown=appuser:appuser app ./app
COPY --chown=appuser:appuser alembic ./alembic
COPY --chown=appuser:appuser alembic.ini ./

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=15s --retries=6 \
    CMD ["python", "-c", "import os, urllib.request; port = os.environ.get('PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3)"]

# Single worker keeps in-memory metrics and lifespan session cleanup consistent.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --no-server-header --timeout-keep-alive 30"]
