# Lightweight PyTorch-free Online Serving Image (Faiss + ONNX Runtime INT8 + FastAPI)
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    KMP_DUPLICATE_LIB_OK=TRUE

RUN pip install --no-cache-dir \
    fastapi>=0.115.0 \
    "uvicorn[standard]>=0.32.0" \
    numpy>=1.26.4 \
    faiss-cpu>=1.9.0 \
    onnxruntime>=1.20.0

COPY pipeline/__init__.py pipeline/06_online_serving.py ./pipeline/
COPY data/processed/meta.json data/processed/user_feature_store.json data/processed/item_feature_store.json data/processed/user_splits.json ./data/processed/
COPY artifacts/retrieval/swing_i2i.json artifacts/retrieval/dssm_items.index artifacts/retrieval/dssm_item_ids.npy artifacts/retrieval/dssm_item_embs.npy artifacts/retrieval/dssm_user_embs.npy ./artifacts/retrieval/
COPY artifacts/serving/din_int8.onnx ./artifacts/serving/

EXPOSE 8000

CMD ["uvicorn", "pipeline.06_online_serving:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
