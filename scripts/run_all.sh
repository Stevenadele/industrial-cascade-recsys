#!/usr/bin/env bash
set -euo pipefail

# End-to-End Reproduction Script for Industrial Cascade RecSys
PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
UVICORN_BIN="${UVICORN_BIN:-.venv/bin/uvicorn}"

echo "=== [1/6] Data Preparation & Leak-Free Feature Engineering ==="
"$PYTHON_BIN" -u pipeline/01_prepare_data.py

echo "=== [2/6] Multi-Channel Retrieval (Swing + DSSM LogQ + MIND) & Faiss ==="
"$PYTHON_BIN" -u pipeline/02_multi_channel_retrieval.py

echo "=== [3/6] Pre-Ranking & Fine-Ranking Ablation (DeepFM / DCNv2 / DIN / PLE) ==="
"$PYTHON_BIN" -u pipeline/03_ranking_ablation.py

echo "=== [4/6] Re-Ranking Diversity Ablation (MMR + Sliding Window) ==="
"$PYTHON_BIN" -u pipeline/04_reranking_mmr.py

echo "=== [5/6] ONNX FP32 Export & INT8 Dynamic Quantization Benchmark ==="
"$PYTHON_BIN" -u pipeline/05_onnx_quantization.py

echo "=== [6/6] Live FastAPI Online Serving (4 Workers) + 500-Req Load Test ==="
"$UVICORN_BIN" pipeline.06_online_serving:app --host 127.0.0.1 --port 8000 --workers 4 --log-level warning &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

for _ in $(seq 1 40); do
  if curl -s http://127.0.0.1:8000/health >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

"$PYTHON_BIN" -u pipeline/07_load_test.py
echo "=== All 6 stages completed! Verified reports saved in results/ ==="
