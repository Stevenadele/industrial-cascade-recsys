"""
Step 6C: Live Concurrent Load Test for FastAPI Online Recommendation Service
============================================================================
Sends 500 concurrent requests across real user IDs to `http://127.0.0.1:8000/recommend/{uid}`
and measures:
- Throughput (QPS)
- End-to-End HTTP Latency (P50 / P95 / P99 ms)
- Per-Stage Server Latency Breakdown (Recall / Pre-Rank / ONNX Fine-Rank / MMR Re-Rank)
"""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np

BASE_URL = "http://127.0.0.1:8000"
TOTAL_REQUESTS = 500
CONCURRENCY = 8

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SERV_DIR = BASE_DIR / "artifacts" / "serving"
SERV_DIR.mkdir(parents=True, exist_ok=True)

_local = threading.local()


def get_client() -> httpx.Client:
    if not hasattr(_local, "client"):
        _local.client = httpx.Client(base_url=BASE_URL, timeout=10.0)
    return _local.client


def send_one(uid: int):
    client = get_client()
    t0 = time.perf_counter()
    r = client.get(f"/recommend/{uid}?top_k=10&mmr_lambda=0.7")
    r.raise_for_status()
    e2e_ms = (time.perf_counter() - t0) * 1000.0
    body = r.json()
    return e2e_ms, body["latency_breakdown_ms"], body


def main():
    # Health check & warmup
    h = httpx.get(f"{BASE_URL}/health", timeout=5.0).json()
    print(f"Server Health: {h}")
    for uid in range(1, 11):
        send_one(uid)

    uids = [((i * 17) % 6000) + 1 for i in range(TOTAL_REQUESTS)]
    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        outputs = list(pool.map(send_one, uids))
    wall_s = time.perf_counter() - t_start

    e2e = np.array([o[0] for o in outputs])
    breakdowns = [o[1] for o in outputs]
    sample_resp = outputs[0][2]

    def pct(arr):
        return {
            "P50_ms": round(float(np.percentile(arr, 50)), 2),
            "P95_ms": round(float(np.percentile(arr, 95)), 2),
            "P99_ms": round(float(np.percentile(arr, 99)), 2),
        }

    report = {
        "total_requests": TOTAL_REQUESTS,
        "concurrency": CONCURRENCY,
        "qps": round(TOTAL_REQUESTS / wall_s, 1),
        "e2e_http_latency": pct(e2e),
        "server_stage_mean_ms": {
            k: round(float(np.mean([b[k] for b in breakdowns])), 3)
            for k in ["recall_ms", "prerank_ms", "finerank_onnx_ms", "rerank_mmr_ms", "total_ms"]
        },
        "sample_user_1_top5": sample_resp["recommendations"][:5],
    }

    (BASE_DIR / "results").mkdir(parents=True, exist_ok=True)
    with open(BASE_DIR / "results" / "load_test_report.json", "w") as f:
        json.dump(report, f, indent=2)
    with open(SERV_DIR / "load_test_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\n================ ONLINE SERVING LOAD TEST REPORT ================")
    print(f"Throughput (QPS, {CONCURRENCY} workers): {report['qps']} req/s")
    print(f"End-to-End HTTP Latency: P50={report['e2e_http_latency']['P50_ms']}ms | P95={report['e2e_http_latency']['P95_ms']}ms | P99={report['e2e_http_latency']['P99_ms']}ms")
    print(f"Server Stage Mean Breakdown (ms): {report['server_stage_mean_ms']}")
    print("\nSample Live Recommendation (User 1, Top-5):")
    for rec in report["sample_user_1_top5"]:
        print(f"  #{rec['rank']} [CTR={rec['pred_ctr']:.4f}] {rec['title']} ({rec['genres']})")


if __name__ == "__main__":
    main()
