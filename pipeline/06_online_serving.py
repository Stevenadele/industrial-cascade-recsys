"""
Step 6B: Production-Style FastAPI Online Recommendation Microservice
====================================================================
Decouples offline PyTorch training from online serving — ZERO PyTorch dependency at runtime!
Full Online Cascade per Request (`GET /recommend/{user_id}`):
1. Feature Store Lookup (in-memory simulation of Redis Feature Store + exposure filter)
2. Multi-Channel Recall:
   - Channel A: DSSM Two-Tower Faiss ANN Search (Top-100)
   - Channel B: Swing I2I Recency-Weighted Recall (Top-100)
   - RRF Fusion -> Top-120 deduplicated candidates
3. Pre-Ranking:
   - Vectorized Two-Tower dot product + genre affinity -> Top-50
4. Fine-Ranking:
   - ONNX Runtime INT8 DIN Target-Attention batch inference on Top-50 candidates
5. Re-Ranking:
   - MMR + Sliding Window Category Scattering -> Top-10
Returns Top-K items with titles, genres, predicted CTR, and per-stage latency breakdown (ms).
"""

import json
import os
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import faiss
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Query

faiss.omp_set_num_threads(1)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
RET_DIR = BASE_DIR / "artifacts" / "retrieval"
SERV_DIR = BASE_DIR / "artifacts" / "serving"

STATE: Dict = {}


def genre_jaccard(g1: set, g2: set) -> float:
    if not g1 and not g2:
        return 0.0
    return len(g1 & g2) / len(g1 | g2)


def mmr_rerank_online(cand_ids: List[int], scores: np.ndarray, top_k: int, lam: float) -> List[int]:
    item_store = STATE["item_store"]
    item_embs_map = STATE["item_embs_map"]
    n = len(cand_ids)
    if n <= top_k:
        return [cand_ids[i] for i in np.argsort(-scores)]

    s_min, s_max = float(scores.min()), float(scores.max())
    rel = (scores - s_min) / (s_max - s_min + 1e-8)

    genre_sets = [set(item_store[str(i)]["genre_ids"]) for i in cand_ids]
    primary_genres = [item_store[str(i)]["primary_genre_id"] for i in cand_ids]
    embs = np.stack([item_embs_map[i] for i in cand_ids], axis=0)
    cos_mat = np.clip(embs @ embs.T, 0.0, 1.0)

    selected = []
    remaining = list(range(n))
    for _ in range(top_k):
        best_idx = None
        best_val = -1e9
        recent_genres = [primary_genres[j] for j in selected[-2:]]
        for idx in remaining:
            if len(recent_genres) == 2 and recent_genres[0] == recent_genres[1] == primary_genres[idx]:
                continue
            if not selected:
                val = float(rel[idx])
            else:
                max_sim = 0.0
                for s_idx in selected:
                    sim = 0.5 * genre_jaccard(genre_sets[idx], genre_sets[s_idx]) + 0.5 * float(cos_mat[idx, s_idx])
                    if sim > max_sim:
                        max_sim = sim
                val = lam * float(rel[idx]) - (1.0 - lam) * max_sim
            if val > best_val:
                best_val = val
                best_idx = idx
        if best_idx is None:
            best_idx = max(remaining, key=lambda idx: float(rel[idx]))
        selected.append(best_idx)
        remaining.remove(best_idx)

    return [cand_ids[i] for i in selected]


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.perf_counter()
    with open(DATA_DIR / "meta.json") as f:
        STATE["meta"] = json.load(f)
    with open(DATA_DIR / "user_feature_store.json") as f:
        STATE["user_store"] = json.load(f)
    with open(DATA_DIR / "item_feature_store.json") as f:
        STATE["item_store"] = json.load(f)
    with open(DATA_DIR / "user_splits.json") as f:
        STATE["seen_items"] = {k: set(v) for k, v in json.load(f)["user_train_items"].items()}
    with open(RET_DIR / "swing_i2i.json") as f:
        STATE["swing_i2i"] = json.load(f)

    # Faiss index & embeddings
    STATE["faiss_index"] = faiss.read_index(str(RET_DIR / "dssm_items.index"))
    dssm_item_ids = np.load(RET_DIR / "dssm_item_ids.npy")
    dssm_item_embs = np.load(RET_DIR / "dssm_item_embs.npy")
    dssm_user_embs = np.load(RET_DIR / "dssm_user_embs.npy")

    STATE["dssm_item_ids"] = dssm_item_ids
    STATE["dssm_item_embs"] = dssm_item_embs
    STATE["dssm_user_embs"] = dssm_user_embs
    STATE["item_id_to_row"] = {int(iid): idx for idx, iid in enumerate(dssm_item_ids)}
    STATE["item_embs_map"] = {int(iid): dssm_item_embs[idx] for idx, iid in enumerate(dssm_item_ids)}
    user_ids_sorted = sorted(int(k) for k in STATE["user_store"].keys())
    STATE["user_id_to_row"] = {uid: idx for idx, uid in enumerate(user_ids_sorted)}

    # ONNX Runtime INT8 session (fallback to FP32 if needed)
    onnx_path = SERV_DIR / "din_int8.onnx"
    if not onnx_path.exists():
        onnx_path = SERV_DIR / "din_fp32.onnx"
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    STATE["ort_session"] = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    STATE["onnx_model_name"] = onnx_path.name

    print(f"[Serving Ready] Loaded Feature Store + Faiss + {onnx_path.name} in {(time.perf_counter()-t0)*1000:.1f} ms")
    yield
    STATE.clear()


app = FastAPI(title="Industrial Multi-Stage RecSys Service", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "num_users": len(STATE.get("user_store", {})),
        "num_items": len(STATE.get("item_store", {})),
        "ranking_engine": STATE.get("onnx_model_name", "unknown"),
    }


@app.get("/recommend/{user_id}")
def recommend(
    user_id: int,
    top_k: int = Query(default=10, ge=1, le=50),
    mmr_lambda: float = Query(default=0.70, ge=0.0, le=1.0),
):
    t_total = time.perf_counter()
    uid_str = str(user_id)
    if uid_str not in STATE["user_store"]:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found")

    uf = STATE["user_store"][uid_str]
    seen = STATE["seen_items"][uid_str]
    item_store = STATE["item_store"]
    dense_stats = STATE["meta"]["dense_stats"]

    # ---------------- Stage 1: Multi-Channel Recall (DSSM Faiss + Swing I2I) ----------------
    t1 = time.perf_counter()
    u_row = STATE["user_id_to_row"][user_id]
    u_emb = STATE["dssm_user_embs"][u_row : u_row + 1]  # (1, D)
    _, idxs = STATE["faiss_index"].search(u_emb, 250)
    item_ids_arr = STATE["dssm_item_ids"]
    dssm_cands = []
    for idx in idxs[0]:
        iid = int(item_ids_arr[idx])
        if iid not in seen:
            dssm_cands.append(iid)
            if len(dssm_cands) >= 100:
                break

    # Swing I2I channel
    swing_scores = defaultdict(float)
    swing_i2i = STATE["swing_i2i"]
    recent = [i for i in uf["hist_items"] if i > 0][-15:]
    for idx, iid in enumerate(reversed(recent)):
        w_t = 0.9 ** idx
        for cid, sim in swing_i2i.get(str(iid), []):
            if cid not in seen:
                swing_scores[cid] += w_t * sim
    swing_cands = [i for i, _ in sorted(swing_scores.items(), key=lambda x: x[1], reverse=True)[:100]]

    # RRF Fusion -> Top-120
    rrf = defaultdict(float)
    for rank, iid in enumerate(dssm_cands, start=1):
        rrf[iid] += 1.2 / (60 + rank)
    for rank, iid in enumerate(swing_cands, start=1):
        rrf[iid] += 1.0 / (60 + rank)
    fused_cands = [i for i, _ in sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:120]]
    recall_ms = (time.perf_counter() - t1) * 1000.0

    # ---------------- Stage 2: Pre-Ranking (120 -> 50) ----------------
    t2 = time.perf_counter()
    item_id_to_row = STATE["item_id_to_row"]
    g_dist = uf["genre_dist"]
    valid_cands = [c for c in fused_cands if c in item_id_to_row]
    c_rows = [item_id_to_row[c] for c in valid_cands]
    dots = STATE["dssm_item_embs"][c_rows] @ u_emb[0]
    affs = np.array([g_dist.get(str(item_store[str(c)]["primary_genre_id"]), 0.0) for c in valid_cands], dtype=np.float32)
    pre_scores = 0.80 * dots + 0.20 * affs
    top50_idx = np.argsort(-pre_scores)[:50]
    cands_50 = [valid_cands[i] for i in top50_idx]
    prerank_ms = (time.perf_counter() - t2) * 1000.0

    # ---------------- Stage 3: Fine-Ranking (ONNX INT8 DIN on 50 candidates) ----------------
    t3 = time.perf_counter()
    n = len(cands_50)
    u_act = (uf["user_activity_log"] - dense_stats["user_activity_log"]["mean"]) / dense_stats["user_activity_log"]["std"]
    u_rat = (uf["user_avg_rating"] - dense_stats["user_avg_rating"]["mean"]) / dense_stats["user_avg_rating"]["std"]

    ort_inputs = {
        "user_id": np.full((n,), user_id, dtype=np.int64),
        "item_id": np.array(cands_50, dtype=np.int64),
        "gender_id": np.full((n,), uf["gender_id"], dtype=np.int64),
        "age_id": np.full((n,), uf["age_id"], dtype=np.int64),
        "occupation_id": np.full((n,), uf["occupation_id"], dtype=np.int64),
        "zip_id": np.full((n,), uf["zip_id"], dtype=np.int64),
        "primary_genre_id": np.array([item_store[str(c)]["primary_genre_id"] for c in cands_50], dtype=np.int64),
        "decade_id": np.array([item_store[str(c)]["decade_id"] for c in cands_50], dtype=np.int64),
        "user_activity_log": np.full((n,), u_act, dtype=np.float32),
        "user_avg_rating": np.full((n,), u_rat, dtype=np.float32),
        "item_pop_log": np.array(
            [(item_store[str(c)]["item_pop_log"] - dense_stats["item_pop_log"]["mean"]) / dense_stats["item_pop_log"]["std"] for c in cands_50],
            dtype=np.float32,
        ),
        "item_avg_rating": np.array(
            [(item_store[str(c)]["item_avg_rating"] - dense_stats["item_avg_rating"]["mean"]) / dense_stats["item_avg_rating"]["std"] for c in cands_50],
            dtype=np.float32,
        ),
        "item_high_rating_rate": np.array(
            [(item_store[str(c)]["item_high_rating_rate"] - dense_stats["item_high_rating_rate"]["mean"]) / dense_stats["item_high_rating_rate"]["std"] for c in cands_50],
            dtype=np.float32,
        ),
        "user_genre_affinity": np.array(
            [
                (g_dist.get(str(item_store[str(c)]["primary_genre_id"]), 0.0) - dense_stats["user_genre_affinity"]["mean"])
                / dense_stats["user_genre_affinity"]["std"]
                for c in cands_50
            ],
            dtype=np.float32,
        ),
        "hist_items": np.tile(np.array(uf["hist_items"], dtype=np.int64), (n, 1)),
        "hist_genres": np.tile(np.array(uf["hist_genres"], dtype=np.int64), (n, 1)),
    }
    ctr_scores = STATE["ort_session"].run(None, ort_inputs)[0]
    score_map = {cid: float(sc) for cid, sc in zip(cands_50, ctr_scores)}
    finerank_ms = (time.perf_counter() - t3) * 1000.0

    # ---------------- Stage 4: Re-Ranking (MMR + Sliding Window) ----------------
    t4 = time.perf_counter()
    final_ids = mmr_rerank_online(cands_50, ctr_scores, top_k=top_k, lam=mmr_lambda)
    rerank_ms = (time.perf_counter() - t4) * 1000.0
    total_ms = (time.perf_counter() - t_total) * 1000.0

    items_out = [
        {
            "rank": r + 1,
            "item_id": cid,
            "title": item_store[str(cid)]["title"],
            "genres": item_store[str(cid)]["genres"],
            "pred_ctr": round(score_map[cid], 4),
        }
        for r, cid in enumerate(final_ids)
    ]

    return {
        "user_id": user_id,
        "recommendations": items_out,
        "latency_breakdown_ms": {
            "recall_ms": round(recall_ms, 3),
            "prerank_ms": round(prerank_ms, 3),
            "finerank_onnx_ms": round(finerank_ms, 3),
            "rerank_mmr_ms": round(rerank_ms, 3),
            "total_ms": round(total_ms, 3),
        },
    }
