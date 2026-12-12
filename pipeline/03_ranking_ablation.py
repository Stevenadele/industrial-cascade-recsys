"""
Step 4: Pre-Ranking Evaluation & Fine-Ranking Multi-Model Ablation
===================================================================
1. Pre-Ranking (Lightweight Two-Tower + Statistical Filter):
   Compresses Top-200 fused recall candidates -> Top-50, measuring latency & hit retention.
2. Fine-Ranking Ablation on strict temporal split (2.38M train / 500k val / 500k test):
   - Baseline: DeepFM (FM + DNN with mean-pooled behavior sequence)
   - Upgrade 1: DCNv2 (Low-Rank Mixture CrossNet + Parallel DNN)
   - Upgrade 2: DIN (Deep Interest Network with Target Attention on hist_items & hist_genres)
   - Upgrade 3: PLE (Progressive Layered Extraction Multi-Task CTR + CVR joint optimization)
3. Industrial Evaluation Metrics:
   - Global AUC, Group AUC (GAUC, weighted by user impressions), LogLoss, NDCG@10.
"""

import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import log_loss, roc_auc_score

from torch_rechub.basic.features import DenseFeature, SequenceFeature, SparseFeature
from torch_rechub.models.multi_task import PLE
from torch_rechub.models.ranking import DCNv2, DIN, DeepFM

SEED = 42
EMBED_DIM = 16
BATCH_SIZE = 4096
EPOCHS = 3
LR = 2e-3

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
RET_DIR = BASE_DIR / "artifacts" / "retrieval"
ART_DIR = BASE_DIR / "artifacts" / "ranking"
ART_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Industrial Metrics: AUC, GAUC (Group AUC), LogLoss, NDCG@10
# ---------------------------------------------------------------------------
def compute_ranking_metrics(y_true: np.ndarray, y_pred: np.ndarray, user_ids: np.ndarray):
    y_pred_clip = np.clip(y_pred, 1e-6, 1.0 - 1e-6)
    auc = float(roc_auc_score(y_true, y_pred_clip))
    ll = float(log_loss(y_true, y_pred_clip))

    # Group by user for GAUC and NDCG@10
    order = np.argsort(user_ids, kind="mergesort")
    u_sorted = user_ids[order]
    y_sorted = y_true[order]
    p_sorted = y_pred_clip[order]

    _, start_idx, counts = np.unique(u_sorted, return_index=True, return_counts=True)

    gauc_num = 0.0
    gauc_den = 0.0
    ndcgs = []

    for s, c in zip(start_idx, counts):
        yt = y_sorted[s : s + c]
        yp = p_sorted[s : s + c]
        pos_cnt = yt.sum()
        if 0 < pos_cnt < c:
            u_auc = roc_auc_score(yt, yp)
            gauc_num += u_auc * c
            gauc_den += c

            # NDCG@10
            k = min(10, c)
            top_idx = np.argsort(-yp)[:k]
            rels = yt[top_idx]
            discounts = np.log2(np.arange(2, k + 2))
            dcg = float((rels / discounts).sum())
            ideal_k = min(int(pos_cnt), k)
            idcg = float((1.0 / np.log2(np.arange(2, ideal_k + 2))).sum())
            ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    gauc = float(gauc_num / gauc_den) if gauc_den > 0 else auc
    ndcg10 = float(np.mean(ndcgs)) if ndcgs else 0.0
    return {
        "AUC": round(float(auc), 4),
        "GAUC": round(float(gauc), 4),
        "LogLoss": round(float(ll), 4),
        "NDCG@10": round(float(ndcg10), 4),
    }


# ---------------------------------------------------------------------------
# Fast In-Memory Batch Iterator (zero DataLoader worker overhead on macOS!)
# ---------------------------------------------------------------------------
def iter_npz_batches(data_dict: dict, batch_size: int, shuffle: bool, device: torch.device):
    n = len(data_dict["click"])
    if shuffle:
        perm = np.random.permutation(n)
    else:
        perm = None

    keys = list(data_dict.keys())
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        idx = perm[start:end] if perm is not None else slice(start, end)
        batch = {}
        for k in keys:
            arr = data_dict[k][idx]
            if arr.dtype == np.float32:
                batch[k] = torch.from_numpy(arr).to(device)
            else:
                batch[k] = torch.from_numpy(arr).long().to(device)
        yield batch


# ---------------------------------------------------------------------------
# Pre-Ranking Stage Evaluation (Top-200 -> Top-50)
# ---------------------------------------------------------------------------
def evaluate_preranking():
    print("\n[Stage 4A] Evaluating Pre-Ranking Stage (Top-200 Fused Recall -> Top-50)...")
    with open(RET_DIR / "fused_candidates_top200.json") as f:
        fused_top200 = json.load(f)
    with open(DATA_DIR / "user_splits.json") as f:
        user_test_items = json.load(f)["user_test_items"]
    with open(DATA_DIR / "user_feature_store.json") as f:
        user_store = json.load(f)
    with open(DATA_DIR / "item_feature_store.json") as f:
        item_store = json.load(f)

    dssm_item_ids = np.load(RET_DIR / "dssm_item_ids.npy")
    dssm_item_embs = np.load(RET_DIR / "dssm_item_embs.npy")
    dssm_user_embs = np.load(RET_DIR / "dssm_user_embs.npy")

    item_id_to_row = {int(iid): idx for idx, iid in enumerate(dssm_item_ids)}
    user_ids_sorted = sorted(int(k) for k in user_store.keys())
    user_id_to_row = {uid: idx for idx, uid in enumerate(user_ids_sorted)}

    t0 = time.time()
    prerank_top50 = {}
    recalls_200, recalls_50, hits_50 = [], [], []

    for uid_str, cands in fused_top200.items():
        uid = int(uid_str)
        u_row = user_id_to_row[uid]
        u_emb = dssm_user_embs[u_row]
        g_dist = user_store[uid_str]["genre_dist"]

        valid_cands = [c for c in cands if c in item_id_to_row]
        c_rows = [item_id_to_row[c] for c in valid_cands]
        # Lightweight vectorized two-tower dot product + genre affinity
        dots = dssm_item_embs[c_rows] @ u_emb
        affs = np.array([g_dist.get(str(item_store[str(c)]["primary_genre_id"]), 0.0) for c in valid_cands], dtype=np.float32)
        scores = 0.80 * dots + 0.20 * affs

        top_idx = np.argsort(-scores)[:50]
        top50 = [valid_cands[i] for i in top_idx]
        prerank_top50[uid_str] = top50

        gt = set(user_test_items[uid_str])
        if gt:
            r200 = len(gt.intersection(valid_cands)) / len(gt)
            r50 = len(gt.intersection(top50)) / len(gt)
            recalls_200.append(r200)
            recalls_50.append(r50)
            hits_50.append(1.0 if len(gt.intersection(top50)) > 0 else 0.0)

    avg_ms = (time.time() - t0) * 1000.0 / len(fused_top200)
    r200_m = float(np.mean(recalls_200))
    r50_m = float(np.mean(recalls_50))
    h50_m = float(np.mean(hits_50))
    retention = r50_m / r200_m if r200_m > 0 else 0.0

    with open(ART_DIR / "prerank_candidates_top50.json", "w") as f:
        json.dump(prerank_top50, f)

    stats = {
        "Recall@200_Input": round(r200_m, 4),
        "PreRank_Recall@50": round(r50_m, 4),
        "PreRank_HitRate@50": round(h50_m, 4),
        "Top200_to_Top50_Retention": round(retention, 4),
        "Avg_Latency_ms": round(avg_ms, 3),
    }
    print(f"    Pre-Ranking (200->50): Recall@50={stats['PreRank_Recall@50']:.4f}, HitRate@50={stats['PreRank_HitRate@50']:.4f}, Latency={stats['Avg_Latency_ms']:.3f} ms/user")
    return stats


# ---------------------------------------------------------------------------
# Feature Builders
# ---------------------------------------------------------------------------
def build_common_features(vs: dict, dense_cols: list):
    sparse_feats = [
        SparseFeature("user_id", vs["user_id"], embed_dim=EMBED_DIM),
        SparseFeature("item_id", vs["item_id"], embed_dim=EMBED_DIM),
        SparseFeature("gender_id", vs["gender_id"], embed_dim=EMBED_DIM),
        SparseFeature("age_id", vs["age_id"], embed_dim=EMBED_DIM),
        SparseFeature("occupation_id", vs["occupation_id"], embed_dim=EMBED_DIM),
        SparseFeature("zip_id", vs["zip_id"], embed_dim=EMBED_DIM),
        SparseFeature("primary_genre_id", vs["primary_genre_id"], embed_dim=EMBED_DIM),
        SparseFeature("decade_id", vs["decade_id"], embed_dim=EMBED_DIM),
    ]
    seq_feats = [
        SequenceFeature("hist_items", vs["item_id"], embed_dim=EMBED_DIM, pooling="mean", shared_with="item_id", padding_idx=0),
        SequenceFeature("hist_genres", vs["primary_genre_id"], embed_dim=EMBED_DIM, pooling="mean", shared_with="primary_genre_id", padding_idx=0),
    ]
    dense_feats = [DenseFeature(c) for c in dense_cols]
    return sparse_feats, seq_feats, dense_feats


def build_din_features(vs: dict, dense_cols: list):
    context_feats = [
        SparseFeature("user_id", vs["user_id"], embed_dim=EMBED_DIM),
        SparseFeature("gender_id", vs["gender_id"], embed_dim=EMBED_DIM),
        SparseFeature("age_id", vs["age_id"], embed_dim=EMBED_DIM),
        SparseFeature("occupation_id", vs["occupation_id"], embed_dim=EMBED_DIM),
        SparseFeature("zip_id", vs["zip_id"], embed_dim=EMBED_DIM),
        SparseFeature("decade_id", vs["decade_id"], embed_dim=EMBED_DIM),
    ] + [DenseFeature(c) for c in dense_cols]

    target_feats = [
        SparseFeature("item_id", vs["item_id"], embed_dim=EMBED_DIM),
        SparseFeature("primary_genre_id", vs["primary_genre_id"], embed_dim=EMBED_DIM),
    ]
    history_feats = [
        SequenceFeature("hist_items", vs["item_id"], embed_dim=EMBED_DIM, pooling="concat", shared_with="item_id", padding_idx=0),
        SequenceFeature("hist_genres", vs["primary_genre_id"], embed_dim=EMBED_DIM, pooling="concat", shared_with="primary_genre_id", padding_idx=0),
    ]
    return context_feats, history_feats, target_feats


# ---------------------------------------------------------------------------
# Generic Trainer for Single-Task CTR Models (DeepFM, DCNv2, DIN)
# ---------------------------------------------------------------------------
def train_and_eval_ctr(name: str, model: nn.Module, train_data: dict, val_data: dict, test_data: dict, device: torch.device):
    print(f"\n[Fine-Ranking] Training {name}...")
    t0 = time.time()
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    criterion = nn.BCELoss()

    best_val_auc = -1.0
    ckpt_path = ART_DIR / f"{name.lower()}_best.pt"

    if ckpt_path.exists():
        print(f"    [Cache] Loading existing checkpoint {ckpt_path.name} and evaluating on test...")
    else:
        for epoch in range(1, EPOCHS + 1):
            model.train()
            total_loss = 0.0
            steps = 0
            for batch in iter_npz_batches(train_data, BATCH_SIZE, shuffle=True, device=device):
                y = batch["click"]
                pred = model(batch)
                loss = criterion(pred, y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                steps += 1

            # Quick validation AUC
            model.eval()
            val_preds = []
            with torch.no_grad():
                for batch in iter_npz_batches(val_data, BATCH_SIZE * 2, shuffle=False, device=device):
                    val_preds.append(model(batch).cpu().numpy())
            val_preds = np.concatenate(val_preds)
            val_auc = float(roc_auc_score(val_data["click"], val_preds))
            print(f"    {name} Epoch {epoch}/{EPOCHS} | Train Loss: {total_loss / steps:.4f} | Val AUC: {val_auc:.4f}")
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                torch.save(model.state_dict(), ckpt_path)

    # Evaluate best checkpoint on Test split
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    test_preds = []
    with torch.no_grad():
        for batch in iter_npz_batches(test_data, BATCH_SIZE * 2, shuffle=False, device=device):
            test_preds.append(model(batch).cpu().numpy())
    test_preds = np.concatenate(test_preds)
    metrics = compute_ranking_metrics(test_data["click"], test_preds, test_data["user_id"])
    metrics["Train_Time_s"] = round(time.time() - t0, 1)
    print(f"    >>> {name} Test Metrics: {metrics}")
    return metrics


# ---------------------------------------------------------------------------
# Trainer for Multi-Task Model (PLE: Joint CTR + CVR Optimization)
# ---------------------------------------------------------------------------
def train_and_eval_ple(model: nn.Module, train_data: dict, val_data: dict, test_data: dict, device: torch.device):
    name = "PLE_MultiTask"
    print(f"\n[Fine-Ranking Multi-Task] Training {name} (Joint CTR + High-Rating CVR)...")
    t0 = time.time()
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    criterion = nn.BCELoss()

    best_score = -1.0
    ckpt_path = ART_DIR / "ple_best.pt"

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for batch in iter_npz_batches(train_data, BATCH_SIZE, shuffle=True, device=device):
            y_ctr = batch["click"]
            y_cvr = batch["cvr"]
            preds = model(batch)  # (B, 2)
            loss_ctr = criterion(preds[:, 0], y_ctr)
            loss_cvr = criterion(preds[:, 1], y_cvr)
            loss = loss_ctr + loss_cvr
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            steps += 1

        model.eval()
        val_ctr_p, val_cvr_p = [], []
        with torch.no_grad():
            for batch in iter_npz_batches(val_data, BATCH_SIZE * 2, shuffle=False, device=device):
                p = model(batch).cpu().numpy()
                val_ctr_p.append(p[:, 0])
                val_cvr_p.append(p[:, 1])
        val_ctr_p = np.concatenate(val_ctr_p)
        val_cvr_p = np.concatenate(val_cvr_p)
        v_ctr_auc = float(roc_auc_score(val_data["click"], val_ctr_p))
        v_cvr_auc = float(roc_auc_score(val_data["cvr"], val_cvr_p))
        print(
            f"    {name} Epoch {epoch}/{EPOCHS} | Train Loss: {total_loss / steps:.4f} | Val CTR AUC: {v_ctr_auc:.4f} | Val CVR AUC: {v_cvr_auc:.4f}"
        )
        if (v_ctr_auc + v_cvr_auc) > best_score:
            best_score = v_ctr_auc + v_cvr_auc
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    test_ctr_p, test_cvr_p = [], []
    with torch.no_grad():
        for batch in iter_npz_batches(test_data, BATCH_SIZE * 2, shuffle=False, device=device):
            p = model(batch).cpu().numpy()
            test_ctr_p.append(p[:, 0])
            test_cvr_p.append(p[:, 1])
    test_ctr_p = np.concatenate(test_ctr_p)
    test_cvr_p = np.concatenate(test_cvr_p)

    ctr_metrics = compute_ranking_metrics(test_data["click"], test_ctr_p, test_data["user_id"])
    cvr_metrics = compute_ranking_metrics(test_data["cvr"], test_cvr_p, test_data["user_id"])
    ctr_metrics["CVR_AUC"] = cvr_metrics["AUC"]
    ctr_metrics["CVR_GAUC"] = cvr_metrics["GAUC"]
    ctr_metrics["Train_Time_s"] = round(time.time() - t0, 1)
    print(f"    >>> {name} Test Metrics: {ctr_metrics}")
    return ctr_metrics


def main():
    set_seed(SEED)
    device = get_device()
    print(f"Using device: {device}")

    with open(DATA_DIR / "meta.json") as f:
        meta = json.load(f)
    vs = meta["vocab_sizes"]
    dense_cols = meta["dense_cols"]

    # Stage 4A: Pre-Ranking Evaluation
    prerank_stats = evaluate_preranking()

    # Load ranking datasets into RAM
    print("\nLoading train/val/test ranking datasets...")
    train_data = dict(np.load(DATA_DIR / "train_rank.npz"))
    val_data = dict(np.load(DATA_DIR / "val_rank.npz"))
    test_data = dict(np.load(DATA_DIR / "test_rank.npz"))

    results = {"PreRanking_200_to_50": prerank_stats, "FineRanking": {}}

    # Model 1: DeepFM (Baseline)
    sp, sq, dn = build_common_features(vs, dense_cols)
    deepfm = DeepFM(
        deep_features=sp + sq + dn,
        fm_features=sp + sq,
        mlp_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "relu"},
    )
    results["FineRanking"]["DeepFM_Baseline"] = train_and_eval_ctr("DeepFM", deepfm, train_data, val_data, test_data, device)

    # Model 2: DCNv2 (Low-Rank Mixture CrossNet + Parallel DNN)
    sp, sq, dn = build_common_features(vs, dense_cols)
    dcnv2 = DCNv2(
        features=sp + sq + dn,
        n_cross_layers=3,
        mlp_params={"dims": [256, 128, 64], "dropout": 0.2, "activation": "relu"},
        model_structure="parallel",
        use_low_rank_mixture=True,
        low_rank=32,
        num_experts=4,
    )
    results["FineRanking"]["DCNv2_LowRankMix"] = train_and_eval_ctr("DCNv2", dcnv2, train_data, val_data, test_data, device)

    # Model 3: DIN (Deep Interest Network - Target Attention on hist_items & hist_genres)
    ctx_f, hist_f, tgt_f = build_din_features(vs, dense_cols)
    din = DIN(
        features=ctx_f,
        history_features=hist_f,
        target_features=tgt_f,
        mlp_params={"dims": [256, 128, 64], "dropout": 0.2},
        attention_mlp_params={"dims": [64, 32], "activation": "prelu", "use_softmax": True},
    )
    results["FineRanking"]["DIN_TargetAttention"] = train_and_eval_ctr("DIN", din, train_data, val_data, test_data, device)

    # Model 4: PLE (Multi-Task CTR + CVR)
    sp, sq, dn = build_common_features(vs, dense_cols)
    ple = PLE(
        features=sp + sq + dn,
        task_types=["classification", "classification"],
        n_level=2,
        n_expert_specific=2,
        n_expert_shared=2,
        expert_params={"dims": [128, 64], "dropout": 0.2, "activation": "relu"},
        tower_params_list=[
            {"dims": [64, 32], "dropout": 0.1, "activation": "relu"},
            {"dims": [64, 32], "dropout": 0.1, "activation": "relu"},
        ],
    )
    results["FineRanking"]["PLE_MultiTask_CTR_CVR"] = train_and_eval_ple(ple, train_data, val_data, test_data, device)

    (BASE_DIR / "results").mkdir(parents=True, exist_ok=True)
    with open(BASE_DIR / "results" / "ranking_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(ART_DIR / "ranking_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n================ FINE-RANKING ABLATION RESULTS (Test 500k Future Rows) ================")
    header = f"{'Model':<24} | {'AUC':>7} | {'GAUC':>7} | {'LogLoss':>8} | {'NDCG@10':>8} | {'CVR_AUC':>8}"
    print(header)
    print("-" * len(header))
    for name, m in results["FineRanking"].items():
        cvr_s = f"{m['CVR_AUC']:.4f}" if "CVR_AUC" in m else "   -    "
        print(f"{name:<24} | {m['AUC']:>7.4f} | {m['GAUC']:>7.4f} | {m['LogLoss']:>8.4f} | {m['NDCG@10']:>8.4f} | {cvr_s:>8}")


if __name__ == "__main__":
    main()
