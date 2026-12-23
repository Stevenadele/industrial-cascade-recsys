"""
Step 5: Re-Ranking Layer — MMR (Maximal Marginal Relevance) & Sliding Window Scattering
=======================================================================================
Takes the Top-50 Pre-Ranking candidates per user, scores them with the trained DIN
Fine-Ranking model, and compares:
1. Greedy Fine-Rank Top-10 (relevance only, baseline)
2. MMR (lambda=0.75) using item embedding cosine similarity + genre Jaccard similarity
3. MMR (lambda=0.55) + Sliding Window rule (no >2 items of the same primary genre in any window of 3)

Metrics Evaluated on 1,000 sampled test users (strictly future ground truth):
- HitRate@10, NDCG@10 (relevance preservation)
- ILD@10 (Intra-List Diversity: avg pairwise 1 - Jaccard(genres))
- Unique_Genres@10 (category coverage per user list)
- Max_Consecutive_Same_Genre (exposure monotony check)
"""

import json
import os
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

from torch_rechub.basic.features import DenseFeature, SequenceFeature, SparseFeature
from torch_rechub.models.ranking import DIN

EMBED_DIM = 16
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
RET_DIR = BASE_DIR / "artifacts" / "retrieval"
RANK_DIR = BASE_DIR / "artifacts" / "ranking"
ART_DIR = BASE_DIR / "artifacts" / "reranking"
ART_DIR.mkdir(parents=True, exist_ok=True)


def build_din_model(meta: dict) -> DIN:
    vs = meta["vocab_sizes"]
    dense_cols = meta["dense_cols"]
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
    return DIN(
        features=context_feats,
        history_features=history_feats,
        target_features=target_feats,
        mlp_params={"dims": [256, 128, 64], "dropout": 0.2},
        attention_mlp_params={"dims": [64, 32], "activation": "prelu", "use_softmax": True},
    )


def genre_jaccard(g1: set, g2: set) -> float:
    if not g1 and not g2:
        return 0.0
    return len(g1 & g2) / len(g1 | g2)


def mmr_rerank(
    cand_ids: list,
    scores: np.ndarray,
    item_store: dict,
    item_embs_map: dict,
    top_k: int = 10,
    lam: float = 0.7,
    enforce_window: bool = False,
):
    """
    MMR score: lambda * norm_rel(i) - (1 - lambda) * max_{j in S} sim(i, j)
    where sim(i, j) = 0.5 * genre_jaccard(i, j) + 0.5 * max(0, cos_sim(emb_i, emb_j))
    """
    n = len(cand_ids)
    if n <= top_k:
        return cand_ids

    # Min-max normalize relevance scores into [0, 1]
    s_min, s_max = float(scores.min()), float(scores.max())
    rel = (scores - s_min) / (s_max - s_min + 1e-8)

    genre_sets = [set(item_store[str(i)]["genre_ids"]) for i in cand_ids]
    primary_genres = [item_store[str(i)]["primary_genre_id"] for i in cand_ids]
    embs = np.stack([item_embs_map[i] for i in cand_ids], axis=0)  # L2-normalized (N, D)
    cos_mat = np.clip(embs @ embs.T, 0.0, 1.0)

    selected = []
    remaining = list(range(n))

    for _ in range(top_k):
        best_idx = None
        best_val = -1e9
        recent_genres = [primary_genres[j] for j in selected[-2:]]

        for idx in remaining:
            # Optional sliding-window hard rule: avoid 3 consecutive items of the same primary genre
            if enforce_window and len(recent_genres) == 2 and recent_genres[0] == recent_genres[1] == primary_genres[idx]:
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

        # Fallback if window rule filtered all remaining
        if best_idx is None:
            best_idx = max(remaining, key=lambda idx: float(rel[idx]))

        selected.append(best_idx)
        remaining.remove(best_idx)

    return [cand_ids[i] for i in selected]


def eval_list_metrics(recs_by_user: dict, user_test_items: dict, item_store: dict, k: int = 10):
    hits, ndcgs, ilds, uniq_genres, max_runs = [], [], [], [], []
    for uid_str, ranked in recs_by_user.items():
        topk = ranked[:k]
        gt = set(user_test_items[uid_str])
        if gt:
            rels = [1.0 if iid in gt else 0.0 for iid in topk]
            hits.append(1.0 if sum(rels) > 0 else 0.0)
            dcg = sum(r / np.log2(idx + 2) for idx, r in enumerate(rels))
            ideal_k = min(len(gt), k)
            idcg = sum(1.0 / np.log2(idx + 2) for idx in range(ideal_k))
            ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

        # Intra-List Diversity (1 - Jaccard over all pairs)
        gsets = [set(item_store[str(i)]["genre_ids"]) for i in topk]
        pair_divs = []
        for a in range(len(gsets)):
            for b in range(a + 1, len(gsets)):
                pair_divs.append(1.0 - genre_jaccard(gsets[a], gsets[b]))
        ilds.append(float(np.mean(pair_divs)) if pair_divs else 0.0)

        pgs = [item_store[str(i)]["primary_genre_id"] for i in topk]
        uniq_genres.append(len(set(pgs)))

        # Max consecutive same primary genre
        max_run, cur_run = 1, 1
        for idx in range(1, len(pgs)):
            if pgs[idx] == pgs[idx - 1]:
                cur_run += 1
                max_run = max(max_run, cur_run)
            else:
                cur_run = 1
        max_runs.append(max_run)

    return {
        "HitRate@10": round(float(np.mean(hits)), 4),
        "NDCG@10": round(float(np.mean(ndcgs)), 4),
        "ILD@10": round(float(np.mean(ilds)), 4),
        "Unique_Genres@10": round(float(np.mean(uniq_genres)), 2),
        "Max_Consec_SameGenre": round(float(np.mean(max_runs)), 2),
    }


def main():
    t0 = time.time()
    with open(DATA_DIR / "meta.json") as f:
        meta = json.load(f)
    with open(DATA_DIR / "user_feature_store.json") as f:
        user_store = json.load(f)
    with open(DATA_DIR / "item_feature_store.json") as f:
        item_store = json.load(f)
    with open(DATA_DIR / "user_splits.json") as f:
        user_test_items = json.load(f)["user_test_items"]
    with open(RANK_DIR / "prerank_candidates_top50.json") as f:
        prerank_top50 = json.load(f)

    dssm_item_ids = np.load(RET_DIR / "dssm_item_ids.npy")
    dssm_item_embs = np.load(RET_DIR / "dssm_item_embs.npy")
    item_embs_map = {int(iid): dssm_item_embs[idx] for idx, iid in enumerate(dssm_item_ids)}

    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    din = build_din_model(meta).to(device)
    din.load_state_dict(torch.load(RANK_DIR / "din_best.pt", map_location=device))
    din.eval()

    dense_stats = meta["dense_stats"]
    user_ids = sorted(prerank_top50.keys(), key=lambda x: int(x))[:1000]  # 1,000 test users for fast full evaluation

    greedy_recs, mmr75_recs, mmr55_win_recs = {}, {}, {}

    with torch.no_grad():
        for uid_str in user_ids:
            uid = int(uid_str)
            cands = prerank_top50[uid_str]
            n = len(cands)
            uf = user_store[uid_str]
            g_dist = uf["genre_dist"]

            # Assemble batch of 50 candidates for DIN scoring
            u_act = (uf["user_activity_log"] - dense_stats["user_activity_log"]["mean"]) / dense_stats["user_activity_log"]["std"]
            u_rat = (uf["user_avg_rating"] - dense_stats["user_avg_rating"]["mean"]) / dense_stats["user_avg_rating"]["std"]

            i_pops = [
                (item_store[str(c)]["item_pop_log"] - dense_stats["item_pop_log"]["mean"]) / dense_stats["item_pop_log"]["std"]
                for c in cands
            ]
            i_rats = [
                (item_store[str(c)]["item_avg_rating"] - dense_stats["item_avg_rating"]["mean"]) / dense_stats["item_avg_rating"]["std"]
                for c in cands
            ]
            i_hrs = [
                (item_store[str(c)]["item_high_rating_rate"] - dense_stats["item_high_rating_rate"]["mean"]) / dense_stats["item_high_rating_rate"]["std"]
                for c in cands
            ]
            ug_affs = [
                (g_dist.get(str(item_store[str(c)]["primary_genre_id"]), 0.0) - dense_stats["user_genre_affinity"]["mean"])
                / dense_stats["user_genre_affinity"]["std"]
                for c in cands
            ]

            batch = {
                "user_id": torch.full((n,), uid, dtype=torch.long, device=device),
                "item_id": torch.tensor(cands, dtype=torch.long, device=device),
                "gender_id": torch.full((n,), uf["gender_id"], dtype=torch.long, device=device),
                "age_id": torch.full((n,), uf["age_id"], dtype=torch.long, device=device),
                "occupation_id": torch.full((n,), uf["occupation_id"], dtype=torch.long, device=device),
                "zip_id": torch.full((n,), uf["zip_id"], dtype=torch.long, device=device),
                "primary_genre_id": torch.tensor([item_store[str(c)]["primary_genre_id"] for c in cands], dtype=torch.long, device=device),
                "decade_id": torch.tensor([item_store[str(c)]["decade_id"] for c in cands], dtype=torch.long, device=device),
                "user_activity_log": torch.full((n,), u_act, dtype=torch.float32, device=device),
                "user_avg_rating": torch.full((n,), u_rat, dtype=torch.float32, device=device),
                "item_pop_log": torch.tensor(i_pops, dtype=torch.float32, device=device),
                "item_avg_rating": torch.tensor(i_rats, dtype=torch.float32, device=device),
                "item_high_rating_rate": torch.tensor(i_hrs, dtype=torch.float32, device=device),
                "user_genre_affinity": torch.tensor(ug_affs, dtype=torch.float32, device=device),
                "hist_items": torch.tensor([uf["hist_items"]] * n, dtype=torch.long, device=device),
                "hist_genres": torch.tensor([uf["hist_genres"]] * n, dtype=torch.long, device=device),
            }
            scores = din(batch).cpu().numpy()

            # 1) Greedy Top-10
            order = np.argsort(-scores)
            greedy_recs[uid_str] = [cands[i] for i in order[:10]]
            # 2) MMR lambda=0.75
            mmr75_recs[uid_str] = mmr_rerank(cands, scores, item_store, item_embs_map, top_k=10, lam=0.75, enforce_window=False)
            # 3) MMR lambda=0.55 + Sliding Window Scattering
            mmr55_win_recs[uid_str] = mmr_rerank(cands, scores, item_store, item_embs_map, top_k=10, lam=0.55, enforce_window=True)

    results = {
        "Greedy_DIN_Top10": eval_list_metrics(greedy_recs, user_test_items, item_store),
        "MMR_Lambda_0.75": eval_list_metrics(mmr75_recs, user_test_items, item_store),
        "MMR_0.55_Plus_Window": eval_list_metrics(mmr55_win_recs, user_test_items, item_store),
    }

    (BASE_DIR / "results").mkdir(parents=True, exist_ok=True)
    with open(BASE_DIR / "results" / "reranking_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(ART_DIR / "reranking_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n================ RE-RANKING DIVERSITY ABLATION (1,000 Test Users, {time.time()-t0:.1f}s) ================")
    header = f"{'Strategy':<24} | {'HitRate@10':>10} | {'NDCG@10':>8} | {'ILD@10':>8} | {'UniqGenres':>10} | {'MaxSameRun':>10}"
    print(header)
    print("-" * len(header))
    for name, m in results.items():
        print(
            f"{name:<24} | {m['HitRate@10']:>10.4f} | {m['NDCG@10']:>8.4f} | {m['ILD@10']:>8.4f} | {m['Unique_Genres@10']:>10.2f} | {m['Max_Consec_SameGenre']:>10.2f}"
        )


if __name__ == "__main__":
    main()
