"""
Step 3: Multi-Channel Retrieval (Swing + DSSM + MIND) with Faiss ANN Indexing
=============================================================================
Implements 3 complementary industrial retrieval channels strictly on TRAIN split:
1. Swing I2I Collaborative Filtering (recency-weighted aggregation over user's last 15 items).
2. DSSM Two-Tower Retrieval (torch_rechub.models.matching.DSSM) trained with:
   - In-Batch Negatives InfoNCE loss
   - LogQ Sampling Bias Correction (mitigating popularity bias in in-batch negatives)
   - Exported to Faiss IndexFlatIP for sub-ms ANN retrieval
3. MIND Multi-Interest Retrieval (torch_rechub.models.matching.MIND) with:
   - Capsule Dynamic Routing (K=4 interest vectors, dynamic_interest=True)
   - In-Batch InfoNCE loss + multi-vector Faiss retrieval
4. Multi-Channel Fusion & Full-Catalog Evaluation (filtering seen train items):
   - Recall@50, Recall@100, HitRate@50, Item Coverage@50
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import faiss
faiss.omp_set_num_threads(1)

from torch_rechub.basic.features import SequenceFeature, SparseFeature
from torch_rechub.models.matching import DSSM, MIND

SEED = 42
BATCH_SIZE = 1024
DSSM_EPOCHS = 5
MIND_EPOCHS = 5
TEMPERATURE = 0.07
EMBED_DIM = 32
TOWER_DIM = 64

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
ART_DIR = BASE_DIR / "artifacts" / "retrieval"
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
# Channel 1: Swing I2I Collaborative Filtering
# ---------------------------------------------------------------------------
def build_swing_i2i(user_train_items: dict, top_k_sim: int = 50, alpha: float = 1.0, max_u_per_item: int = 120):
    """Fast industrial Swing I2I computed strictly on train interactions."""
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    item_users = defaultdict(list)
    user_sets = {}
    for uid_str, items in user_train_items.items():
        uid = int(uid_str)
        # Keep unique items per user
        u_set = set(items)
        user_sets[uid] = u_set
        for iid in u_set:
            item_users[iid].append(uid)

    # Cap ultra-popular items' user lists to bound O(U^2) pair explosion (standard industrial trick)
    sampled_item_users = {}
    for iid, ulist in item_users.items():
        if len(ulist) > max_u_per_item:
            sampled_item_users[iid] = rng.choice(ulist, size=max_u_per_item, replace=False).tolist()
        else:
            sampled_item_users[iid] = ulist

    # Build user-pair weights from co-interacted items
    # For each item i, accumulate pair weights across co-users
    item_pair_scores = defaultdict(lambda: defaultdict(float))
    # Map user -> list of items (restricted to sampled appearances for speed)
    user_to_items_fast = defaultdict(list)
    for iid, ulist in sampled_item_users.items():
        for u in ulist:
            user_to_items_fast[u].append(iid)

    # Compute Swing score via user-pair overlap
    for iid, ulist in sampled_item_users.items():
        m = len(ulist)
        if m < 2:
            continue
        # Sample at most 40 users per item for pairwise overlap to run in ~10s on CPU
        if m > 40:
            ulist_sub = ulist[:40]
        else:
            ulist_sub = ulist
        ms = len(ulist_sub)
        for a in range(ms):
            u = ulist_sub[a]
            u_set = user_sets[u]
            u_items = user_to_items_fast[u]
            for b in range(a + 1, ms):
                v = ulist_sub[b]
                v_set = user_sets[v]
                overlap = len(u_set & v_set)
                w = 1.0 / (alpha + overlap)
                # Distribute weight to shared items
                common_items = u_set & v_set
                for j in common_items:
                    if j != iid:
                        item_pair_scores[iid][j] += w

    swing_i2i = {}
    for iid, sims in item_pair_scores.items():
        top_sims = sorted(sims.items(), key=lambda x: x[1], reverse=True)[:top_k_sim]
        swing_i2i[str(iid)] = [[int(j), round(float(s), 5)] for j, s in top_sims]

    print(f"    [Swing] Built I2I table for {len(swing_i2i):,} items in {time.time() - t0:.1f}s")
    return swing_i2i


def recall_swing_for_user(
    hist_items: list,
    seen_set: set,
    swing_i2i: dict,
    top_k: int = 100,
    recent_n: int = 15,
    decay: float = 0.9,
):
    """Recency-weighted Swing retrieval for a single user."""
    scores = defaultdict(float)
    recent = hist_items[-recent_n:]
    for idx, iid in enumerate(reversed(recent)):
        w_time = decay ** idx
        for cand_id, sim in swing_i2i.get(str(iid), []):
            if cand_id not in seen_set:
                scores[cand_id] += w_time * sim
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [i for i, _ in ranked]


# ---------------------------------------------------------------------------
# Dataset for Retrieval Models (DSSM & MIND) using strictly causal train positives
# ---------------------------------------------------------------------------
class MatchTrainDataset(Dataset):
    def __init__(self, user_train_items: dict, user_store: dict, item_store: dict, max_seq_len: int):
        self.samples = []
        for uid_str, items in user_train_items.items():
            uid = int(uid_str)
            uf = user_store[uid_str]
            n = len(items)
            # Use up to last 60 positive transitions per user for balanced, fast retrieval training
            start = max(1, n - 60)
            for idx in range(start, n):
                target_i = items[idx]
                hist = items[max(0, idx - max_seq_len) : idx]
                pad = max_seq_len - len(hist)
                hist_pad = [0] * pad + hist
                itf = item_store[str(target_i)]
                self.samples.append(
                    (
                        uid,
                        uf["gender_id"],
                        uf["age_id"],
                        uf["occupation_id"],
                        uf["zip_id"],
                        hist_pad,
                        target_i,
                        itf["primary_genre_id"],
                        itf["decade_id"],
                    )
                )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        uid, g, age, occ, z, hist, iid, pg, dec = self.samples[idx]
        return {
            "user_id": torch.tensor(uid, dtype=torch.long),
            "gender_id": torch.tensor(g, dtype=torch.long),
            "age_id": torch.tensor(age, dtype=torch.long),
            "occupation_id": torch.tensor(occ, dtype=torch.long),
            "zip_id": torch.tensor(z, dtype=torch.long),
            "hist_items": torch.tensor(hist, dtype=torch.long),
            "item_id": torch.tensor(iid, dtype=torch.long),
            "primary_genre_id": torch.tensor(pg, dtype=torch.long),
            "decade_id": torch.tensor(dec, dtype=torch.long),
        }


def compute_logq_table(user_train_items: dict, num_items: int) -> torch.Tensor:
    counts = np.ones(num_items, dtype=np.float32)  # Laplace smoothing
    for items in user_train_items.values():
        for i in items:
            counts[i] += 1.0
    probs = counts / counts.sum()
    return torch.tensor(np.log(probs), dtype=torch.float32)


# ---------------------------------------------------------------------------
# Channel 2: DSSM Two-Tower (In-Batch InfoNCE + LogQ Bias Correction)
# ---------------------------------------------------------------------------
def train_dssm(dataset: MatchTrainDataset, meta: dict, logq: torch.Tensor, device: torch.device):
    print("\n[Channel 2] Training DSSM Two-Tower (In-Batch InfoNCE + LogQ Correction)...")
    t0 = time.time()
    vs = meta["vocab_sizes"]

    user_features = [
        SparseFeature("user_id", vs["user_id"], embed_dim=EMBED_DIM),
        SparseFeature("gender_id", vs["gender_id"], embed_dim=EMBED_DIM),
        SparseFeature("age_id", vs["age_id"], embed_dim=EMBED_DIM),
        SparseFeature("occupation_id", vs["occupation_id"], embed_dim=EMBED_DIM),
        SparseFeature("zip_id", vs["zip_id"], embed_dim=EMBED_DIM),
        SequenceFeature("hist_items", vs["item_id"], embed_dim=EMBED_DIM, pooling="mean", padding_idx=0),
    ]
    item_features = [
        SparseFeature("item_id", vs["item_id"], embed_dim=EMBED_DIM),
        SparseFeature("primary_genre_id", vs["primary_genre_id"], embed_dim=EMBED_DIM),
        SparseFeature("decade_id", vs["decade_id"], embed_dim=EMBED_DIM),
    ]

    model = DSSM(
        user_features=user_features,
        item_features=item_features,
        user_params={"dims": [128, TOWER_DIM], "activation": "relu", "dropout": 0.1},
        item_params={"dims": [128, TOWER_DIM], "activation": "relu", "dropout": 0.1},
        temperature=TEMPERATURE,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-5)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=0)
    logq_dev = logq.to(device)

    model.mode = "in_batch"
    for epoch in range(1, DSSM_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for batch in loader:
            batch_dev = {k: v.to(device) for k, v in batch.items()}
            u_emb, i_emb = model(batch_dev)  # L2-normalized (B, D)
            logits = torch.matmul(u_emb, i_emb.T) / TEMPERATURE  # (B, B)

            # LogQ sampling bias correction (Google/YouTube SBC trick)
            item_ids = batch_dev["item_id"]
            batch_logq = logq_dev[item_ids].unsqueeze(0)  # (1, B)
            logits = logits - batch_logq

            # Mask false negatives (same item appearing elsewhere in batch)
            same_item = item_ids.unsqueeze(1) == item_ids.unsqueeze(0)
            eye = torch.eye(len(item_ids), dtype=torch.bool, device=device)
            logits = logits.masked_fill(same_item & (~eye), -1e9)

            labels = torch.arange(len(item_ids), device=device)
            loss = F.cross_entropy(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            steps += 1
        print(f"    DSSM Epoch {epoch}/{DSSM_EPOCHS} | In-Batch InfoNCE Loss: {total_loss / steps:.4f}")

    print(f"    [DSSM] Trained in {time.time() - t0:.1f}s")
    return model


@torch.no_grad()
def build_dssm_faiss_and_retrieve(
    model: DSSM,
    user_store: dict,
    item_store: dict,
    user_train_items: dict,
    device: torch.device,
    top_k: int = 100,
):
    model.eval()
    # 1) Encode all items
    item_ids = sorted(int(k) for k in item_store.keys())
    item_batch = {
        "item_id": torch.tensor(item_ids, dtype=torch.long, device=device),
        "primary_genre_id": torch.tensor([item_store[str(i)]["primary_genre_id"] for i in item_ids], dtype=torch.long, device=device),
        "decade_id": torch.tensor([item_store[str(i)]["decade_id"] for i in item_ids], dtype=torch.long, device=device),
    }
    model.mode = "item"
    item_embs = model(item_batch).cpu().numpy().astype(np.float32)

    index = faiss.IndexFlatIP(item_embs.shape[1])
    index.add(item_embs)
    faiss.write_index(index, str(ART_DIR / "dssm_items.index"))
    np.save(ART_DIR / "dssm_item_ids.npy", np.array(item_ids, dtype=np.int64))
    np.save(ART_DIR / "dssm_item_embs.npy", item_embs)

    # 2) Encode all users
    user_ids = sorted(int(k) for k in user_store.keys())
    user_embs_list = []
    model.mode = "user"
    for start in range(0, len(user_ids), 1024):
        chunk = user_ids[start : start + 1024]
        ub = {
            "user_id": torch.tensor(chunk, dtype=torch.long, device=device),
            "gender_id": torch.tensor([user_store[str(u)]["gender_id"] for u in chunk], dtype=torch.long, device=device),
            "age_id": torch.tensor([user_store[str(u)]["age_id"] for u in chunk], dtype=torch.long, device=device),
            "occupation_id": torch.tensor([user_store[str(u)]["occupation_id"] for u in chunk], dtype=torch.long, device=device),
            "zip_id": torch.tensor([user_store[str(u)]["zip_id"] for u in chunk], dtype=torch.long, device=device),
            "hist_items": torch.tensor([user_store[str(u)]["hist_items"] for u in chunk], dtype=torch.long, device=device),
        }
        user_embs_list.append(model(ub).cpu().numpy().astype(np.float32))
    user_embs = np.vstack(user_embs_list)
    np.save(ART_DIR / "dssm_user_embs.npy", user_embs)

    # 3) Batch Faiss ANN search (over-fetch to filter seen train items)
    t_search = time.time()
    search_k = top_k + 300
    _, idxs = index.search(user_embs, search_k)
    search_ms = (time.time() - t_search) * 1000.0 / len(user_ids)
    print(f"    [DSSM Faiss] Avg ANN query latency: {search_ms:.3f} ms/user (catalog={len(item_ids):,})")

    item_ids_arr = np.array(item_ids, dtype=np.int64)
    recs = {}
    for pos, uid in enumerate(user_ids):
        seen = set(user_train_items[str(uid)])
        cands = []
        for idx in idxs[pos]:
            iid = int(item_ids_arr[idx])
            if iid not in seen:
                cands.append(iid)
                if len(cands) >= top_k:
                    break
        recs[uid] = cands
    return recs


# ---------------------------------------------------------------------------
# Channel 3: MIND Multi-Interest Capsule Network (K=4, dynamic_interest=True)
# ---------------------------------------------------------------------------
def train_mind(dataset: MatchTrainDataset, meta: dict, logq: torch.Tensor, device: torch.device):
    print("\n[Channel 3] Training MIND Multi-Interest Network (K=4 Capsules, Dynamic Interest)...")
    t0 = time.time()
    vs = meta["vocab_sizes"]

    user_features = [
        SparseFeature("user_id", vs["user_id"], embed_dim=EMBED_DIM),
        SparseFeature("gender_id", vs["gender_id"], embed_dim=EMBED_DIM),
        SparseFeature("age_id", vs["age_id"], embed_dim=EMBED_DIM),
        SparseFeature("occupation_id", vs["occupation_id"], embed_dim=EMBED_DIM),
    ]
    history_features = [
        SequenceFeature("hist_items", vs["item_id"], embed_dim=EMBED_DIM, pooling="concat", shared_with="item_id", padding_idx=0)
    ]
    item_features = [SparseFeature("item_id", vs["item_id"], embed_dim=EMBED_DIM)]
    neg_item_feature = [SequenceFeature("neg_items", vs["item_id"], embed_dim=EMBED_DIM, pooling="concat", shared_with="item_id")]

    model = MIND(
        user_features=user_features,
        history_features=history_features,
        item_features=item_features,
        neg_item_feature=neg_item_feature,
        max_length=meta["max_seq_len"],
        temperature=TEMPERATURE,
        interest_num=4,
        dynamic_interest=True,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-5)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=0)
    logq_dev = logq.to(device)

    model.mode = "in_batch"
    for epoch in range(1, MIND_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for batch in loader:
            batch_dev = {k: v.to(device) for k, v in batch.items()}
            # MIND expects item_id shape (B,) and uses best_interest_emb vs pos_item_emb
            best_u_emb, pos_i_emb = model(batch_dev)
            best_u_emb = F.normalize(best_u_emb.squeeze(1), p=2, dim=-1)
            pos_i_emb = F.normalize(pos_i_emb.squeeze(1), p=2, dim=-1)

            logits = torch.matmul(best_u_emb, pos_i_emb.T) / TEMPERATURE
            item_ids = batch_dev["item_id"]
            logits = logits - logq_dev[item_ids].unsqueeze(0)

            same_item = item_ids.unsqueeze(1) == item_ids.unsqueeze(0)
            eye = torch.eye(len(item_ids), dtype=torch.bool, device=device)
            logits = logits.masked_fill(same_item & (~eye), -1e9)

            labels = torch.arange(len(item_ids), device=device)
            loss = F.cross_entropy(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            steps += 1
        print(f"    MIND Epoch {epoch}/{MIND_EPOCHS} | In-Batch InfoNCE Loss: {total_loss / steps:.4f}")

    print(f"    [MIND] Trained in {time.time() - t0:.1f}s")
    return model


@torch.no_grad()
def build_mind_faiss_and_retrieve(
    model: MIND,
    user_store: dict,
    item_store: dict,
    user_train_items: dict,
    device: torch.device,
    top_k: int = 100,
):
    model.eval()
    item_ids = sorted(int(k) for k in item_store.keys())
    model.mode = "item"
    item_embs = model({"item_id": torch.tensor(item_ids, dtype=torch.long, device=device)}).squeeze(1)
    item_embs = F.normalize(item_embs, p=2, dim=-1).cpu().numpy().astype(np.float32)

    index = faiss.IndexFlatIP(item_embs.shape[1])
    index.add(item_embs)
    faiss.write_index(index, str(ART_DIR / "mind_items.index"))
    np.save(ART_DIR / "mind_item_ids.npy", np.array(item_ids, dtype=np.int64))

    user_ids = sorted(int(k) for k in user_store.keys())
    item_ids_arr = np.array(item_ids, dtype=np.int64)
    recs = {}
    model.mode = "user"
    per_interest_k = top_k + 100

    t_search = time.time()
    for start in range(0, len(user_ids), 512):
        chunk = user_ids[start : start + 512]
        ub = {
            "user_id": torch.tensor(chunk, dtype=torch.long, device=device),
            "gender_id": torch.tensor([user_store[str(u)]["gender_id"] for u in chunk], dtype=torch.long, device=device),
            "age_id": torch.tensor([user_store[str(u)]["age_id"] for u in chunk], dtype=torch.long, device=device),
            "occupation_id": torch.tensor([user_store[str(u)]["occupation_id"] for u in chunk], dtype=torch.long, device=device),
            "hist_items": torch.tensor([user_store[str(u)]["hist_items"] for u in chunk], dtype=torch.long, device=device),
        }
        # (B, K, D)
        u_multi = model(ub)
        norms = torch.norm(u_multi, dim=-1, keepdim=True)
        active = (norms.squeeze(-1) > 1e-6).cpu().numpy()
        u_multi_norm = F.normalize(u_multi, p=2, dim=-1).cpu().numpy().astype(np.float32)

        B, K, D = u_multi_norm.shape
        scores_all, idxs_all = index.search(u_multi_norm.reshape(B * K, D), per_interest_k)
        scores_all = scores_all.reshape(B, K, per_interest_k)
        idxs_all = idxs_all.reshape(B, K, per_interest_k)

        for b_idx, uid in enumerate(chunk):
            seen = set(user_train_items[str(uid)])
            best_score = {}
            for k in range(K):
                if not active[b_idx, k]:
                    continue
                for s, i_idx in zip(scores_all[b_idx, k], idxs_all[b_idx, k]):
                    iid = int(item_ids_arr[i_idx])
                    if iid in seen:
                        continue
                    if iid not in best_score or s > best_score[iid]:
                        best_score[iid] = float(s)
            top_items = sorted(best_score.items(), key=lambda x: x[1], reverse=True)[:top_k]
            recs[uid] = [i for i, _ in top_items]

    search_ms = (time.time() - t_search) * 1000.0 / len(user_ids)
    print(f"    [MIND Faiss] Avg multi-interest ANN query latency: {search_ms:.3f} ms/user")
    return recs


# ---------------------------------------------------------------------------
# Multi-Channel Fusion (Reciprocal Rank Fusion) & Evaluation
# ---------------------------------------------------------------------------
def fuse_channels_rrf(channel_recs: dict, weights: dict, top_k: int = 200, rrf_k: int = 60):
    """Reciprocal Rank Fusion (RRF) across multiple retrieval channels."""
    user_ids = next(iter(channel_recs.values())).keys()
    fused = {}
    for uid in user_ids:
        scores = defaultdict(float)
        for name, recs in channel_recs.items():
            w = weights[name]
            for rank, iid in enumerate(recs.get(uid, []), start=1):
                scores[iid] += w / (rrf_k + rank)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        fused[uid] = [i for i, _ in ranked]
    return fused


def evaluate_retrieval(recs: dict, user_test_items: dict, total_catalog: int, ks=(50, 100)):
    metrics = {}
    for k in ks:
        recalls = []
        hits = []
        unique_items = set()
        for uid, cands in recs.items():
            gt = set(user_test_items[str(uid)])
            if not gt:
                continue
            topk = cands[:k]
            unique_items.update(topk)
            hit_cnt = len(gt.intersection(topk))
            recalls.append(hit_cnt / len(gt))
            hits.append(1.0 if hit_cnt > 0 else 0.0)
        metrics[f"Recall@{k}"] = round(float(np.mean(recalls)), 4)
        metrics[f"HitRate@{k}"] = round(float(np.mean(hits)), 4)
        metrics[f"Coverage@{k}"] = round(len(unique_items) / total_catalog, 4)
    return metrics


def main():
    set_seed(SEED)
    device = get_device()
    print(f"Using device: {device}")

    with open(DATA_DIR / "meta.json") as f:
        meta = json.load(f)
    with open(DATA_DIR / "user_splits.json") as f:
        splits = json.load(f)
    with open(DATA_DIR / "user_feature_store.json") as f:
        user_store = json.load(f)
    with open(DATA_DIR / "item_feature_store.json") as f:
        item_store = json.load(f)

    user_train_items = splits["user_train_items"]
    user_test_items = splits["user_test_items"]
    total_catalog = len(item_store)

    # 1) Swing I2I (reuse cached table if already built)
    swing_path = ART_DIR / "swing_i2i.json"
    if swing_path.exists():
        print("\n[Channel 1] Loading cached Swing I2I table...")
        with open(swing_path) as f:
            swing_i2i = json.load(f)
    else:
        print("\n[Channel 1] Building Swing I2I Collaborative Filtering...")
        swing_i2i = build_swing_i2i(user_train_items)
        with open(swing_path, "w") as f:
            json.dump(swing_i2i, f)

    swing_recs = {}
    for uid_str, hist in user_train_items.items():
        uid = int(uid_str)
        swing_recs[uid] = recall_swing_for_user(hist, set(hist), swing_i2i, top_k=100)

    # Shared training dataset for DSSM & MIND
    train_ds = MatchTrainDataset(user_train_items, user_store, item_store, meta["max_seq_len"])
    print(f"\nBuilt causal retrieval training set: {len(train_ds):,} transitions")
    logq = compute_logq_table(user_train_items, meta["vocab_sizes"]["item_id"])

    # 2) DSSM Two-Tower (reuse checkpoint if already trained)
    dssm_ckpt = ART_DIR / "dssm_model.pt"
    if dssm_ckpt.exists():
        print("\n[Channel 2] Loading cached DSSM checkpoint...")
        vs = meta["vocab_sizes"]
        dssm_model = DSSM(
            user_features=[
                SparseFeature("user_id", vs["user_id"], embed_dim=EMBED_DIM),
                SparseFeature("gender_id", vs["gender_id"], embed_dim=EMBED_DIM),
                SparseFeature("age_id", vs["age_id"], embed_dim=EMBED_DIM),
                SparseFeature("occupation_id", vs["occupation_id"], embed_dim=EMBED_DIM),
                SparseFeature("zip_id", vs["zip_id"], embed_dim=EMBED_DIM),
                SequenceFeature("hist_items", vs["item_id"], embed_dim=EMBED_DIM, pooling="mean", padding_idx=0),
            ],
            item_features=[
                SparseFeature("item_id", vs["item_id"], embed_dim=EMBED_DIM),
                SparseFeature("primary_genre_id", vs["primary_genre_id"], embed_dim=EMBED_DIM),
                SparseFeature("decade_id", vs["decade_id"], embed_dim=EMBED_DIM),
            ],
            user_params={"dims": [128, TOWER_DIM], "activation": "relu", "dropout": 0.1},
            item_params={"dims": [128, TOWER_DIM], "activation": "relu", "dropout": 0.1},
            temperature=TEMPERATURE,
        ).to(device)
        dssm_model.load_state_dict(torch.load(dssm_ckpt, map_location=device))
    else:
        dssm_model = train_dssm(train_ds, meta, logq, device)
        torch.save(dssm_model.state_dict(), dssm_ckpt)
    dssm_recs = build_dssm_faiss_and_retrieve(dssm_model, user_store, item_store, user_train_items, device, top_k=100)

    # 3) MIND Multi-Interest
    mind_model = train_mind(train_ds, meta, logq, device)
    torch.save(mind_model.state_dict(), ART_DIR / "mind_model.pt")
    mind_recs = build_mind_faiss_and_retrieve(mind_model, user_store, item_store, user_train_items, device, top_k=100)

    # 4) Multi-Channel RRF Fusion
    fused_recs = fuse_channels_rrf(
        {"swing": swing_recs, "dssm": dssm_recs, "mind": mind_recs},
        weights={"swing": 1.0, "dssm": 1.2, "mind": 1.2},
        top_k=200,
    )

    # Save top-200 fused candidates for downstream Pre-Ranking / Re-Ranking evaluation
    with open(ART_DIR / "fused_candidates_top200.json", "w") as f:
        json.dump({str(k): v for k, v in fused_recs.items()}, f)

    # Evaluate all channels & fusion
    results = {
        "Swing_I2I": evaluate_retrieval(swing_recs, user_test_items, total_catalog),
        "DSSM_TwoTower_LogQ": evaluate_retrieval(dssm_recs, user_test_items, total_catalog),
        "MIND_MultiInterest": evaluate_retrieval(mind_recs, user_test_items, total_catalog),
        "MultiChannel_RRF_Fusion": evaluate_retrieval(fused_recs, user_test_items, total_catalog),
    }

    (BASE_DIR / "results").mkdir(parents=True, exist_ok=True)
    with open(BASE_DIR / "results" / "retrieval_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(ART_DIR / "retrieval_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n================ RETRIEVAL ABLATION RESULTS (Test Future Split) ================")
    header = f"{'Channel':<26} | {'Recall@50':>9} | {'HitRate@50':>10} | {'Cov@50':>8} | {'Recall@100':>10} | {'HitRate@100':>11}"
    print(header)
    print("-" * len(header))
    for name, m in results.items():
        print(
            f"{name:<26} | {m['Recall@50']:>9.4f} | {m['HitRate@50']:>10.4f} | {m['Coverage@50']:>8.4f} | {m['Recall@100']:>10.4f} | {m['HitRate@100']:>11.4f}"
        )


if __name__ == "__main__":
    main()
