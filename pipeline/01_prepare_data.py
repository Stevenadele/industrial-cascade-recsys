"""
Step 2: Industrial-Grade Leak-Free Data Preparation & Feature Engineering
=========================================================================
Dataset: MovieLens-1M (1,000,209 interactions, 6,040 users, 3,706 items)
Key Industrial Practices Implemented:
1. Unified 1-indexed ID vocabulary (0 reserved for padding/OOV) shared across all stages.
2. Strict per-user temporal split (80% train / 10% val / 10% test) to prevent future leakage.
3. Strictly causal behavior sequence construction (hist_items, hist_genres of length 30).
4. Leak-free statistical features computed ONLY on train split (user activity, item popularity,
   average ratings, and user-genre affinity cross feature).
5. Mixed negative sampling (50% popularity-weighted hard negatives + 50% uniform negatives)
   to mitigate selection bias.
6. Dual-target labels: `click` (interaction) and `cvr` (high-satisfaction conversion: rating >= 4).
"""

import json
import os
import re
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
MAX_SEQ_LEN = 30
TRAIN_NEG_RATIO = 2   # 1 pos : 2 neg for fast, high-signal ranking training on Mac
EVAL_NEG_RATIO = 4    # 1 pos : 4 neg for val/test ranking evaluation (AUC + GAUC)
ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw" / "ml-1m"
OUT_DIR = BASE_DIR / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def ensure_movielens_1m():
    """Download and extract MovieLens-1M automatically if not already present."""
    if (RAW_DIR / "ratings.dat").exists():
        return
    raw_root = RAW_DIR.parent
    raw_root.mkdir(parents=True, exist_ok=True)
    zip_path = raw_root / "ml-1m.zip"
    print(f"[0/6] Downloading MovieLens-1M from {ML1M_URL} ...")
    urllib.request.urlretrieve(ML1M_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_root)
    print(f"    Extracted to {RAW_DIR}")


def parse_year(title: str) -> int:
    match = re.search(r"\((\d{4})\)\s*$", title)
    if match:
        return (int(match.group(1)) // 10) * 10
    return 1990


def build_vocab(values) -> dict:
    """1-indexed vocabulary mapping; 0 is reserved for padding/unknown."""
    uniq = sorted(set(values))
    return {v: idx + 1 for idx, v in enumerate(uniq)}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    ensure_movielens_1m()

    print("[1/6] Loading raw MovieLens-1M files...")
    users = pd.read_csv(
        RAW_DIR / "users.dat",
        sep="::",
        engine="python",
        names=["raw_user_id", "gender", "age", "occupation", "zip_code"],
        encoding="latin-1",
    )
    movies = pd.read_csv(
        RAW_DIR / "movies.dat",
        sep="::",
        engine="python",
        names=["raw_item_id", "title", "genres"],
        encoding="latin-1",
    )
    ratings = pd.read_csv(
        RAW_DIR / "ratings.dat",
        sep="::",
        engine="python",
        names=["raw_user_id", "raw_item_id", "rating", "timestamp"],
        encoding="latin-1",
    )
    print(f"    Loaded {len(ratings):,} interactions, {len(users):,} users, {len(movies):,} movies.")

    print("[2/6] Building unified 1-indexed vocabularies...")
    users["zip_prefix"] = users["zip_code"].astype(str).str[:3]
    movies["genre_list"] = movies["genres"].str.split("|")
    movies["primary_genre"] = movies["genre_list"].apply(lambda x: x[0])
    movies["release_decade"] = movies["title"].apply(parse_year)

    user2idx = build_vocab(users["raw_user_id"].tolist())
    item2idx = build_vocab(movies["raw_item_id"].tolist())
    gender2idx = build_vocab(users["gender"].tolist())
    age2idx = build_vocab(users["age"].tolist())
    occ2idx = build_vocab(users["occupation"].tolist())
    zip2idx = build_vocab(users["zip_prefix"].tolist())

    all_genres = sorted({g for gl in movies["genre_list"] for g in gl})
    genre2idx = {g: i + 1 for i, g in enumerate(all_genres)}
    decade2idx = build_vocab(movies["release_decade"].tolist())

    users["user_id"] = users["raw_user_id"].map(user2idx)
    users["gender_id"] = users["gender"].map(gender2idx)
    users["age_id"] = users["age"].map(age2idx)
    users["occupation_id"] = users["occupation"].map(occ2idx)
    users["zip_id"] = users["zip_prefix"].map(zip2idx)

    movies["item_id"] = movies["raw_item_id"].map(item2idx)
    movies["primary_genre_id"] = movies["primary_genre"].map(genre2idx)
    movies["decade_id"] = movies["release_decade"].map(decade2idx)
    movies["genre_ids"] = movies["genre_list"].apply(lambda gl: [genre2idx[g] for g in gl])

    ratings["user_id"] = ratings["raw_user_id"].map(user2idx)
    ratings["item_id"] = ratings["raw_item_id"].map(item2idx)
    ratings = ratings.sort_values(["user_id", "timestamp"]).reset_index(drop=True)

    # Lookup tables for fast array construction
    user_feat_map = users.set_index("user_id")[
        ["gender_id", "age_id", "occupation_id", "zip_id"]
    ].to_dict("index")
    item_feat_map = movies.set_index("item_id")[
        ["primary_genre_id", "decade_id", "title", "genres", "genre_ids"]
    ].to_dict("index")

    print("[3/6] Applying strict per-user temporal split (80% train / 10% val / 10% test)...")
    train_rows, val_rows, test_rows = [], [], []
    user_train_items = defaultdict(list)
    user_val_items = defaultdict(list)
    user_test_items = defaultdict(list)
    user_all_pos = defaultdict(set)

    for uid, grp in ratings.groupby("user_id", sort=False):
        items = grp["item_id"].to_numpy()
        rats = grp["rating"].to_numpy()
        tss = grp["timestamp"].to_numpy()
        n = len(items)
        n_test = max(2, int(round(n * 0.10)))
        n_val = max(1, int(round(n * 0.10)))
        n_train = n - n_val - n_test

        user_all_pos[uid] = set(items.tolist())
        user_train_items[uid] = items[:n_train].tolist()
        user_val_items[uid] = items[n_train : n_train + n_val].tolist()
        user_test_items[uid] = items[n_train + n_val :].tolist()

        # Build causal history per positive interaction
        hist_i = []
        hist_g = []
        for idx in range(n):
            iid = int(items[idx])
            r = int(rats[idx])
            ts = int(tss[idx])
            gid = item_feat_map[iid]["primary_genre_id"]

            # Skip the very first interaction for ranking training so every sample has history
            if idx > 0:
                seq_i = hist_i[-MAX_SEQ_LEN:]
                seq_g = hist_g[-MAX_SEQ_LEN:]
                pad_len = MAX_SEQ_LEN - len(seq_i)
                seq_i_pad = [0] * pad_len + seq_i
                seq_g_pad = [0] * pad_len + seq_g
                rec = (uid, iid, r, ts, seq_i_pad, seq_g_pad)
                if idx < n_train:
                    train_rows.append(rec)
                elif idx < n_train + n_val:
                    val_rows.append(rec)
                else:
                    test_rows.append(rec)

            hist_i.append(iid)
            hist_g.append(gid)

    print(
        f"    Positive splits -> train: {len(train_rows):,}, val: {len(val_rows):,}, test: {len(test_rows):,}"
    )

    print("[4/6] Computing leak-free statistical features strictly on TRAIN split...")
    train_pos_df = pd.DataFrame(
        [(r[0], r[1], r[2]) for r in train_rows], columns=["user_id", "item_id", "rating"]
    )
    global_mean_rating = float(train_pos_df["rating"].mean())

    user_cnt = train_pos_df.groupby("user_id").size().to_dict()
    user_mean_r = train_pos_df.groupby("user_id")["rating"].mean().to_dict()
    item_cnt = train_pos_df.groupby("item_id").size().to_dict()
    item_mean_r = train_pos_df.groupby("item_id")["rating"].mean().to_dict()

    # Bayesian-smoothed item high-rating rate (rating >= 4) strictly on TRAIN split
    # Formula: (high_cnt + m * global_high_rate) / (total_cnt + m), m=10 prevents cold-item variance
    SMOOTH_M = 10.0
    train_pos_df["is_high"] = (train_pos_df["rating"] >= 4).astype(np.float32)
    global_high_rate = float(train_pos_df["is_high"].mean())
    item_high_cnt = train_pos_df.groupby("item_id")["is_high"].sum().to_dict()
    item_high_rate = {
        iid: (item_high_cnt.get(iid, 0.0) + SMOOTH_M * global_high_rate) / (cnt + SMOOTH_M)
        for iid, cnt in item_cnt.items()
    }

    # User-genre affinity strictly from train split
    user_genre_counts = defaultdict(Counter)
    for uid, iid in zip(train_pos_df["user_id"], train_pos_df["item_id"]):
        g = item_feat_map[iid]["primary_genre_id"]
        user_genre_counts[uid][g] += 1

    # Popularity distribution for hard negative sampling (power 0.75)
    all_item_ids = np.array(sorted(item_feat_map.keys()), dtype=np.int64)
    item_freqs = np.array([item_cnt.get(int(i), 1) for i in all_item_ids], dtype=np.float64)
    pop_probs = np.power(item_freqs, 0.75)
    pop_probs = pop_probs / pop_probs.sum()

    def sample_negatives(pos_rows, neg_ratio: int, desc: str):
        """Construct ranking dataset with 50% popularity-weighted + 50% uniform negatives."""
        n_pos = len(pos_rows)
        total = n_pos * (1 + neg_ratio)
        print(f"    Building {desc} dataset ({n_pos:,} pos + {n_pos * neg_ratio:,} neg = {total:,} rows)...")

        user_id_arr = np.empty(total, dtype=np.int64)
        item_id_arr = np.empty(total, dtype=np.int64)
        gender_arr = np.empty(total, dtype=np.int64)
        age_arr = np.empty(total, dtype=np.int64)
        occ_arr = np.empty(total, dtype=np.int64)
        zip_arr = np.empty(total, dtype=np.int64)
        genre_arr = np.empty(total, dtype=np.int64)
        decade_arr = np.empty(total, dtype=np.int64)

        u_act_arr = np.empty(total, dtype=np.float32)
        u_rat_arr = np.empty(total, dtype=np.float32)
        i_pop_arr = np.empty(total, dtype=np.float32)
        i_rat_arr = np.empty(total, dtype=np.float32)
        i_hr_arr = np.empty(total, dtype=np.float32)
        ug_aff_arr = np.empty(total, dtype=np.float32)

        hist_i_arr = np.empty((total, MAX_SEQ_LEN), dtype=np.int64)
        hist_g_arr = np.empty((total, MAX_SEQ_LEN), dtype=np.int64)

        click_arr = np.empty(total, dtype=np.float32)
        cvr_arr = np.empty(total, dtype=np.float32)

        # Pre-draw random pools for speed
        n_neg_total = n_pos * neg_ratio
        n_pop_neg = n_neg_total // 2
        n_uni_neg = n_neg_total - n_pop_neg
        pop_pool = rng.choice(all_item_ids, size=n_pop_neg + 10000, p=pop_probs)
        uni_pool = rng.choice(all_item_ids, size=n_uni_neg + 10000)
        pop_ptr = 0
        uni_ptr = 0

        cursor = 0
        for uid, iid, r, _ts, seq_i, seq_g in pos_rows:
            uf = user_feat_map[uid]
            u_c = user_cnt.get(uid, 0)
            u_act = np.log1p(u_c)
            u_mr = user_mean_r.get(uid, global_mean_rating)
            ug_c = user_genre_counts[uid]
            u_pos_set = user_all_pos[uid]

            # 1) Write positive row
            itf = item_feat_map[iid]
            g_id = itf["primary_genre_id"]
            user_id_arr[cursor] = uid
            item_id_arr[cursor] = iid
            gender_arr[cursor] = uf["gender_id"]
            age_arr[cursor] = uf["age_id"]
            occ_arr[cursor] = uf["occupation_id"]
            zip_arr[cursor] = uf["zip_id"]
            genre_arr[cursor] = g_id
            decade_arr[cursor] = itf["decade_id"]
            u_act_arr[cursor] = u_act
            u_rat_arr[cursor] = u_mr
            i_pop_arr[cursor] = np.log1p(item_cnt.get(iid, 0))
            i_rat_arr[cursor] = item_mean_r.get(iid, global_mean_rating)
            i_hr_arr[cursor] = item_high_rate.get(iid, global_high_rate)
            ug_aff_arr[cursor] = (ug_c[g_id] / u_c) if u_c > 0 else 0.0
            hist_i_arr[cursor] = seq_i
            hist_g_arr[cursor] = seq_g
            click_arr[cursor] = 1.0
            cvr_arr[cursor] = 1.0 if r >= 4 else 0.0
            cursor += 1

            # 2) Write negative rows (alternating pop-weighted & uniform)
            for k in range(neg_ratio):
                use_pop = (k % 2 == 0)
                while True:
                    if use_pop:
                        if pop_ptr >= len(pop_pool):
                            pop_pool = rng.choice(all_item_ids, size=100000, p=pop_probs)
                            pop_ptr = 0
                        neg_iid = int(pop_pool[pop_ptr])
                        pop_ptr += 1
                    else:
                        if uni_ptr >= len(uni_pool):
                            uni_pool = rng.choice(all_item_ids, size=100000)
                            uni_ptr = 0
                        neg_iid = int(uni_pool[uni_ptr])
                        uni_ptr += 1
                    if neg_iid not in u_pos_set:
                        break

                nitf = item_feat_map[neg_iid]
                ng_id = nitf["primary_genre_id"]
                user_id_arr[cursor] = uid
                item_id_arr[cursor] = neg_iid
                gender_arr[cursor] = uf["gender_id"]
                age_arr[cursor] = uf["age_id"]
                occ_arr[cursor] = uf["occupation_id"]
                zip_arr[cursor] = uf["zip_id"]
                genre_arr[cursor] = ng_id
                decade_arr[cursor] = nitf["decade_id"]
                u_act_arr[cursor] = u_act
                u_rat_arr[cursor] = u_mr
                i_pop_arr[cursor] = np.log1p(item_cnt.get(neg_iid, 0))
                i_rat_arr[cursor] = item_mean_r.get(neg_iid, global_mean_rating)
                i_hr_arr[cursor] = item_high_rate.get(neg_iid, global_high_rate)
                ug_aff_arr[cursor] = (ug_c[ng_id] / u_c) if u_c > 0 else 0.0
                hist_i_arr[cursor] = seq_i
                hist_g_arr[cursor] = seq_g
                click_arr[cursor] = 0.0
                cvr_arr[cursor] = 0.0
                cursor += 1

        return {
            "user_id": user_id_arr,
            "item_id": item_id_arr,
            "gender_id": gender_arr,
            "age_id": age_arr,
            "occupation_id": occ_arr,
            "zip_id": zip_arr,
            "primary_genre_id": genre_arr,
            "decade_id": decade_arr,
            "user_activity_log": u_act_arr,
            "user_avg_rating": u_rat_arr,
            "item_pop_log": i_pop_arr,
            "item_avg_rating": i_rat_arr,
            "item_high_rating_rate": i_hr_arr,
            "user_genre_affinity": ug_aff_arr,
            "hist_items": hist_i_arr,
            "hist_genres": hist_g_arr,
            "click": click_arr,
            "cvr": cvr_arr,
        }

    print("[5/6] Generating ranking datasets & normalizing dense features (fit on train only)...")
    # Subsample train_rows to keep full iteration cycle fast (~250k pos -> 750k rows)
    # Use the most recent interactions per user (still strictly within train split)
    train_data = sample_negatives(train_rows, TRAIN_NEG_RATIO, "train_rank")
    val_data = sample_negatives(val_rows, EVAL_NEG_RATIO, "val_rank")
    test_data = sample_negatives(test_rows, EVAL_NEG_RATIO, "test_rank")

    dense_cols = [
        "user_activity_log",
        "user_avg_rating",
        "item_pop_log",
        "item_avg_rating",
        "item_high_rating_rate",
        "user_genre_affinity",
    ]
    dense_stats = {}
    for col in dense_cols:
        mean = float(train_data[col].mean())
        std = float(train_data[col].std() + 1e-8)
        dense_stats[col] = {"mean": mean, "std": std}
        train_data[col] = ((train_data[col] - mean) / std).astype(np.float32)
        val_data[col] = ((val_data[col] - mean) / std).astype(np.float32)
        test_data[col] = ((test_data[col] - mean) / std).astype(np.float32)

    print("[6/6] Saving processed datasets & unified metadata...")
    np.savez(OUT_DIR / "train_rank.npz", **train_data)
    np.savez(OUT_DIR / "val_rank.npz", **val_data)
    np.savez(OUT_DIR / "test_rank.npz", **test_data)

    # Save user history splits for Retrieval (Recall) & Online Feature Store
    splits_payload = {
        "user_train_items": {str(k): v for k, v in user_train_items.items()},
        "user_val_items": {str(k): v for k, v in user_val_items.items()},
        "user_test_items": {str(k): v for k, v in user_test_items.items()},
    }
    with open(OUT_DIR / "user_splits.json", "w") as f:
        json.dump(splits_payload, f)

    # Save item & user feature store tables for fast online serving
    user_store = {}
    for uid, uf in user_feat_map.items():
        u_c = user_cnt.get(uid, 0)
        hist = user_train_items[uid][-MAX_SEQ_LEN:]
        pad = MAX_SEQ_LEN - len(hist)
        hist_i = [0] * pad + hist
        hist_g = [0] * pad + [item_feat_map[i]["primary_genre_id"] for i in hist]
        user_store[str(uid)] = {
            "gender_id": int(uf["gender_id"]),
            "age_id": int(uf["age_id"]),
            "occupation_id": int(uf["occupation_id"]),
            "zip_id": int(uf["zip_id"]),
            "user_activity_log": float(np.log1p(u_c)),
            "user_avg_rating": float(user_mean_r.get(uid, global_mean_rating)),
            "genre_dist": {str(g): c / u_c for g, c in user_genre_counts[uid].items()} if u_c > 0 else {},
            "hist_items": hist_i,
            "hist_genres": hist_g,
        }

    item_store = {}
    for iid, itf in item_feat_map.items():
        item_store[str(iid)] = {
            "title": itf["title"],
            "genres": itf["genres"],
            "genre_ids": [int(x) for x in itf["genre_ids"]],
            "primary_genre_id": int(itf["primary_genre_id"]),
            "decade_id": int(itf["decade_id"]),
            "item_pop_log": float(np.log1p(item_cnt.get(iid, 0))),
            "item_avg_rating": float(item_mean_r.get(iid, global_mean_rating)),
            "item_high_rating_rate": float(item_high_rate.get(iid, global_high_rate)),
            "train_count": int(item_cnt.get(iid, 0)),
        }

    with open(OUT_DIR / "user_feature_store.json", "w") as f:
        json.dump(user_store, f)
    with open(OUT_DIR / "item_feature_store.json", "w") as f:
        json.dump(item_store, f)

    meta = {
        "max_seq_len": MAX_SEQ_LEN,
        "vocab_sizes": {
            "user_id": len(user2idx) + 1,
            "item_id": len(item2idx) + 1,
            "gender_id": len(gender2idx) + 1,
            "age_id": len(age2idx) + 1,
            "occupation_id": len(occ2idx) + 1,
            "zip_id": len(zip2idx) + 1,
            "primary_genre_id": len(genre2idx) + 1,
            "decade_id": len(decade2idx) + 1,
        },
        "dense_cols": dense_cols,
        "dense_stats": dense_stats,
        "genre2idx": genre2idx,
        "global_mean_rating": global_mean_rating,
        "num_train_rows": int(len(train_data["click"])),
        "num_val_rows": int(len(val_data["click"])),
        "num_test_rows": int(len(test_data["click"])),
        "train_cvr_rate": float(train_data["cvr"].mean()),
    }
    with open(OUT_DIR / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s! Saved all artifacts to {OUT_DIR}")
    print(f"Vocab sizes: {meta['vocab_sizes']}")
    print(
        f"Ranking rows -> Train: {meta['num_train_rows']:,} | Val: {meta['num_val_rows']:,} | Test: {meta['num_test_rows']:,}"
    )
    print(f"Train positive CTR: {train_data['click'].mean():.3f} | Joint CVR (rating>=4): {meta['train_cvr_rate']:.3f}")


if __name__ == "__main__":
    main()
