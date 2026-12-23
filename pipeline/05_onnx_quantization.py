"""
Step 6A: ONNX Export & INT8 Dynamic Quantization Benchmark for DIN Fine-Ranking
===============================================================================
Uses torch_rechub.utils.onnx_export.ONNXWrapper + torch_rechub.utils.quantization.quantize_model
to export our trained DIN model to ONNX FP32 and ONNX INT8, then benchmarks:
- Model File Size (MB)
- Inference Latency (P50 / P99 ms for online batch_size=50 candidates)
- Speedup Ratio vs PyTorch CPU FP32
- Numerical Precision Fidelity (Max & Mean Absolute Difference)
"""

import json
import os
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import onnxruntime as ort
import torch

from torch_rechub.basic.features import DenseFeature, SequenceFeature, SparseFeature
from torch_rechub.models.ranking import DIN
from torch_rechub.utils.onnx_export import ONNXWrapper
from torch_rechub.utils.quantization import quantize_model

EMBED_DIM = 16
INPUT_NAMES = [
    "user_id",
    "item_id",
    "gender_id",
    "age_id",
    "occupation_id",
    "zip_id",
    "primary_genre_id",
    "decade_id",
    "user_activity_log",
    "user_avg_rating",
    "item_pop_log",
    "item_avg_rating",
    "item_high_rating_rate",
    "user_genre_affinity",
    "hist_items",
    "hist_genres",
]

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
RANK_DIR = BASE_DIR / "artifacts" / "ranking"
SERV_DIR = BASE_DIR / "artifacts" / "serving"
SERV_DIR.mkdir(parents=True, exist_ok=True)


def build_din(meta: dict) -> DIN:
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


def make_sample_inputs(meta: dict, batch_size: int = 50):
    vs = meta["vocab_sizes"]
    L = meta["max_seq_len"]
    torch.manual_seed(42)
    sample = {
        "user_id": torch.randint(1, vs["user_id"], (batch_size,), dtype=torch.long),
        "item_id": torch.randint(1, vs["item_id"], (batch_size,), dtype=torch.long),
        "gender_id": torch.randint(1, vs["gender_id"], (batch_size,), dtype=torch.long),
        "age_id": torch.randint(1, vs["age_id"], (batch_size,), dtype=torch.long),
        "occupation_id": torch.randint(1, vs["occupation_id"], (batch_size,), dtype=torch.long),
        "zip_id": torch.randint(1, vs["zip_id"], (batch_size,), dtype=torch.long),
        "primary_genre_id": torch.randint(1, vs["primary_genre_id"], (batch_size,), dtype=torch.long),
        "decade_id": torch.randint(1, vs["decade_id"], (batch_size,), dtype=torch.long),
        "user_activity_log": torch.randn(batch_size, dtype=torch.float32),
        "user_avg_rating": torch.randn(batch_size, dtype=torch.float32),
        "item_pop_log": torch.randn(batch_size, dtype=torch.float32),
        "item_avg_rating": torch.randn(batch_size, dtype=torch.float32),
        "item_high_rating_rate": torch.randn(batch_size, dtype=torch.float32),
        "user_genre_affinity": torch.randn(batch_size, dtype=torch.float32),
        "hist_items": torch.randint(0, vs["item_id"], (batch_size, L), dtype=torch.long),
        "hist_genres": torch.randint(0, vs["primary_genre_id"], (batch_size, L), dtype=torch.long),
    }
    return sample


def main():
    with open(DATA_DIR / "meta.json") as f:
        meta = json.load(f)

    din = build_din(meta)
    din.load_state_dict(torch.load(RANK_DIR / "din_best.pt", map_location="cpu"))
    din.eval()

    wrapper = ONNXWrapper(din, INPUT_NAMES)
    wrapper.eval()
    sample_dict = make_sample_inputs(meta, batch_size=50)
    sample_tuple = tuple(sample_dict[name] for name in INPUT_NAMES)

    fp32_path = SERV_DIR / "din_fp32.onnx"
    int8_path = SERV_DIR / "din_int8.onnx"

    print("[1/3] Exporting DIN model to ONNX FP32...")
    dynamic_axes = {name: {0: "batch_size"} for name in INPUT_NAMES}
    dynamic_axes["score"] = {0: "batch_size"}
    torch.onnx.export(
        wrapper,
        sample_tuple,
        str(fp32_path),
        input_names=INPUT_NAMES,
        output_names=["score"],
        dynamic_axes=dynamic_axes,
        opset_version=17,
        dynamo=False,
    )

    print("[2/3] Applying INT8 Dynamic Quantization via torch_rechub.utils.quantization...")
    quantize_model(str(fp32_path), str(int8_path), mode="int8")

    # Save PyTorch reference weights size
    pt_size_mb = (RANK_DIR / "din_best.pt").stat().st_size / (1024 * 1024)
    fp32_size_mb = fp32_path.stat().st_size / (1024 * 1024)
    int8_size_mb = int8_path.stat().st_size / (1024 * 1024)

    print("[3/3] Benchmarking PyTorch FP32 vs ONNX FP32 vs ONNX INT8 (batch_size=50, 200 runs)...")
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    ort_fp32 = ort.InferenceSession(str(fp32_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    ort_int8 = ort.InferenceSession(str(int8_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    ort_inputs = {name: sample_dict[name].numpy() for name in INPUT_NAMES}

    # Warmup
    with torch.no_grad():
        ref_out = din(sample_dict).numpy()
    fp32_out = ort_fp32.run(None, ort_inputs)[0]
    int8_out = ort_int8.run(None, ort_inputs)[0]

    def bench(fn, runs=200):
        latencies = []
        for _ in range(runs):
            t0 = time.perf_counter()
            fn()
            latencies.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(latencies)
        return {
            "P50_ms": round(float(np.percentile(arr, 50)), 3),
            "P95_ms": round(float(np.percentile(arr, 95)), 3),
            "P99_ms": round(float(np.percentile(arr, 99)), 3),
            "Mean_ms": round(float(arr.mean()), 3),
        }

    with torch.no_grad():
        pt_bench = bench(lambda: din(sample_dict))
    fp32_bench = bench(lambda: ort_fp32.run(None, ort_inputs))
    int8_bench = bench(lambda: ort_int8.run(None, ort_inputs))

    results = {
        "PyTorch_CPU_FP32": {
            "Size_MB": round(pt_size_mb, 3),
            **pt_bench,
            "Speedup": 1.0,
            "Mean_Abs_Diff": 0.0,
        },
        "ONNX_Runtime_FP32": {
            "Size_MB": round(fp32_size_mb, 3),
            **fp32_bench,
            "Speedup": round(pt_bench["P50_ms"] / fp32_bench["P50_ms"], 2),
            "Mean_Abs_Diff": round(float(np.abs(ref_out - fp32_out).mean()), 6),
        },
        "ONNX_Runtime_INT8": {
            "Size_MB": round(int8_size_mb, 3),
            **int8_bench,
            "Speedup": round(pt_bench["P50_ms"] / int8_bench["P50_ms"], 2),
            "Mean_Abs_Diff": round(float(np.abs(ref_out - int8_out).mean()), 6),
        },
    }

    (BASE_DIR / "results").mkdir(parents=True, exist_ok=True)
    with open(BASE_DIR / "results" / "onnx_benchmark.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(SERV_DIR / "onnx_benchmark.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n================ ONNX & INT8 QUANTIZATION BENCHMARK (Batch=50 Candidates) ================")
    header = f"{'Backend':<22} | {'Size(MB)':>8} | {'P50(ms)':>8} | {'P99(ms)':>8} | {'Speedup':>8} | {'MeanDiff':>10}"
    print(header)
    print("-" * len(header))
    for name, m in results.items():
        print(
            f"{name:<22} | {m['Size_MB']:>8.3f} | {m['P50_ms']:>8.3f} | {m['P99_ms']:>8.3f} | {m['Speedup']:>7.2f}x | {m['Mean_Abs_Diff']:>10.6f}"
        )


if __name__ == "__main__":
    main()
