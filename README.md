# Industrial Cascade RecSys 🚀

> **端到端工业级多阶段级联推荐系统：多路召回（Swing + DSSM LogQ + MIND + Faiss）→ 粗排 → 精排多模型消融（DeepFM / DCNv2 / PLE / DIN）→ MMR 重排打散 → ONNX INT8 无 PyTorch 依赖高并发在线服务**

[![Python 3.10-3.12](https://img.shields.io/badge/Python-3.10%20--%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Faiss](https://img.shields.io/badge/ANN-Faiss-008080)](https://github.com/facebookresearch/faiss)
[![ONNX Runtime](https://img.shields.io/badge/Serving-ONNX%20INT8-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📌 项目简介

本项目基于 [`torch-rechub`](https://github.com/datawhalechina/torch-rechub) 开源推荐算法库进行端到端工业级二次开发，完整构建并验证了一套**离线训练与在线推理彻底解耦**的四阶段级联推荐系统。

与常见的单模型 Notebook/Toy 项目不同，本仓库重点落地了工业推荐系统的核心工程与算法闭环：
- **严防数据穿越（Leak-Free）与特征工程**：在 MovieLens-1M（1,000,209 条真实交互）上按单用户时间戳严格切分 `80% Train / 10% Val / 10% Test`，因果构造历史行为序列、用户-类目亲和度与**贝叶斯平滑物品好评率（Bayesian-Smoothed `item_high_rating_rate`）**，并采用流行度加权 + 随机混合负采样缓解曝光偏差。
- **多路召回 + 纠偏 + 向量检索**：融合 **Swing 协同过滤**、**DSSM 双塔（In-Batch InfoNCE + LogQ 流行度纠偏）** 与 **MIND 多兴趣胶囊网络**，通过 **Faiss** 实现亚毫秒级 ANN 检索与 RRF 融合。
- **精排与多目标体系化消融**：在同一防穿越切分上依次迭代 **DeepFM → DCNv2 → PLE（CTR + 高满意度 CVR 多目标）→ DIN（Target Attention 行为序列建模）**，以工业核心指标 **GAUC** 和 **NDCG@10** 量化每步收益。
- **多样性重排与高性能部署**：引入 **MMR + 滑动窗口类目打散** 破除信息茧房；通过 **ONNX 导出 + INT8 动态量化** 实现 **67.1%** 模型体积压缩与 **2.84x** 推理加速；在线 **FastAPI** 服务彻底剥离 PyTorch 依赖，实测达到 **477.5 QPS / P99 19.08 ms**。

---

## 🏗️ 系统架构图

```mermaid
flowchart LR
    subgraph Offline["离线训练与索引构建 (PyTorch / torch-rechub)"]
        direction TB
        RAW["MovieLens-1M<br/>1,000,209 条时间戳交互"] --> FE["01_prepare_data.py<br/>严格按时间切分 80/10/10<br/>因果序列 + 贝叶斯平滑统计特征"]
        FE --> SW["Swing I2I 协同过滤"]
        FE --> DS["DSSM 双塔召回<br/>In-Batch InfoNCE + LogQ 纠偏"]
        FE --> MD["MIND 多兴趣胶囊网络<br/>K=4 动态兴趣路由"]
        FE --> RK["03_ranking_ablation.py<br/>DeepFM / DCNv2 / PLE / DIN"]
        RK --> Q["05_onnx_quantization.py<br/>ONNX FP32 导出 + INT8 量化"]
    end

    subgraph Online["在线高并发微服务 (FastAPI + Faiss + ONNX INT8，零 PyTorch 依赖)"]
        direction TB
        REQ["GET /recommend/{user_id}"] --> FS["Feature Store 实时查特征<br/>+ 历史曝光过滤"]
        FS --> RET["Stage 1: 多路召回 + RRF 融合<br/>Faiss ANN + Swing (0.56 ms)"]
        RET --> PRE["Stage 2: 粗排轻量过滤<br/>Top-120 -> Top-50 (0.19 ms)"]
        PRE --> FIN["Stage 3: ONNX INT8 DIN 精排<br/>50 候选批量推理 (1.19 ms)"]
        FIN --> RER["Stage 4: MMR + 滑动窗口打散<br/>Top-50 -> Top-10 (0.80 ms)"]
        RER --> OUT["返回 Top-10 推荐列表 + 逐阶段耗时"]
    end

    SW -.->|"swing_i2i.json"| RET
    DS -.->|"Faiss IndexFlatIP"| RET
    Q -.->|"din_int8.onnx (0.346 MB)"| FIN
```

---

## 📊 全链路实测实验记录

> 所有实验原始 JSON 日志均保存在 [`results/`](results/) 目录中，可直接查阅核验。

### 1. 多路召回消融实验（[`results/retrieval_metrics.json`](results/retrieval_metrics.json)）

在 6,040 名用户的**未来 10% 交互测试集**上（过滤训练集已曝光物品）进行全库检索评估：

| 召回通道 | Recall@50 | HitRate@50 | Coverage@50 | Recall@100 | HitRate@100 | 单用户检索延迟 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Swing I2I 协同过滤** | 0.1806 | 0.7156 | 0.2753 | 0.2848 | 0.8445 | 内存查表 |
| **DSSM 双塔（InfoNCE + LogQ 纠偏）** | 0.2110 | 0.6666 | **0.7015** | 0.3244 | 0.7952 | **0.069 ms** |
| **MIND 多兴趣胶囊网络（$K=4$）** | 0.1742 | 0.6659 | 0.6892 | 0.2753 | 0.8061 | 0.500 ms |
| **三路 RRF 融合（线上方案）** | **0.2222** | **0.7359** | 0.6420 | **0.3389** | **0.8720** | **0.56 ms** |

- **关键发现**：Swing 头部精准但长尾覆盖率仅 `27.5%`；引入 LogQ 流行度纠偏的 DSSM 将覆盖率拉升至 `70.15%`；三路 RRF 融合在所有准确率指标上全面超越单路（`Recall@50` 相对 Swing **+23.0%**，`HitRate@100` 达 **87.2%**）。

---

### 2. 粗排与精排四模型消融（[`results/ranking_metrics.json`](results/ranking_metrics.json)）

- **粗排（Top-200 → Top-50）**：双塔向量内积 + 用户类目亲和度轻量过滤，`Recall@50 = 0.2024`，单用户耗时 **0.088 ms**。
- **精排（Train 238 万行 / Test 50 万行未来交互，含贝叶斯平滑好评率特征）**：

| 精排模型 | 核心结构演进 | Test AUC | Test GAUC | LogLoss | NDCG@10 | CVR AUC / GAUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **DeepFM（Baseline）** | 二阶 FM + DNN（行为序列均值池化） | 0.8609 | 0.8568 | 0.3659 | 0.7461 | - |
| **DCNv2（Low-Rank Mix）** | 显式高阶交叉网络 + 低秩专家混合 | 0.8634 | 0.8583 | 0.3640 | 0.7452 | - |
| **PLE 多目标（CTR + CVR）** | CGC 共享/专属专家联合优化点击与高分转化 | 0.8679 | 0.8623 | 0.3619 | 0.7468 | **0.8603 / 0.8512** |
| **DIN（Target Attention）** | 候选物品对历史行为/类目序列做局部激活 | **0.8863** | **0.8794** | **0.3385** | **0.7877** | - |

- **关键发现**：
  1. **特征工程收益验证**：新增贝叶斯平滑物品好评率 `item_high_rating_rate`（平滑系数 $m=10$）后，`DIN` Test AUC 从 `0.8781` 提升至 **`0.8863`（+0.82pp）**，`PLE` CVR AUC 从 `0.8556` 提升至 **`0.8603`（+0.47pp）**；
  2. **多目标正向迁移**：**PLE** 通过高满意度转化任务（`rating >= 4`）的正向迁移，使主任务 CTR `GAUC` 相比 DeepFM 提升 **+0.55pp**；
  3. **序列注意力突破**：**DIN** 通过 Target Attention 打破静态均值池化瓶颈，相比 DeepFM 基线实现 **`AUC +2.54pp`、`GAUC +2.26pp`、`NDCG@10 +4.16pp`**。

---

### 3. 重排多样性打散评估（[`results/reranking_metrics.json`](results/reranking_metrics.json)）

在 1,000 名测试用户的 Top-50 精排候选上对比不同重排策略：

| 重排策略 | HitRate@10 | NDCG@10 | ILD@10（类内多样性） | Top-10 唯一类目数 | 最大连续同类数 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Greedy DIN Top-10（纯精排）** | 0.3350 | 0.0639 | 0.5784 | 2.42 | 5.93 |
| **MMR ($\lambda=0.75$)** | **0.3560** | 0.0655 | 0.6746 | 2.91 | 4.99 |
| **MMR ($\lambda=0.55$) + 滑动窗口打散** | **0.3560 (+2.10pp)** | **0.0658 (+3.0%)** | **0.6949 (+20.1%)** | **3.23 (+33.5%)** | **3.88 (-34.6%)** |

---

### 4. ONNX INT8 量化加速 & 在线并发压测（[`results/onnx_benchmark.json`](results/onnx_benchmark.json) / [`results/load_test_report.json`](results/load_test_report.json)）

#### DIN 模型推理加速（Online Batch = 50 候选，200 次统计）

| 推理后端 | 模型体积 (MB) | P50 延迟 (ms) | P99 延迟 (ms) | 加速比 | 数值误差 (MeanDiff) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PyTorch CPU FP32** | 1.052 | 1.557 | 2.841 | 1.00x | 0.000000 |
| **ONNX Runtime FP32** | 1.073 | 0.584 | **0.716** | **2.67x** | 0.000000 |
| **ONNX Runtime INT8** | **0.346 (-67.1%)** | **0.549** | 0.876 | **2.84x** | 0.013627 |

#### FastAPI 在线推荐服务并发压测（4 Workers + HTTP Keep-Alive，500 并发请求）

- **吞吐量（QPS）**：**477.5 req/s**（较未复用短连接单进程 23.6 QPS 提升 **20.2x**）
- **端到端 HTTP 延迟**：**P50 = 7.42 ms | P95 = 15.90 ms | P99 = 19.08 ms**
- **服务端纯计算耗时拆解（均值 2.74 ms）**：
  - Multi-Channel Recall (Faiss + Swing + RRF): `0.560 ms`
  - Pre-Ranking (120 → 50): `0.187 ms`
  - Fine-Ranking (ONNX INT8 DIN, 50 items): `1.194 ms`
  - Re-Ranking (MMR + Sliding Window): `0.797 ms`

<details>
<summary>📌 点击查看在线接口真实返回示例（User 1, Top-5，展示 MMR + 滑动窗口有效打破同类扎堆）</summary>

```json
[
  {"rank": 1, "item_id": 361,  "title": "Lion King, The (1994)",           "genres": "Animation|Children's|Musical",                "pred_ctr": 0.9934},
  {"rank": 2, "item_id": 316,  "title": "Shawshank Redemption, The (1994)","genres": "Drama",                                       "pred_ctr": 0.9423},
  {"rank": 3, "item_id": 1,    "title": "Toy Story (1995)",                "genres": "Animation|Children's|Comedy",                 "pred_ctr": 0.9899},
  {"rank": 4, "item_id": 2012, "title": "Little Mermaid, The (1989)",      "genres": "Animation|Children's|Comedy|Musical|Romance", "pred_ctr": 0.9816},
  {"rank": 5, "item_id": 353,  "title": "Forrest Gump (1994)",             "genres": "Comedy|Romance|War",                          "pred_ctr": 0.9200}
]
```
*可以看到重排在保持高 CTR 精度的同时，将 `Animation`、`Drama`、`Comedy/War` 合理穿插排布，显著缓解了纯精排列表同类扎堆问题。*

</details>

---

## 🛠️ 关键工程细节与避坑记录

1. **双塔 In-Batch 假负样本屏蔽 + LogQ 纠偏**：在 `pipeline/02_multi_channel_retrieval.py` 中对同一 Batch 内的重复正样本显式 Mask 为 `-1e9`，并对 Logits 减去 $\log Q(i)$，消除热门物品在 In-Batch Softmax 中的过惩罚偏差。
2. **贝叶斯平滑防冷门方差 + 离线/在线特征一致性**：对冷门物品好评率引入平滑项 $(c_{\text{pos}} + m \cdot \bar{p}) / (c + m)$，并同步落盘到 `item_feature_store.json` 与 `meta.json`，确保线上推理与离线训练特征口径 100% 一致。
3. **ONNX 导出精度严格对齐**：修复 `ONNXWrapper` 包装类未显式调用 `wrapper.eval()` 导致导出后 PyTorch 自动恢复 `training=True` 触发 Dropout 的隐蔽 Bug，使 ONNX FP32 误差严格降至 `0.000000`。
4. **离线/在线彻底解耦与 OpenMP 隔离**：在线推理容器（见 [`Dockerfile`](Dockerfile)）完全不安装 PyTorch，仅依赖 `faiss-cpu + onnxruntime + fastapi`，彻底规避 macOS/Linux 下 `libomp` 线程池冲突并大幅降低容器镜像体积。

---

## 📂 目录结构

```text
industrial-cascade-recsys/
├── pipeline/
│   ├── 01_prepare_data.py             # 自动下载 MovieLens-1M + 防穿越切分 + 贝叶斯平滑特征工程
│   ├── 02_multi_channel_retrieval.py  # Swing + DSSM(LogQ) + MIND 多路召回 + Faiss 检索
│   ├── 03_ranking_ablation.py         # 粗排评估 + DeepFM / DCNv2 / DIN / PLE 精排消融
│   ├── 04_reranking_mmr.py            # MMR + 滑动窗口类目打散多样性评估
│   ├── 05_onnx_quantization.py        # DIN 导出 ONNX FP32 + INT8 动态量化压测
│   ├── 06_online_serving.py           # 无 PyTorch 依赖的 FastAPI 四阶段在线推荐服务
│   └── 07_load_test.py                # 并发 HTTP Keep-Alive 压测脚本
├── results/                           # 全部 5 份实测 JSON 实验报告（可直接核验）
├── scripts/
│   └── run_all.sh                     # 一键端到端复现脚本
├── Dockerfile                         # 轻量级在线推理镜像（仅 Faiss + ONNX + FastAPI）
├── pyproject.toml                     # Python 依赖声明（支持 uv / pip）
└── LICENSE                            # MIT License
```

---

## 🚀 快速开始（Quickstart）

### 1. 安装依赖（推荐使用 `uv`）

```bash
git clone https://github.com/Stevenadele/industrial-cascade-recsys.git
cd industrial-cascade-recsys

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
```

### 2. 一键跑完全链路实验（自动下载 MovieLens-1M）

```bash
bash scripts/run_all.sh
```

或按阶段单独运行：

```bash
.venv/bin/python -u pipeline/01_prepare_data.py
.venv/bin/python -u pipeline/02_multi_channel_retrieval.py
.venv/bin/python -u pipeline/03_ranking_ablation.py
.venv/bin/python -u pipeline/04_reranking_mmr.py
.venv/bin/python -u pipeline/05_onnx_quantization.py

# 启动 4-Worker 在线推荐微服务
.venv/bin/uvicorn pipeline.06_online_serving:app --host 127.0.0.1 --port 8000 --workers 4

# 新终端测试接口或运行 500 并发压测
curl "http://127.0.0.1:8000/recommend/1?top_k=10&mmr_lambda=0.7"
.venv/bin/python -u pipeline/07_load_test.py
```

---

## 🙏 致谢

- 推荐模型基础组件与 ONNX 量化工具封装基于 [Datawhale/torch-rechub](https://github.com/datawhalechina/torch-rechub)（MIT License）。
- 实验数据集采用 GroupLens 公开的 [MovieLens-1M](https://grouplens.org/datasets/movielens/1m/)。
