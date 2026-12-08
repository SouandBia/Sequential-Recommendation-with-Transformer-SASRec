# CineNext AI — Sequential Recommendation with Transformers (SASRec)

<!--
Project: CineNext AI — Team 39
File: README.md
Owner: @frontend
Contributing Agents: @scaffold
AI Model: Gemini 4 Hydrogen (XHigh)
Responsible Student: Both students (Hoàng Ngọc So & Quách Tú Mỹ)
Purpose: Complete project overview, reproducible setup/CLI workflow, verified results, error analysis, and submission guide
-->

**Sequential Movie Recommendation on MovieLens 1M: SASRec vs. GRU4Rec vs. Popularity**

- **Team 39**: Hoàng Ngọc So & Quách Tú Mỹ
- **Application**: **CineNext AI** (4-page Dark Cinematic Streamlit web application with portable CPU inference)

---

## 1. Project Overview & Research Question

Sequential recommender systems predict the next item a user will interact with from their ordered chronological interaction history. Unlike static collaborative filtering or global popularity ranking, sequential models must capture both **long-range user preferences** and **short-term sequential transitions**.

- **Research Question**: *Can self-attention-based sequential recommendation (SASRec) predict users' next movie interactions on MovieLens 1M more accurately than recurrent (GRU4Rec) and popularity-based methods?*
- **Project Objectives**:
  1. Build a **zero-leakage** chronological Leave-One-Out (LOO) preprocessing pipeline on MovieLens 1M (`PAD_ID = 0`, training-only item vocabulary `1..3,704`).
  2. Implement and fairly benchmark **SASRec** (causal multi-head self-attention Transformer) against **GRU4Rec** (padding-invariant unidirectional GRU) and **Popularity** (non-personalized frequency baseline) using identical splits, training-only negative sampling, and full-catalog **HR@10** / **NDCG@10** metrics.
  3. Conduct controlled one-factor-at-a-time (OFAT) validation sweeps, multi-seed evaluation (`42, 123, 2026`), stratified error analysis, and deliver **CineNext AI** — a Google Stitch MCP-designed, CPU-ready 4-page Streamlit web application.

---

## 2. Technology Stack & Verified Environment

- **Language & Runtime**: Python `3.12.10` (compatible with Python 3.11 / 3.12; invoked via `py -3.12` on Windows)
- **Deep Learning & Data**: PyTorch (`torch 2.5.1+cu121`), NumPy, Pandas, PyYAML
- **Visualization & UI**: Matplotlib (300 DPI academic figures), Streamlit (`1.65.0`), Google Stitch MCP (Dark Cinematic UI design system)
- **Testing**: Pytest (`98` automated tests)
- **Verified Local Hardware**:
  - **OS**: Windows 11 (`NT 10.0.26200.0`)
  - **GPU (Training & Parity Checks)**: NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, Driver `621.47`, CUDA `12.1`, AMP enabled)
  - **CPU (Final Benchmark & Streamlit App)**: Portable `device="cpu"` inference (`< 1 ms/user` batch evaluation; `~2–4 ms` interactive single-user top-10 prediction)

---

## 3. Dataset Statistics (MovieLens 1M)

Verified from [`data/processed/dataset_stats.json`](data/processed/dataset_stats.json):

| Metric | Value | Notes |
|---|---:|---|
| Raw & Clean Ratings | `1,000,209` | `0` duplicate `(user, movie)` pairs removed; implicit chronological order |
| Users | `6,040` | Total sequence length: `min=20`, `median=96`, `mean=165.60`, `p90=400`, `max=2,314` |
| Training-Mapped Movies | `3,704` | Contiguous IDs `1..3,704`; `PAD_ID = 0` reserved; 2 test-only items excluded |
| Training Interactions | `988,129` | Train length: `min=18`, `median=94`, `mean=163.60`, `p90=398`, `max=2,312` |
| Matrix Sparsity / Density | `95.58%` / `4.42%` | Measured strictly on training interactions |
| Validation Coverage | `6,040 / 6,040` (`100.00%`) | `0` unseen validation targets |
| Held-Out Test Coverage | `6,038 / 6,040` (`99.97%`) | `2` unseen test targets mapped to `null` and excluded uniformly across all models |

---

## 4. Installation & Reproducible Execution Workflow

### Setup (Windows RTX 4060, Python 3.11 / 3.12)

```powershell
py -3.12 -m pip install torch --index-url https://download.pytorch.org/whl/cu121
py -3.12 -m pip install -r requirements.txt
```

### End-to-End Commands

```powershell
# 1. Download & preprocess MovieLens 1M (zero-leakage chronological Leave-One-Out split)
py -3.12 scripts/download_data.py
py -3.12 scripts/prepare_data.py

# 2. Train individual models (val-only by default; test stays untouched)
py -3.12 scripts/train.py --model popularity
py -3.12 scripts/train.py --model gru4rec --config configs/gru4rec.yaml --seed 42
py -3.12 scripts/train.py --model sasrec --config configs/sasrec.yaml --seed 42

# 3. Full Phase 5 pipeline (OFAT sweeps, multi-seed runs 42/123/2026, test eval, error analysis, 300-DPI plots)
py -3.12 scripts/run_experiments.py --stage all

# 4. Evaluate canonical best checkpoints fairly on CPU (held-out test split, full 3,704-item catalog)
py -3.12 scripts/evaluate.py --model all --split test --device cpu --gru4rec-checkpoint checkpoints/gru4rec_best.pt --sasrec-checkpoint checkpoints/sasrec_best.pt

# 5. Run the complete automated test suite (98 unit, integration, leakage, CPU/GPU parity & AppTest checks)
py -3.12 -m pytest -v

# 6. Launch the 4-page CineNext AI Streamlit web application (CPU inference)
py -3.12 -m streamlit run app/Home.py
```

---

## 5. Experimental Results (Verified Held-Out Test Benchmark)

### Stage 1: Controlled OFAT Validation Sweep (`seed=42`, `val` Split Only)

From the shared initial center `(L=100, D=64, dropout=0.2)` (`SASRec val HR@10=0.2450 / NDCG@10=0.1274`; `GRU4Rec val HR@10=0.1760 / NDCG@10=0.0857`), both models independently improved along sequence length (`L=200`) and width (`D=128`) and converged on **`L=200, D=128, hidden_dim=128, dropout=0.2`**:
- **SASRec Sweep Winner**: `val HR@10 = 0.2659`, `val NDCG@10 = 0.1414` (`best_epoch = 53 / 63`, `178.5 s`, `329.1 MB` peak VRAM)
- **GRU4Rec Sweep Winner**: `val HR@10 = 0.2275`, `val NDCG@10 = 0.1182` (`best_epoch = 100 / 100`, `504.5 s`, `130.1 MB` peak VRAM)

### Stage 2: Final Multi-Seed Held-Out Test Comparison (`seeds = 42, 123, 2026`, `ddof=1`, CPU Evaluated)

Verified from [`experiments/model_comparison.json`](experiments/model_comparison.json) across `6,038 / 6,040` (`99.97%`) eligible users and all `3,704` catalog movies:

| Model | Final Configuration | Val HR@10 | Val NDCG@10 | **Test HR@10** | **Test NDCG@10** | CPU Latency | Canonical Best Checkpoint |
|---|---|---:|---:|---:|---:|---:|---|
| **Popularity** | Train frequencies | `0.0417` | `0.0206` | `0.0353` | `0.0173` | `0.0265 ms/user` | `checkpoints/popularity.json` |
| **GRU4Rec** | `L=200, D=128, 1L, drop=0.2` | `0.2316 ± 0.0053` | `0.1193 ± 0.0022` | `0.2147 ± 0.0038` | `0.1125 ± 0.0030` | `0.2782 ± 0.0069 ms/user` | `checkpoints/gru4rec_best.pt` (`seed=2026`) |
| **SASRec** | `L=200, D=128, 2L, 2H, drop=0.2` | **`0.2709 ± 0.0043`** | **`0.1446 ± 0.0028`** | **`0.2475 ± 0.0042`** | **`0.1336 ± 0.0029`** | `0.7898 ± 0.0053 ms/user` | `checkpoints/sasrec_best.pt` (`seed=123`) |

- **Relative Gains (Held-Out Test)**: SASRec outperforms capacity-matched GRU4Rec by **`+15.3%` relative HR@10** (`+0.0328`) and **`+18.8%` relative NDCG@10** (`+0.0211`), and outperforms Popularity by **`7.0×` HR@10** and **`7.7×` NDCG@10**.

---

## 6. Error Analysis Highlights

Evaluated on the canonical best checkpoints (`sasrec_best.pt` and `gru4rec_best.pt`, `6,038` test users) in [`experiments/error_analysis.json`](experiments/error_analysis.json):

- **Outcome Partition**: `both_hit = 893 (14.79%)`, `sasrec_only_hit = 627 (10.38%)`, `gru4rec_only_hit = 424 (7.02%)`, `both_miss = 4,094 (67.80%)`.
- **Target Popularity Tiers (Why Self-Attention Beats Recurrent Compression)**:
  - **Head (Top 10%, `n=2,439`)**: GRU4Rec slightly edges HR@10 (`0.3670` vs. `0.3579`), while SASRec edges rank-aware NDCG@10 (`0.2031` vs. `0.2027`).
  - **Mid (Next 30%, `n=2,533`)**: SASRec leads strongly (`0.2065` vs. `0.1469`, **`+40.6%`**).
  - **Tail (Bottom 60%, `n=1,066`)**: SASRec achieves **`0.1163` vs. `0.0469` (`2.48×` GRU4Rec)** while Popularity scores `0.0000` — because causal self-attention attends directly to relevant earlier niche/franchise movies across the 200-step window rather than compressing history into one bottleneck hidden state.
- **User History Length & Genre Transitions**: SASRec consistently outperforms GRU4Rec across **Short (`<50`, `n=1,834`)** (`0.3037` vs. `0.2546`), **Medium (`50–149`, `n=2,132`)** (`0.2542` vs. `0.2167`), **Long (`>=150`, `n=2,072`)** (`0.2032` vs. `0.1873`), and **Genre Shift (`n=613`)** (`0.1387` vs. `0.1011`, **`+37.1%`**).

---

## 7. Visual Previews

### Verified Quantitative Evaluation & Error Analysis Figures

![Held-Out Test Model Comparison](experiments/figures/model_comparison.png)

![Held-Out Test Error Analysis Breakdown](experiments/figures/error_analysis.png)

### Google Stitch MCP Dark Cinematic UI Design Previews (Adapted into Native Streamlit)

> *Note: The UI visuals below are Google Stitch MCP design system previews (`projects/5473965346897709070`, `assets/8629299808336215237`) adapted into native Streamlit pages (`app/Home.py` and `app/pages/1_Recommendations.py`), rather than live browser screenshots.*

![CineNext AI Stitch Design Preview — Project Overview](design/stitch/screens/1_overview.png)

![CineNext AI Stitch Design Preview — Movie Recommendations](design/stitch/screens/2_recommendations.png)

---

## 8. Known Limitations

1. **Implicit Feedback Only**: Ratings (`1–5`) are binarized into implicit chronological interactions; explicit rating intensity, review text, and user demographics are not modeled.
2. **Cold-Start Items & Users**: Two MovieLens 1M test-only movies (`raw_movie_id ∈ {2226, 3280}`) never appear in training (`99.97%` test coverage), and completely empty interaction histories rely on the Popularity cold-start fallback.
3. **Training Budget & Objective**: `GRU4Rec` stopped gently improving near `best_epoch=99–100` under the fixed 100-epoch cap, and both neural models optimize 1-negative sampled BCE rather than multi-negative InfoNCE/BPR losses or side-information fusion.

---

## 9. Balanced Team 39 Contribution Summary (~50 / 50)

| Student | Core Technical & Academic Responsibilities |
|---|---|
| **Hoàng Ngọc So** | Environment & CUDA verification (`tests/test_environment.py`), **SASRec** Transformer architecture & zero-leakage tests (`src/models/sasrec.py`, `configs/sasrec.yaml`), training pipeline & Single-GPU sweep orchestration (`src/training/*`, `scripts/train.py`, `scripts/run_experiments.py`), **CPU inference engine** (`src/inference/recommend_movies.py`, `tests/test_inference.py`), E2E integration tests, live recommendation demo. |
| **Quách Tú Mỹ** | **MovieLens 1M** ingestion, chronological sorting & zero-leakage LOO pipeline (`src/data/*`, `scripts/download_data.py`, `scripts/prepare_data.py`), **Popularity** & **GRU4Rec** baselines (`src/models/popularity.py`, `src/models/gru4rec.py`, `configs/gru4rec.yaml`), full-catalog evaluator, error analysis & 300-DPI figures (`src/evaluation/*`, `scripts/evaluate.py`), **Google Stitch MCP** design tokens & **4-page Streamlit app** (`design/stitch/*`, `app/*`, `tests/test_app.py`). |
| **Shared** | Architecture contracts, code review, experimental interpretation, [`docs/DEMO_GUIDE.md`](docs/DEMO_GUIDE.md), academic report (`docs/report/CineNext_AI_Team39_Report.docx`), and 5-slide presentation (`docs/presentation/CineNext_AI_Team39_Presentation.pptx`). |

---

## 10. Academic References

1. **Kang, W.-C., & McAuley, J. (2018).** *Self-Attentive Sequential Recommendation.* IEEE International Conference on Data Mining (ICDM).
2. **Hidasi, B., Karatzoglou, A., Baltrunas, L., & Tikk, D. (2016).** *Session-based Recommendations with Recurrent Neural Networks.* International Conference on Learning Representations (ICLR).
3. **Harper, F. M., & Konstan, J. A. (2015).** *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems (TiiS), 5(4), 1–19.
4. **Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017).** *Attention Is All You Need.* Advances in Neural Information Processing Systems (NeurIPS).
5. **Sun, F., Liu, J., Wu, J., Pei, C., Lin, X., Ou, W., & Jiang, P. (2019).** *BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer.* ACM International Conference on Information and Knowledge Management (CIKM).

---

## 11. Project Documentation

- [`AGENTS.md`](AGENTS.md) — Global agent rules, coding standards, and swarm roster
- [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) — Project requirements, phase roadmap, and workload split
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — System layout and shared data/model/evaluation contracts
- [`docs/FILE_OWNERSHIP.md`](docs/FILE_OWNERSHIP.md) — Central file ownership and verification registry
- [`docs/PROGRESS.md`](docs/PROGRESS.md) — Chronological progress log and verified experiment records
- [`docs/DEMO_GUIDE.md`](docs/DEMO_GUIDE.md) — Reproducible 5-minute instructor demonstration walkthrough
