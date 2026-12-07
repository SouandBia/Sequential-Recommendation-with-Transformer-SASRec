# CineNext AI — Team 39

<!--
Project: CineNext AI — Team 39
File: README.md
Owner: @scaffold
AI Model: Gemini 4 Hydrogen (XHigh)
Responsible Student: Both students (Hoàng Ngọc So & Quách Tú Mỹ)
Purpose: Repository overview, verified Phase 1 setup, and planned workflow guide
-->

**Sequential Recommendation with Transformers (SASRec vs. GRU4Rec vs. Popularity)** on MovieLens 1M.

- **Team 39**: Hoàng Ngọc So & Quách Tú Mỹ
- **Current Phase**: Phase 1 — Project Initialization (In Progress)

---

## 1. Project Overview & Research Question

CineNext AI is an academic sequential recommendation system built on the MovieLens 1M dataset (~1M ratings across 6,040 users and ~3,900 movies treated as implicit chronological interactions).

- **Research Question**: *Can self-attention-based sequential recommendation (SASRec) predict users' next movie interactions on MovieLens 1M more accurately than recurrent (GRU4Rec) and popularity-based methods?*
- **Models**:
  - **SASRec** (Self-Attentive Sequential Recommendation — causal Transformer encoder)
  - **GRU4Rec** (Gated Recurrent Unit baseline)
  - **Popularity** (non-personalized training-frequency baseline)
- **Evaluation Protocol**: Chronological leave-one-out splitting (`train` / `val` / `test`) with zero data leakage and full-catalog **HR@10** and **NDCG@10** evaluation.

---

## 2. Technology Stack

- **Language & Runtime**: Python 3.11 / 3.12 (`py -3.12` verified locally)
- **Deep Learning & Data**: PyTorch (`torch 2.5.1+cu121`), NumPy, Pandas, PyYAML
- **Visualization & Web App**: Matplotlib, Streamlit (Phase 6 CineNext AI UI)
- **Testing & Academic Deliverables**: Pytest, `python-docx`, `python-pptx`

---

## 3. Verified Local Environment (Phase 1)

- **Operating System**: Windows 11 (`NT 10.0.26200.0`)
- **GPU**: NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, Driver `621.47`)
- **Python Interpreter**: `py -3.12` (`Python 3.12.10` with `torch 2.5.1+cu121`, CUDA `12.1`, `torch.cuda.is_available() == True`)
  - *Note*: The default `python` command on PATH resolves to Python `3.10.11` without ML packages; always use `py -3.12` on this machine.
  - `python-pptx` (needed in Phase 8) is included in [`requirements.txt`](requirements.txt) and not yet installed in Phase 1.

### Setup Reference (Windows RTX 4060, Python 3.11 / 3.12)

If setting up a fresh environment:

```powershell
py -3.12 -m pip install torch --index-url https://download.pytorch.org/whl/cu121
py -3.12 -m pip install -r requirements.txt
```

---

## 4. Execution Workflow

### Phase 1 (Available Now)

Run the Phase 1 environment and repository sanity test suite:

```powershell
py -3.12 -m pytest -v
```

### Planned Workflow (Upcoming Phases)

The scripts below will be implemented in Phases 2–6 and are not yet present in Phase 1:

```powershell
# Phase 2 — Download & preprocess MovieLens 1M (zero-leakage chronological LOO split)
py -3.12 scripts/download_data.py
py -3.12 scripts/prepare_data.py

# Phases 3–5 — Train GRU4Rec / SASRec and run full-catalog evaluation
py -3.12 scripts/train.py --config configs/gru4rec.yaml
py -3.12 scripts/train.py --config configs/sasrec.yaml
py -3.12 scripts/evaluate.py

# Phase 6 — Launch the CineNext AI Streamlit application (CPU inference)
py -3.12 -m streamlit run app/Home.py
```

---

## 5. Current Status (Phase 1)

- Repository scaffold, shared contracts, ownership registry, and environment smoke tests are being established.
- No MovieLens dataset files have been downloaded, no models have been trained, and no evaluation metrics have been generated yet.

---

## 6. Project Documentation

- [`AGENTS.md`](AGENTS.md) — Global agent rules, coding standards, and swarm roster
- [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) — Project requirements, phase roadmap, and workload split
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — System layout and shared data/model/evaluation contracts
- [`docs/FILE_OWNERSHIP.md`](docs/FILE_OWNERSHIP.md) — Central file ownership and verification registry
- [`docs/PROGRESS.md`](docs/PROGRESS.md) — Chronological progress log and environment verification record
