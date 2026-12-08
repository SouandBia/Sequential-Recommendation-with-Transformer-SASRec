# Project: CineNext AI — Team 39
# File: app/pages/3_About.py
# Owner: @frontend
# AI Model: Gemini 4 Hydrogen (XHigh)
# Responsible Student: Quách Tú Mỹ
# Purpose: Page 4 — Team 39, methodology, tech stack, model cards, academic references, and repo link

from pathlib import Path
import sys
from typing import Any

import streamlit as st
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.apply_theme import apply_theme

_GITHUB_REPO_URL = "https://github.com/SouandBia/Sequential-Recommendation-with-Transformer-SASRec"


def _load_yaml(path: Path) -> dict[str, Any]:
    """Load a UTF-8 YAML configuration file."""
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    """Render CineNext AI Page 4: About the Project."""
    st.set_page_config(
        page_title="CineNext AI — About the Project",
        page_icon="ℹ️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_theme()

    sasrec_cfg = _load_yaml(REPO_ROOT / "configs" / "sasrec.yaml")
    gru4rec_cfg = _load_yaml(REPO_ROOT / "configs" / "gru4rec.yaml")

    with st.sidebar:
        st.markdown("### 🎬 CineNext AI")
        st.caption("Team 39 • Hoàng Ngọc So & Quách Tú Mỹ")
        st.divider()
        st.caption("Verified Environment: Python 3.12 + CUDA 12.1")
        st.caption("GPU Training: NVIDIA RTX 4060 (8 GB)")

    st.title("About CineNext AI")
    st.caption(
        "Academic sequential recommendation benchmark comparing self-attentive (SASRec), "
        "recurrent (GRU4Rec), and popularity-based recommenders on MovieLens 1M."
    )

    st.subheader("Team 39 — Balanced Student Ownership (~50 / 50)")
    t1, t2 = st.columns(2)
    with t1:
        st.markdown(
            """
            <div class="cn-card">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <span class="cn-card-title">Hoàng Ngọc So</span>
                    <span class="cn-badge cn-badge-emerald">50% Responsibility</span>
                </div>
                <p class="cn-muted" style="margin-top:8px;">
                    • Environment smoke verification &amp; PyTorch CUDA setup<br/>
                    • SASRec causal Transformer implementation &amp; future-leakage tests<br/>
                    • Shared training pipeline, hyperparameter sweeps &amp; multi-seed GPU training<br/>
                    • CPU-ready movie inference engine (<code>src/inference/recommend_movies.py</code>)
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with t2:
        st.markdown(
            """
            <div class="cn-card">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <span class="cn-card-title">Quách Tú Mỹ</span>
                    <span class="cn-badge cn-badge-emerald">50% Responsibility</span>
                </div>
                <p class="cn-muted" style="margin-top:8px;">
                    • MovieLens 1M ingestion, chronological sorting &amp; zero-leakage splitting<br/>
                    • Popularity &amp; padding-invariant GRU4Rec baseline models<br/>
                    • Full-catalog HR@10 / NDCG@10 evaluator, error analysis &amp; 300-DPI figures<br/>
                    • Google Stitch MCP dark cinematic design &amp; 4-page Streamlit web app
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Research Methodology")
    r1, r2 = st.columns(2)
    r3, r4 = st.columns(2)
    methodology_cards = [
        (
            r1,
            "1. Chronological Leave-One-Out",
            "User interactions are sorted strictly by (timestamp, MovieID) keeping the earliest duplicate. "
            "The last item forms held-out test, second-to-last forms validation, and all earlier items form training.",
        ),
        (
            r2,
            "2. Zero-Leakage Vocabulary",
            "Item IDs 1..3,704 and popularity counts come strictly from training interactions (PAD_ID=0). "
            "Unseen validation/test items never enter the vocabulary and are excluded uniformly with exact coverage logging.",
        ),
        (
            r3,
            "3. Matched Sampled BCE Training",
            "Both SASRec and GRU4Rec optimize sampled binary cross-entropy with 1 uniform negative per "
            "valid step and mixed-precision training on NVIDIA RTX 4060, ensuring an apples-to-apples comparison.",
        ),
        (
            r4,
            "4. Fair Full-Catalog Evaluation",
            "Every model scores the full 3,704-item catalog, masking PAD_ID=0 and full prior history, "
            "with deterministic (score desc, item_id asc) tie-breaking for exact HR@10 and NDCG@10.",
        ),
    ]
    for col, title, desc in methodology_cards:
        with col:
            st.markdown(
                f"""
                <div class="cn-card">
                    <div class="cn-card-title">{title}</div>
                    <p class="cn-muted">{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.subheader("Technology Stack & Verified Hardware Environment")
    st.markdown(
        """
        <div class="cn-card">
            <span class="cn-badge cn-badge-indigo">Python 3.12.10 (py -3.12)</span>
            <span class="cn-badge cn-badge-indigo">PyTorch 2.5.1+cu121</span>
            <span class="cn-badge cn-badge-violet">CUDA 12.1</span>
            <span class="cn-badge cn-badge-emerald">NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)</span>
            <span class="cn-badge">NumPy &amp; Pandas</span>
            <span class="cn-badge">PyYAML</span>
            <span class="cn-badge">Matplotlib (300 DPI)</span>
            <span class="cn-badge cn-badge-violet">Streamlit + Google Stitch MCP</span>
            <span class="cn-badge">Pytest</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Model Cards & Architectural Details")
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            f"""
            <div class="cn-card-best">
                <div class="cn-card-title">SASRec (Primary Model)</div>
                <p class="cn-muted">
                    Pre-LN causal multi-head self-attention Transformer
                    (<code>L={sasrec_cfg['max_seq_len']}</code>, <code>D={sasrec_cfg['embedding_dim']}</code>,
                    <code>{sasrec_cfg['num_layers']}</code> layers, <code>{sasrec_cfg['num_heads']}</code> heads,
                    <code>dropout={sasrec_cfg['dropout']}</code>). Uses right-aligned positional embeddings
                    for strict left-padding invariance and NaN-free causal+padding attention masking.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f"""
            <div class="cn-card">
                <div class="cn-card-title">GRU4Rec (RNN Baseline)</div>
                <p class="cn-muted">
                    Padding-invariant unidirectional GRU
                    (<code>L={gru4rec_cfg['max_seq_len']}</code>, <code>D={gru4rec_cfg['embedding_dim']}</code>,
                    <code>{gru4rec_cfg['num_layers']}</code> layer, <code>dropout={gru4rec_cfg['dropout']}</code>).<br/>
                    <strong>Controlled differences from Hidasi et al. (2016):</strong><br/>
                    1) Left-padded user histories <code>(B, L)</code> instead of session-parallel hidden carry.<br/>
                    2) External embedding &amp; output dropout because <code>num_layers=1</code>.<br/>
                    3) Adam + sampled BCE over dot-product logits matching SASRec instead of TOP1/BPR.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            """
            <div class="cn-card">
                <div class="cn-card-title">Popularity (Frequency Baseline)</div>
                <p class="cn-muted">
                    Pure Python/NumPy global frequency baseline counting interactions strictly on
                    training sequences. Excludes seen history &amp; <code>PAD_ID=0</code>, breaks ties
                    deterministically by ascending <code>item_id</code>, and acts as the automatic
                    cold-start fallback for empty watch histories.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Academic References")
    st.markdown(
        """
        1. **Kang, W.-C., & McAuley, J. (2018).** *Self-Attentive Sequential Recommendation.* IEEE International Conference on Data Mining (ICDM).
        2. **Hidasi, B., Karatzoglou, A., Baltrunas, L., & Tikk, D. (2016).** *Session-based Recommendations with Recurrent Neural Networks.* International Conference on Learning Representations (ICLR).
        3. **Harper, F. M., & Konstan, J. A. (2015).** *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems (TiiS), 5(4), 1–19.
        4. **Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017).** *Attention Is All You Need.* Advances in Neural Information Processing Systems (NeurIPS).
        5. **Sun, F., Liu, J., Wu, J., Pei, C., Lin, X., Ou, W., & Jiang, P. (2019).** *BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer.* ACM International Conference on Information and Knowledge Management (CIKM).
        """
    )

    st.divider()
    st.markdown(
        f"**Source Code Repository:** [CineNext AI on GitHub]({_GITHUB_REPO_URL})"
    )


if __name__ == "__main__":
    main()
