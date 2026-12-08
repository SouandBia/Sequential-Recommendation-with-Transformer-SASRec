# Project: CineNext AI — Team 39
# File: app/Home.py
# Owner: @frontend
# AI Model: Gemini 4 Hydrogen (XHigh)
# Responsible Student: Quách Tú Mỹ
# Purpose: Page 1 — Project Overview with verified MovieLens 1M KPIs, model results, and pipeline

import json
from pathlib import Path
import sys

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.apply_theme import apply_theme


def _load_json(path: Path) -> dict:
    """Load a UTF-8 JSON file from disk."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    """Render CineNext AI Page 1: Project Overview."""
    st.set_page_config(
        page_title="CineNext AI — Project Overview",
        page_icon="🎬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_theme()

    with st.sidebar:
        st.markdown("### 🎬 CineNext AI")
        st.caption("Team 39 • Hoàng Ngọc So & Quách Tú Mỹ")
        st.divider()
        st.caption("Dataset: MovieLens 1M")
        st.caption("Protocol: Leave-One-Out • Full-Catalog K=10")

    stats = _load_json(REPO_ROOT / "data" / "processed" / "dataset_stats.json")
    comparison = _load_json(REPO_ROOT / "experiments" / "model_comparison.json")
    summary = comparison["summary"]

    sas = summary["sasrec"]
    gru = summary["gru4rec"]
    pop = summary["popularity"]

    hr_rel_gain = ((sas["test_hr10_mean"] - gru["test_hr10_mean"]) / gru["test_hr10_mean"]) * 100.0
    ndcg_rel_gain = (
        (sas["test_ndcg10_mean"] - gru["test_ndcg10_mean"]) / gru["test_ndcg10_mean"]
    ) * 100.0
    hr_vs_pop = sas["test_hr10_mean"] / pop["test_hr10_mean"]
    ndcg_vs_pop = sas["test_ndcg10_mean"] / pop["test_ndcg10_mean"]

    st.markdown(
        """
        <div class="cn-hero">
            <span class="cn-badge cn-badge-indigo">Sequential Recommendation Benchmark • MovieLens 1M</span>
            <h1 class="cn-hero-title">CineNext AI — Sequential Movie Recommendation with Transformers</h1>
            <p class="cn-hero-sub">
                <strong>Team 39:</strong> Hoàng Ngọc So &amp; Quách Tú Mỹ &nbsp;|&nbsp;
                <strong>Research Question:</strong> Can self-attention-based sequential recommendation (SASRec)
                predict users' next movie interactions on MovieLens 1M more accurately than recurrent (GRU4Rec)
                and popularity-based methods?
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("MovieLens 1M Dataset Snapshot")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Clean Interactions",
        f"{stats['clean_interactions_count']:,}",
        delta=f"{stats['train_interactions_count']:,} train • {stats['duplicates_removed']} dupes",
        delta_color="off",
    )
    k2.metric(
        "Users",
        f"{stats['num_users']:,}",
        delta=f"Median {stats['train_seq_len_stats']['median']:.0f} • Max {stats['total_seq_len_stats']['max']:,} seq",
        delta_color="off",
    )
    k3.metric(
        "Mapped Movies",
        f"{stats['num_items']:,}",
        delta=f"PAD_ID={stats['pad_id']} • Sparsity {stats['sparsity'] * 100:.2f}%",
        delta_color="off",
    )
    k4.metric(
        "Held-Out Test Coverage",
        f"{stats['test_coverage_pct']:.2f}%",
        delta=f"{stats['eligible_test_users']:,}/{stats['num_users']:,} ({stats['excluded_test_unseen']} unseen excluded)",
        delta_color="off",
    )

    st.subheader("Final Held-Out Test Performance (Full-Catalog K=10)")
    st.caption(
        f"Evaluated on CPU across {comparison['eligible_test_users']:,} eligible test users "
        f"({comparison['test_coverage_pct']:.2f}% coverage) and all {stats['num_items']:,} items. "
        f"SASRec improves over GRU4Rec by +{hr_rel_gain:.1f}% HR@10 and +{ndcg_rel_gain:.1f}% NDCG@10 "
        f"({hr_vs_pop:.1f}x HR@10 and {ndcg_vs_pop:.1f}x NDCG@10 over Popularity)."
    )

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            f"""
            <div class="cn-card-best">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <span class="cn-card-title">SASRec</span>
                    <span class="cn-badge cn-badge-emerald">Best Model • 3 Seeds</span>
                </div>
                <p class="cn-muted" style="margin:6px 0 12px 0;">
                    Test HR@10: <strong class="cn-mono" style="color:#10B981;">{sas['test_hr10_mean']:.4f} ± {sas['test_hr10_std']:.4f}</strong><br/>
                    Test NDCG@10: <strong class="cn-mono" style="color:#10B981;">{sas['test_ndcg10_mean']:.4f} ± {sas['test_ndcg10_std']:.4f}</strong><br/>
                    Val HR@10: <span class="cn-mono">{sas['val_hr10_mean']:.4f} ± {sas['val_hr10_std']:.4f}</span><br/>
                    CPU Latency: <span class="cn-mono">{sas['cpu_ms_per_user_mean']:.4f} ms/user</span>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f"""
            <div class="cn-card">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <span class="cn-card-title">GRU4Rec</span>
                    <span class="cn-badge cn-badge-indigo">RNN Baseline • 3 Seeds</span>
                </div>
                <p class="cn-muted" style="margin:6px 0 12px 0;">
                    Test HR@10: <strong class="cn-mono" style="color:#F1F5F9;">{gru['test_hr10_mean']:.4f} ± {gru['test_hr10_std']:.4f}</strong><br/>
                    Test NDCG@10: <strong class="cn-mono" style="color:#F1F5F9;">{gru['test_ndcg10_mean']:.4f} ± {gru['test_ndcg10_std']:.4f}</strong><br/>
                    Val HR@10: <span class="cn-mono">{gru['val_hr10_mean']:.4f} ± {gru['val_hr10_std']:.4f}</span><br/>
                    CPU Latency: <span class="cn-mono">{gru['cpu_ms_per_user_mean']:.4f} ms/user</span>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f"""
            <div class="cn-card">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <span class="cn-card-title">Popularity</span>
                    <span class="cn-badge cn-badge-violet">Non-Personalized</span>
                </div>
                <p class="cn-muted" style="margin:6px 0 12px 0;">
                    Test HR@10: <strong class="cn-mono" style="color:#F1F5F9;">{pop['test_hr10_mean']:.4f}</strong><br/>
                    Test NDCG@10: <strong class="cn-mono" style="color:#F1F5F9;">{pop['test_ndcg10_mean']:.4f}</strong><br/>
                    Val HR@10: <span class="cn-mono">{pop['val_hr10_mean']:.4f}</span><br/>
                    CPU Latency: <span class="cn-mono">{pop['cpu_ms_per_user_mean']:.4f} ms/user</span>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Model Summaries")
    a1, a2, a3 = st.columns(3)
    with a1:
        st.markdown(
            """
            <div class="cn-card">
                <div class="cn-card-title">SASRec (Self-Attention)</div>
                <p class="cn-muted">
                    2-layer Pre-LN causal Transformer encoder (2 heads, L=200, D=128) with right-aligned
                    positional embeddings for strict left-padding invariance and zero future leakage.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with a2:
        st.markdown(
            """
            <div class="cn-card">
                <div class="cn-card-title">GRU4Rec (Recurrent Baseline)</div>
                <p class="cn-muted">
                    1-layer unidirectional GRU (L=200, D=128) using packed sequences for left-padding
                    invariance and trained with the identical sampled BCE loss for fair comparison.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with a3:
        st.markdown(
            """
            <div class="cn-card">
                <div class="cn-card-title">Popularity (Frequency Baseline)</div>
                <p class="cn-muted">
                    Counts training interaction frequencies strictly without validation/test leakage.
                    Also powers transparent cold-start fallback when user watch history is empty.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("End-to-End Architecture Flow")
    f1, f2, f3, f4 = st.columns(4)
    flow_steps = [
        (
            f1,
            "01 • Data Ingestion",
            "MovieLens 1M ratings sorted by (timestamp, MovieID) with earliest deduplication.",
            "cn-badge-indigo",
        ),
        (
            f2,
            "02 • Zero-Leakage Split",
            "Train-only vocabulary (1..3,704), PAD_ID=0, chronological Leave-One-Out val & test.",
            "cn-badge-violet",
        ),
        (
            f3,
            "03 • GPU Training",
            "Sampled BCE loss on RTX 4060 AMP across OFAT validation sweep & seeds 42, 123, 2026.",
            "cn-badge-indigo",
        ),
        (
            f4,
            "04 • Eval & CPU Inference",
            "Full-catalog HR@10/NDCG@10 benchmarking and portable CPU Top-10 UI recommendations.",
            "cn-badge-emerald",
        ),
    ]
    for col, title, desc, badge_cls in flow_steps:
        with col:
            st.markdown(
                f"""
                <div class="cn-flow-step">
                    <span class="cn-badge {badge_cls}">{title}</span>
                    <p class="cn-muted" style="margin-top:10px;margin-bottom:0;">{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()
    nav1, nav2, nav3 = st.columns(3)
    with nav1:
        st.page_link("pages/1_Recommendations.py", label="🎬 Launch Movie Recommendations")
    with nav2:
        st.page_link("pages/2_Evaluation.py", label="📊 Explore Model Evaluation")
    with nav3:
        st.page_link("pages/3_About.py", label="ℹ️ About Team 39 & Methodology")


if __name__ == "__main__":
    main()
