# Project: CineNext AI — Team 39
# File: app/pages/2_Evaluation.py
# Owner: @frontend
# AI Model: Gemini 4 Hydrogen (XHigh)
# Responsible Student: Quách Tú Mỹ
# Purpose: Page 3 — Verified Model Evaluation, Training Curves, Sweeps, and Error Analysis

import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import streamlit as st
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.apply_theme import apply_theme


def _load_json(path: Path) -> dict[str, Any]:
    """Load a UTF-8 JSON file from disk."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_yaml(path: Path) -> dict[str, Any]:
    """Load a UTF-8 YAML configuration file."""
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _format_mean_std(mean_val: float, std_val: float, num_seeds: int) -> str:
    """Format mean ± std cleanly when num_seeds > 1."""
    if num_seeds <= 1:
        return f"{mean_val:.4f}"
    return f"{mean_val:.4f} ± {std_val:.4f}"


def _build_breakdown_df(section: dict[str, Any], bucket_order: list[str]) -> pd.DataFrame:
    """Convert an error_analysis.json stratified section into a display DataFrame."""
    rows: list[dict[str, Any]] = []
    for key in bucket_order:
        bucket = section[key]
        rows.append(
            {
                "Segment": bucket["label"],
                "Users": int(bucket["user_count"]),
                "Popularity HR@10": round(float(bucket["popularity"]["hr10"]), 4),
                "GRU4Rec HR@10": round(float(bucket["gru4rec"]["hr10"]), 4),
                "SASRec HR@10": round(float(bucket["sasrec"]["hr10"]), 4),
                "Popularity NDCG@10": round(float(bucket["popularity"]["ndcg10"]), 4),
                "GRU4Rec NDCG@10": round(float(bucket["gru4rec"]["ndcg10"]), 4),
                "SASRec NDCG@10": round(float(bucket["sasrec"]["ndcg10"]), 4),
            }
        )
    return pd.DataFrame(rows)


def _collect_early_stop_notes(exp_dir: Path, model_prefix: str) -> list[str]:
    """Read per-seed final run summaries dynamically to report exact stopping epochs."""
    notes: list[str] = []
    for path in sorted(exp_dir.glob(f"{model_prefix}_final_seed*_summary.json")):
        data = _load_json(path)
        notes.append(
            f"seed {data['seed']}: best epoch {data['best_epoch']} / ran {data['epochs_ran']} epochs"
        )
    return notes


def main() -> None:
    """Render CineNext AI Page 3: Verified Model Evaluation."""
    st.set_page_config(
        page_title="CineNext AI — Model Evaluation",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_theme()

    exp_dir = REPO_ROOT / "experiments"
    fig_dir = exp_dir / "figures"

    comparison = _load_json(exp_dir / "model_comparison.json")
    comparison_df = pd.read_csv(exp_dir / "model_comparison.csv")
    sweep_df = pd.read_csv(exp_dir / "hyperparameter_sweep.csv")
    error_data = _load_json(exp_dir / "error_analysis.json")
    sasrec_cfg = _load_yaml(REPO_ROOT / "configs" / "sasrec.yaml")
    gru4rec_cfg = _load_yaml(REPO_ROOT / "configs" / "gru4rec.yaml")

    summary = comparison["summary"]
    sas = summary["sasrec"]
    gru = summary["gru4rec"]
    pop = summary["popularity"]

    hr_gain_pct = ((sas["test_hr10_mean"] - gru["test_hr10_mean"]) / gru["test_hr10_mean"]) * 100.0
    ndcg_gain_pct = (
        (sas["test_ndcg10_mean"] - gru["test_ndcg10_mean"]) / gru["test_ndcg10_mean"]
    ) * 100.0
    tail_bucket = error_data["by_target_popularity"]["tail"]
    tail_lift = float(tail_bucket["sasrec"]["hr10"]) / float(tail_bucket["gru4rec"]["hr10"])

    with st.sidebar:
        st.markdown("### 🎬 CineNext AI")
        st.caption("Team 39 • Hoàng Ngọc So & Quách Tú Mỹ")
        st.divider()
        st.caption(
            f"Held-out Test: {comparison['eligible_test_users']:,} users "
            f"({comparison['test_coverage_pct']:.2f}%)"
        )
        st.caption(f"Eval Device: {comparison['eval_device'].upper()} • ddof={comparison['std_ddof']}")

    st.title("Model Evaluation & Error Analysis")
    st.caption(
        "All metrics, hyperparameter sweeps, figures, and case studies below are loaded directly from "
        "verified Phase 5 experiment logs and held-out test artifacts."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "SASRec Test HR@10",
        f"{sas['test_hr10_mean']:.4f} ± {sas['test_hr10_std']:.4f}",
        delta=f"Val {sas['val_hr10_mean']:.4f} • 3 seeds",
        delta_color="off",
    )
    k2.metric(
        "SASRec Test NDCG@10",
        f"{sas['test_ndcg10_mean']:.4f} ± {sas['test_ndcg10_std']:.4f}",
        delta=f"Val {sas['val_ndcg10_mean']:.4f} • 3 seeds",
        delta_color="off",
    )
    k3.metric(
        "Gain vs. GRU4Rec",
        f"+{hr_gain_pct:.1f}% HR@10",
        delta=f"+{ndcg_gain_pct:.1f}% NDCG@10",
        delta_color="off",
    )
    k4.metric(
        "Long-Tail Item Lift",
        f"{tail_lift:.2f}x vs GRU4Rec",
        delta=f"Tail HR@10 {tail_bucket['sasrec']['hr10']:.4f} vs {tail_bucket['gru4rec']['hr10']:.4f}",
        delta_color="off",
    )

    tab_comp, tab_curves, tab_err = st.tabs(
        ["Model Comparison", "Training Curves & Sweeps", "Error Analysis"]
    )

    with tab_comp:
        st.subheader("Final Multi-Seed Summary (Mean ± Std)")
        summary_rows = []
        for key, label in (
            ("popularity", "Popularity"),
            ("gru4rec", "GRU4Rec"),
            ("sasrec", "SASRec"),
        ):
            entry = summary[key]
            n_seeds = int(entry["num_seeds"])
            summary_rows.append(
                {
                    "Model": label,
                    "Seeds": ", ".join(str(s) for s in entry["seeds"]),
                    "Val HR@10": _format_mean_std(
                        entry["val_hr10_mean"], entry["val_hr10_std"], n_seeds
                    ),
                    "Val NDCG@10": _format_mean_std(
                        entry["val_ndcg10_mean"], entry["val_ndcg10_std"], n_seeds
                    ),
                    "Test HR@10": _format_mean_std(
                        entry["test_hr10_mean"], entry["test_hr10_std"], n_seeds
                    ),
                    "Test NDCG@10": _format_mean_std(
                        entry["test_ndcg10_mean"], entry["test_ndcg10_std"], n_seeds
                    ),
                    "CPU ms/user": _format_mean_std(
                        entry["cpu_ms_per_user_mean"], entry["cpu_ms_per_user_std"], n_seeds
                    ),
                    "Best Checkpoint": entry["best_checkpoint"],
                }
            )
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

        with st.expander("Per-Seed Raw Run Metrics (model_comparison.csv)"):
            st.dataframe(comparison_df, use_container_width=True, hide_index=True)

        st.image(
            str(fig_dir / "model_comparison.png"),
            caption=(
                f"Held-out test HR@10 and NDCG@10 across {comparison['eligible_test_users']:,} "
                "MovieLens 1M users (mean ± std across seeds 42, 123, 2026)."
            ),
            use_container_width=True,
        )

        st.subheader("Final Tuned Model Hyperparameters (YAML)")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**SASRec (`configs/sasrec.yaml`)**")
            st.json(sasrec_cfg)
        with c2:
            st.markdown("**GRU4Rec (`configs/gru4rec.yaml`)**")
            st.json(gru4rec_cfg)

    with tab_curves:
        st.subheader("Training Dynamics (3-Seed Final Runs)")
        sas_notes = _collect_early_stop_notes(exp_dir, "sasrec")
        gru_notes = _collect_early_stop_notes(exp_dir, "gru4rec")
        st.image(
            str(fig_dir / "training_curves.png"),
            caption=(
                "Training sampled BCE loss and validation NDCG@10 across epochs. "
                f"SASRec early-stopped cleanly ({'; '.join(sas_notes)}; mean/std band averages "
                f"remaining active seeds after earliest stop). GRU4Rec: {'; '.join(gru_notes)}."
            ),
            use_container_width=True,
        )

        st.subheader("Controlled Validation OFAT Sweep (Seed 42, Val Split Only)")
        st.image(
            str(fig_dir / "hyperparameter_sweep.png"),
            caption=(
                "One-factor-at-a-time validation NDCG@10 sweep over max_seq_len (L), "
                "embedding/hidden dim (D), and dropout rate. Both models converged on "
                "L=200, D=128, dropout=0.2."
            ),
            use_container_width=True,
        )

        sweep_filter = st.selectbox(
            "Filter sweep table by model",
            options=["All", "sasrec", "gru4rec"],
            key="eval_sweep_filter",
        )
        view_sweep = (
            sweep_df if sweep_filter == "All" else sweep_df[sweep_df["model"] == sweep_filter]
        )
        st.dataframe(view_sweep, use_container_width=True, hide_index=True)

    with tab_err:
        st.subheader("Stratified Held-Out Test Error Analysis")
        st.image(
            str(fig_dir / "error_analysis.png"),
            caption=(
                "Canonical best checkpoints evaluated on held-out test interactions "
                f"({error_data['overall']['eligible_users']:,} eligible users)."
            ),
            use_container_width=True,
        )

        outcomes = error_data["sasrec_vs_gru4rec_outcomes"]
        tier_stats = error_data["popularity_tier_stats"]
        st.markdown("**SASRec vs. GRU4Rec Outcome Partition**")
        o1, o2, o3, o4 = st.columns(4)
        o1.metric(
            "Both Hit",
            f"{outcomes['both_hit']['count']:,}",
            delta=f"{outcomes['both_hit']['pct']:.2f}%",
            delta_color="off",
        )
        o2.metric(
            "SASRec Only Hit",
            f"{outcomes['sasrec_only_hit']['count']:,}",
            delta=f"{outcomes['sasrec_only_hit']['pct']:.2f}%",
            delta_color="off",
        )
        o3.metric(
            "GRU4Rec Only Hit",
            f"{outcomes['gru4rec_only_hit']['count']:,}",
            delta=f"{outcomes['gru4rec_only_hit']['pct']:.2f}%",
            delta_color="off",
        )
        o4.metric(
            "Both Miss",
            f"{outcomes['both_miss']['count']:,}",
            delta=f"{outcomes['both_miss']['pct']:.2f}%",
            delta_color="off",
        )

        st.markdown("**By User Training History Length**")
        st.dataframe(
            _build_breakdown_df(error_data["by_history_length"], ["short", "medium", "long"]),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("**By Target Movie Popularity Tier**")
        st.caption(
            f"Tier item counts: Head = {tier_stats['head_items']} items "
            f"(≥ {tier_stats['head_min_train_count']} train interactions), "
            f"Mid = {tier_stats['mid_items']} items "
            f"(≥ {tier_stats['mid_min_train_count']}), "
            f"Tail = {tier_stats['tail_items']} items."
        )
        st.dataframe(
            _build_breakdown_df(error_data["by_target_popularity"], ["head", "mid", "tail"]),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("**By Genre Consistency vs. Genre Shift (Last 5 Movies → Target)**")
        st.dataframe(
            _build_breakdown_df(
                error_data["by_genre_shift"], ["consistent_genre", "genre_shift"]
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Anonymized Case Study Inspector")
        case_group_label = st.radio(
            "Case Study Group",
            ["SASRec Wins, GRU4Rec Fails", "GRU4Rec Wins, SASRec Fails"],
            horizontal=True,
            key="eval_case_group",
        )
        group_key = (
            "sasrec_wins_gru4rec_fails"
            if case_group_label == "SASRec Wins, GRU4Rec Fails"
            else "gru4rec_wins_sasrec_fails"
        )
        cases = error_data["case_studies"][group_key]
        case_idx = st.selectbox(
            "Select Case Study",
            options=list(range(len(cases))),
            format_func=lambda idx: (
                f"Case #{idx + 1} — User #{cases[idx]['user_id']} • "
                f"Target: {cases[idx]['target_movie']['title']} "
                f"(SASRec #{cases[idx]['sasrec_rank']} vs GRU4Rec #{cases[idx]['gru4rec_rank']})"
            ),
            key="eval_case_idx",
        )
        case = cases[case_idx]

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("History Length", f"{case['history_len']} movies")
        r2.metric("SASRec Rank", f"#{case['sasrec_rank']}")
        r3.metric("GRU4Rec Rank", f"#{case['gru4rec_rank']}")
        r4.metric("Popularity Rank", f"#{case['popularity_rank']}")

        st.markdown(
            f"**Ground-Truth Held-Out Target:** `{case['target_movie']['title']}` "
            f"({case['target_movie']['genres']}) — "
            f"{case['target_movie']['train_count']} training interactions"
        )

        c_hist, c_pred = st.columns(2)
        with c_hist:
            st.markdown("**Recent 5 Chronological Movies**")
            recent_df = pd.DataFrame(
                [
                    {
                        "Order": idx + 1,
                        "Title": m["title"],
                        "Genres": m["genres"],
                    }
                    for idx, m in enumerate(case["recent_5_movies"])
                ]
            )
            st.dataframe(recent_df, use_container_width=True, hide_index=True)
        with c_pred:
            st.markdown("**Model Top-3 Predictions**")
            pred_df = pd.DataFrame(
                {
                    "Rank": [1, 2, 3],
                    "SASRec Top-3": case["sasrec_top3"],
                    "GRU4Rec Top-3": case["gru4rec_top3"],
                }
            )
            st.dataframe(pred_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
