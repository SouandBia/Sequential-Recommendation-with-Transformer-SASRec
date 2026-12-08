# Project: CineNext AI — Team 39
# File: app/pages/1_Recommendations.py
# Owner: @frontend
# AI Model: Gemini 4 Hydrogen (XHigh)
# Responsible Student: Quách Tú Mỹ
# Purpose: Page 2 — Interactive Movie Recommendations with chronological editor and 3-model comparison

import html
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.apply_theme import apply_theme
from src.inference.recommend_movies import load_inference_artifacts, recommend_movies

_MODEL_LABELS = {
    "sasrec": "SASRec (Self-Attention)",
    "gru4rec": "GRU4Rec (RNN Baseline)",
    "popularity": "Popularity (Global Baseline)",
}
_SCIFI_RAW_IDS = (260, 1196, 1240, 589, 2571)
_DRAMA_RAW_IDS = (912, 1307, 215, 1721, 2858)
_MAX_EDITOR_ROWS_DEFAULT = 25


@st.cache_resource(show_spinner="Loading CineNext AI CPU checkpoints...")
def _get_artifacts() -> dict[str, Any]:
    """Load and cache CPU inference artifacts across reruns."""
    return load_inference_artifacts(
        data_dir=REPO_ROOT / "data" / "processed",
        checkpoint_dir=REPO_ROOT / "checkpoints",
        device="cpu",
    )


def _resolve_preset_ids(catalog: pd.DataFrame, raw_ids: tuple[int, ...]) -> list[int]:
    """Map raw MovieLens MovieIDs to internal item IDs in catalog order."""
    raw_to_item = dict(zip(catalog["raw_movie_id"].astype(int), catalog["item_id"].astype(int)))
    return [raw_to_item[rid] for rid in raw_ids if rid in raw_to_item]


def _set_history(new_history: list[int]) -> None:
    """Replace watch history in session state and mark results ready for refresh."""
    st.session_state["rec_history"] = list(new_history)
    st.session_state["rec_dirty"] = True


def _add_movie_to_history(item_id: int | None) -> None:
    """Append selected movie ID as the most recent item in watch history."""
    if item_id is None:
        return
    history = list(st.session_state.get("rec_history", []))
    if item_id in history:
        st.session_state["rec_editor_notice"] = "Selected movie is already in the watch sequence."
        return
    history.append(int(item_id))
    st.session_state["rec_history"] = history
    st.session_state["rec_dirty"] = True
    st.session_state["rec_editor_notice"] = None


def _move_history_item(idx: int, delta: int) -> None:
    """Swap a watch-history item earlier (delta=-1) or later (delta=+1)."""
    history = list(st.session_state.get("rec_history", []))
    target = idx + delta
    if 0 <= idx < len(history) and 0 <= target < len(history):
        history[idx], history[target] = history[target], history[idx]
        st.session_state["rec_history"] = history
        st.session_state["rec_dirty"] = True


def _remove_history_item(idx: int) -> None:
    """Remove item at index idx from watch history."""
    history = list(st.session_state.get("rec_history", []))
    if 0 <= idx < len(history):
        history.pop(idx)
        st.session_state["rec_history"] = history
        st.session_state["rec_dirty"] = True


def _run_generation(
    history: list[int],
    view_mode: str,
    selected_model: str,
    artifacts: dict[str, Any],
) -> dict[str, Any]:
    """Run single-model or 3-model side-by-side CPU inference."""
    if view_mode == "Side-by-Side 3-Model Comparison":
        results = {
            name: recommend_movies(history, name, artifacts, top_k=10, exclude_seen=True)
            for name in ("sasrec", "gru4rec", "popularity")
        }
        return {"mode": "compare", "results": results}

    res = recommend_movies(history, selected_model, artifacts, top_k=10, exclude_seen=True)
    return {"mode": "single", "results": {selected_model: res}}


def _render_genre_pills(genres_str: str) -> str:
    """Build escaped HTML genre pill tags."""
    parts = [g.strip() for g in str(genres_str).split("|") if g.strip()]
    return "".join(f'<span class="cn-genre-pill">{html.escape(part)}</span>' for part in parts)


def _render_result_column(res: dict[str, Any], header_label: str) -> None:
    """Render one model's fallback status, CPU latency, and Top-10 cinematic cards."""
    st.markdown(f"#### {header_label}")

    if res["fallback_used"] and res["fallback_reason"]:
        st.warning(res["fallback_reason"], icon="⚠️")

    m1, m2, m3 = st.columns(3)
    m1.metric("Model Used", res["model_used"].upper())
    m2.metric("CPU Latency", f"{res['latency_ms']:.2f} ms")
    m3.metric(
        "Window Used",
        f"{res['truncated_to']} / {res['valid_history_count']}",
    )

    recs = res["recommendations"]
    if not recs:
        st.info("No unseen recommendations remain in catalog.")
        return

    for rec in recs:
        title_esc = html.escape(str(rec["title"]))
        pills_html = _render_genre_pills(rec["genres"])
        st.markdown(
            f"""
            <div class="cn-rec-card">
                <div class="cn-rec-header">
                    <div class="cn-rec-title">
                        <span class="cn-rank-badge">#{rec['rank']}</span>{title_esc}
                    </div>
                    <div class="cn-rec-score cn-mono">{rec['score']:.3f}</div>
                </div>
                <div style="margin-top:6px;">{pills_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander(f"Tabular View — {header_label}"):
        df = pd.DataFrame(recs)[["rank", "item_id", "raw_movie_id", "title", "genres", "score"]]
        st.dataframe(df, use_container_width=True, hide_index=True)


def main() -> None:
    """Render CineNext AI Page 2: Interactive Movie Recommendations."""
    st.set_page_config(
        page_title="CineNext AI — Movie Recommendations",
        page_icon="🎥",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_theme()

    artifacts = _get_artifacts()
    catalog: pd.DataFrame = artifacts["movies_catalog"]
    lookup: dict[int, dict[str, Any]] = artifacts["movie_lookup"]
    splits: dict[str, dict[str, Any]] = artifacts["splits"]
    sample_users: list[str] = artifacts["sample_users"]

    scifi_preset = _resolve_preset_ids(catalog, _SCIFI_RAW_IDS)
    drama_preset = _resolve_preset_ids(catalog, _DRAMA_RAW_IDS)

    if "rec_history" not in st.session_state:
        st.session_state["rec_history"] = list(scifi_preset)
    if "rec_dirty" not in st.session_state:
        st.session_state["rec_dirty"] = False
    if "rec_editor_notice" not in st.session_state:
        st.session_state["rec_editor_notice"] = None
    if "rec_output" not in st.session_state:
        st.session_state["rec_output"] = _run_generation(
            history=st.session_state["rec_history"],
            view_mode="Single Model",
            selected_model="sasrec",
            artifacts=artifacts,
        )

    with st.sidebar:
        st.markdown("### 🎬 CineNext AI")
        st.caption("Team 39 • Hoàng Ngọc So & Quách Tú Mỹ")
        st.divider()
        st.caption(
            f"CPU Inference • {artifacts['num_items']:,} Movies • "
            f"Max Seq Len: {artifacts['max_seq_lens']['sasrec']}"
        )

    st.title("Movie Recommendations")
    st.caption(
        "Build or load a chronological watch history (oldest → most recent) and score all "
        f"{artifacts['num_items']:,} MovieLens 1M movies on CPU."
    )

    left_col, right_col = st.columns([1.05, 1.35], gap="large")

    with left_col:
        st.subheader("Chronological Watch History Builder")

        input_mode = st.radio(
            "History Input Mode",
            ["Build Custom History", "Load Existing MovieLens User"],
            horizontal=True,
            key="rec_input_mode",
        )

        st.markdown("**Quick Demo Presets**")
        p1, p2, p3 = st.columns(3)
        p1.button(
            "Sci-Fi Action Sequence",
            key="preset_scifi",
            on_click=_set_history,
            args=(scifi_preset,),
            use_container_width=True,
        )
        p2.button(
            "Classic Drama & Romance",
            key="preset_drama",
            on_click=_set_history,
            args=(drama_preset,),
            use_container_width=True,
        )
        p3.button(
            "Cold-Start Empty History",
            key="preset_empty",
            on_click=_set_history,
            args=([],),
            use_container_width=True,
        )

        if input_mode == "Load Existing MovieLens User":
            with st.container(border=True):
                selected_uid = st.selectbox(
                    "Select MovieLens 1M User ID",
                    options=sample_users,
                    index=0,
                    key="rec_user_select",
                )
                user_train = [int(x) for x in splits[selected_uid]["train"]]
                st.caption(
                    f"User #{selected_uid} chronological train sequence: {len(user_train)} movies"
                )
                preview_slice = user_train[-8:]
                preview_offset = len(user_train) - len(preview_slice)
                preview_lines = [
                    f"{preview_offset + idx + 1}. {lookup.get(iid, {}).get('title', f'Item {iid}')} "
                    f"({lookup.get(iid, {}).get('genres', '')})"
                    for idx, iid in enumerate(preview_slice)
                ]
                st.text("\n".join(preview_lines))
                st.button(
                    "Load User History into Editor",
                    key="btn_load_user",
                    on_click=_set_history,
                    args=(user_train,),
                    use_container_width=True,
                )

        with st.container(border=True):
            search_query = st.text_input(
                "Search MovieLens 1M catalog (title or genre)",
                placeholder="e.g., Toy Story, Sci-Fi, Casablanca, 1999...",
                key="rec_movie_search",
            ).strip()

            if search_query:
                mask = catalog["title"].str.contains(
                    search_query, case=False, na=False, regex=False
                ) | catalog["genres"].str.contains(
                    search_query, case=False, na=False, regex=False
                )
                filtered = catalog[mask]
            else:
                filtered = catalog

            st.caption(f"Showing {len(filtered):,} of {len(catalog):,} catalog movies")
            options = filtered["item_id"].tolist()
            if options:
                selected_item_id = st.selectbox(
                    "Select movie to append (as most recent)",
                    options=options,
                    format_func=lambda iid: f"{lookup[iid]['title']} [{lookup[iid]['genres']}]",
                    key="rec_movie_picker",
                )
            else:
                selected_item_id = None
                st.info("No catalog movies match that filter.")

            st.button(
                "+ Add Movie to Sequence",
                key="btn_add_movie",
                on_click=_add_movie_to_history,
                args=(selected_item_id,),
                disabled=(selected_item_id is None),
                use_container_width=True,
            )

        if st.session_state.get("rec_editor_notice"):
            st.info(st.session_state["rec_editor_notice"])

        history: list[int] = list(st.session_state["rec_history"])
        hdr_l, hdr_r = st.columns([2, 1])
        hdr_l.markdown(f"**Watch Sequence ({len(history)} items • Oldest 1 → Most Recent {len(history)})**")
        hdr_r.button(
            "Clear All",
            key="btn_clear_history",
            on_click=_set_history,
            args=([],),
            disabled=(len(history) == 0),
            use_container_width=True,
        )

        if len(history) > 200:
            st.info(
                f"History has {len(history)} movies. Neural models score the most recent 200 items "
                f"while excluding all {len(history)} watched movies from recommendations."
            )

        if not history:
            st.info(
                "Empty watch history — clicking Generate Recommendations with SASRec or GRU4Rec "
                "will demonstrate the automatic Popularity cold-start fallback."
            )
        else:
            show_all = False
            if len(history) > _MAX_EDITOR_ROWS_DEFAULT:
                show_all = st.checkbox(
                    f"Show all {len(history)} items in editor (default shows most recent {_MAX_EDITOR_ROWS_DEFAULT})",
                    value=False,
                    key="rec_show_all_rows",
                )
            start_idx = 0 if show_all else max(0, len(history) - _MAX_EDITOR_ROWS_DEFAULT)
            if start_idx > 0:
                st.caption(
                    f"Earlier items #1–#{start_idx} remain in chronological history and are masked from output."
                )

            for idx in range(start_idx, len(history)):
                item_id = history[idx]
                meta = lookup.get(item_id, {"title": f"Item {item_id}", "genres": ""})
                c_txt, c_up, c_dn, c_rm = st.columns([5.2, 0.9, 0.9, 0.9])
                c_txt.markdown(f"**{idx + 1}.** {meta['title']}  \n`{meta['genres']}`")
                c_up.button(
                    "↑",
                    key=f"move_up_{idx}",
                    on_click=_move_history_item,
                    args=(idx, -1),
                    disabled=(idx == 0),
                    help="Move earlier",
                )
                c_dn.button(
                    "↓",
                    key=f"move_dn_{idx}",
                    on_click=_move_history_item,
                    args=(idx, 1),
                    disabled=(idx == len(history) - 1),
                    help="Move more recent",
                )
                c_rm.button(
                    "✕",
                    key=f"remove_{idx}",
                    on_click=_remove_history_item,
                    args=(idx,),
                    help="Remove movie",
                )

    with right_col:
        st.subheader("Next-Movie Predictions")

        view_mode = st.radio(
            "Recommendation View",
            ["Single Model", "Side-by-Side 3-Model Comparison"],
            horizontal=True,
            key="rec_view_mode",
        )

        selected_model = "sasrec"
        if view_mode == "Single Model":
            selected_model = st.selectbox(
                "Select Recommendation Model",
                options=["sasrec", "gru4rec", "popularity"],
                format_func=lambda m: _MODEL_LABELS[m],
                key="rec_model_select",
            )

        if st.button(
            "Generate Recommendations",
            type="primary",
            key="btn_generate_recs",
            use_container_width=True,
        ):
            st.session_state["rec_output"] = _run_generation(
                history=list(st.session_state["rec_history"]),
                view_mode=view_mode,
                selected_model=selected_model,
                artifacts=artifacts,
            )
            st.session_state["rec_dirty"] = False

        if st.session_state.get("rec_dirty"):
            st.caption(
                "Watch history changed — click **Generate Recommendations** above to update predictions."
            )

        output = st.session_state["rec_output"]
        if output["mode"] == "compare":
            results_map = output["results"]
            c_sas, c_gru, c_pop = st.columns(3, gap="medium")
            with c_sas:
                _render_result_column(results_map["sasrec"], "SASRec")
            with c_gru:
                _render_result_column(results_map["gru4rec"], "GRU4Rec")
            with c_pop:
                _render_result_column(results_map["popularity"], "Popularity")

            sas_ids = {r["item_id"] for r in results_map["sasrec"]["recommendations"]}
            gru_ids = {r["item_id"] for r in results_map["gru4rec"]["recommendations"]}
            pop_ids = {r["item_id"] for r in results_map["popularity"]["recommendations"]}
            st.caption(
                f"Top-10 Overlap: SASRec ∩ GRU4Rec = {len(sas_ids & gru_ids)}/10 • "
                f"SASRec ∩ Popularity = {len(sas_ids & pop_ids)}/10 • "
                f"GRU4Rec ∩ Popularity = {len(gru_ids & pop_ids)}/10"
            )
        else:
            only_key = next(iter(output["results"]))
            _render_result_column(output["results"][only_key], _MODEL_LABELS[only_key])


if __name__ == "__main__":
    main()
