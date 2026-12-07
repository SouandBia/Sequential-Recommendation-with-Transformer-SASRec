# Project: CineNext AI — Team 39
# File: scripts/evaluate.py
# Owner: @evaluation
# AI Model: Gemini 4 Hydrogen (XHigh)
# Responsible Student: Quách Tú Mỹ
# Purpose: CLI evaluation orchestrator for saved baseline and neural checkpoints

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluate_model import evaluate_model
from src.models.gru4rec import GRU4Rec
from src.models.popularity import PopularityRecommender
from src.training.load_checkpoint import load_checkpoint


def _format_markdown_table(rows: list[dict[str, Any]]) -> str:
    """Format evaluation metrics into a concise Markdown comparison table."""
    lines = [
        "| Model | Split | HR@10 | NDCG@10 | Eligible | Coverage (%) | ms/user |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['split']} | {row['hr10']:.4f} | {row['ndcg10']:.4f} | "
            f"{row['eligible_users']}/{row['total_users']} | "
            f"{row['coverage_pct']:.2f} | {row['inference_ms_per_user']:.4f} |"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for checkpoint evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate saved CineNext AI checkpoints.")
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["popularity", "gru4rec", "all"],
        help="Model checkpoint(s) to evaluate.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["val", "test", "both"],
        help="Dataset split(s) to evaluate (default: val).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Execution device for neural checkpoint evaluation (default: cpu).",
    )
    parser.add_argument(
        "--gru4rec-checkpoint",
        type=Path,
        default=REPO_ROOT / "checkpoints" / "gru4rec_seed42.pt",
        help="Path to GRU4Rec checkpoint (.pt).",
    )
    parser.add_argument(
        "--popularity-checkpoint",
        type=Path,
        default=REPO_ROOT / "checkpoints" / "popularity.json",
        help="Path to Popularity checkpoint (.json).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data" / "processed",
        help="Directory containing splits.json and item_mapping.json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "experiments" / "phase3_val_comparison.json",
        help="Output JSON path for comparison results.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Load saved checkpoints, evaluate fairly on requested splits, and save comparison JSON."""
    args = build_parser().parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda, but CUDA is not available.")

    with (args.data_dir / "splits.json").open("r", encoding="utf-8") as f:
        splits = json.load(f)
    with (args.data_dir / "item_mapping.json").open("r", encoding="utf-8") as f:
        item_mapping = json.load(f)

    num_items = int(item_mapping["num_items"])
    pad_id = int(item_mapping.get("pad_id", 0))
    split_names = ["val", "test"] if args.split == "both" else [args.split]
    models_to_eval = ["popularity", "gru4rec"] if args.model == "all" else [args.model]

    results: list[dict[str, Any]] = []

    if "popularity" in models_to_eval:
        pop_model = PopularityRecommender.load(args.popularity_checkpoint)
        for split_name in split_names:
            metrics = evaluate_model(
                model=pop_model,
                splits=splits,
                num_items=num_items,
                split_name=split_name,
                max_seq_len=100,
                device="cpu",
                pad_id=pad_id,
            )
            results.append({"model": "popularity", "device": "cpu", **metrics})

    if "gru4rec" in models_to_eval:
        ckpt = load_checkpoint(args.gru4rec_checkpoint, map_location=args.device)
        cfg = ckpt["config"]
        ckpt_num_items = int(ckpt["num_items"])
        ckpt_pad_id = int(ckpt.get("pad_id", pad_id))
        gru_model = GRU4Rec(
            num_items=ckpt_num_items,
            max_seq_len=int(cfg.get("max_seq_len", 100)),
            embedding_dim=int(cfg.get("embedding_dim", 64)),
            hidden_dim=int(cfg.get("hidden_dim", 64)),
            num_layers=int(cfg.get("num_layers", 1)),
            dropout=float(cfg.get("dropout", 0.2)),
            pad_id=ckpt_pad_id,
        )
        gru_model.load_state_dict(ckpt["model_state_dict"])
        gru_model.to(args.device)

        for split_name in split_names:
            metrics = evaluate_model(
                model=gru_model,
                splits=splits,
                num_items=ckpt_num_items,
                split_name=split_name,
                max_seq_len=int(cfg.get("max_seq_len", 100)),
                device=args.device,
                batch_size=int(cfg.get("eval_batch_size", 256)),
                pad_id=ckpt_pad_id,
            )
            results.append(
                {
                    "model": "gru4rec",
                    "device": args.device,
                    "best_epoch": int(ckpt["best_epoch"]),
                    "seed": int(ckpt["seed"]),
                    **metrics,
                }
            )

    payload = {
        "split_mode": args.split,
        "device": args.device,
        "num_items": num_items,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(_format_markdown_table(results))
    print(f"\nSaved evaluation comparison to {args.output}")


if __name__ == "__main__":
    main()
