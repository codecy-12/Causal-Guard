#!/usr/bin/env python3
"""Train CDEA with the paper's six-head objective and calibrate thresholds."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from causal_guard.cdea.calibration import calibrate_thresholds
from causal_guard.cdea.training import train_cdea
from causal_guard.dataset import load_transition_samples
from causal_guard.io import load_mapg, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapg-dir", required=True)
    parser.add_argument("--transitions", required=True)
    parser.add_argument("--output", required=True, help="Checkpoint path (e.g. runs/cdea/model.pt).")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--text-dim", type=int, default=128)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    graphs = [load_mapg(path) for path in sorted(Path(args.mapg_dir).glob("*_graph.json"))]
    samples = load_transition_samples(args.transitions)
    train_samples = [sample for sample in samples if sample.phase != "test"] or samples
    valid_samples = [sample for sample in samples if sample.phase == "valid"] or train_samples
    model, tensorizer, report = train_cdea(
        graphs,
        train_samples,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        text_dim=args.text_dim,
        device=device,
        max_samples=args.max_samples,
    )
    thresholds = calibrate_thresholds(
        model,
        tensorizer,
        graphs,
        valid_samples,
        device=device,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "tensorizer_config": {"text_dim": tensorizer.text_dim, "tool_vocab_size": tensorizer.tool_vocab_size},
            "model_config": {
                "hidden_dim": args.hidden_dim,
                "num_layers": args.num_layers,
                "attention_heads": 4,
                "history_layers": 1,
            },
            "thresholds": thresholds,
            "losses": report.losses,
        },
        output,
    )
    write_json(output.with_suffix(".thresholds.json"), thresholds)
    print(json.dumps({"checkpoint": str(output), "losses": report.losses, "thresholds": thresholds}, indent=2))


if __name__ == "__main__":
    main()
