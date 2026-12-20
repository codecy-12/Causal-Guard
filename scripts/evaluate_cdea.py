#!/usr/bin/env python3
"""Evaluate CDEA edge detection and agent-level AUC (top-3 mean aggregation)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from causal_guard.dataset import load_transition_samples
from causal_guard.evaluation import (
    evaluate_agent_level,
    evaluate_edge_detection,
    load_cdea_checkpoint,
    score_transition_samples,
)
from causal_guard.io import load_mapg, read_json, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapg-dir", required=True)
    parser.add_argument("--transitions", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--thresholds", help="Optional JSON threshold file; defaults to checkpoint thresholds.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--policy", default="recall_90")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    graphs = [load_mapg(path) for path in sorted(Path(args.mapg_dir).glob("*_graph.json"))]
    samples = load_transition_samples(args.transitions)
    model, tensorizer, thresholds = load_cdea_checkpoint(args.checkpoint, device=args.device)
    if args.thresholds:
        thresholds = read_json(args.thresholds)
    test_samples = [sample for sample in samples if sample.phase == "test"] or samples
    scored = score_transition_samples(
        model,
        tensorizer,
        graphs,
        test_samples,
        thresholds=thresholds,
        policy=args.policy,
        device=args.device,
    )
    report = {
        "edge_detection": evaluate_edge_detection(scored),
        "agent_level": evaluate_agent_level(scored, graphs, top_k=3),
        "threshold_policy": args.policy,
    }
    write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
