#!/usr/bin/env python3
"""Build a Multi-Agent Provenance Graph (MAPG) from runtime event logs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from causal_guard.io import load_runtime_events, save_mapg
from causal_guard.mapg import MAPGBuilder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", required=True, help="Runtime event JSONL file.")
    parser.add_argument("--task-content", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--topology", default=None)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument(
        "--chunk-strategy",
        default="structure_aware",
        choices=("fixed_token", "sentence", "paragraph", "recursive", "semantic", "structure_aware"),
    )
    args = parser.parse_args()

    events = load_runtime_events(args.logs)
    graph = MAPGBuilder(
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        chunk_strategy=args.chunk_strategy,
    ).build(events, task_content=args.task_content, topology=args.topology)
    save_mapg(graph, args.output_dir)
    print(json.dumps({"trace_id": graph.trace_id, "nodes": len(graph.nodes), "edges": len(graph.edges)}))


if __name__ == "__main__":
    main()
