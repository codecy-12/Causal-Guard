#!/usr/bin/env python3
"""Convert legacy transition JSONL files to the current TransitionSample schema.

Legacy rows use ``history_graph`` and ``y_*`` label fields.  The current schema
uses ``history_node_ids``, ``history_edge_ids``, and the six label keys
``infeasible, structure, semantics, consistency, operation, calibration``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterator

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from causal_guard.io import iter_jsonl


def convert_row(row: dict[str, Any]) -> dict[str, Any]:
    legacy = dict(row.get("labels", {}))
    history = dict(row.get("history_graph", {}))
    infeasible = int(legacy.get("y_infeasible_edge", 0) or 0)
    labels = {
        "infeasible": infeasible,
        "structure": int(legacy.get("y_structural_anomaly", 0) or 0),
        "semantics": int(legacy.get("y_semantic_anomaly", 0) or 0),
        "consistency": int(legacy.get("y_consistency_anomaly", 0) or 0),
        "operation": int(
            legacy.get("y_operation_anomaly", 0)
            or legacy.get("y_unsafe_operation", 0)
            or legacy.get("y_unsafe_action", 0)
            or 0
        ),
        "calibration": infeasible,
        "source_introduction": int(legacy.get("y_source_intro", 0) or 0),
    }
    if legacy.get("hard_negative_type"):
        labels["corruption_type"] = legacy["hard_negative_type"]
    return {
        "sample_id": str(row.get("sample_id", "")),
        "trace_id": str(row.get("trace_id", "")),
        "task_id": str(row.get("task_id", row.get("trace_id", ""))),
        "topology": row.get("topology"),
        "attack_type": row.get("attack_type"),
        "phase": str(row.get("phase", "train")),
        "candidate_edge": dict(row.get("candidate_edge", {})),
        "labels": labels,
        "history_node_ids": list(history.get("node_ids", row.get("history_node_ids", []))),
        "history_edge_ids": list(history.get("edge_ids", row.get("history_edge_ids", []))),
    }


def convert_file(input_path: Path, output_path: Path, *, trace_ids: set[str] | None = None) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for row in iter_jsonl(input_path):
            if trace_ids is not None and str(row.get("trace_id")) not in trace_ids:
                continue
            handle.write(json.dumps(convert_row(row), ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--trace-ids", help="Optional file with one trace_id per line.")
    args = parser.parse_args()
    trace_ids = None
    if args.trace_ids:
        trace_ids = {
            line.strip()
            for line in Path(args.trace_ids).read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    count = convert_file(Path(args.input), Path(args.output), trace_ids=trace_ids)
    print(json.dumps({"rows": count, "output": args.output}))


if __name__ == "__main__":
    main()
