#!/usr/bin/env python3
"""Build a minimal-impact recovery plan from an attributed causal graph."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from causal_guard.attribution import RootCauseCandidate
from causal_guard.io import load_mapg, read_json, write_json
from causal_guard.recovery import SurgicalRecoveryPlanner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", required=True)
    parser.add_argument("--attribution", required=True, help="Output JSON from attribute_mapg.py.")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    graph = load_mapg(args.graph)
    data = read_json(args.attribution)
    rows = data.get("root_causes", []) if isinstance(data, dict) else data  # type: ignore[union-attr]
    root_causes = [RootCauseCandidate.from_dict(row) for row in rows]
    plan = SurgicalRecoveryPlanner().build_plan(graph, root_causes)
    write_json(args.output, plan.to_dict())
    print(json.dumps(plan.to_dict(), indent=2))


if __name__ == "__main__":
    main()
