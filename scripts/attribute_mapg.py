#!/usr/bin/env python3
"""Run Stage III root-cause attribution over a MAPG and suspicious edges."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from causal_guard.attribution import AttributionConfig, HeuristicProxy, LLMProxyClient, MAPGAttributor
from causal_guard.io import load_mapg, read_json, write_json
from causal_guard.schema import SuspiciousTransition


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", required=True)
    parser.add_argument("--suspicious", required=True, help="JSON list of SuspiciousTransition objects.")
    parser.add_argument("--task", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--local-proxy", action="store_true", help="Use the deterministic offline heuristic proxy.")
    args = parser.parse_args()

    graph = load_mapg(args.graph)
    rows = read_json(args.suspicious)
    suspicious = [SuspiciousTransition.from_dict(row) for row in rows]  # type: ignore[union-attr]
    proxy = HeuristicProxy() if args.local_proxy else LLMProxyClient.from_env()
    result = MAPGAttributor(AttributionConfig()).attribute(graph, suspicious, task=args.task, proxy=proxy)
    write_json(args.output, result.to_dict())
    print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
