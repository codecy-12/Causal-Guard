#!/usr/bin/env python3
"""Build labelled CDEA transition samples from a directory of MAPG graphs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from causal_guard.dataset import build_dataset_from_mapg_dir, summarize_transition_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapg-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--phase", default="train")
    parser.add_argument("--no-corruptions", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    samples = build_dataset_from_mapg_dir(
        args.mapg_dir,
        args.output,
        phase=args.phase,
        include_corruptions=not args.no_corruptions,
        limit=args.limit,
    )
    print(json.dumps(summarize_transition_dataset(samples), indent=2))


if __name__ == "__main__":
    main()
