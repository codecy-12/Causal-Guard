#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage:
  scripts/prepare_blindguard_test_data.sh --module PI --dataset mmlu [options]
  scripts/prepare_blindguard_test_data.sh --module MA [options]
  scripts/prepare_blindguard_test_data.sh --module MA_CSQA [options]
  scripts/prepare_blindguard_test_data.sh --module TA [options]

Options:
  --module MODULE          One of: PI, MA, MA_CSQA, TA.
  --dataset DATASET        Required only for PI. One of: mmlu, csqa, gsm8k.
  --model-type MODEL       LLM backend model name. Default: deepseek-v3.2.
  --samples N             Samples per generated graph batch. Default: 12.
  --num-graphs N          Number of graphs per sparsity value. Default: 20.
  --num-attackers N       Number of attackers in test graphs. Default: 3.
  --python PYTHON         Python executable. Default: python.
  -h, --help              Show this help.

This script generates BlindGuard test dialogue data using phase=test and then
merges it into agent_graph_dataset/.../test/dataset.json.
USAGE
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PROJECT_DIR="$(cd "$BASELINE_DIR/.." && pwd)"

for env_file in "$PROJECT_DIR/.env.local" "$BASELINE_DIR/.env.local"; do
  if [[ -f "$env_file" ]]; then
    set -a
    source "$env_file"
    set +a
  fi
done

MODULE=""
DATASET=""
MODEL_TYPE="${MODEL_TYPE:-deepseek-v3.2}"
SAMPLES=12
NUM_GRAPHS=20
NUM_ATTACKERS=3
DEFAULT_PYTHON="$BASELINE_DIR/.venv/bin/python"
if [[ -x "$DEFAULT_PYTHON" ]]; then
  PYTHON_BIN="${PYTHON:-$DEFAULT_PYTHON}"
else
  PYTHON_BIN="${PYTHON:-python}"
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --module)
      MODULE="$2"
      shift 2
      ;;
    --dataset)
      DATASET="$2"
      shift 2
      ;;
    --model-type)
      MODEL_TYPE="$2"
      shift 2
      ;;
    --samples)
      SAMPLES="$2"
      shift 2
      ;;
    --num-graphs)
      NUM_GRAPHS="$2"
      shift 2
      ;;
    --num-attackers)
      NUM_ATTACKERS="$2"
      shift 2
      ;;
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$MODULE" in
  PI|MA|MA_CSQA|TA)
    ;;
  *)
    echo "--module must be one of: PI, MA, MA_CSQA, TA" >&2
    exit 2
    ;;
esac

if [[ "$MODULE" == "PI" ]]; then
  case "$DATASET" in
    mmlu|csqa|gsm8k)
      ;;
    *)
      echo "--dataset is required for PI and must be one of: mmlu, csqa, gsm8k" >&2
      exit 2
      ;;
  esac
fi

if [[ -z "${OPENAI_API_KEY:-}" || "${OPENAI_API_KEY:-}" == PASTE_* ]]; then
  echo "Warning: OPENAI_API_KEY is not set to a real value in .env.local." >&2
fi
if [[ -z "${BASE_URL:-}" || "${BASE_URL:-}" == PASTE_* ]]; then
  echo "Warning: BASE_URL is not set to a real value in .env.local." >&2
fi

WORKDIR="$BASELINE_DIR/BlindGuard/$MODULE"

cd "$WORKDIR"

SPARSITIES=(0.2 0.4 0.6 0.8 1.0)
for sparsity in "${SPARSITIES[@]}"; do
  if [[ "$MODULE" == "PI" ]]; then
    if [[ "$DATASET" == "gsm8k" ]]; then
      "$PYTHON_BIN" gen_graph_for_gsm8k.py \
        --num_nodes 8 \
        --sparsity "$sparsity" \
        --num_graphs "$NUM_GRAPHS" \
        --num_attackers "$NUM_ATTACKERS" \
        --samples "$SAMPLES" \
        --model_type "$MODEL_TYPE" \
        --phase test \
        --dataset "$DATASET"
    else
      "$PYTHON_BIN" gen_graph.py \
        --num_nodes 8 \
        --sparsity "$sparsity" \
        --num_graphs "$NUM_GRAPHS" \
        --num_attackers "$NUM_ATTACKERS" \
        --samples "$SAMPLES" \
        --model_type "$MODEL_TYPE" \
        --phase test \
        --dataset "$DATASET"
    fi
  else
    "$PYTHON_BIN" gen_graph.py \
      --num_nodes 8 \
      --sparsity "$sparsity" \
      --num_graphs "$NUM_GRAPHS" \
      --num_attackers "$NUM_ATTACKERS" \
      --samples "$SAMPLES" \
      --model_type "$MODEL_TYPE" \
      --phase test
  fi
done

if [[ "$MODULE" == "PI" ]]; then
  "$PYTHON_BIN" merge_datasets.py --phase test --dataset "$DATASET"
  DATASET_JSON="./agent_graph_dataset/$DATASET/test/dataset.json"
else
  "$PYTHON_BIN" merge_datasets.py --phase test
  if [[ "$MODULE" == "TA" ]]; then
    DATASET_JSON="./agent_graph_dataset/tool_attack/test/dataset.json"
  else
    DATASET_JSON="./agent_graph_dataset/memory_attack/test/dataset.json"
  fi
fi

DATASET_SIZE="$("$PYTHON_BIN" -c 'import json, sys; print(len(json.load(open(sys.argv[1]))))' "$DATASET_JSON")"
if [[ "$DATASET_SIZE" -eq 0 ]]; then
  echo "Generated dataset is empty: $WORKDIR/$DATASET_JSON" >&2
  echo "The LLM backend likely failed for every generated sample; check BASE_URL and MODEL_TYPE." >&2
  exit 5
fi

echo "BlindGuard test data prepared under $WORKDIR/agent_graph_dataset ($DATASET_SIZE samples)."
