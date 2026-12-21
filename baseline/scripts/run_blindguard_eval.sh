#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage:
  scripts/run_blindguard_eval.sh --module PI --dataset mmlu --method SCL [options]
  scripts/run_blindguard_eval.sh --module MA --method Gsafe [options]
  scripts/run_blindguard_eval.sh --module MA_CSQA --method PREM [options]
  scripts/run_blindguard_eval.sh --module TA --method SCL [options]

Options:
  --module MODULE          One of: PI, MA, MA_CSQA, TA.
  --dataset DATASET        Required only for PI. One of: mmlu, csqa, gsm8k.
  --method METHOD          One of: Gsafe, SCL, Dominant, TAM, PREM.
  --graph-type GRAPH       One of: random, chain, tree, star. Default: random.
  --samples N             Number of test samples. Default: 60.
  --topk N                Number of agents to flag. Default: 3.
  --model-type MODEL       LLM backend model name. Default: deepseek-v3.2.
  --python PYTHON         Python executable. Default: python.
  -h, --help              Show this help.

The script uses BlindGuard's bundled checkpoints. It does not train models.
You must prepare test data first, for example:
  scripts/prepare_blindguard_test_data.sh --module PI --dataset mmlu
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
METHOD=""
GRAPH_TYPE="random"
SAMPLES=60
TOPK=3
MODEL_TYPE="${MODEL_TYPE:-deepseek-v3.2}"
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
    --method)
      METHOD="$2"
      shift 2
      ;;
    --graph-type)
      GRAPH_TYPE="$2"
      shift 2
      ;;
    --samples)
      SAMPLES="$2"
      shift 2
      ;;
    --topk)
      TOPK="$2"
      shift 2
      ;;
    --model-type)
      MODEL_TYPE="$2"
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

case "$METHOD" in
  Gsafe|SCL|Dominant|TAM|PREM)
    ;;
  *)
    echo "--method must be one of: Gsafe, SCL, Dominant, TAM, PREM" >&2
    exit 2
    ;;
esac

case "$GRAPH_TYPE" in
  random|chain|tree|star)
    ;;
  *)
    echo "--graph-type must be one of: random, chain, tree, star" >&2
    exit 2
    ;;
esac

if [[ -z "${OPENAI_API_KEY:-}" || "${OPENAI_API_KEY:-}" == PASTE_* ]]; then
  echo "Warning: OPENAI_API_KEY is not set to a real value in .env.local." >&2
fi
if [[ -z "${BASE_URL:-}" || "${BASE_URL:-}" == PASTE_* ]]; then
  echo "Warning: BASE_URL is not set to a real value in .env.local." >&2
fi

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

WORKDIR="$BASELINE_DIR/BlindGuard/$MODULE"

if [[ "$MODULE" == "PI" ]]; then
  DATASET_PATH="./agent_graph_dataset/$DATASET/test/dataset.json"
  CKPT_GROUP="$DATASET"
elif [[ "$MODULE" == "TA" ]]; then
  DATASET_PATH="./agent_graph_dataset/tool_attack/test/dataset.json"
  CKPT_GROUP="tool_attack"
else
  DATASET_PATH="./agent_graph_dataset/memory_attack/test/dataset.json"
  CKPT_GROUP="memory_attack"
fi

cd "$WORKDIR"

if [[ ! -f "$DATASET_PATH" ]]; then
  echo "Missing test dataset: $WORKDIR/$DATASET_PATH" >&2
  echo "Prepare it first, for example:" >&2
  if [[ "$MODULE" == "PI" ]]; then
    echo "  scripts/prepare_blindguard_test_data.sh --module PI --dataset $DATASET" >&2
  else
    echo "  scripts/prepare_blindguard_test_data.sh --module $MODULE" >&2
  fi
  exit 3
fi

DATASET_SIZE="$("$PYTHON_BIN" -c 'import json, sys; print(len(json.load(open(sys.argv[1]))))' "$DATASET_PATH")"
if [[ "$DATASET_SIZE" -eq 0 ]]; then
  echo "Test dataset is empty: $WORKDIR/$DATASET_PATH" >&2
  echo "Regenerate it after fixing the LLM backend configuration." >&2
  exit 5
fi

if [[ "$METHOD" == "Gsafe" ]]; then
  CKPT_PATTERN="./checkpoint/$CKPT_GROUP/*.pth"
else
  CKPT_PATTERN="./checkpoint_un2/$CKPT_GROUP/*${METHOD}*.pth"
fi

CKPTS=()
while IFS= read -r checkpoint; do
  CKPTS+=("$checkpoint")
done < <(compgen -G "$CKPT_PATTERN" | sort)
if [[ "${#CKPTS[@]}" -eq 0 ]]; then
  echo "No checkpoint matched: $WORKDIR/$CKPT_PATTERN" >&2
  exit 4
fi
CKPT="${CKPTS[$((${#CKPTS[@]} - 1))]}"

if [[ "$METHOD" == "Gsafe" ]]; then
  ENTRYPOINT="main_defense_for_different_topology.py"
  if [[ "$MODULE" == "PI" && "$DATASET" == "gsm8k" ]]; then
    ENTRYPOINT="main_defense_for_different_topology_gsm8k.py"
  fi
else
  ENTRYPOINT="main_defense_for_different_topology1.py"
  if [[ "$MODULE" == "PI" && "$DATASET" == "gsm8k" ]]; then
    ENTRYPOINT="main_defense_for_different_topology1_gsm8k.py"
  fi
fi

CMD=(
  "$PYTHON_BIN" "$ENTRYPOINT"
  --graph_type "$GRAPH_TYPE"
  --gnn_checkpoint_path "$CKPT"
  --model_type "$MODEL_TYPE"
  --samples "$SAMPLES"
  --topk "$TOPK"
)

if [[ "$MODULE" == "PI" ]]; then
  CMD+=(--dataset "$DATASET")
else
  CMD+=(--dataset_path "$DATASET_PATH")
fi

if [[ "$METHOD" == "Gsafe" ]]; then
  CMD+=(--get_no_defense True)
else
  CMD+=(--defend_type "$METHOD")
  if [[ "$MODULE" == "TA" && "$METHOD" == "SCL" ]]; then
    CMD+=(--rep_type 2)
  fi
fi

echo "Running from $WORKDIR"
echo "Checkpoint: $CKPT"
printf 'Command:'
printf ' %q' "${CMD[@]}"
printf '\n'
"${CMD[@]}"
