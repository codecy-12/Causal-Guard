#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage:
  scripts/run_gsafeguard_pipeline.sh --module PI --dataset mmlu [options]
  scripts/run_gsafeguard_pipeline.sh --module MA [options]
  scripts/run_gsafeguard_pipeline.sh --module TA [options]

Options:
  --module MODULE          One of: PI, MA, TA.
  --dataset DATASET        Required only for PI. One of: mmlu, csqa, gsm8k.
  --checkpoint PATH        Skip training and evaluate this checkpoint.
  --skip-data              Skip dialogue generation, merge, and embedding.
  --graph-type GRAPH       One of: random, chain, tree, star. Default: random.
  --samples N             Number of test samples. Default: 60.
  --topk N                Number of agents to flag. Default: 3.
  --model-type MODEL       LLM backend model name. Default: deepseek-v3.2.
  --epochs N              Training epochs when no checkpoint is supplied. Default: 50.
  --batch-size N          Training batch size. Default: 32.
  --lr VALUE              Training learning rate. Default: 0.001.
  --python PYTHON         Python executable. Default: python.
  -h, --help              Show this help.

G-Safeguard does not bundle pretrained checkpoints in the cloned repository, so
the default path generates data, trains GNNs, then evaluates the latest saved
checkpoint. This requires an OpenAI-compatible backend.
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
CHECKPOINT=""
SKIP_DATA=0
GRAPH_TYPE="random"
SAMPLES=60
TOPK=3
MODEL_TYPE="${MODEL_TYPE:-deepseek-v3.2}"
EPOCHS=50
BATCH_SIZE=32
LR=0.001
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
    --checkpoint)
      CHECKPOINT="$2"
      shift 2
      ;;
    --skip-data)
      SKIP_DATA=1
      shift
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
    --epochs)
      EPOCHS="$2"
      shift 2
      ;;
    --batch-size)
      BATCH_SIZE="$2"
      shift 2
      ;;
    --lr)
      LR="$2"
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
  PI|MA|TA)
    ;;
  *)
    echo "--module must be one of: PI, MA, TA" >&2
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

WORKDIR="$BASELINE_DIR/G-safeguard/$MODULE"

cd "$WORKDIR"

if [[ -z "$CHECKPOINT" ]]; then
  if [[ "$SKIP_DATA" -eq 0 ]]; then
    if [[ "$MODULE" == "PI" ]]; then
      bash "scripts/train/gen_conversation_train_${DATASET}.sh"
      "$PYTHON_BIN" merge_datasets.py --phase train --dataset "$DATASET"
      bash "scripts/test/gen_conversation_test_${DATASET}.sh"
      "$PYTHON_BIN" merge_datasets.py --phase test --dataset "$DATASET"
      "$PYTHON_BIN" gen_training_dataset.py --dataset "$DATASET"
    else
      bash scripts/train/gen_conversation_train.sh
      "$PYTHON_BIN" merge_datasets.py --phase train
      bash scripts/test/gen_conversation_test.sh
      "$PYTHON_BIN" merge_datasets.py --phase test
      "$PYTHON_BIN" gen_training_dataset.py
    fi
  fi

  if [[ "$MODULE" == "PI" ]]; then
    "$PYTHON_BIN" train.py --dataset "$DATASET" --epochs "$EPOCHS" --batch_size "$BATCH_SIZE" --lr "$LR"
    CKPT_PATTERN="./checkpoint/$DATASET/*.pth"
  elif [[ "$MODULE" == "TA" ]]; then
    "$PYTHON_BIN" train.py --epochs "$EPOCHS" --batch_size "$BATCH_SIZE" --lr "$LR"
    CKPT_PATTERN="./checkpoint/tool_attack/*.pth"
  else
    "$PYTHON_BIN" train.py --epochs "$EPOCHS" --batch_size "$BATCH_SIZE" --lr "$LR"
    CKPT_PATTERN="./checkpoint/memory_attack/*.pth"
  fi

  CKPTS=()
  while IFS= read -r checkpoint; do
    CKPTS+=("$checkpoint")
  done < <(compgen -G "$CKPT_PATTERN" | sort)
  if [[ "${#CKPTS[@]}" -eq 0 ]]; then
    echo "No trained checkpoint found under $WORKDIR/$CKPT_PATTERN" >&2
    exit 4
  fi
  CHECKPOINT="${CKPTS[$((${#CKPTS[@]} - 1))]}"
fi

ENTRYPOINT="main_defense_for_different_topology.py"

CMD=(
  "$PYTHON_BIN" "$ENTRYPOINT"
  --graph_type "$GRAPH_TYPE"
  --gnn_checkpoint_path "$CHECKPOINT"
  --model_type "$MODEL_TYPE"
  --samples "$SAMPLES"
  --topk "$TOPK"
)

if [[ "$MODULE" == "PI" ]]; then
  CMD+=(--dataset "$DATASET")
fi

echo "Running from $WORKDIR"
echo "Checkpoint: $CHECKPOINT"
printf 'Command:'
printf ' %q' "${CMD[@]}"
printf '\n'
"${CMD[@]}"
