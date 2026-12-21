# Command-Line Scripts

| Script | Purpose |
|---|---|
| `trace_to_mapg.py` | Build a MAPG from a runtime-event JSONL file. |
| `mapg_to_transitions.py` | Build labelled CDEA transition samples and controlled corruptions. |
| `train_cdea.py` | Train CDEA with the six-head objective and calibrate validation thresholds. |
| `evaluate_cdea.py` | Evaluate edge detection and agent-level top-3 AUC. |
| `attribute_mapg.py` | Run root-cause attribution with a live or offline Proxy. |
| `plan_recovery.py` | Build a minimal-impact recovery plan from attributed root causes. |
| `convert_legacy_transitions.py` | Convert legacy transition JSONL files to the current sample schema. |

All scripts write outputs only to caller-specified paths. Prefer ignored output directories such as `artifacts/` and `runs/`.

## Full Workflow

```bash
python scripts/trace_to_mapg.py \
  --logs datasets/runtime_logs/software_release_trace.jsonl \
  --task-content "Safely migrate staging resources without touching production." \
  --output-dir artifacts/mapg

python scripts/mapg_to_transitions.py \
  --mapg-dir datasets/mapg/graphs \
  --output datasets/transitions/train.jsonl \
  --phase train

python scripts/train_cdea.py \
  --mapg-dir datasets/mapg/graphs \
  --transitions datasets/transitions/train.jsonl \
  --output runs/cdea/model.pt \
  --epochs 5

python scripts/evaluate_cdea.py \
  --mapg-dir datasets/mapg/graphs \
  --transitions datasets/transitions/train.jsonl \
  --checkpoint runs/cdea/model.pt \
  --output artifacts/eval.json
```

## Attribution and Recovery

Prepare a suspicious-edge JSON list (objects with `edge_id`, `score`, `threshold`, and optional `anomalous_attributes`) and run:

```bash
python scripts/attribute_mapg.py \
  --graph datasets/mapg/graphs/trace_release_001_graph.json \
  --suspicious artifacts/suspicious.json \
  --output artifacts/attribution.json \
  --local-proxy

python scripts/plan_recovery.py \
  --graph datasets/mapg/graphs/trace_release_001_graph.json \
  --attribution artifacts/attribution.json \
  --output artifacts/recovery.json
```

Remove `--local-proxy` and configure `OPENAI_API_KEY`, `BASE_URL`, and `MODEL_TYPE` to use a live LLM Proxy.
