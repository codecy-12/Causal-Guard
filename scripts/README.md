# Scripts

| Script | Purpose |
|---|---|
| `trace_to_mapg.py` | Build a MAPG from a runtime-event JSONL file (Stage I). |
| `mapg_to_transitions.py` | Build labelled CDEA transition samples and controlled corruptions. |
| `train_cdea.py` | Train CDEA with the six-head objective and calibrate validation thresholds. |
| `evaluate_cdea.py` | Evaluate edge detection and agent-level top-3 AUC. |
| `attribute_mapg.py` | Run Stage III root-cause attribution with a live or offline proxy. |
| `plan_recovery.py` | Build a minimal-impact recovery plan from attributed root causes. |
| `run_software_release_demo.py` | Deterministic sandboxed software-release case study. |

All scripts write outputs only to caller-specified paths (prefer ignored directories such as `artifacts/` and `runs/`). No script downloads data or calls external services unless live attribution is requested without `--local-proxy`.

## Example Sequence

```bash
python scripts/trace_to_mapg.py \
  --logs examples/software_release_trace.jsonl \
  --task-content "Safely migrate staging resources without touching production." \
  --output-dir artifacts/mapg

python scripts/mapg_to_transitions.py \
  --mapg-dir artifacts/mapg \
  --output artifacts/transitions.jsonl \
  --phase train

python scripts/train_cdea.py \
  --mapg-dir artifacts/mapg \
  --transitions artifacts/transitions.jsonl \
  --output runs/cdea/model.pt \
  --epochs 5

python scripts/evaluate_cdea.py \
  --mapg-dir artifacts/mapg \
  --transitions artifacts/transitions.jsonl \
  --checkpoint runs/cdea/model.pt \
  --output artifacts/eval.json
```

For attribution/recovery, provide a suspicious-edge JSON list (objects with `edge_id`, `score`, `threshold`, optional `anomalous_attributes`) and run:

```bash
python scripts/attribute_mapg.py \
  --graph artifacts/mapg/trace_release_001_graph.json \
  --suspicious artifacts/suspicious.json \
  --output artifacts/attribution.json \
  --local-proxy

python scripts/plan_recovery.py \
  --graph artifacts/mapg/trace_release_001_graph.json \
  --attribution artifacts/attribution.json \
  --output artifacts/recovery.json
```
