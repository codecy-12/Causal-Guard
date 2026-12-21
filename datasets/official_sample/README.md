# Official Test Subset

This directory contains a small subset of the official CDEA test data.

## Contents

- `mapg/graphs/`: three test MAPG graphs covering Memory Attack (PoisonRAG), Prompt Injection (MMLU), and Tool Attack (InjecAgent).
- `transitions/test.jsonl`: 1,519 test transition samples for these three traces, converted to the current `TransitionSample` schema.
- `manifest_subset.jsonl`: manifest records for the three traces (local path prefixes removed).
- `summary.json`: full-dataset split and label statistics (local path prefixes removed).

## Full Dataset Layout

The complete local dataset used for training and evaluation contains:

| Dataset | Graphs / Samples |
|---|---|
| `real_deepseek_official_runtime_v0` | 5,160 MAPG graphs (train 4,080, valid 720, test 360); 552,980 nodes; 1,224,640 edges |
| `real_deepseek_official_infeasible_v1` | 3,379,310 transition samples |
| `real_deepseek_official_infeasible_v2` | 3,388,446 transition samples |

v2 split counts:

| Split | Samples | Clean | Infeasible | Source intro | Hard negative |
|---|---:|---:|---:|---:|---:|
| train | 2,683,765 | 739,391 | 1,901,664 | 42,710 | 739,391 |
| valid | 474,787 | 130,519 | 336,578 | 7,690 | 130,519 |
| test | 229,894 | 60,120 | 165,334 | 4,440 | 60,120 |

Place the full dataset under local directories such as `data/ptad/` or `datasets/` if needed. The full transition files are tens of gigabytes and are not committed to this repository.

## Schema Conversion

The full transition files use the legacy field names `history_graph` and `y_*` labels. Use `scripts/convert_legacy_transitions.py` to produce the current schema:

```bash
python scripts/convert_legacy_transitions.py \
  --input data/ptad/real_deepseek_official_infeasible_v2/transitions/test.jsonl \
  --output artifacts/test_converted.jsonl \
  --trace-ids artifacts/trace_ids.txt
```
