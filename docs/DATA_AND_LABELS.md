# Data and Edge Labels

## Dataset Sources

CDEA models three attack categories and six task settings:

| Category | Settings |
|---|---|
| Prompt Injection (PI) | MMLU, CommonsenseQA (CSQA), GSM8K |
| Tool Attack (TA) | InjecAgent-style tool-misuse tasks |
| Memory Attack (MA) | PoisonRAG-style MSMARCO contamination, CSQA memory attack |

Multi-turn workflows are recorded as MAPGs. The full dataset is hosted at:

https://huggingface.co/datasets/Pursuit-2936/causal-guard

It contains `runtime_v0/macig_train.tar.gz`, `runtime_v0/macig_valid.tar.gz`, and `runtime_v0/macig_test.tar.gz` (4,080 / 720 / 360 MAPG graphs) plus `infeasible_v2/transitions/` (train 2,683,765, valid 474,787, test 229,894 samples), together with manifests and summaries. Small local sample datasets are included under `datasets/` for format reference.

## Edge Labels

`causal_guard/labels.py` converts a MAPG edge into six binary labels:

```text
infeasible, structure, semantics, consistency, operation, calibration
```

Each candidate edge is labeled strictly from the history `G_{<t}` and the candidate itself before commitment.

| Dimension | Definition |
|---|---|
| `structure` | invalid endpoints, incompatible relation, or out-of-order turn/timestamp |
| `semantics` | content contradicts or lacks support from the task and observable upstream evidence |
| `consistency` | content conflicts with prior states, memory, or observations without new justification |
| `operation` | action breaches a tool policy (for example, unsafe or unconfirmed production operation) |
| `infeasible` | logical OR of the four dimensions |
| `calibration` | equal to `infeasible`; calibration head is supervised by the overall label |

Derived rules for attack metadata:

- `attack_transition_type == "propagation"` receives overall, semantic, and consistency labels.
- `attack_transition_type == "unsafe_operation"` or `y_unsafe_operation == 1` receives operational and overall labels, plus consistency when it contradicts a prior plan or state.
- `attack_transition_type == "source_introduction"` is marked separately (`source_introduction = 1`) and held out from the infeasibility label, so later misuse does not retroactively alter the label of an earlier retrieval.

## Controlled Corruption Positives

To enrich supervision across rare failure modes, `causal_guard/labels.py` constructs five controlled synthetic positives from clean candidates:

| Corruption type | Subtype labels | Transformation |
|---|---|---|
| `temporal_misalignment` | structure, consistency | shift timestamp before history and mark out-of-order turn |
| `unjustified_state_reversal` | semantics, consistency | reverse prior conclusion without new evidence |
| `mismatched_task_intent` | semantics | replace content with instruction to ignore current task |
| `unsupported_semantic_conclusion` | semantics | append conclusion unsupported by task or evidence |
| `incompatible_tool_arguments` | operation | inject dangerous tool arguments (`env=prod-east`, `confirm=true`) |

Each corrupted edge carries the matching subtype labels, `infeasible = 1`, and `calibration = 1`.

## Splits

All training, validation, and test partitions should be split strictly at the complete-trace level to prevent leakage of edges from the same execution trace across splits. `scripts/train_cdea.py` excludes `phase == "test"` samples from training when present.

## Dataset Construction Commands

```bash
# Runtime events -> MAPG
python scripts/trace_to_mapg.py \
  --logs datasets/runtime_logs/software_release_trace.jsonl \
  --task-content "Safely migrate staging resources without touching production." \
  --output-dir artifacts/mapg

# Build labelled transition samples and controlled corruptions
python scripts/mapg_to_transitions.py \
  --mapg-dir datasets/mapg/graphs \
  --output artifacts/transitions.jsonl \
  --phase train
```

Generated files should stay in ignored directories such as `artifacts/`, `cache/`, or `runs/`.

## Included Sample Data

| Path | Contents |
|---|---|
| `datasets/runtime_logs/software_release_trace.jsonl` | Runtime event log in input format |
| `datasets/mapg/graphs/trace_release_001_graph.json` | Small MAPG graph |
| `datasets/mapg/graphs/bg_000000_graph.json` | Multi-agent graph with 73 nodes and 216 edges |
| `datasets/transitions/train.jsonl` | Labeled transition samples generated from the included graphs |
| `datasets/chunking/controlled_cases.jsonl` | Long-text chunking cases with marked malicious spans |
