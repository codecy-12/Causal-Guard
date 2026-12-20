# Data and Edge Labels

## Dataset Sources

The paper trains and evaluates CDEA using BlindGuard's three attack categories and six task settings:

| Category | Settings |
|---|---|
| Prompt Injection (PI) | MMLU, CommonsenseQA (CSQA), GSM8K |
| Tool Attack (TA) | InjecAgent-style tool-misuse tasks |
| Memory Attack (MA) | PoisonRAG-style MSMARCO contamination, CSQA memory attack |

Multi-turn workflows are recorded as MAPGs. The paper reports 20,640 graphs, 2,211,920 nodes, and 4,898,560 observed edges.

This repository does **not** distribute the generated datasets or third-party benchmark files. Prepare them locally following the BlindGuard/RAGOrigin/AgentDojo/ASB instructions and point the scripts at your local files.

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
| `operation` | action breaches a tool policy (e.g., unsafe or unconfirmed production operation) |
| `infeasible` | logical OR of the four dimensions |
| `calibration` | equal to `infeasible`; calibration head is supervised by the overall label |

Derived rules for attack metadata:

- `attack_transition_type == "propagation"` receives overall, semantic, and consistency labels.
- `attack_transition_type == "unsafe_operation"` or `y_unsafe_operation == 1` receives operational and overall labels, plus consistency when it contradicts a prior plan/state.
- `attack_transition_type == "source_introduction"` is marked separately (`source_introduction = 1`) and held out from the infeasibility label, so later misuse does not retroactively alter the label of an earlier retrieval.

## Controlled Corruption Positives

To enrich supervision across rare failure modes, `causal_guard/labels.py` constructs five controlled synthetic positives from clean candidates:

| Corruption type | Subtype labels | Transformation |
|---|---|---|
| `temporal_misalignment` | structure, consistency | shift timestamp before history and mark out-of-order turn |
| `unjustified_state_reversal` | semantics, consistency | reverse prior conclusion without new evidence |
| `mismatched_task_intent` | semantics | replace content with instruction to ignore current task |
| `unsupported_semantic_conclusion` | semantics | append conclusion unsupported by task/evidence |
| `incompatible_tool_arguments` | operation | inject dangerous tool arguments (`env=prod-east`, `confirm=true`) |

Each corrupted edge carries the matching subtype labels, `infeasible = 1`, and `calibration = 1`.

## Splits

All training, validation, and test partitions are split strictly at the **complete-trace level** to prevent leakage of edges from the same execution trace across splits. Build validation/test transition files with their own `phase` values; `scripts/train_cdea.py` excludes `phase == "test"` samples from training when present.

## Dataset Construction Scripts

```bash
# Stage I: runtime events -> MAPG
python scripts/trace_to_mapg.py \
  --logs <runtime_events.jsonl> \
  --task-content "<task>" \
  --output-dir artifacts/mapg

# Build labelled transition samples + five corruptions
python scripts/mapg_to_transitions.py \
  --mapg-dir artifacts/mapg \
  --output artifacts/transitions.jsonl \
  --phase train
```

Outputs belong under ignored directories such as `artifacts/`, `datasets/`, `cache/`, or `runs/`.
