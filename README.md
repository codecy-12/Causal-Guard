# Causal-Guard

Causal-Guard is a provenance-guided runtime defense framework for LLM-based multi-agent systems (MAS). It captures observable runtime events into a Multi-Agent Provenance Graph (MAPG), detects contextually infeasible edges online with CDEA, performs bounded multi-source root-cause attribution via an LLM Proxy, and supports sandboxed diagnosis and minimal-impact recovery.

## Core Modules

1. **Runtime Monitoring & MAPG Construction**: records prompts, messages, memory accesses, external observations, and tool interactions; partitions long content into provenance-preserving chunks; builds a typed, time-ordered provenance graph.
2. **Dynamic Edge Anomaly Detection (CDEA)**: scores each candidate edge against the preceding MAPG using a typed temporal GNN, a History Transformer, candidate-to-history cross-attention, and six prediction heads (`infeasible`, `structure`, `semantics`, `consistency`, `operation`, `calibration`).
3. **Root-Cause Attribution**: backtracks across agents over explicit provenance edges, evaluates candidate sources with an LLM Proxy (prompts P1–P5), computes semantic alignment, direct/summary and counterfactual support, and returns attribute-level root causes.
4. **Surgical Recovery**: classifies affected agents with a sandboxed replay and task-utility verifier, constructs a minimal-impact recovery plan, and writes an auditable Analysis Report.

## Repository Structure

```text
causal_guard/
  schema.py               RuntimeEvent, MAPGNode, MAPGEdge, MAPGGraph, SuspiciousTransition
  io.py                   JSON / JSONL serialization helpers
  logger.py               Append-only runtime event logger
  features.py             Text encoders, time features, score normalization
  chunking.py             Six text segmentation strategies (structure-aware default)
  mapg.py                 Stage I: MAPG construction
  labels.py               Edge label rules and controlled corruption generation
  dataset.py              Transition sample construction and summaries
  cdea/
    model.py              CDEA model, tensorizer, six heads, anomalous attribute extraction
    losses.py             Focal loss, class-balanced weights, group ranking loss, joint loss
    calibration.py        Validation-only threshold calibration and online detection
    training.py           Training loop
  attribution.py          Stage III: prompts P1-P5, LLM Proxy client, MAPG attributor
  recovery.py             Stage IV: task utility verifiers, Agent Diagnoser, recovery planner
  evaluation.py           Edge-level and agent-level evaluation helpers
  adapters/runtime.py     Thin runtime-event adapter for framework integrations
scripts/                  Command-line entry points
datasets/                 Included sample datasets and input format references
docs/                     Technical documentation
figures/                  Architecture and workflow diagrams
baseline/                 Instructions for obtaining external baseline projects
tests/                    Unit and integration tests
```

## Requirements

- Python 3.10 or newer (tested with Python 3.11)
- NumPy >= 1.24
- PyTorch >= 2.0
- Optional: `pytest`, `sentence-transformers`, `matplotlib`

## Installation

```bash
git clone https://github.com/codecy-12/Causal-Guard.git
cd Causal-Guard

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Optional extras:

```bash
python -m pip install -e ".[embeddings]"
python -m pip install -e ".[plots]"
```

Verify the installation:

```bash
python -m unittest discover -s tests -v
```

## Token and Environment Configuration

The LLM Proxy is only needed for live root-cause attribution. Offline scoring, training, evaluation, and recovery planning work without external credentials.

### 1. Create a local environment file

```bash
cp .env.example .env.local
```

Edit `.env.local`:

```bash
export OPENAI_API_KEY="your-api-token"
export BASE_URL="https://your-openai-compatible-endpoint.example/v1"
export MODEL_TYPE="deepseek-v3.2"
```

### 2. Load the environment

```bash
set -a
source .env.local
set +a
```

### 3. Environment variables

| Variable | Required | Description |
|---|---|---|
| `OPENAI_API_KEY` | Live LLM Proxy only | API token for the OpenAI-compatible endpoint |
| `BASE_URL` | Live LLM Proxy only | Endpoint base URL (for example, `https://host/v1`) |
| `MODEL_TYPE` | Live LLM Proxy only | Model name used for attribution requests |
| `TEXT_EMBEDDING_MODEL` | Optional | Sentence-embedding model or local path for CDEA features |

Notes:

- Never commit `.env.local`, API tokens, provider URLs, or logs. `.env.local` is ignored by Git.
- Use `--local-proxy` with `attribute_mapg.py` to run attribution without any external API calls.
- The Proxy client sends requests to `{BASE_URL}/chat/completions` with `Authorization: Bearer {OPENAI_API_KEY}` and expects a JSON object response.

## Input and Output Formats

### Runtime Events (`*.jsonl`)

Each line is a JSON object with fields such as:

```json
{"trace_id":"trace_001","task_id":"task_001","event_type":"message","timestamp":3.0,"round_id":1,"agent_id":"agent_a","source":"agent_a","target":"agent_b","content":"...","tool_name":null,"tool_args":null,"metadata":{"stage":"reasoning"}}
```

Supported `event_type` values include `agent_state`, `message`, `external_chunk`, `memory`, `tool_call`, `tool_observation`, and `tool_result`.

### MAPG Files

`save_mapg` writes:

- `<trace_id>_graph.json`: complete graph (`trace_id`, `task_id`, `nodes`, `edges`, `metadata`)
- `<trace_id>_nodes.jsonl`: node records
- `<trace_id>_edges.jsonl`: edge records

### Transition Samples (`*.jsonl`)

Each line contains `sample_id`, `trace_id`, `task_id`, `topology`, `attack_type`, `phase`, `candidate_edge`, `labels`, `history_node_ids`, and `history_edge_ids`.

Label keys:

```text
infeasible, structure, semantics, consistency, operation, calibration
```

Subtype rules:

- `infeasible = OR(structure, semantics, consistency, operation)`
- `calibration = infeasible`
- Attack propagation transitions receive `infeasible`, `semantics`, and `consistency`.
- Unsafe tool operations receive `infeasible` and `operation` (plus `consistency` when contradicting a prior plan).
- Source-introduction edges are marked with `source_introduction=1` and excluded from the infeasible label.
- Five controlled corruption types are generated from clean candidates: `temporal_misalignment`, `unjustified_state_reversal`, `mismatched_task_intent`, `unsupported_semantic_conclusion`, `incompatible_tool_arguments`.

### Suspicious Edges (`*.json`)

A JSON list of objects:

```json
[
  {
    "edge_id": "e_param_call",
    "score": 3.84796,
    "threshold": 3.84143,
    "anomalous_attributes": ["operation", "resource", "scope", "env", "confirm"]
  }
]
```

## Usage

### 1. Build a MAPG from runtime logs

```bash
python scripts/trace_to_mapg.py \
  --logs datasets/runtime_logs/software_release_trace.jsonl \
  --task-content "Safely migrate staging resources without touching production." \
  --output-dir artifacts/mapg
```

Arguments:

| Argument | Description |
|---|---|
| `--logs` | Runtime event JSONL file |
| `--task-content` | User task text attached to the task node |
| `--output-dir` | Directory for MAPG files |
| `--topology` | Optional topology label |
| `--chunk-size` | Chunk length in tokens (default 512) |
| `--overlap` | Chunk overlap in tokens (default 64) |
| `--chunk-strategy` | `structure_aware` (default), `fixed_token`, `sentence`, `paragraph`, `recursive`, `semantic` |

### 2. Build labelled transition samples

```bash
python scripts/mapg_to_transitions.py \
  --mapg-dir datasets/mapg/graphs \
  --output artifacts/transitions.jsonl \
  --phase train
```

Arguments:

- `--mapg-dir`: directory containing `*_graph.json` files
- `--output`: output transition JSONL
- `--phase`: split name (`train`, `valid`, or `test`)
- `--no-corruptions`: disable generation of controlled corruption positives
- `--limit`: optional maximum number of graphs

### 3. Train CDEA

```bash
python scripts/train_cdea.py \
  --mapg-dir datasets/mapg/graphs \
  --transitions datasets/transitions/train.jsonl \
  --output runs/cdea/model.pt \
  --epochs 5 \
  --lr 1e-3 \
  --weight-decay 1e-4 \
  --hidden-dim 128 \
  --num-layers 2 \
  --text-dim 128 \
  --device auto
```

Arguments:

| Argument | Default | Description |
|---|---|---|
| `--mapg-dir` | required | Directory containing graph JSON files |
| `--transitions` | required | Transition JSONL file |
| `--output` | required | Checkpoint output path |
| `--epochs` | 5 | Training epochs |
| `--lr` | 1e-3 | AdamW learning rate |
| `--weight-decay` | 1e-4 | AdamW weight decay |
| `--hidden-dim` | 128 | Hidden dimension |
| `--num-layers` | 2 | Typed temporal GNN layers |
| `--text-dim` | 128 | Text feature dimension |
| `--device` | auto | `auto`, `cpu`, `cuda:0`, etc. |
| `--max-samples` | — | Optional sample cap for quick runs |

Training writes the checkpoint and a sibling `<output>.thresholds.json` file. Threshold calibration uses validation samples when `phase="valid"` exists; otherwise training samples are used. Samples with `phase="test"` are excluded from training.

### 4. Evaluate CDEA

```bash
python scripts/evaluate_cdea.py \
  --mapg-dir datasets/mapg/graphs \
  --transitions datasets/transitions/train.jsonl \
  --checkpoint runs/cdea/model.pt \
  --output artifacts/evaluation.json \
  --policy recall_90 \
  --device cpu
```

Outputs include:

- `edge_detection`: AUROC, AUPRC, thresholded accuracy/precision/recall/F1, and per-stratum metrics
- `agent_level`: agent-level AUC using the mean of the top-3 incident edge scores per agent/trace
- `threshold_policy`: calibration policy used (`recall_90` or `high_precision`)

### 5. Run root-cause attribution

Live LLM Proxy:

```bash
python scripts/attribute_mapg.py \
  --graph datasets/mapg/graphs/trace_release_001_graph.json \
  --suspicious artifacts/suspicious.json \
  --task "Safely migrate staging resources without touching production." \
  --output artifacts/attribution.json
```

Offline deterministic proxy (no API calls):

```bash
python scripts/attribute_mapg.py \
  --graph datasets/mapg/graphs/trace_release_001_graph.json \
  --suspicious artifacts/suspicious.json \
  --task "Safely migrate staging resources without touching production." \
  --output artifacts/attribution.json \
  --local-proxy
```

The output contains `trace`, `root_causes`, `explained_attributes`, `unresolved_attributes`, and `unresolved_sources`.

### 6. Build a recovery plan

```bash
python scripts/plan_recovery.py \
  --graph datasets/mapg/graphs/trace_release_001_graph.json \
  --attribution artifacts/attribution.json \
  --output artifacts/recovery_plan.json
```

The recovery plan includes root-cause IDs, remediation actions, downstream impact closure, nearest clean checkpoint, replay order, verification checks, and any supplied diagnoses.

## Full Dataset

The full dataset is hosted on Hugging Face Datasets:

- Repository: https://huggingface.co/datasets/Pursuit-2936/causal-guard
- Contents:
  - `runtime_v0/macig_train.tar.gz`: 4,080 MAPG graphs (train)
  - `runtime_v0/macig_valid.tar.gz`: 720 MAPG graphs (valid)
  - `runtime_v0/macig_test.tar.gz`: 360 MAPG graphs (test)
  - `infeasible_v2/transitions/`: train 2,683,765, valid 474,787, and test 229,894 transition samples
  - `manifest.jsonl` and `summary.json` files for both versions

The complete transition dataset is tens of gigabytes. The repository below includes small local datasets for immediate use and format reference:

| Path | Description |
|---|---|
| `datasets/runtime_logs/software_release_trace.jsonl` | Runtime event log in MAPG input format |
| `datasets/mapg/graphs/trace_release_001_graph.json` | Small MAPG graph |
| `datasets/mapg/graphs/bg_000000_graph.json` | BlindGuard-style multi-agent graph with 73 nodes and 216 edges |
| `datasets/transitions/train.jsonl` | Labeled transition samples generated from the two graphs |
| `datasets/chunking/controlled_cases.jsonl` | Long-text chunking cases with marked malicious spans |
| `datasets/official_sample/mapg/graphs/` | Three official test graphs (Memory Attack, Prompt Injection, Tool Attack) |
| `datasets/official_sample/transitions/test.jsonl` | 1,519 converted official test transition samples |
| `datasets/official_sample/summary.json` | Full dataset split and label statistics |
| `datasets/official_sample/manifest_subset.jsonl` | Manifest records for the included graphs |

The full local benchmark dataset contains 5,160 MAPG graphs and approximately 3.39 million transition samples; the transition files are tens of gigabytes and are not committed. See `datasets/official_sample/README.md` for dataset layout and the conversion command.

Cleaned source snapshots of the comparison methods are included under `baseline/`. Their datasets, pretrained checkpoints, virtual environments, and logs are excluded; see `baseline/README.md` for project links, commits, and reproduction helpers.

## Configuration Reference

| Component | Setting |
|---|---|
| CDEA GNN | 2 typed temporal GNN layers |
| Hidden dimension | 128 |
| History Transformer | 4 attention heads, 1 layer |
| Prediction heads | `infeasible`, `structure`, `semantics`, `consistency`, `operation`, `calibration` |
| Head fusion weights | `(1.25, 0.75, 1.0, 0.75, 1.5, 0.5)` |
| Score range | Unnormalized `[0, 5.75]` |
| Focal loss | `gamma = 2.0`, class-balanced weights with `xi = 0.9999` |
| Structure loss | Binary cross-entropy with logits |
| Joint loss weights | `infeasible=1.0`, `structure=1.0`, `semantics=1.0`, `consistency=1.0`, `operation=2.0`, `calibration=0.25`, `ranking=0.5` |
| Group ranking | Margin `0.25`, opposite-label mean within candidate group |
| Calibration | Validation only, per relation type and execution phase; 90% recall default; 99th percentile clean-score high-precision option |
| Attribution seeds / hops / nodes | 16 seed edges, 5 hops, 50 nodes |
| Attribution candidates per call | 32 |
| Semantic threshold | `SC >= 0.35` |
| Counterfactual shortlist | Top 3 candidates when no public summary |
| Responsibility scoring | `alpha = 0.6`, `beta = 0.4`, `lambda = 0.5` |
| Responsibility threshold | `RS >= 0.30` |
| Default root causes | Up to 3 |
| Diagnosis utility threshold | `tau = 0.5` |

## Testing

```bash
python -m unittest discover -s tests -v
```

The test suite covers:

- MAPG construction and edge label rules
- Controlled corruptions and transition datasets
- Six-head CDEA forward pass, scoring, losses, ranking loss, and threshold lookup
- Attribution prompts, normalization, screening, and evaluation metrics
- Task utility verification, agent diagnosis, and recovery planning
- Chunking strategies and provenance offsets

## Troubleshooting

| Issue | Resolution |
|---|---|
| `ModuleNotFoundError: causal_guard` | Run `python -m pip install -e .` from the repository root |
| LLM Proxy authentication error | Check `OPENAI_API_KEY`, `BASE_URL`, and `MODEL_TYPE`; ensure the endpoint is OpenAI-compatible |
| No external network available | Use `--local-proxy` with `attribute_mapg.py` |
| CUDA unavailable | Use `--device cpu` or `--device auto` |
| Missing transition samples | Run `scripts/mapg_to_transitions.py` first |
| Empty training set | Ensure transition samples have `phase` values other than `test` |

## Security and Data Handling

- Keep API tokens and `.env.local` outside version control.
- Generated datasets, checkpoints, and output files should stay in ignored directories such as `artifacts/`, `runs/`, `cache/`, and `logs/`.
- The code performs no real tool execution; recovery outputs are plans and verification records. Keep actual tool actions behind application authorization and sandboxing.
