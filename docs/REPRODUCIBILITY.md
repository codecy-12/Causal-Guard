# Reproducibility Notes

## Environment

- Python 3.10 or newer (tested on Python 3.11).
- NumPy and PyTorch 2.x for the core implementation and CDEA model.
- Optional: `pytest` for tests, `sentence-transformers` for embeddings, `matplotlib` for plots.

The test suite uses the Python standard library `unittest` and runs on CPU:

```bash
python -m unittest discover -s tests -v
```

## Randomness and Splits

- Dataset splits are at the complete-trace level; validation is used only for threshold calibration and operating point selection; test is used only for final reporting.
- Set random seeds for dataset corruption sampling (`TransitionDatasetBuilder(rng_seed=...)`), training, and framework experiments.
- The sandbox case study is deterministic and makes no network calls.

## LLM Proxy and External Services

Live attribution requires an OpenAI-compatible Proxy configured through environment variables (see `.env.example`):

```bash
export OPENAI_API_KEY="..."
export BASE_URL="https://your-endpoint.example/v1"
export MODEL_TYPE="deepseek-v3.2"
```

Credentials must never be committed. The repository provides `HeuristicProxy` for deterministic offline tests and demos.

## Local Output Directories

Generated artifacts should be kept outside version control:

| Content | Suggested directory |
|---|---|
| Runtime logs and MAPG graphs | `artifacts/` |
| Transition datasets | `datasets/` |
| Tensor caches | `cache/` |
| Checkpoints and thresholds | `runs/` |
| Evaluation reports | `artifacts/` |
| Third-party baseline checkouts | `baseline/<name>/` (ignored) |

## What Is Not Included

- Generated datasets and benchmark files (BlindGuard, AgentDojo, ASB, PoisonRAG, InjecAgent, etc.).
- Trained CDEA checkpoints.
- Experimental result tables and provider response logs.
- Third-party baseline source code.

The repository is intentionally a code-and-protocol release. The manuscript describes the dataset sizes, evaluation setup, and results.

## Anonymity and Cleanup Checklist

Before publishing:

- Confirm `.env.local`, API keys, provider URLs, logs, checkpoints, and local absolute paths are absent.
- Confirm `git status` shows only source code, documentation, tests, examples, and method figures.
- Run the test suite after any code change.
