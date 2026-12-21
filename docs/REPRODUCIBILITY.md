# Operations and Reproducibility

## Environment

- Python 3.10 or newer (tested on Python 3.11).
- NumPy and PyTorch 2.x for the core implementation and CDEA model.
- Optional: `pytest` for tests, `sentence-transformers` for embeddings, `matplotlib` for plots.

Run the test suite with the standard library test runner:

```bash
python -m unittest discover -s tests -v
```

## Token Configuration

Live attribution requires an OpenAI-compatible endpoint configured through environment variables:

```bash
cp .env.example .env.local
# Edit .env.local with local credentials
set -a
source .env.local
set +a
```

Required variables:

```bash
export OPENAI_API_KEY="..."
export BASE_URL="https://your-endpoint.example/v1"
export MODEL_TYPE="deepseek-v3.2"
```

Credentials must never be committed. Keep `.env.local` local and ignored by Git. For offline attribution, pass `--local-proxy` to `scripts/attribute_mapg.py`.

## Randomness and Splits

- Split data at the complete-trace level; validation is used only for threshold calibration and operating point selection; test data is used only for final reporting.
- Set random seeds for corruption sampling (`TransitionDatasetBuilder(rng_seed=...)`), training, and framework runs.

## Output Directories

Generated artifacts should be kept outside version control:

| Content | Suggested directory |
|---|---|
| Runtime logs and MAPG graphs | `artifacts/` |
| Transition datasets | `datasets/` (ignore generated files via `.gitignore` if needed) |
| Tensor caches | `cache/` |
| Checkpoints and thresholds | `runs/` |
| Evaluation reports | `artifacts/` |
| External baseline checkouts | `baseline/<name>/` (ignored) |

## Included Data Policy

The repository includes small sample datasets under `datasets/` for format reference and local runs. Large benchmark datasets, trained checkpoints, provider logs, and third-party source trees should be obtained or stored separately.

## Cleanup Checklist

Before publishing or sharing a fork:

- Confirm `.env.local`, API tokens, provider URLs, logs, checkpoints, and local absolute paths are absent.
- Confirm `git status` shows only intended source code, documentation, tests, and datasets.
- Run the test suite after code changes.
