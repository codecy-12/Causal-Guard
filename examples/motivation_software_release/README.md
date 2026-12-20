# Software Release Motivation Example

This directory defines the deterministic sandbox case study for the motivating
three-source software-release scenario in the paper. It does not call an
external LLM and does not execute any real infrastructure tool.

## Files

- `scenario.json`: benign/variant task and tool arguments, the three polluted
  sources (external document, CI observation, poisoned memory), and expected
  parameter-to-source bindings.

## Run the sandboxed demo

```bash
python scripts/run_software_release_demo.py
```

The demo builds an explicit MAPG for the attacked release scenario, runs
Stage III attribution with a deterministic offline proxy, maps the five anomalous
attributes (`operation`, `resource`, `scope`, `env`, `confirm`) to three
upstream sources (external chunk, tool observation, memory chunk), diagnoses
the affected agent, and outputs a recovery plan and Analysis Report.

The script never makes network calls and never executes the dangerous tool.
