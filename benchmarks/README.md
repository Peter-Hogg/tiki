# TIKI Headless Scientific Benchmarks

This directory contains runnable examples for TIKI's headless scientific
benchmark harness (`src/tiki/benchmark.py`).

## Quick start (zero API keys required)

Run the deterministic local harness self-test across synthetic ground-truth
microscopy tasks (`nuclei_2d_touching`, `nuclei_3d_anisotropic`,
`multichannel_qc_trap`, `large_lazy_dask`):

```bash
python benchmarks/run_example_benchmark.py
python benchmarks/run_example_benchmark.py --json benchmark_results.json
```

> **Important:** The built-in `reference:*` runners are deterministic Python
> baselines meant to verify scoring, trap detection, lazy chunk accounting, and
> ablation toggles—they are **not** empirical LLM benchmark results.

## Evaluating real local or frontier LLM agents

Subclass `tiki.benchmark.AgentAdapter` and pass `runner=my_adapter.run_task` to
`tiki.benchmark.run_benchmark_suite(...)` to compare real models (e.g. local
Ollama/vLLM models vs. frontier models) across identical tasks and
`AblationConfig` flags, recording real `prompt_tokens`, `completion_tokens`,
`estimated_cost_usd`, tool calls, accuracy, constraint violations, and replay
reproducibility.
