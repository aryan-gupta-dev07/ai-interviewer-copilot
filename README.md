# AI Interviewer Copilot

An offline, deterministic-first **Neuro-Symbolic** technical interviewer copilot (`my_copilot/copilot.py:MyCopilot`) that verifies code ownership, technical depth, design reasoning, and job fit from a candidate's resume, git repositories, build logs, and job description.

Built on the official 7-method evaluation harness (`start`, `suggest`, `asked`, `record`, `notes`, `report`, `rank`), supporting both **Copilot** and **AI-Only** modes as well as multi-candidate **Ranking**.

## Key Documents & Deliverables

| Path | Description |
| --- | --- |
| [`RESEARCH.md`](RESEARCH.md) | Research findings, problem analysis, and empirical motivation (human-written). |
| [`SOLUTION.md`](SOLUTION.md) | Solution design, trade-offs, and evaluation discussion (human-written). |
| [`LATENCY_REPORT.md`](LATENCY_REPORT.md) | Measured Kaggle T4 latency, RAM, and VRAM report across all 7 harness methods. |
| [`resource_report.json`](resource_report.json) | Raw profiling metrics exported from Kaggle T4 GPU execution. |
| [`requirements.txt`](requirements.txt) | Pinned core Python dependencies. |
| [`doc/ARCHITECTURE.md`](doc/ARCHITECTURE.md) | System pipeline, `my_copilot/` module map, and core design choices. |
| [`doc/SETUP_AND_REPRODUCIBILITY.md`](doc/SETUP_AND_REPRODUCIBILITY.md) | Local CPU, Kaggle T4 GPU, harness, and evaluation reproduction steps. |
| `my_copilot/` | Full copilot implementation (forensics, mutation probes, planner, judge, local LLM engine, ranker, security). |
| `eval/` & `test_forensics.py` | Unit tests, edge-case stress suite, semantic benchmark, ablation, metamorphic, ranker stability, and security suites. |
| `docs/` | Official starter-kit protocol, report format, sample, and reference specifications. |

## Highlights & Verified Results (Kaggle Tesla T4 GPU)

- **100% Offline Runtime:** Runs locally on `qwen2.5-coder-7b-instruct-q4_k_m.gguf` (`4.36 GB`, 4-bit quantized, CUDA 12 GPU offload) with zero network access during preparation, live turns, reporting, or ranking.
- **Resource Footprint:** Peak Process RAM `851.9 MB` (`0.83 GB` / `30 GB` limit) and Peak GPU VRAM `2723.0 MB` (`2.66 GB` per GPU on T4 x2 / `16 GB` single-T4 limit).
- **Method Latency (Strict Harness Validation — Exit Code `0`, Zero Warnings):**
  - `start()`: mean `2.215s` (`max 2.274s`, limit `<= 600s`)
  - `suggest()` / `asked()` / `notes()` / `report()`: `0.000s` (pre-compiled evidence-grounded probes, limit `<= 20s`)
  - `record()`: mean `0.019s` on deterministic fast-path, `~4–6s` on local GPU semantic verification (limit `<= 20s`)
  - `rank()`: `0.001s` (limit `<= 600s`)
- **Evaluation Gates (`SUITE SUMMARY: ALL GATES PASSED`):**
  - **Forensics Unit Tests (`test_forensics.py`):** PASS
  - **Edge-Case Stress Suite (`eval/stress_test.py`):** `3/3` PASS
  - **Semantic Verification Benchmark (`eval/semantic_benchmark.py`):** `9/10` Strict PASS (`+6/10` over Symbolic-Only, `0/3` false accusations on genuine authors)
  - **Ablation, Metamorphic, Ranker & Security Suite (`eval/ablation_and_metamorphic.py`):** `15/15` personas PASS, `0.00` ESL/terse fluency gap, `1.0` 20-shuffle Kendall's Tau + IIA PASS, `8/8` red-team attacks caught (`0/4` benign FP)

## Quick Start

### 1. Install Core Dependencies
```bash
pip install -r requirements.txt
```
For local GPU semantic verification (`llama-cpp-python` + CUDA 12 + GGUF model download), follow [`doc/SETUP_AND_REPRODUCIBILITY.md`](doc/SETUP_AND_REPRODUCIBILITY.md).

### 2. Run via Official Harness

**Copilot mode:**
```bash
python3 -m harness run \
  --class my_copilot/copilot.py:MyCopilot \
  --candidate candidates/candidate_01 \
  --job-description ranking/job_description.md \
  --script examples/scripts/demo_script.json \
  --out runs/candidate_01
```

**AI-only mode:**
```bash
python3 -m harness run \
  --class my_copilot/copilot.py:MyCopilot \
  --mode ai_only \
  --candidate candidates/candidate_01 \
  --job-description ranking/job_description.md \
  --out runs/ai-only-candidate_01
```

**Multi-candidate ranking:**
```bash
python3 -m harness rank \
  --class my_copilot/copilot.py:MyCopilot \
  --runs runs/rank-candidate_01 runs/rank-candidate_02 runs/rank-candidate_03 \
         runs/rank-candidate_04 runs/rank-candidate_05 runs/rank-candidate_06 \
  --out runs/ranking
```

### 3. Notebook Submission Entry Point
The submitted Kaggle notebook sets up the pinned environment and local model, and ends with the harness entry point:
```python
from harness import run
run(MyCopilot())
```