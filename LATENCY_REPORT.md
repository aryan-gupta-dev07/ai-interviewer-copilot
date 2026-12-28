# Latency, Memory, and VRAM Report

Measured on a clean end-to-end Kaggle GPU commit run (`ai-interviewer-copilot-submission`, Version 4, total notebook run `1035.4s`, zero harness errors or warnings).

## 1. Execution Environment & Model

- **Hardware:** Kaggle NVIDIA Tesla T4 (`15,360 MiB` VRAM per GPU; evaluated within the 1x T4 16 GB VRAM / 30 GB RAM specification)
- **Local Model:** `qwen2.5-coder-7b-instruct-q4_k_m.gguf` (`4.36 GB`, 4-bit quantized, CUDA 12 GPU offload enabled)
- **Runtime Configuration:** `COPILOT_DISABLE_LIVE_MUTATION=1` (deterministic static probe mode, `temperature=0`)
- **Network Mode:** 100% offline during interview preparation, live turns, reporting, and ranking
- **Raw Artifact:** `resource_report.json` (exported from Kaggle `/kaggle/working/resource_report.json`)

## 2. Memory & VRAM Footprint

| Resource | Measured Peak | Evaluation Limit | Utilization | Status |
|---|---:|---:|---:|---|
| **Peak Process RAM** | `851.9 MB` (`0.83 GB`) | `30 GB` | `2.8%` | PASS |
| **Peak GPU VRAM** | `2723.0 MB` (`2.66 GB`)* | `16 GB` | `16.6%` (single-GPU equivalent `~33%`) | PASS |

*\*Measured via `nvidia-smi` per-GPU peak on Kaggle `T4 x2` where the `4.36 GB` GGUF weights + KV cache are offloaded across GPUs (`~5.3 GB` combined footprint), remaining well within a single `16 GB` T4 GPU.*

## 3. Per-Method Latency Breakdown (Harness Profiling)

Profiled across `candidate_01` (copilot), `candidate_06` (copilot), `candidate_01` (AI-only), and multi-candidate ranking using the official harness interface:

| Method | Calls | Min (s) | Median (s) | Mean (s) | Max (s) | Official Limit | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `start()` | 3 | `2.185` | `2.185` | `2.215` | `2.274` | `<= 600s` (10 min) | PASS |
| `suggest()` | 7 | `0.000` | `0.000` | `0.000` | `0.000` | `<= 20s` | PASS |
| `asked()` | 7 | `0.000` | `0.000` | `0.000` | `0.000` | `<= 20s` | PASS |
| `notes()` | 6 | `0.000` | `0.000` | `0.000` | `0.000` | `<= 20s` | PASS |
| `record()` (fast-path) | 7 | `0.002` | `0.022` | `0.019` | `0.030` | `<= 20s` | PASS |
| `report()` | 3 | `0.000` | `0.000` | `0.000` | `0.000` | `<= 20s` | PASS |
| `rank()` | 1 | `0.001` | `0.001` | `0.001` | `0.001` | `<= 600s` (10 min) | PASS |

### Why `suggest()`, `notes()`, and `report()` are Sub-Millisecond
During `start()` (`~2.2s`), the forensic engine parses git history, build logs, AST/call graphs, operator mutants, and test assertions, pre-compiling 24–25 evidence-grounded anti-AI probes in memory. Serving the next probe (`suggest()`), updating live notes (`notes()`), and assembling the final grounded report (`report()`) therefore execute deterministically without blocking on LLM decoding.

## 4. End-to-End Harness Run Timings (All 6 Sample Candidates)

Full harness execution including subprocess startup, strict validation (`lenient: false`, `exit_code: 0`), and transcript generation:

| Harness Run | Mode | Wall Time (s) | Validation |
|---|---|---:|---|
| `candidate_01` (cold start / initial load) | Copilot | `13.34` | PASS |
| `candidate_02` | Copilot | `3.03` | PASS |
| `candidate_03` | Copilot | `3.03` | PASS |
| `candidate_04` | Copilot | `2.86` | PASS |
| `candidate_05` | Copilot | `2.91` | PASS |
| `candidate_06` | Copilot | `2.98` | PASS |
| `candidate_01` | AI-Only | `2.94` | PASS |
| `candidate_06` | AI-Only | `2.89` | PASS |
| Multi-candidate `rank()` (all 6 candidates) | Ranking | `0.19` | PASS |

## 5. Live LLM-Invoked `record()` Latency (Substantive Multi-Turn Interviews)

In the harness smoke runs above, short placeholder answers hit the deterministic symbolic fast-path (`0.019s` mean). When candidates provide substantive technical explanations that require semantic verification against code context, `record()` invokes the local `Qwen2.5-Coder-7B` model on GPU:

| Benchmark Suite | Scope | Symbolic-Only (No LLM) | Full Neuro-Symbolic (LLM Active) | Avg. Per Multi-Turn Interview |
|---|---|---:|---:|---:|
| **Semantic Verification Benchmark** | 10 multi-turn adversarial & genuine cases | `2.74s` (`3/10` pass) | `220.09s` (`9/10` pass) | `~22.0s` (`~4–6s` per LLM-verified turn) |
| **Controlled Ablation Suite** | 15 multi-turn personas | `3.50s` | `191.72s` (`15/15` pass) | `~12.8s` per full interview |

Even on deep semantic turns where local LLM verification triggers, per-turn `record()` latency remains comfortably below the `20s` harness response budget while delivering a `+6/10` strict pass gain over symbolic-only verification.

## 6. Evaluation Suite Runtime Summary

- **Forensics Unit Tests (`test_forensics.py`):** `0.55s` — PASS
- **Edge-Case Stress Suite (`eval/stress_test.py`):** `0.30s` — PASS (`3/3`)
- **Semantic Verification Benchmark (`eval/semantic_benchmark.py`):** `225.45s` — PASS
- **Ablation, Metamorphic, Ranker & Security Suite (`eval/ablation_and_metamorphic.py`):** `611.25s` — PASS (`ALL GATES PASSED`)