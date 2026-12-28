# System Architecture — AI Interviewer Copilot

A deterministic-first, **Neuro-Symbolic** interview copilot running 100% offline on a local quantized model (`qwen2.5-coder-7b-instruct-q4_k_m.gguf`) via the 7-method evaluation harness (`my_copilot/copilot.py:MyCopilot`).

## 1. High-Level Pipeline

```text
[Resume + Git Bundles + Build Logs + Job Description]
                        │
                        ▼
     ┌──────────────────────────────────────┐
     │  1. start() — Offline Forensics      │  (~2.2s, zero LLM blocking)
     │  forensics.py + mutation_runner.py   │
     │  security.py (repo injection filter) │
     └──────────────────┬───────────────────┘
                        │  Verified claims, git diffs, call graph,
                        │  operator mutants, test assertions
                        ▼
     ┌──────────────────────────────────────┐
     │  2. planner.py — Probe Compiler      │
     │  Ranks projects by JD relevance &    │
     │  pre-compiles 24–25 anti-AI probes   │
     └──────────────────┬───────────────────┘
                        │
                        ▼
  ┌────────────────────────────────────────────┐
  │  3. Interview Loop (<= 10 turns)           │
  │  suggest() -> asked() -> record() -> notes │
  │  - security.py: answer injection/PII guard │
  │  - judge.py: symbolic fast-path (~0.02s)   │
  │              + llm_engine.py GPU semantic  │
  │              verification (est. ~4–6s/turn)│
  └─────────────────────┬──────────────────────┘
                        │  Grounded evidence records (evidence.py)
                        ▼
     ┌──────────────────────────────────────┐
     │  4. report() & rank()                │
     │  - Grounded Author / Not Author /    │
     │    Inconclusive verdict + heuristics │
     │  - ranker.py: deterministic ranking  │
     │    with uncertainty flags            │
     └──────────────────────────────────────┘
```

## 2. Module Map (`my_copilot/`)

| Module | Responsibility |
|---|---|
| `copilot.py` | Exposes `MyCopilot` implementing all 7 harness methods (`start`, `suggest`, `asked`, `record`, `notes`, `report`, `rank`) across `copilot` and `ai_only` modes. |
| `forensics.py` | Extracts resume projects, matches git bundles, verifies claims against source/build logs, and builds cross-file call graphs, commit-diff hunks, and untested symbol inventories. |
| `mutation_runner.py` | Generates concrete operator-mutant probes (e.g., `<` to `<=`, `>` to `>=`) anchored to real source lines and test assertions; runs in fast static operator-boundary mode under `COPILOT_DISABLE_LIVE_MUTATION=1`. |
| `planner.py` | Ranks candidate projects by JD overlap, constructs the 4-area interview plan (`ownership`, `understanding`, `design_reasoning`, `job_fit`), and adapts probe order if the interviewer asks a custom question. |
| `judge.py` | Evaluates each candidate answer against the asked question, repository facts, and prior turns; routes terse/non-substantive answers through a fast symbolic path and substantive explanations through GPU semantic verification. |
| `llm_engine.py` | Manages local CUDA-accelerated inference for `qwen2.5-coder-7b-instruct-q4_k_m.gguf` with deterministic decoding (`temperature=0`) and zero network calls at runtime. |
| `evidence.py` | Enforces traceability by binding every brief statement, live note, score, and verdict to real conversation turns, commit hashes, file paths, and line ranges. |
| `ranker.py` | Deterministically ranks N candidates for a shared JD based on verified ownership, job-fit evidence, build health, and contradicted-claim penalties, explicitly flagging `Inconclusive` uncertainty. |
| `security.py` | Quarantines prompt-injection strings in repository files/commits and candidate answers, and enforces the PII/protected-attribute guard on suggested questions. |

## 3. Core Design Choices

- **Pre-compiled Forensic Probes:** Running static and git analysis once in `start()` (~2.2s with `COPILOT_DISABLE_LIVE_MUTATION=1`) keeps `suggest()`, `asked()`, `notes()`, and `report()` sub-millisecond while ensuring every question targets real diffs, build failures, or code boundaries rather than generic LLM trivia.
- **Neuro-Symbolic Verification:** Pure symbolic checks miss plausible-sounding logic inversions (`3/10` on `eval/semantic_benchmark.py`), while pure LLM judges drift and hallucinate citations. Combining symbolic grounding with local 7B semantic verification achieves `9/10` (`+6/10` causal delta) with `0/3` false accusations on genuine authors.
- **Conservative Verdicts & Fairness:** Insufficient evidence defaults to `Inconclusive` rather than guessing. Content-focused scoring with BM25 retrieval yields a `0.00` ESL/terse fluency gap across the 15-persona ablation suite (`eval/ablation_and_metamorphic.py`).
- **Low Resource Footprint:** Peak `851.9 MB` (`0.83 GB`) RAM and `2723.0 MB` (`2.66 GB` per GPU on Kaggle `T4 x2`; `~5.3 GB` combined offload) VRAM, fitting comfortably within the single-T4 `16 GB` VRAM / `30 GB` RAM evaluation budget.

## 4. Verification Artifacts

- **Harness & Latency:** `LATENCY_REPORT.md`, `resource_report.json`
- **Unit & Stress Tests:** `test_forensics.py`, `eval/stress_test.py` (`3/3` pass)
- **Benchmarks & Invariance:** `eval/semantic_benchmark.py` (`9/10`), `eval/ablation_and_metamorphic.py` (`15/15` personas, Kendall's Tau `1.0`, `8/8` red-team attacks caught, `0/4` benign false positives)