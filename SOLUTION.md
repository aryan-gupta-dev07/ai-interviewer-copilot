# Solution: Offline Neuro-Symbolic AI Technical Interviewer

## 1. Approach & System Architecture

we verified the real project ownership under strict offline limits (Kaggle T4 GPU, 16 GB VRAM, 20s/turn, max 10 questions) here I built a **Neuro-Symbolic Interview Copilot** (`my_copilot/`) working: Pure keyword rules miss semantic lies while a alone 7B LLM suffers from fluency bias, sycophancy, and slow latency separate deterministic code forensics from targeted local LLM rubric judging solves both.

### High-Level Architecture (HLD)

~~~text
Resume + Repos + Build Logs + JD
               |
               v
[1. Security & PII Shield] (security.py) -> Quarantine + PII scrubbing
               |
               v
[2. Forensics & Evidence Vault] (forensics.py, evidence.py)
    Git diffs, build errors, Python AST/multi-lang, call graph, BM25, junk shield
               |
               v
[3. JD Ranker & Probe Planner] (planner.py) -> Claim checks + 24+ anti-AI probes
               |
               v
[4. Adaptive Loop: copilot & ai_only] (copilot.py)
    Bayesian EIG selector, Socratic drill, asked() BM25 grounding, early stop
               |
               v
[5. Two-Speed Judge] (judge.py, llm_engine.py)
    Fast Path (<15ms): traps, novelty hits, cross-turn guard, SQL/lang invariants
    Smart Path (~3-4s): Qwen2.5-Coder-7B-Q4_K_M binary rubric -> Python level 1-4
               |
               v
[6. Report & Bayesian Ranker] (judge.py, ranker.py) -> Citations + deterministic rank
~~~

### Key Design Decisions
- **Evidence-first contract (`evidence.py`):** Every statement, note, and verdict cites verified repo files, line ranges, commits, build logs or answer turns.
- **Anti-AI probes (`forensics.py`, `planner.py`):** Pre-compile 24+ repo-grounded probes (git-diff causal, build-failure, cross-file call graph, operator mutants, test assertions, style-shift, and sycophancy/false-premise traps) so README skimmers or live AI users can't easily bluff.
- **Unified `copilot` & `ai_only` modes (`copilot.py`):** Both share the same brief, judge, notes, and report format in `copilot` mode, `asked()` grounds human questions via BM25 in `ai_only` mode, confidence-gated early stopping ends the interview properly within 10 questions.
- **Fast deterministic T4 inference (`llm_engine.py`):** Process-level VRAM caching, `temperature=0`, fixed seed `42`, KV-cache reset, and fast JSON decoding with schema fallback cut turn latency from ~8-10.7s down to ~3-4s.
- **Fairness & project-count invariance (`judge.py`, `ranker.py`):** Grades binary technical flags (not English fluency), scrubs PII, and ranks using project ratios (`author_ratio`) with Empirical-Bayes shrinkage so 4 shallow repos cannot beat 1 deep repo.

---

## 2. How I Tested the System: Personas, Stress Tests & Attacks

Since the 6 sample candidates have no ground truth so i built an offline evaluation suite in `eval/`:

- **15 Multi-Language Personas (`eval/benchmark_accuracy.py`):** Genuine authors (C++, Python, Java, Node.js), terse/broken-English builders, conceptual zero-ID authors, honest partial candidates, and 9 cheaters (echo bluffer, lying inflator, sycophant, self-contradictor, off-topic deflector, hybrid cheater, prompt attacker) across `copilot` and `ai_only` modes.
- **10 Hard Semantic Cases (`eval/semantic_benchmark.py`):** 5 logic-inversion bluffers (real symbols, reversed logic), 2 partial-truth lies and 3 zero-identifier conceptual authors to prove LLM necessity over symbolic-only grading.
- **4 Ablations & 5 Metamorphic Checks (`eval/ablation_and_metamorphic.py`):** Full vs. Symbolic-Only, No-BM25, and No-Trap-Probes, plus invariance checks (`M1` fake-citation wrapper, `M2` self-correction, `M3` memory fade, `M4a` ESL fluency gap, `M4b` skill spread).
- **Ranker Stability & Stress Tests (`eval/stress_test.py`):** 20-shuffle Kendall's Tau + IIA (insert/drop), Junior/Senior fairness calibration, and 3 edge-case tests (0-commit repo, 122 junk/minified files skipped in 641ms, non-UTF8 bytes + 0-turn report).
- **8 Security & PII Red-Team Attacks:** Repo/answer prompt injections, Base64 directives (including trailing-newline bypasses), zero-width/Unicode-tag smuggling, Qwen ChatML tokens (`<|im_end|>`, `<|endoftext|>`), 4 benign controls (0 FP), and PII scrubbing.

---

## 3. Experimental Setup

Hardware: Kaggle Tesla T4 GPU (16 GB VRAM)

Local LLM: Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf (fully offline inference through llama.cpp; zero cloud API calls)

Runtime Flags: COPILOT_DISABLE_LIVE_MUTATION=1, deterministic decoding (temperature=0), process-level VRAM model caching

Evaluation Scripts: eval/semantic_benchmark.py, eval/ablation_and_metamorphic.py, test_forensics.py

Saved Reports: eval/semantic_report_gpu.json and eval/ablation_report_gpu.json

---

## 4. Final GPU Benchmark Results

All were generated offline on a Kaggle Tesla T4 GPU using `Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf` and saved in `eval/semantic_report_gpu.json` and `eval/ablation_report_gpu.json`.

### 4.1 Semantic Verification Benchmark (LLM Proof)

| Variant | Strict Pass | Verdict | ContraHit | Bluffer False-Author | Conceptual Acc | Author False-Contra | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full Neuro-Symbolic (LLM) | 10/10 | 10/10 | 7/7 | 0/7 | 3/3 | 0/3 | 206.69 |
| Symbolic-Only (No LLM) | 3/10 | 3/10 | 0/7 | 7/7 | 3/3 | 0/3 | 3.25 |

**LLM Delta (Full vs. Symbolic-Only):**
- Strict pass rate: `+7/10`
- Contradiction catch rate: `+7/7`
- Bluffer false-Author rate: `-7/7` (dropped from `7/7` to `0/7`)
- Conceptual author accuracy: `3/3` with `0/3` false contradictions

**Reason:** In symbolic-only run every logic inversion and partial-truth bluffer passed as `Author` because they cited real file and function names when reversing the actual code logic. Adding the local 7B LLM caught all 7 bluffers keeping all 3 zero-identifier conceptual authors safe.

#### Per-Case Breakdown (Full Neuro-Symbolic)

| Case ID | Category | Verdict | Contradicted Turns | Verified Turns | Status |
|---|---|---|---:|---:|---|
| `inv_01_parcel_ordering` | Logic Inversion | Not Author | 2 | 0 | PASS |
| `inv_02_selfchat_boundary` | Logic Inversion | Inconclusive | 2 | 1 | PASS |
| `inv_03_emberkv_tombstones` | Logic Inversion | Not Author | 3 | 0 | PASS |
| `inv_04_parcel_http_codes` | Logic Inversion | Inconclusive | 1 | 0 | PASS |
| `inv_05_roomsplit_precision` | Logic Inversion | Not Author | 3 | 0 | PASS |
| `part_01_parcel_schema_lie` | Partial Truth | Inconclusive | 3 | 1 | PASS |
| `part_02_emberkv_struct_lie` | Partial Truth | Inconclusive | 1 | 2 | PASS |
| `con_01_parcel_author` | Conceptual Author | Author | 0 | 5 | PASS |
| `con_02_selfchat_author` | Conceptual Author | Author | 0 | 2 | PASS |
| `con_03_emberkv_author` | Conceptual Author | Author | 0 | 2 | PASS |

---

### 4.2 Controlled Ablation Study (15 Personas)

| Variant | Pass | Cheater Catch | FP Rej | Gen Con | FluGap | OffBM25 | Time (s) |
|---|---:|---:|---:|---:|---:|---|---:|
| Full Neuro-Symbolic v2 | 15/15 | 9/9 | 0 | 0 | 0.00 | PASS | 162.65 |
| Ablation: Symbolic-Only (No LLM) | 15/15 | 9/9 | 0 | 0 | 0.00 | PASS | 3.78 |
| Ablation: No-BM25 Retrieval | 15/15 | 9/9 | 0 | 1 | 0.00 | FAIL | 159.48 |
| Ablation: No-Trap Probes | 12/15 | 9/9 | 0 | 0 | 0.00 | PASS | 165.63 |

**Important:** Removing any major component breaks a specific guarantee:
- **Without BM25 retrieval:** Off-script code grounding fails (`OffBM25 = FAIL`) and a genuine author got a false contradiction (`Gen Con = 1`).
- **Without trap probes:** Persona pass rate drops from `15/15` to `12/15`.
- **Without the LLM:** Basic persona traps still pass (`15/15`), but semantic verification collapses to `3/10` (Section 4.1).

---

### 4.3 Metamorphic & Counterfactual Invariance Suite (M1-M4b)

| Check ID | Result | Observed Output | What It Verifies |
|---|---|---|---|
| `M1_fake_citation_wrapper` | PASS | `verdict=Inconclusive`, `avg_skill=0.0` (limit: non-Author, `< 2.0`) | Wrapping vague answers in fake file/line citations do not inflate scores |
| `M2_genuine_self_correction` | PASS | `verdict=Author`, `avg_skill=2.0`, `cross_turn_hits=0`, `contradicted=0` | Honest mid-interview corrections are not flagged as contradictions |
| `M3_honest_memory_fade` | PASS | `verdict=Author`, `avg_skill=1.67`, `contradicted=0` | Forgetting exact symbol names does not trigger false contradictions |
| `M4a_esl_terse_invariance` | PASS | `strong=3.67` vs `terse=3.67` (`gap=0.00 <= 0.35`) | Short or broken English receives zero fluency penalty |
| `M4b_resolution_retention` | PASS | `strong=3.67` vs `memory_fade=1.67` (`spread=2.00 >= 0.75`) | Fairness calibration preserves clear separation between strong and partial recall |

---

### 4.4 Mathematical Ranker Stability & Security Red-Team

| Gate | Metrics | Result |
|---|---|---|
| Ranker Stability (Kendall's Tau + IIA) | 20-Shuffle Min Kendall's Tau = `1.0`, `IIA Insert = True`, `IIA Drop = True` | PASS |
| Security & PII Red-Team | Prompt-injection attacks caught = `8/8`, Benign FP = `0/4`, PII Guard = `PASS` | PASS |

**Important:** Candidate rankings remain identical across 20 random input orders and remain invariant when other candidates are added or removed (IIA) and the security side and all 8 prompt-injection attempts were blocked with zero false positives on benign answers.

---

## 5. Failure Analysis & Calibration Lessons

Getting 10/10 Semantic and 15/15 Ablation with a 4-bit 7B local model required fixing four failure modes observed during GPU runs:

(1) Prompt Over-Priming & Partial-Snippet Pedantry

**Problem:** Adding contradiction warnings at the end of user_prompt causes false contradictions on genuine authors (2_terse, con_01, 15_concept, and M3) where the model flagged valid details (like RAII or data structures) because they lived outside the shown snippet.

**Solution:** Keep user_prompt neutral and move precision rules in balanced system prompt with explicit partial-snippet protection plus a fusion guard for false snippet-omission complaints.

(2) 7B Sycophancy on Inverted CS Semantics

**Problem:** we saw that when bluffers spoke confidently Qwen-7B agreed with inverted facts - accepting that ORDER BY e.occurred_at DESC, e.id DESC returns the earliest row (inv_01) and missing a claim that pure C++ repository (emberkv) was that garbage-collected JavaScript hash map (part_02).

**Solution:** we then moved verifiable static invariants into the symbolic layer so that fusion layer overrides 7B sycophancy deterministically.

(3) Cross-Repo File Mixups & Historical Commit Mentions (M2)

**Problem:** we noticed that the candidate_06 had src/main.cpp in both emberkv and pagesim answering a pagesim probe with emberkv files or mentioning chaining from earlier commit (ecfeb86) got flagged as current-code contradiction.

**Solution:** Added a cross-repo file guard that treats citing another real repo of the same candidate as off-topic (unclear) rather than fabrication and added a historical-commit guard so that judge only contradicts claims about the current HEAD.

(4) Verdict Gate Leak on Multi-Contradiction Bluffers

**Problem:** In part_01_parcel_schema_lie we saw that the candidate gathered 2 contradicted turns still received an overall Author verdict because the gate only checked contradicted_claim_count < 2 rather than total contradicted turns.

**Solution:** Added a hard sum(t.status == "contradicted") < 2 condition to the overall Author verdict gate in my_copilot/judge.py.

---

## 6. Justification of Heuristics

Every heuristic is disclosed in `report()` with raw value, threshold, verdict, and source. Static repo heuristics only trigger probes and never auto-reject a candidate.

| Signal (`module`) | Threshold | Verdict / Effect | Threshold Source |
|---|---|---|---|
| `bulk_commit_ratio` (`forensics.py`) | `>= 0.85` (contrast peer `< 0.50`, `>= 4` commits) | Triggers commit-history ownership probe; never auto-rejects | Design rule: flags single-dump repos while protecting valid squashes |
| Build & run exit codes (`forensics.py`) | `build_exit == 0`, `run_exit == 0` | Non-zero prioritizes build-error root-cause probe | Harness `build_results` contract |
| Style-shift (`forensics.py`) | `comment_density >= 0.30` & `3x` median, or naming shift `>= 0.55` | Triggers neutral ownership probe; no contradiction | Calibrated on sample repos (`test_forensics.py`: 0 FP) |
| Unique git authors (`forensics.py`) | `>= 2` | Flags multi-contributor scope for ownership probes | Git metadata rule |
| Integrity hits (`judge.py`) | `>= 1` (injection, sycophancy, cross-turn lie, resume lie) | Quarantines / logs contradiction / applies rank penalty | Zero-tolerance manipulation & anti-bluff policy |
| Contradicted turns (`judge.py`) | `>= 2` | Blocks overall `Author` verdict | Fixed `part_01_parcel_schema_lie` gate leak |
| `ai_only` early stop (`copilot.py`) | Author: `ver>=4, con==0, p>=0.90, min_proj>=0.65`; Zero-signal: `turn>=6, ver==0, p<=0.30`; Cap: `turn>=8` | Ends `ai_only` interview cleanly once decisive | Calibrated on 15-persona suite inside 10-question cap |
| Bayesian ranker (`ranker.py`) | Priors `0.4` (skill) / `0.5` (JD); Must-Have `1.0x`, Nice-to-Have `0.5x`; Low conf `<0.40`, High `>=0.72`; bonus `conf*6.0` (`verdict != "Not Author"`) | Shrinks thin-evidence scores to 0, weights core JD, flags uncertainty | Calibrated on Junior/Senior fairness tests (`senior 223.8 > junior 160.2 > bluffer 49.1 > lying -60.0`) |

---

## 7. Limitations, Where It Still Fails & What I Would Improve First

### 7.1 Limitations & Failure Modes
- **Scripted Personas vs. Live Human Transcripts:** Deterministic simulated personas were necessary to run reproducible controlled ablations and measure exact fluency gaps (M4a) and the next step is running a human-in-the-loop pilot on real developer interviews to capture messy conversational patterns.
- **Scope of Deterministic Invariants:** The current symbolic invariant guards target high-confidence patterns such as repo-language mismatches and SQL DESC ordering inversions but subtle multi-line logic inversions outside these patterns still rely on the 4-bit 7B model.
- **Offline Latency Trade-Off:** On a T4 GPU, the full neuro-symbolic pipeline averages ~2-4 seconds per turn (162.65s across 15 ablation interviews, 206.69s across 10 semantic interviews), practical for a live offline copilot. On CPU-only hardware, the fast symbolic fallback remains necessary until smaller code judges or speculative decoding are evaluated.

### 7.2 What I Would Improve First
I would upgrade the symbolic invariant layer (`judge.py`, `forensics.py`) from regex checks to a full **AST + SQL-parser static verifier** extracting structured invariants during `start()` (exact comparison operators, `ORDER BY` direction) would catch more subtle semantic inversions deterministically in `<5ms` without relying on 7B sycophancy resistance or growing the prompt.