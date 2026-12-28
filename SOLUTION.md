# Solution

## How my system works

Here, I observed that using only rules miss false semantic claims and with simple 7B model the  i faced the problem of fluency bias, slow speed and false agreement so i combined both (rules for hard facts and local 7B model for semantic meaning).

First of all the solution is clean and protect(security.py) it first blocks the injection prompts from the main repo text and answers and I remove/scrub PII (personal details like name, email).

(2) Repo forensics & evidence (forensics.py, evidence.py): start() (~2.2s) in git diffs, commit history, build errors, Python AST + multi-language symbols, cross-file calls, operator boundaries, and BM25 search make indexes.
Here evidence.py links every claim, note, and verdict to real file path, line numbers, commit hash.

(3) Planning question(planner.py) here i match the JD from project and rank according to it and make 20-25 repo grounded question from it(commit-diff, build-error, cross-file call, operator flip, and false-premise traps).

(4) Running the interview(copilot.py): copilot and ai_only both use the same engine. In copilot mode if any human interviewer ask it's own question then 'asked()' find the relevant code using BM25. In ai_only mode, when it gets enough evidence about the candidate then it can stop the system even before the 10 question.

(5) Two-speed judging (judge.py, llm_engine.py): For short, vague, trap and rule break answer is judged in milliseconds(~0.02s). For real technical explanations the offline (Qwen2.5-Coder-7B-Instruct-Q4_K_M) goes to GPU(temperature=0, seed 42, VRAM cached) and returns yes/no for rubric flags and python calculate the level 1-4 from it.

(6) Report & ranking (judge.py, ranker.py): Final grounded report and pure python deterministic ranking is made that works on project ratio(author_ratio) and JD weight instead of project count.

## How I tested system

I have made the offline test suite in 'eval/' as the sample candidate do not have the ground truth or real answer key.

It has 15 personas (eval/benchmark_accuracy.py): real authors (C++, Python, Java and Node.js), short/broken-English developers, conceptual authors that forgets the real function name, partial-knowledge candidates and types of cheaters (word echoer, liar, self-contradictor, off-topic, prompt attacker) in both modes.

It has 10 semantic test cases (eval/semantic_benchmark.py): here the 5 bluffers that mention the real function name and reverse the logic, 2 for partial truth and 3 for conceptual genuine authors that proves the necessity of LLM.

In Ablation & fairness checks (eval/ablation_and_metamorphic.py): I checked  every part without(LLM, BM25, trap probes) and ran the 5 consistency tests that shows that score shouldn't increase in fake citations and there should be no penalty for honest self correction and not giving false for forgotten name. 

There should be zero penalty for broken english or sort of rules. There must a clear gap between strong vs weak candidate.

## Setup and final Kaggle T4 results

Hardware & Model: Kaggle Tesla T4 GPU (16 GB VRAM spec), offline Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf (4.36 GB) via llama.cpp, COPILOT_DISABLE_LIVE_MUTATION=1, temperature=0.

Resources & Speed: Peak RAM  is 851.9 MB (0.83 GB), Peak VRAM 2723.0 MB (2.66 GB per GPU on T4 x2, ~5.3 GB combined), start() avg 2.215s, suggest() / asked() / notes() / report() 0.000s, record() fast-path 0.019s (GPU semantic turns about est. ~4–6s), rank() 0.001s.All harness runs Exit code: 0 with zero warnings.

Full Neuro-Symbolic (LLM): 9/10 strict pass (6/7 bluffers caught, 1/7 missed - part_01_parcel_schema_lie, 3/3 conceptual authors safe with 0/3 false contradictions, ~220s total).

Symbolic-Only (No LLM): 3/10 strict pass (0/7 bluffers caught, said all 7  Author, 3/3 conceptual authors safe, ~2.7–2.9s).
I add the local 7B model improved strict pass from 3/10 to 9/10 (+6/10). False Author on bluffers dropped from 7/7 to 1/7 and  all the 3 genuine conceptual authors remain safe (0/3 false contradictions).

Ablation Study (15 personas):Full v2: 15/15 pass, 9/9 cheaters caught, 0 false rejections, 0.00 fluency gap, OffBM25 = PASS (~192s).
No-BM25: OffBM25 = FAIL and fluency gap increased to 0.34(~168s).
No-Trap Probes: pass rate drops to 12/15(~197s).
Symbolic-Only: 15/15 pass (~3.5–3.7s) means basic traps can pass through rules but to catch semantic lies LLM is required.

It has Fairness, Ranker, Stress & Security: Here all 5 fairness checks(M1-M4b) pass ESL/terse gap 0.00 (3.67 vs 3.67), strong vs memory-fade spread 2.00 (3.67 vs 1.67).
For Ranker stability: kendall's Tau is 1.0 for 20 shuffles and insert/drop invariance 'True'. 
Security: 8/8 prompt-injection attacks caught, 0/4 false positives on normal answers, PII guard PASS.
Stress tests: 3/3 PASS (0-commit repo clean, 122 junk-files skip in 22ms, non-UTF8 + repo injection caught).

## Problem with Bugs during testing and how I fixed them

I observed that the penalty that authors got during strict prompt when the author mentioned something(RAII or data structure) not present in the shown snippet. So i decided to neutralise the user prompt and to guard the system from false complain during the outer code .

I saw that the local 7B model hallucinate in confident bluffer like (the oldest row is SQL ORDER BY ... DESC), so i fixed it by putting 100% deterministic repo language in python rule.

The problem of Same filename across 2 repos and old commits (M2): If the author talks about the old commit then judge should not consider it as a 'FALSE' claim so i treated it like a 'off-topic/unclear' and for old commit: added a historical commit guard so that it contradicts only for current HEAD.

I caught a problem of Multi-contradiction bug in this a bluffer with 2 contradicted turns is considered as author so i put a hard check (contradicted turns < 2 for Author).
In 'COPILOT_DISABLE_LIVE_MUTATION=1 mode' it still has one failure remaining(9/10) because sometimes the 7B model accepts a partial-truth lie as true.

## Heuristics and thresholds

Here the heuristic report() shows raw value, threshold, verdict, and source and not reject automatically but triggers probe.
When bulk_commit_ratio >= 0.85 (other repo < 0.50 and >= 4 commits): ask only ownership question, and not punish squash commits.
Build/run exit code != 0: build-failure give priority to root-cause question.
Style-shift (comment_density >= 0.30 and 3x median or naming shift >= 0.55): ask  neutral question(0 false positives on sample repos).
Unique git authors >= 2: ask candidate about its contribution on work.
Integrity hit >= 1 (injection, sycophancy trap, cross-turn lie, resume lie): gives penalty. Here the Contradicted turns >= 2:  it blocks the Author verdict.

When i get enough confidence or turns i use ai_only early stop(Author: ver >= 4, con == 0, p >= 0.90, min_proj >= 0.65; zero-signal: turn >= 6, ver == 0, p <= 0.30; cap at turn 8). Ranking weights: must-have JD requirement 1.0x, nice-to-have 0.5x, priors 0.4 (skill) / 0.5 (JD), low confidence < 0.40, high >= 0.72  so that score does not inflate for lower evidence.

## Limitations and what I would fix next

It still runs on evaluation scripted personas but in real human interviews it will have messy follow-ups and interruptions for which next real human pilot is needed.
Symbolic guards still works on high-confidence patterns (language mismatch, SQL DESC) but subtle partial-truth schema lies (like part_01_parcel_schema_lie it has 9/10  1 miss) still depends on 4-bit 7B model.

The 7B model will be slow for CPU-only machine so symbolic fallback works there (T4 GPU ~4–6s/turn). The first improvement in(judge.py and forensics.py) so that i can upgrade regex invariants to proper AST + SQL-parser static so that schema columns, table names, and comparison operators <5ms can deterministically verify so that it can caught partial-truth lies without depending on 7B model. 