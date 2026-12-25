# Field Research: Technical Project Evaluation & Methods Studied

## 1. How Interviewers Evaluate Candidate Projects Today & Existing Tools

In most of the hiring pipelines today the project evaluation is mostly manual and shallow because the interviewer have limited time so they have less time to go deep in actual repository.

### 1.1 Current Manual Process
- **Resume bullet scanning:** Recruiters and HR mostly read project titles, tech stack keywords (like C++, Python, SQLite, React) and claimed qualification  without checking if those claims actually exist in the code.

- **Quick GitHub skim:** when a repo link is attached interviewers spend 2–3 minutes in  `README.md` or the folder structure checking git commit history, diff hunks, test assertions, or actually building and running the repo almost never happens in real hiring.

- **Generic verbal walkthrough:** The interview usually starts with questions like "Walk me through your project", "What was the hardest bug you fixed?" or "How would you scale this?". A candidate who remember the README or using live AI tool during the call can answer this easily.

- **Take-home assignments:** Some teams send a small coding task instead of checking past projects. This take hours of  candidate's time and has become easy to solve using AI coding assistants.

### 1.2 Existing Tools & AI Interviewers
To scale screening, companies currently use four main types of tools:

1. **Automated Coding & DSA Platforms (HackerRank, CodeSignal):** Candidates solve timed algorithm problems, SQL queries, or MCQs in a browser sandbox. Scoring is automated using hidden test cases.
2. **Live Pair-Programming IDEs (CoderPad, HackerRank CodePair):** A shared browser IDE where a human interviewer can see the candidate write, run, and debugging the code live.
3. **Outsourced Technical & Async Video Platforms (Karat, HireVue):** Karat uses trained external human interviewers with standardized rubrics so engineering teams save that time. HireVue runs one-way recorded video interviews or structured Q&A with automated scoring/transcription.
4. **AI Technical Interviewers (Mercor, micro1, and generic LLM interview bots):** Automated text or voice bots read a candidate's resume and the job description ask follow-up technical question and generate a summary or score at the end.

---

## 2. What Each Approach Does Well vs. Where It Fails

| Approach / Tool | What It Does Well | Where It Fails for Project Verification |
|---|---|---|
| **Manual Human Walkthrough** | Flexible conversation, good intuition on trade-offs, can adapt to unexpected answers. | No time to inspect full repos, git diffs, or build logs; strong fluency bias (confident English speakers score higher than nervous/terse genuine builders); inconsistent across interviewers. |
| **DSA Platforms (HackerRank, CodeSignal)** | Fast, objective, scalable, easy to compare hundreds of candidates on the same problem. | Tests puzzle-solving not whether the candidate actually built their resume projects, understands system trade-offs, or writes real maintainable code. |

| **Live Coding IDEs (CoderPad)** | Good signal on live debugging, coding habits, and communication. | Still depends on human interviewer preparation; does not verify ownership of the candidate's existing GitHub projects or detect fabricated resume claims. |

| **Outsourced / Async Video (Karat, HireVue)** | Standardized rubrics and structured hiring pipeline. | Expensive (for human-as-a-service) or rigid neither performs deep code-level repo forensics, build checks, or live anti-AI code probing. |

| **AI Interviewers (Mercor, micro1, LLM bots)** | Available 24/7, low cost per screen, fast resume-to-question generation. | Mostly grounded in resume text, not the actual repo code/git history; easily fool by fluent ChatGPT-style bluffers; sycophantic when candidates sound confident vulnerable to prompt injection, relies on hosted cloud APIs (privacy and offline issues). |

###  Gaps Across Existing Tools
1. **No code-to-claim verification:** Existing tools trust the resume or README instead of checking whether claimed features, tests and build actually works on `main`.
2. **Easy to game with live AI:** Generic project questions can be paste in an LLM in real time tools rarely ask about the specific commit diffs, broken build errors, or edge-case operator flips that require the real author memory.
3. **Fluency bias vs. real knowledge:** Both human interviewers and standard LLM graders reward long, polished English answers and penalize terse, broken-English developers who actually know the mechanism.
4. **Weak integrity & manipulation defenses:** Untrusted candidate repos (READMEs, comments, commit messages) and live answers can contain prompt-injection directives that can trick the standard LLM interviewers.
5. **Non-deterministic & biased ranking:** Ask LLM to rank candidates or summing project counts introduces order bias and favors candidates with 4 shallow repos over 1 deep project.

---

## 3. Methods Studied: Why I Chose or Rejected Each

To solve these gaps within strict local-model constraints (offline T4 GPU, 16 GB VRAM, 20s/turn limit, max 10 questions), I studied multiple methods across three areas: understanding code, choosing questions, and judging/ranking answers.

### 3.1 Understanding Code (Repository Analysis & Context)

- **Rejected — Resume & README-only parsing:**
  - *Why rejected:* Resumes and READMEs are candidate-written text they can be  outdated, or contain prompt-injection lines. They cannot prove code ownership.
- **Rejected — Simple Git heuristics alone (commit count / single bulk commit auto-reject):**
  - *Reject:* A genuine developer sometime squashes commits before pushing, or has a repo with 0 commits or a single initial commit using bulk-commit ratio as an automatic "Not Author" verdict creates unfair false rejections.
- **Rejected — Pure regex code parsing:**
  - *Problem:* Real repositories contain messy folders (`node_modules/`, `dist/`, minified bundles, `.ipynb` notebooks, non-UTF8 files). Regex alone breaks in multi-language syntax and pick the junk symbols.
- **Rejected — Dumping the entire repository into the LLM context:**
  - *Why rejected:* Local 7B quantized models have a tight context budget (around 3K–4K tokens for fast T4 latency). Dumping raw files causes truncation and slows every turn and make the model miss the exact bug or function being discussed.

- **Chosen — Multi-Signal Static Forensics + Junk-Repo Shield:**
  - *Reason:* Deterministic Python analysis run in ~2 seconds during `start()`, costs zero VRAM, and extract the hard ground truth like git diff hunks (exact changed lines and commit hashes), multi-commit file evolution, compiler/runtime build errors with nearby code context and python AST + multi-language/notebook symbol extraction, cross-file call graphs and untested core functions. A junk-repo shield skips binaries, minified files, and build that artifacts safely.
- **Chosen — BM25 Targeted Code Retrieval:**
  - *Reason:* Instead of stuffing the whole repo into the prompt, BM25 retrieves only the top code snippets matching the active question and the candidate's actual answer so that also solves the "off-script" problem: if a genuine developer mentions a real file outside the initial probe BM25 fetch it so the judge can verify it instead of marking it unsupported.

---

### 3.2 Choosing Questions (Interview Planning & Probing)

- **Rejected — Generic open-ended project questions:**
  - *Problem:* Questions like "How does your project work?" give almost zero impact between a real author and one reading the README or using an AI assistant live.
- **Rejected — Fixed static question order:**
  - *Reason:* With a strict 10-question cap across multiple projects and 4 evaluation areas (Ownership, Understanding, Design Reasoning, Job Fit) a fixed checklist can waste turns on areas that are already cleared while leaving gaps in critical JD requirements.
- **Rejected — Free-form LLM question generation on every turn:**
  - *Problem:* Small local models can hallucinate line numbers ask about functions that do not exist which violates strict evidence traceability and slows down `suggest()`.

- **Chosen — Pre-Compiled Evidence-Grounded Anti-AI Probes:**
  - *Reason:* During `start()`, the planner builds the targeted probes directly tied to real repo evidence:
    - *Git-diff causal probes:* it ask why a specific bug-fix commit changed a line and what breaks if it is reversed.
    - *Build-failure probes:*  it ask for root cause of an actual compiler/runtime error in `build_results`.
    - *Cross-file call-graph & commit-evolution probes:* understanding how state flows across files rather than guessing from one snippet.
    - *Operator-mutant & test-assertion probes:* Flip a real operator (like `>` to `>=`) or point to a real test assertion to test exact boundary behavior.
    - *Sycophancy & false-premise traps:* Ask about a resume claim missing from `main` or a non-existent technology to catch bluffers who agree with anything.
- ** — Confidence-Guided Selection (Bayesian EIG), Socratic Drills & Early Stopping:**
  - *Problem:* Selecting the next probe based on skill/project  makes the most of the 10-question limit and when a answer is vague or partial a 3-step Socratic drill pushes for concrete internal detail. In `ai_only` mode confidence gated early stopping ends the interview cleanly once authorship and skill signals cross threshold instead of wasting turns.

---

### 3.3 Judging Answers, Security & Candidate Ranking

- **Rejected — Pure symbolic / keyword matching:**
  - *Problem:* While symbolic rules catch missing technologies, echoes and traps in milliseconds they cannot verify semantic correctness. A smart bluffer who cites real file and function names while inverting the actual logic ( ex claiming `ORDER BY ... DESC` returns the earliest row, or claiming floats when the code uses integer paise) passes pure symbolic checks.
- **Rejected — Direct LLM numeric scoring (asking the LLM for a 1–4 or 1–10 score):**
  - *Reject:* Local 7B models show three problems when asked for direct numeric scores: fluency bias (longer fluent answers get higher numbers), score drift across runs, and sensitivity to phrasing.
- **Rejected — Calling the heavy LLM on every single turn:**
  - *Problem:* placeholder answers, pure prompt-injection turns, and explicit cross-turn self-contradictions don't need GPU inference. Running LLM blindly on every turn wastes latency and risks 7B hallucinations on trivial cases.
- **Rejected — Hosted cloud LLM APIs (GPT-4o / Claude / Groq):**
  - *Reason:* Strictly disallowed by the offline local-model requirement and creates privacy risks when sending private candidate repositories to external servers.
- **Rejected — LLM-based candidate ranking:**
  - *Problem:* Pairwise or listwise LLM ranking is slow, non-deterministic sensitive to input order and prone to fluency or project count bias.
- **Rejected — Plain English regex for prompt-injection defense:**
  - *Problem:* Simple rules are bypassed using zero-width characters, Unicode tag smuggling, Base64-encoded instructions, or model-specific ChatML closing tokens (`<|im_end|>`).

- **Chosen — Two-Speed Neuro-Symbolic Judge (Symbolic Fast-Path + Local `Qwen2.5-Coder-7B-Q4_K_M`):**
  - *Reason:* The fast symbolic layer handle that clear deterministic signals ( cross-turn belief contradictions, static repo-language conflicts, SQL `DESC` inversion checks, and prompt-injection quarantine) in milliseconds. Substantive answers can go to the local 4-bit quantized `Qwen2.5-Coder-7B-Instruct` model via `llama.cpp` on T4 GPU fitting within ~5 GB VRAM with process-level model caching and `temperature=0`, fixed seed.
- **Chosen — Reason-First Binary Rubric JSON + Deterministic Python Scoring:**
  - *Reason:* Instead of asking the 7B model to guess a score, the model writes one short reasoning sentence first and fills binary flags (`contradicts_repo`, `explained_mechanism`, `explained_why_or_edge_case`, `answered_wrong_topic`, etc.). Python maps those booleans to levels 1–4 and thus removes fluency drift while keeping GPU runs reproducible.
- **Chosen — Multi-Layer Security Quarantine & PII Scrubber:**
  - *Reason:* Normalizing text and wrapping all untrusted repo/answer text inside `<untrusted_data>` tags prevents manipulation from both repositories and live answers. Scrubbing names colleges emails and locations protects fairness.
- **Chosen — Pure-Python Empirical-Bayes JD-Weighted Ranker:**
  - *Reason:* Runs in milliseconds with zero VRAM and 100% determinism. It weights must have requirements (`1.0x`) over (`0.5x`)  as it uses Empirical-Bayes shrinkage so candidates with thin evidence are pulled towards 0 instead of inflated normalizes by project ratio (`author_ratio`) so that 4 shallow repos cannot beat 1 deep repo, and explicitly flags `Inconclusive` candidates rather than treating them as `Not Author`.