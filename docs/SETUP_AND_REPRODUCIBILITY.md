# Setup & Reproducibility Guide

End-to-end instructions to reproduce all harness runs, evaluation suites, and Kaggle T4 GPU latency/VRAM measurements for `my_copilot/copilot.py:MyCopilot`.

## 1. Prerequisites & Offline Policy

- **Python:** Tested on Python `3.10+` (local CPU/symbolic runs) and Python `3.13` (Kaggle GPU container).
- **Hardware:** Local symbolic mode runs on any CPU; full Neuro-Symbolic GPU verification runs within the NVIDIA Tesla T4 (`16 GB` VRAM, `30 GB` RAM) specification using `qwen2.5-coder-7b-instruct-q4_k_m.gguf` (`4.36 GB`).
- **Offline Runtime Guarantee:** Network access is used **only** during one-time setup (installing wheels and downloading the GGUF model). All interview preparation (`start`), live turns (`suggest`, `asked`, `record`, `notes`), reporting (`report`), and ranking (`rank`) execute 100% offline with zero external API calls.

## 2. Core Installation (Local / CPU)

```bash
git clone [https://github.com/aryan-gupta-dev07/ai-interviewer-copilot.git](https://github.com/aryan-gupta-dev07/ai-interviewer-copilot.git)
cd ai-interviewer-copilot
python3 -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Local GPU Model Setup (Kaggle T4 / CUDA 12)

Install the GPU inference runtime, CUDA 12 runtime/cuBLAS libraries, and profiling helper:

```bash
pip install psutil huggingface_hub nvidia-cuda-runtime-cu12 nvidia-cublas-cu12
pip install --prefer-binary llama-cpp-python \
  --extra-index-url [https://abetlen.github.io/llama-cpp-python/whl/cu124](https://abetlen.github.io/llama-cpp-python/whl/cu124)
```

Download the 4-bit quantized local GGUF model once before running offline:

```bash
python3 -c "
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id='Qwen/Qwen2.5-Coder-7B-Instruct-GGUF',
    filename='qwen2.5-coder-7b-instruct-q4_k_m.gguf',
    local_dir='models',
)
"
```

Set the runtime environment variables:

```bash
export COPILOT_MODEL_PATH="$(pwd)/models/qwen2.5-coder-7b-instruct-q4_k_m.gguf"
export COPILOT_DISABLE_LIVE_MUTATION=1
export COPILOT_GPU_LAYERS=-1
```

## 4. Reproducing Official Harness Runs

### Copilot Mode (All 6 Sample Candidates)
```bash
for c in candidate_01 candidate_02 candidate_03 candidate_04 candidate_05 candidate_06; do
  COPILOT_DISABLE_LIVE_MUTATION=1 python3 -m harness run \
    --class my_copilot/copilot.py:MyCopilot \
    --candidate "candidates/${c}" \
    --job-description ranking/job_description.md \
    --script examples/scripts/demo_script.json \
    --out "runs/rank-${c}"
done
```

### AI-Only Mode
```bash
COPILOT_DISABLE_LIVE_MUTATION=1 python3 -m harness run \
  --class my_copilot/copilot.py:MyCopilot \
  --mode ai_only \
  --candidate candidates/candidate_01 \
  --job-description ranking/job_description.md \
  --out runs/ai-only-candidate_01
```

### Multi-Candidate Ranking
```bash
COPILOT_DISABLE_LIVE_MUTATION=1 python3 -m harness rank \
  --class my_copilot/copilot.py:MyCopilot \
  --runs runs/rank-candidate_01 runs/rank-candidate_02 runs/rank-candidate_03 \
         runs/rank-candidate_04 runs/rank-candidate_05 runs/rank-candidate_06 \
  --out runs/ranking
```

All runs validate in strict mode (`lenient: false`, `exit_code: 0`, zero problems, zero warnings).

## 5. Reproducing Evaluation Suites

Run the four verification suites from the repository root (after generating the `runs/rank-candidate_*` harness artifacts above):

```bash
python3 test_forensics.py
python3 eval/stress_test.py
COPILOT_DISABLE_LIVE_MUTATION=1 python3 eval/semantic_benchmark.py
COPILOT_DISABLE_LIVE_MUTATION=1 python3 eval/ablation_and_metamorphic.py
```

Expected headline gates on Kaggle T4 GPU (`LLM Active: True`):
- **Forensics Unit Tests:** PASS (`0.55s`)
- **Edge-Case Stress Suite:** `3/3` PASS (`0.30s`)
- **Semantic Verification Benchmark:** `9/10` Strict PASS (`+6/10` over Symbolic-Only `3/10`, `0/3` false contradictions on genuine conceptual authors)
- **Ablation, Metamorphic, Ranker & Security Suite:** `15/15` personas PASS, `0.00` ESL/terse fluency gap, `1.0` 20-shuffle Kendall's Tau + IIA PASS, `8/8` red-team attacks caught (`0/4` benign FP) — `SUITE SUMMARY: ALL GATES PASSED`

## 6. Reproducing on Kaggle (Submission Notebook)

1. Open the submitted public Kaggle notebook (`ai-interviewer-copilot-submission`) with **GPU T4** enabled.
2. Click **Save Version -> Save & Run All** (zero manual steps required).
   - **Cell 1** clones the public repository, installs dependencies, downloads `qwen2.5-coder-7b-instruct-q4_k_m.gguf`, and sets `COPILOT_DISABLE_LIVE_MUTATION=1`.
   - **Cell 2** runs the required harness entry point (`from harness import run; run(MyCopilot())`) and validates cleanly with `Exit code: 0`.
3. To reproduce the full benchmark and profiling artifacts recorded in `LATENCY_REPORT.md` and `resource_report.json` (Peak RAM `851.9 MB`, Peak VRAM `2723.0 MB` / `2.66 GB` per GPU on `T4 x2`), execute the commands in Sections 4 and 5 in the same Kaggle GPU environment.