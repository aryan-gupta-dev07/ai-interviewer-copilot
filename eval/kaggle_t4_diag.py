"""Kaggle T4 GPU Diagnostic Run #1: Real GGUF 7B accuracy, latency, VRAM, and strict GPU repro validator."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run(cmd: list[str], env: dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    print(f"\n$ {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, text=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit {proc.returncode}): {' '.join(cmd)}")
    return proc


def _gpu_vram_snapshot(label: str) -> None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
        print(f"[GPU {label}] {out}")
    except Exception:
        print(f"[GPU {label}] nvidia-smi unavailable")


def main() -> None:
    print("=" * 90)
    print("KAGGLE T4 DIAGNOSTIC RUN #1 — REAL GGUF LLM VALIDATION")
    print("=" * 90)
    _gpu_vram_snapshot("start")

    # 1. Verify llama_cpp + GGUF model discovery
    sys.path.insert(0, str(ROOT))
    from my_copilot.llm_engine import _discover_gguf_model

    model_path = _discover_gguf_model()
    print(f"Discovered GGUF model: {model_path}")
    if not model_path:
        raise SystemExit("ERROR: No .gguf model found. Download Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf first.")

    # 2. Unpack all 6 candidates with valid Linux paths (fast deterministic pass, 0 GPU)
    print("\n[Step 1/4] Preparing Linux harness transcripts for all 6 candidates...")
    cpu_env = dict(os.environ)
    cpu_env["COPILOT_DISABLE_LLM"] = "1"
    for i in range(1, 7):
        cid = f"candidate_0{i}"
        out_dir = ROOT / "runs" / f"shield_{cid}"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        _run(
            [
                sys.executable, "-m", "harness", "run",
                "--class", "my_copilot/copilot.py:MyCopilot",
                "--candidate", f"candidates/{cid}",
                "--script", "examples/scripts/demo_script.json",
                "--out", f"runs/shield_{cid}",
            ],
            env=cpu_env,
        )

    # 3. Run full 12-persona multi-language benchmark WITH REAL GPU LLM (isolated subprocess)
    print("\n[Step 2/4] Running 12-persona Multi-Language Benchmark on REAL GPU LLM...")
    gpu_env = dict(os.environ)
    gpu_env.pop("COPILOT_DISABLE_LLM", None)
    t_bench0 = time.perf_counter()
    _run([sys.executable, "eval/benchmark_accuracy.py"], env=gpu_env)
    bench_s = time.perf_counter() - t_bench0
    print(f"[Benchmark Wall Time] {bench_s:.1f}s")

    # 4. Run REAL Smart-Path GPU `harness repro` (isolated subprocess = clean VRAM)
    print("\n[Step 3/4] Running REAL Smart-Path GPU `harness repro` (candidate_06, 4 real turns)...")
    repro_dir = ROOT / "runs" / "kaggle_gpu_repro"
    if repro_dir.exists():
        shutil.rmtree(repro_dir)
    t_repro0 = time.perf_counter()
    repro_proc = _run(
        [
            sys.executable, "-m", "harness", "repro",
            "--class", "my_copilot/copilot.py:MyCopilot",
            "--candidate", "candidates/candidate_06",
            "--script", "eval/gpu_repro_script.json",
            "--out", "runs/kaggle_gpu_repro",
        ],
        env=gpu_env,
        check=False,
    )
    repro_s = time.perf_counter() - t_repro0

    # 5. Summary & rank() latency sanity check
    print("\n[Step 4/4] Final Diagnostic Summary & rank() Latency Check...")
    metrics_path = ROOT / "eval" / "baseline_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
    max_turn_ms = max((p.get("avg_turn_ms", 0.0) for p in metrics.get("personas", [])), default=0.0)

    # Measure pure-Python rank() latency (must be <1s, 0 VRAM)
    from my_copilot.copilot import MyCopilot

    r1_report = json.loads((repro_dir / "run1" / "report.json").read_text(encoding="utf-8")) if (repro_dir / "run1" / "report.json").is_file() else {}
    t_rk0 = time.perf_counter()
    cp_rank = MyCopilot()
    cp_rank.rank(
        {"path": str(ROOT / "ranking" / "job_description.md")},
        [{"candidate": "c6", "report": r1_report}],
    )
    rank_ms = (time.perf_counter() - t_rk0) * 1000.0

    print("\n" + "=" * 90)
    print("DIAGNOSTIC SCORECARD (COPY-PASTE THIS BACK):")
    print(f"  Model Backend          : {metrics.get('backend')}")
    print(f"  12-Persona Pass Rate   : {metrics.get('overall_pass_rate')}%")
    print(f"  Cheater Catch Rate     : {metrics.get('cheater_catch_rate')}%")
    print(f"  Terse False-Reject     : {metrics.get('terse_false_reject_rate')}%")
    print(f"  Fluency Bias Gap       : {metrics.get('fluency_bias_gap')} levels (target <= 0.50)")
    print(f"  Ranking Accuracy       : {metrics.get('ranking_accuracy')}%")
    print(f"  BM25 Off-Script        : {metrics.get('offscript_bm25_ok')}")
    print(f"  Max Avg Turn Latency   : {max_turn_ms:.1f} ms (limit: 20,000 ms)")
    print(f"  Smart-Path GPU repro   : EXIT CODE {repro_proc.returncode} ({repro_s:.1f}s total for run1+run2)")
    print(f"  rank() Latency (0 VRAM): {rank_ms:.2f} ms (limit: 1,000 ms)")
    print("=" * 90)


if __name__ == "__main__":
    main()