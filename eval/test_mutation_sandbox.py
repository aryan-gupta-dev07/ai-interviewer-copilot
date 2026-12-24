"""Smoke test for sandboxed live operator-mutation execution across all 6 candidates."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from my_copilot.evidence import EvidenceVault
from my_copilot.forensics import analyze_repository
from my_copilot.mutation_runner import verify_mutants_in_sandbox


def main() -> None:
    targets = [f"candidate_0{i}" for i in range(1, 7)]
    t_total = time.perf_counter()
    grand = {"tested": 0, "killed": 0, "timeout": 0, "survived": 0, "skipped": 0}

    with tempfile.TemporaryDirectory(prefix="copilot_bundle_test_", ignore_cleanup_errors=True) as tmp:
        tmp_root = Path(tmp)

        for cid in targets:
            cand_dir = ROOT / "candidates" / cid
            cand_json = cand_dir / "candidate.json"
            if not cand_json.is_file():
                continue

            meta = json.loads(cand_json.read_text(encoding="utf-8"))
            br_by_repo: dict[str, dict] = {}
            for b in meta.get("build_results", []):
                br = dict(b)
                if br.get("build_log") and not br.get("build_log_path"):
                    br["build_log_path"] = str((cand_dir / br["build_log"]).resolve())
                if br.get("run_output") and not br.get("run_output_path"):
                    br["run_output_path"] = str((cand_dir / br["run_output"]).resolve())
                br_by_repo[br["repo"]] = br

            print(f"\n==================== {cid} ====================")
            for repo_meta in meta.get("repos", []):
                rname = repo_meta["name"]
                bundle_path = cand_dir / repo_meta["bundle"]
                dest = tmp_root / cid / rname
                dest.parent.mkdir(parents=True, exist_ok=True)

                clone = subprocess.run(
                    ["git", "clone", "--quiet", str(bundle_path), str(dest)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                if clone.returncode != 0:
                    print(f"  [CLONE FAILED] {rname}: {clone.stderr.strip()}")
                    continue

                br = br_by_repo.get(rname, {"repo": rname, "status": "unknown"})
                repo_info = {"name": rname, "path": str(dest), "url": repo_meta.get("url", "")}

                vault = EvidenceVault()
                vault.load_start_inputs({}, [repo_info], {}, [br])
                rf = analyze_repository(repo_info, br, vault)

                t0 = time.perf_counter()
                summary = verify_mutants_in_sandbox(
                    repo_path=dest,
                    primary_lang=rf.primary_language,
                    build_result=br,
                    mutants=rf.operator_mutants,
                    max_mutants=4,
                )
                dt = time.perf_counter() - t0
                for k in grand:
                    grand[k] += summary.get(k, 0)

                print(
                    f"  Repo: {rname} ({rf.primary_language}) | build={br.get('status')} "
                    f"| Extracted={len(rf.operator_mutants)} | Run={dt:.2f}s | {summary}"
                )
                for m in rf.operator_mutants[:4]:
                    status = getattr(m, "exec_status", "not_run")
                    ms = getattr(m, "exec_ms", 0.0)
                    ft = getattr(m, "failing_test", None)
                    snip = getattr(m, "failure_snippet", None)
                    print(
                        f"    [{status:8s}] {m.path}:{m.line_no} ({m.original_op}->{m.mutated_op}) "
                        f"{ms:.0f}ms | test={ft} | {snip}"
                    )

    print(f"\n=== GRAND TOTAL === {grand} | Total wall time: {time.perf_counter() - t_total:.2f}s")


if __name__ == "__main__":
    main()