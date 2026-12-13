import json
import subprocess
import tempfile
from pathlib import Path

from my_copilot.evidence import EvidenceVault
from my_copilot.forensics import analyze_repository

cdir = Path("candidates/candidate_06")
cfg = json.loads((cdir / "candidate.json").read_text(encoding="utf-8"))
tmp = tempfile.mkdtemp()

repos = []
for r in cfg["repos"]:
    dest = f"{tmp}/{r['name']}"
    subprocess.run(["git", "clone", "-q", str(cdir / r["bundle"]), dest], check=True)
    repos.append({"name": r["name"], "url": r["url"], "path": dest})

brs = [
    {
        **b,
        "build_log_path": str(cdir / b["build_log"]),
        "run_output_path": str(cdir / b["run_output"]) if b.get("run_output") else None,
    }
    for b in cfg["build_results"]
]

vault = EvidenceVault()
vault.load_start_inputs(
    {"text_path": str(cdir / cfg["resume"]["text"])},
    repos,
    {"path": str(cdir / cfg["job_description"])},
    brs,
)

for r in repos:
    br = next(b for b in brs if b["repo"] == r["name"])
    f = analyze_repository(r, br, vault)
    print(
        f"{r['name']} -> {f.primary_language} | commits: {len(f.commits)} | "
        f"bulk: {f.bulk_commit_ratio} | build: {f.build_status} | "
        f"build_errs: {f.build_error_lines[:2]} | injections: {len(f.injection_hits)}"
    )
    
from my_copilot.planner import build_brief_and_plan

forensics_map = {
    r["name"]: analyze_repository(r, next(b for b in brs if b["repo"] == r["name"]), vault)
    for r in repos
}
brief, jd_reqs, _, probes = build_brief_and_plan(
    vault.resume_text, vault.jd_text, repos, forensics_map, vault
)
print("\nBRIEF SUMMARY:", brief["summary"])
for i, p in enumerate(brief["projects"], 1):
    print(f"  Project #{i}: {p['name']} (repo={p['repo']}, build={p['build_status']}) -> {p['relevance']}")
print("\nTOP 4 PROBES:")
for q in probes[:4]:
    print(f"  [{q.area} L{q.level}] {q.question}")    