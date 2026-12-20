"""Zero-hallucination evidence builder and verifier for all 6 harness evidence types."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

_FALLBACK_SKIP_DIRS = frozenset(
    {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", ".tox", ".mypy_cache"}
)


def _normalize_ws(text: str) -> str:
    """Collapse all whitespace/newlines to single spaces for harness-compatible quote checks."""
    return re.sub(r"\s+", " ", text.strip())


def _try_run_git(repo_path: str, args: list[str]) -> str | None:
    """Run a read-only git command safely; return None instead of crashing on empty/0-commit repos."""
    try:
        proc = subprocess.run(
            ["git", "-C", repo_path, "-c", "safe.directory=*", *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        )
        return proc.stdout
    except (subprocess.CalledProcessError, OSError):
        return None


class EvidenceVault:
    """Stores raw ground-truth artifacts and only mints 100% verified evidence objects."""

    def __init__(self) -> None:
        self.resume_text: str = ""
        self.resume_norm: str = ""
        self.jd_text: str = ""
        self.jd_norm: str = ""

        # repo_name -> {rel_path: list_of_lines}
        self.repo_files: dict[str, dict[str, list[str]]] = {}
        # repo_name -> list of full commit SHAs on main (newest first)
        self.repo_commits: dict[str, list[str]] = {}
        # repo_name -> {"build_log": str, "run_output": str, "build_norm": str, "run_norm": str}
        self.build_texts: dict[str, dict[str, str]] = {}
        # turn_number (1-indexed) -> raw candidate answer
        self.answers: dict[int, str] = {}

    def load_start_inputs(
        self,
        resume: dict[str, str],
        repos: list[dict[str, str]],
        job_description: dict[str, str],
        build_results: list[dict[str, Any]],
    ) -> None:
        """Index all read-only start() inputs deterministically."""
        resume_file = resume.get("text_path") or resume.get("path") or ""
        self.resume_text = self._read_file(resume_file) if resume_file else ""
        self.resume_norm = _normalize_ws(self.resume_text)

        jd_file = job_description.get("path") or job_description.get("text_path") or ""
        self.jd_text = self._read_file(jd_file) if jd_file else ""
        self.jd_norm = _normalize_ws(self.jd_text)

        for repo in sorted(repos, key=lambda r: r["name"]):
            name = repo["name"]
            path = repo["path"]
            self._index_repo_main(name, path)

        for br in sorted(build_results, key=lambda b: b["repo"]):
            repo_name = br["repo"]
            build_log = self._read_file(br["build_log_path"]) if br.get("build_log_path") else ""
            run_out = self._read_file(br["run_output_path"]) if br.get("run_output_path") else ""
            self.build_texts[repo_name] = {
                "build_log": build_log,
                "run_output": run_out,
                "build_norm": _normalize_ws(build_log),
                "run_norm": _normalize_ws(run_out),
            }

    def record_answer(self, turn: int, answer: str) -> None:
        """Store raw candidate answer for turn-level verbatim citations."""
        self.answers[turn] = answer or ""

    def _read_file(self, file_path: str) -> str:
        return Path(file_path).read_text(encoding="utf-8", errors="replace")

    def _index_repo_main(self, repo_name: str, repo_path: str) -> None:
        """Index tracked files and commit SHAs from branch 'main' (with safe fallback for 0-commit repos)."""
        commits_raw = _try_run_git(repo_path, ["rev-list", "main"])
        if commits_raw is None:
            commits_raw = _try_run_git(repo_path, ["rev-list", "HEAD"])
        self.repo_commits[repo_name] = (
            [c.strip() for c in commits_raw.splitlines() if c.strip()] if commits_raw else []
        )

        files_raw = _try_run_git(repo_path, ["ls-tree", "-r", "--name-only", "main"])
        if files_raw is None:
            files_raw = _try_run_git(repo_path, ["ls-tree", "-r", "--name-only", "HEAD"])

        root = Path(repo_path)
        if files_raw is not None:
            rel_paths = sorted(line.strip() for line in files_raw.splitlines() if line.strip())
        else:
            # 0-commit repo fallback: read working tree files directly while skipping git/vendor dirs
            rel_paths = []
            if root.is_dir():
                for p in sorted(root.rglob("*")):
                    if not p.is_file():
                        continue
                    rel_parts = p.relative_to(root).parts
                    if any(part in _FALLBACK_SKIP_DIRS for part in rel_parts):
                        continue
                    rel_paths.append("/".join(rel_parts))

        file_map: dict[str, list[str]] = {}
        for rel in rel_paths:
            # Always use POSIX forward slashes for harness evidence paths
            rel_posix = rel.replace("\\", "/")
            full_path = root / rel_posix
            if not full_path.is_file():
                continue
            try:
                raw_bytes = full_path.read_bytes()
                # Skip binary files from line-based code citations
                if b"\x00" in raw_bytes[:4096]:
                    continue
                text = raw_bytes.decode("utf-8", errors="replace")
                file_map[rel_posix] = text.splitlines()
            except OSError:
                continue

        self.repo_files[repo_name] = file_map

    # --- Verified Evidence Builders (return None if invalid) ---

    def cite_code(
        self, repo: str, path: str, start_line: int, end_line: int
    ) -> dict[str, Any] | None:
        rel = path.replace("\\", "/").lstrip("/")
        lines = self.repo_files.get(repo, {}).get(rel)
        if not lines:
            return None
        max_line = len(lines)
        s = max(1, min(int(start_line), max_line))
        e = max(s, min(int(end_line), max_line))
        return {
            "type": "code",
            "repo": repo,
            "path": rel,
            "start_line": s,
            "end_line": e,
        }

    def cite_commit(self, repo: str, commit_prefix: str) -> dict[str, Any] | None:
        prefix = commit_prefix.strip()
        if len(prefix) < 7:
            return None
        for full_sha in self.repo_commits.get(repo, []):
            if full_sha.startswith(prefix):
                return {"type": "commit", "repo": repo, "commit": full_sha}
        return None

    def cite_build(self, repo: str, quote: str | None = None) -> dict[str, Any] | None:
        entry = self.build_texts.get(repo)
        if entry is None:
            return None
        if quote is None:
            return {"type": "build", "repo": repo}
        norm_q = _normalize_ws(quote)
        if not norm_q:
            return None
        if norm_q in entry["build_norm"] or norm_q in entry["run_norm"]:
            return {"type": "build", "repo": repo, "quote": quote.strip()}
        return None

    def cite_answer(self, turn: int, quote: str) -> dict[str, Any] | None:
        raw = self.answers.get(turn)
        norm_q = _normalize_ws(quote)
        if raw is None or not norm_q:
            return None
        if norm_q in _normalize_ws(raw):
            return {"type": "answer", "turn": turn, "quote": quote.strip()}
        return None

    def cite_resume(self, quote: str) -> dict[str, Any] | None:
        norm_q = _normalize_ws(quote)
        if not norm_q or norm_q not in self.resume_norm:
            return None
        return {"type": "resume", "quote": quote.strip()}

    def cite_jd(self, quote: str) -> dict[str, Any] | None:
        norm_q = _normalize_ws(quote)
        if not norm_q or norm_q not in self.jd_norm:
            return None
        return {"type": "job_description", "quote": quote.strip()}

    def filter_valid(self, items: list[dict[str, Any] | None]) -> list[dict[str, Any]]:
        """Drop invalid/None items and deduplicate deterministically."""
        seen: set[tuple[Any, ...]] = set()
        out: list[dict[str, Any]] = []
        for item in items:
            if not item:
                continue
            key = tuple(sorted(item.items()))
            if key not in seen:
                seen.add(key)
                out.append(item)
        return out