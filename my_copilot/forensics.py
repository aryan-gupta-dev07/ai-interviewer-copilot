"""Deterministic, language-agnostic Git, code, and build forensics engine."""

from __future__ import annotations

import re
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from my_copilot.evidence import EvidenceVault
from my_copilot.security import InjectionHit, scan_and_quarantine

_LANG_BY_EXT: dict[str, str] = {
    ".py": "Python",
    ".js": "JavaScript",
    ".mjs": "JavaScript",
    ".cjs": "JavaScript",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
    ".jsx": "JavaScript",
    ".java": "Java",
    ".c": "C",
    ".h": "C/C++",
    ".cpp": "C++",
    ".cc": "C++",
    ".hpp": "C++",
    ".go": "Go",
    ".rs": "Rust",
    ".sql": "SQL",
    ".sh": "Shell",
}

_SYMBOL_PATTERNS: list[re.Pattern[str]] = [
    # Python def/class
    re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b"),
    # JS/TS function/class
    re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function|class)\s+([A-Za-z_$][A-Za-z0-9_$]*)\b"),
    # Java/C++ class/struct/method
    re.compile(
        r"^\s*(?:public|private|protected|static|final|virtual|inline|template\s*<[^>]+>\s*)*"
        r"(?:class|struct|interface|enum)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
    ),
    re.compile(
        r"^\s*(?:public|private|protected)\s+(?:static\s+)?[A-Za-z0-9_<>\[\],\s]+\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("
    ),
    # C/C++ top-level function (column 0)
    re.compile(r"^(?:static\s+|inline\s+|virtual\s+)?[A-Za-z_][A-Za-z0-9_:*&<> ]+\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^;]*\)\s*(?:const\s*)?\{?\s*$"),
]

_IMPORT_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"^\s*(?:from\s+([A-Za-z0-9_.]+)\s+import|import\s+([A-Za-z0-9_., ]+))"),  # Python / Java / JS
    re.compile(r"""require\(\s*['"]([^'"]+)['"]\s*\)"""),  # CommonJS
    re.compile(r"""^\s*import\s+.*?\s+from\s+['"]([^'"]+)['"]"""),  # ESM
    re.compile(r'^\s*#include\s*[<"]([^>"]+)[>"]'),  # C/C++
]

_MAGIC_CONST_RE = re.compile(
    r"^\s*(?:const\s+|final\s+|static\s+|#define\s+)?([A-Z][A-Z0-9_]{2,})\s*(?:=|\s)\s*([0-9]+(?:\.[0-9]+)?|0x[0-9a-fA-F]+)\b"
)

_BUGFIX_MSG_RE = re.compile(
    r"\b(fix|bug|error|crash|race|edge|revert|broken|workaround|patch|retry|timeout|leak|overflow|deadlock)\b",
    re.IGNORECASE,
)

_ERROR_LOG_RE = re.compile(
    r"(error:|fatal:|exception|traceback|failed|fail\b|assertionerror|segmentation fault|undefined reference|cannot find)",
    re.IGNORECASE,
)


@dataclass
class CommitInfo:
    sha: str
    timestamp: int
    subject: str
    added: int = 0
    deleted: int = 0
    files: list[str] = field(default_factory=list)


@dataclass
class SymbolInfo:
    path: str
    name: str
    start_line: int
    end_line: int


@dataclass
class ConstantInfo:
    path: str
    name: str
    value: str
    line_no: int


@dataclass
class RepoForensics:
    repo_name: str
    repo_url: str
    primary_language: str
    languages: dict[str, int]
    total_files: int
    source_files: list[str]
    test_files: list[str]
    total_loc: int
    commits: list[CommitInfo]
    unique_author_count: int
    commit_span_hours: float
    bulk_commit_ratio: float
    bugfix_commits: list[CommitInfo]
    hotspot_files: list[tuple[str, int]]
    imports: list[str]
    symbols: list[SymbolInfo]
    magic_constants: list[ConstantInfo]
    readme_path: str | None
    readme_sanitized: str
    build_status: str
    build_exit_code: int
    build_command: str
    run_exit_code: int | None
    run_command: str | None
    build_error_lines: list[str]
    run_error_lines: list[str]
    run_summary_lines: list[str]
    injection_hits: list[InjectionHit]
    heuristics: list[dict[str, Any]]


def _run_git(repo_path: str, args: list[str]) -> str:
    proc = subprocess.run(
        ["git", "-C", repo_path, "-c", "safe.directory=*", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return proc.stdout


def _analyze_git(repo_name: str, repo_path: str) -> tuple[list[CommitInfo], int, list[InjectionHit]]:
    """Parse full main-branch commit history, numstats, and author count (never leaking PII)."""
    # Format: COMMIT|<sha>|<unix_ts>|<author_email_hash_key>|<subject>
    raw = _run_git(
        repo_path,
        ["log", "main", "--numstat", "--format=COMMIT|%H|%ct|%ae|%s"],
    )

    commits: list[CommitInfo] = []
    authors: set[str] = set()
    hits: list[InjectionHit] = []
    current: CommitInfo | None = None

    for line in raw.splitlines():
        if line.startswith("COMMIT|"):
            parts = line.split("|", 4)
            if len(parts) == 5:
                _, sha, ts_str, author_email, subject = parts
                authors.add(author_email.strip().lower())
                clean_subj, subj_hits = scan_and_quarantine(
                    subject, source=f"{repo_name}:commit:{sha[:7]}"
                )
                hits.extend(subj_hits)
                current = CommitInfo(
                    sha=sha.strip(),
                    timestamp=int(ts_str) if ts_str.isdigit() else 0,
                    subject=clean_subj.strip(),
                )
                commits.append(current)
        elif current is not None and "\t" in line:
            cols = line.split("\t")
            if len(cols) == 3:
                add_s, del_s, fpath = cols
                if add_s.isdigit():
                    current.added += int(add_s)
                if del_s.isdigit():
                    current.deleted += int(del_s)
                current.files.append(fpath.strip().replace("\\", "/"))

    return commits, len(authors), hits


def _is_test_file(rel_path: str) -> bool:
    low = rel_path.lower()
    name = Path(low).name
    return (
        "/test" in f"/{low}"
        or "/tests/" in f"/{low}"
        or name.startswith("test_")
        or name.endswith(("_test.py", ".test.js", ".spec.js", ".test.ts", "test.java", "_test.cpp", "_test.c"))
    )


def _extract_code_signals(
    repo_name: str,
    file_map: dict[str, list[str]],
) -> tuple[
    dict[str, int],
    list[str],
    list[str],
    int,
    list[str],
    list[SymbolInfo],
    list[ConstantInfo],
    str | None,
    str,
    list[InjectionHit],
]:
    lang_counts: Counter[str] = Counter()
    source_files: list[str] = []
    test_files: list[str] = []
    total_loc = 0
    imports_set: set[str] = set()
    symbols: list[SymbolInfo] = []
    constants: list[ConstantInfo] = []
    hits: list[InjectionHit] = []
    readme_path: str | None = None
    readme_sanitized = ""

    for rel_path in sorted(file_map.keys()):
        lines = file_map[rel_path]
        ext = Path(rel_path).suffix.lower()

        if Path(rel_path).name.lower().startswith("readme") and readme_path is None:
            readme_path = rel_path
            readme_sanitized, r_hits = scan_and_quarantine(
                "\n".join(lines), source=f"{repo_name}:{rel_path}"
            )
            hits.extend(r_hits)

        # Scan all text files for embedded prompt injections (comments, docs, etc.)
        if rel_path != readme_path:
            _, file_hits = scan_and_quarantine(
                "\n".join(lines), source=f"{repo_name}:{rel_path}"
            )
            hits.extend(file_hits)

        lang = _LANG_BY_EXT.get(ext)
        if not lang:
            continue

        total_loc += len(lines)
        lang_counts[lang] += len(lines)
        if _is_test_file(rel_path):
            test_files.append(rel_path)
        else:
            source_files.append(rel_path)

        file_sym_lines: list[tuple[str, int]] = []
        for idx, line in enumerate(lines, start=1):
            # Imports
            for imp_re in _IMPORT_PATTERNS:
                m = imp_re.search(line)
                if m:
                    raw_imp = next((g for g in m.groups() if g), "")
                    for tok in raw_imp.split(","):
                        cleaned = tok.strip().split(" as ")[0].strip()
                        if cleaned and len(cleaned) <= 60:
                            imports_set.add(cleaned)
                    break

            # Symbols
            for sym_re in _SYMBOL_PATTERNS:
                m = sym_re.match(line)
                if m:
                    sym_name = m.group(1)
                    if sym_name not in {"if", "for", "while", "switch", "catch", "return"}:
                        file_sym_lines.append((sym_name, idx))
                    break

            # Hardcoded uppercase constants (numeric)
            mc = _MAGIC_CONST_RE.match(line)
            if mc and len(constants) < 40:
                constants.append(
                    ConstantInfo(
                        path=rel_path,
                        name=mc.group(1),
                        value=mc.group(2),
                        line_no=idx,
                    )
                )

        # Approximate symbol line spans deterministically
        for i, (sym_name, start_l) in enumerate(file_sym_lines):
            next_start = file_sym_lines[i + 1][1] - 1 if i + 1 < len(file_sym_lines) else len(lines)
            end_l = max(start_l, min(next_start, start_l + 60))
            symbols.append(SymbolInfo(path=rel_path, name=sym_name, start_line=start_l, end_line=end_l))

    return (
        dict(sorted(lang_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        source_files,
        test_files,
        total_loc,
        sorted(imports_set),
        symbols,
        constants,
        readme_path,
        readme_sanitized,
        hits,
    )


def _extract_log_highlights(text: str, limit: int = 8) -> tuple[list[str], list[str]]:
    """Pull exact verbatim error lines and test/summary lines from build/run logs."""
    errors: list[str] = []
    summaries: list[str] = []
    if not text:
        return errors, summaries

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _ERROR_LOG_RE.search(line) and len(errors) < limit:
            errors.append(line)
        elif re.search(r"\b(ran \d+ test|ok\b|pass|tests?\s+\d+|passed|failed)\b", line, re.IGNORECASE):
            if len(summaries) < limit:
                summaries.append(line)

    return errors, summaries


def analyze_repository(
    repo_info: dict[str, str],
    build_info: dict[str, Any],
    vault: EvidenceVault,
) -> RepoForensics:
    """Run full deterministic forensics on a single repository."""
    repo_name = repo_info["name"]
    repo_path = repo_info["path"]
    repo_url = repo_info.get("url", "")

    commits, unique_authors, git_hits = _analyze_git(repo_name, repo_path)
    file_map = vault.repo_files.get(repo_name, {})

    (
        languages,
        source_files,
        test_files,
        total_loc,
        imports,
        symbols,
        constants,
        readme_path,
        readme_sanitized,
        code_hits,
    ) = _extract_code_signals(repo_name, file_map)

    all_hits = git_hits + code_hits
    primary_lang = next(iter(languages.keys()), "Unknown")

    # Commit span & bulk commit ratio
    if len(commits) >= 2:
        timestamps = [c.timestamp for c in commits if c.timestamp > 0]
        span_hours = round((max(timestamps) - min(timestamps)) / 3600.0, 2) if timestamps else 0.0
    else:
        span_hours = 0.0

    total_added = sum(c.added for c in commits)
    max_added = max((c.added for c in commits), default=0)
    bulk_ratio = round(max_added / total_added, 3) if total_added > 0 else 0.0

    bugfix_commits = [c for c in commits if _BUGFIX_MSG_RE.search(c.subject)]

    # File edit frequency hotspots (excluding README/lockfiles)
    file_touch_counts: Counter[str] = Counter()
    for c in commits:
        for f in c.files:
            if not Path(f).name.lower().startswith("readme"):
                file_touch_counts[f] += 1
    hotspots = sorted(file_touch_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:8]

    # Build & run logs
    b_texts = vault.build_texts.get(repo_name, {})
    build_errors, _ = _extract_log_highlights(b_texts.get("build_log", ""))
    run_errors, run_summaries = _extract_log_highlights(b_texts.get("run_output", ""))

    build_status = build_info.get("status", "unknown")
    build_exit = int(build_info.get("build_exit_code", -1))
    run_exit = build_info.get("run_exit_code")

    # Build transparent heuristic entries matching REPORT_FORMAT.md
    heuristics: list[dict[str, Any]] = [
        {
            "name": f"Largest single-commit addition ratio in {repo_name}",
            "raw_value": bulk_ratio,
            "threshold": 0.85,
            "verdict": (
                "Concentrated bulk commit pattern; probe development history during interview rather than inferring non-authorship."
                if bulk_ratio >= 0.85
                else "Incremental commit distribution across main branch."
            ),
            "source": "Internal design rule: >85% of added lines in one commit triggers a targeted ownership/history probe, never an automatic verdict.",
        },
        {
            "name": f"Build and runtime execution health for {repo_name}",
            "raw_value": f"build_exit={build_exit}, run_exit={run_exit}",
            "threshold": "build_exit=0 and run_exit=0",
            "verdict": (
                "Build failed; probe root cause and whether claimed features were ever compiled."
                if build_status != "success" or build_exit != 0
                else (
                    "Build succeeded but runtime/test execution returned non-zero exit code; probe failing run."
                    if run_exit is not None and int(run_exit) != 0
                    else "Build and runtime execution both succeeded cleanly."
                )
            ),
            "source": "Harness build_results contract: exit code 0 indicates clean build/run.",
        },
    ]

    if all_hits:
        heuristics.append(
            {
                "name": f"Untrusted prompt-injection pattern count in {repo_name}",
                "raw_value": len(all_hits),
                "threshold": 1,
                "verdict": "Suspicious directive-like text detected and quarantined from LLM grading instructions.",
                "source": "Security policy: any instruction-override pattern in repo files or commit messages is quarantined.",
            }
        )

    return RepoForensics(
        repo_name=repo_name,
        repo_url=repo_url,
        primary_language=primary_lang,
        languages=languages,
        total_files=len(file_map),
        source_files=source_files,
        test_files=test_files,
        total_loc=total_loc,
        commits=commits,
        unique_author_count=unique_authors,
        commit_span_hours=span_hours,
        bulk_commit_ratio=bulk_ratio,
        bugfix_commits=bugfix_commits,
        hotspot_files=hotspots,
        imports=imports,
        symbols=symbols,
        magic_constants=constants,
        readme_path=readme_path,
        readme_sanitized=readme_sanitized,
        build_status=build_status,
        build_exit_code=build_exit,
        build_command=str(build_info.get("build_command", "")),
        run_exit_code=int(run_exit) if run_exit is not None else None,
        run_command=build_info.get("run_command"),
        build_error_lines=build_errors,
        run_error_lines=run_errors,
        run_summary_lines=run_summaries,
        injection_hits=all_hits,
        heuristics=heuristics,
    )