"""Sandboxed live operator-mutation runner for execution-verified interview probing.

Copies a passing repository into an isolated temporary directory, verifies baseline
tests pass on the host runtime, then applies extracted OperatorMutant flips one at a
time under strict wall-clock timeouts to classify each mutant as:
  - killed   : test suite fails (extracts exact failing test name & assertion snippet)
  - timeout  : mutation induces hang / infinite loop (killed by timeout)
  - survived : test suite still passes (equivalent mutant or test-coverage blind spot)
  - skipped  : build failed, runtime tool unavailable, low disk, or baseline failed
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


# Patterns to extract concrete failing test names across Python, Node/JS, Java, and C++
_FAIL_TEST_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"^(?:FAIL|ERROR):\s+([A-Za-z0-9_.\-()/ ]+?)\s*$", re.MULTILINE),  # Python unittest
    re.compile(r"^FAILED\s+([^\s]+)", re.MULTILINE),  # pytest
    re.compile(r"^\s*(?:✖|×|not ok\s+\d+\s*-?)\s+(.+?)\s*$", re.MULTILINE),  # Node test runner / TAP
    re.compile(r"^\s*\[  FAILED  \]\s+([^\s(]+)", re.MULTILINE),  # GoogleTest C++
    re.compile(r"Assertion\s+`([^`]+)'\s+failed", re.MULTILINE),  # C/C++ assert()
    re.compile(r"at\s+([A-Za-z0-9_.$]+Test[A-Za-z0-9_.$]*)\(", re.MULTILINE),  # Java stacktrace
]

_ASSERT_SNIPPET_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(AssertionError:[^\n]{1,180})"),
    re.compile(r"(Assertion\s+[^\n]{1,180}failed[^\n]{0,60})"),
    re.compile(r"(Expected[^\n]{1,160})"),
    re.compile(r"(actual\s*[:=][^\n]{1,140})", re.IGNORECASE),
    re.compile(r"(Traceback[^\n]*\n(?:.*\n){0,4}.*Error:[^\n]{1,140})"),
]

_TEST_SEGMENT_RE = re.compile(
    r"\b(?:unittest|pytest|test|tests|ctest|junit|regress|check)\b", re.IGNORECASE
)
_COMPILED_LANGS = {"C++", "C", "Java", "Go", "Rust"}
_MIN_FREE_BYTES = 50 * 1024 * 1024  # 50 MB safety floor


@dataclass
class MutationExecResult:
    """Execution outcome for a single candidate operator mutant."""

    status: str  # killed | timeout | survived | skipped | error
    failing_test: str | None = None
    failure_snippet: str | None = None
    exec_ms: float = 0.0


def _clean_one_line(text: str, max_len: int = 160) -> str:
    collapsed = " ".join((text or "").split())
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max_len - 3].rstrip() + "..."


def _extract_test_command(run_command: str) -> str:
    """Isolate the test segment from chained commands like 'npm test && npm run headless'."""
    parts = [p.strip() for p in run_command.split("&&") if p.strip()]
    if not parts:
        return ""
    test_parts = [p for p in parts if _TEST_SEGMENT_RE.search(p)]
    return " && ".join(test_parts) if test_parts else parts[0]


def _normalize_command_for_host(cmd: str) -> tuple[str, list[str]]:
    """Normalize python/python3 invocations to sys.executable and return required binaries."""
    segments = [s.strip() for s in cmd.split("&&") if s.strip()]
    normalized: list[str] = []
    binaries: list[str] = []

    py_exe = f'"{sys.executable}"'
    for seg in segments:
        try:
            tokens = shlex.split(seg, posix=(os.name != "nt"))
        except ValueError:
            tokens = seg.split()
        if not tokens:
            continue
        head = tokens[0].strip("\"'")
        if head in {"python", "python3"}:
            seg = re.sub(r"^python3?\b", lambda _: py_exe, seg, count=1)
            binaries.append(sys.executable)
        else:
            binaries.append(head)
        normalized.append(seg)

    return " && ".join(normalized), binaries


def _binaries_available(binaries: list[str]) -> bool:
    for b in binaries:
        if not b:
            continue
        if b.startswith("./") or b.startswith(".\\") or os.path.sep in b or "/" in b:
            if Path(b).exists():
                continue
            if b.startswith("./") or b.startswith(".\\"):
                continue
            return False
        if shutil.which(b) is None:
            return False
    return True


def _select_sandbox_base(src_root: Path, min_free_bytes: int = _MIN_FREE_BYTES) -> Path | None:
    """Select the first writable directory with sufficient free disk space."""
    candidates: list[Path] = []
    env_dir = os.environ.get("COPILOT_SANDBOX_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend([Path(tempfile.gettempdir()), Path.cwd(), src_root.parent])

    seen: set[str] = set()
    for base in candidates:
        try:
            resolved = base.resolve()
        except OSError:
            continue
        key = str(resolved).lower()
        if key in seen or not resolved.is_dir():
            continue
        seen.add(key)
        try:
            if shutil.disk_usage(resolved).free >= min_free_bytes and os.access(resolved, os.W_OK):
                return resolved
        except OSError:
            continue
    return None


def _parse_failure_details(
    stdout: str, stderr: str, sandbox: Path | None = None
) -> tuple[str | None, str | None]:
    combined = f"{stdout}\n{stderr}".strip()
    if sandbox is not None:
        sb_str = str(sandbox)
        for prefix in (
            sb_str + "\\",
            sb_str + "/",
            sb_str,
            sb_str.replace("\\", "/") + "/",
            sb_str.replace("\\", "/"),
        ):
            combined = combined.replace(prefix, "")
    combined = re.sub(r"[A-Za-z]:\\[^\s\x22\x27]+?copilot_mut_[^\\]+\\repo\\", "", combined)
    combined = re.sub(r"/[^\s\x22\x27]+?copilot_mut_[^/]+/repo/", "", combined)

    failing_test: str | None = None
    for pat in _FAIL_TEST_PATTERNS:
        m = pat.search(combined)
        if m:
            candidate = _clean_one_line(m.group(1), 100)
            if candidate:
                failing_test = candidate
                break

    snippet: str | None = None
    for pat in _ASSERT_SNIPPET_PATTERNS:
        m = pat.search(combined)
        if m:
            snippet = _clean_one_line(m.group(1), 160)
            break

    if not snippet and combined:
        lines = [ln.strip() for ln in combined.splitlines() if ln.strip()]
        interesting = [
            ln for ln in lines if any(k in ln.lower() for k in ("fail", "error", "assert", "expect"))
        ]
        snippet = _clean_one_line(interesting[0] if interesting else lines[-1], 160)

    return failing_test, snippet


def _run_shell(cmd: str, cwd: Path, timeout_s: float) -> tuple[int | None, str, str, float, bool]:
    t0 = time.perf_counter()
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CI"] = "true"
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            shell=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            env=env,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return proc.returncode, proc.stdout or "", proc.stderr or "", elapsed_ms, False
    except subprocess.TimeoutExpired as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return None, out, err, elapsed_ms, True


def _apply_mutant_line(file_path: Path, line_no: int, original_line: str, mutated_line: str) -> bytes | None:
    """Surgically replace one line in-place while preserving indentation and EOL. Returns original bytes."""
    if not file_path.is_file():
        return None
    orig_bytes = file_path.read_bytes()
    text = orig_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines(keepends=True)
    idx = line_no - 1
    if idx < 0 or idx >= len(lines):
        return None

    raw = lines[idx]
    eol = "\r\n" if raw.endswith("\r\n") else ("\n" if raw.endswith("\n") else "")
    body = raw[: -len(eol)] if eol else raw
    indent = body[: len(body) - len(body.lstrip())]

    orig_strip = original_line.strip()
    mut_strip = mutated_line.strip()
    if not orig_strip or orig_strip == mut_strip:
        return None

    if body.strip() == orig_strip:
        new_raw = f"{indent}{mut_strip}{eol}"
    elif orig_strip in body:
        new_raw = body.replace(orig_strip, mut_strip, 1) + eol
    else:
        return None

    if new_raw == raw:
        return None

    lines[idx] = new_raw
    file_path.write_text("".join(lines), encoding="utf-8")
    return orig_bytes


def verify_mutants_in_sandbox(
    repo_path: str | Path,
    primary_lang: str,
    build_result: dict[str, Any] | None,
    mutants: list[Any],
    max_mutants: int = 4,
    per_mutant_timeout_s: float = 4.0,
    repo_budget_s: float = 12.0,
) -> dict[str, int]:
    """Execute up to `max_mutants` operator mutants in an isolated temp copy of `repo_path`.

    Mutates each OperatorMutant object's `exec_status`, `failing_test`, `failure_snippet`,
    and `exec_ms` attributes in-place. Never raises on I/O or environment failures.
    """
    summary = {"tested": 0, "killed": 0, "timeout": 0, "survived": 0, "skipped": 0}

    if os.environ.get("COPILOT_DISABLE_LIVE_MUTATION", "").strip() in {"1", "true", "yes"}:
        return summary
    if not mutants or not build_result:
        return summary
    if (
        build_result.get("status") != "success"
        or build_result.get("build_exit_code") != 0
        or build_result.get("run_exit_code") != 0
    ):
        for m in mutants[:max_mutants]:
            m.exec_status = "skipped"
            summary["skipped"] += 1
        return summary

    src_root = Path(repo_path)
    if not src_root.is_dir():
        return summary

    raw_run = str(build_result.get("run_command") or "").strip()
    raw_build = str(build_result.get("build_command") or "").strip()
    test_cmd = _extract_test_command(raw_run)
    if not test_cmd:
        return summary

    full_cmd = f"{raw_build} && {test_cmd}" if (primary_lang in _COMPILED_LANGS and raw_build) else test_cmd
    norm_cmd, binaries = _normalize_command_for_host(full_cmd)
    if not norm_cmd or not _binaries_available(binaries):
        for m in mutants[:max_mutants]:
            m.exec_status = "skipped"
            summary["skipped"] += 1
        return summary

    sandbox_base = _select_sandbox_base(src_root)
    if sandbox_base is None:
        for m in mutants[:max_mutants]:
            m.exec_status = "skipped"
            summary["skipped"] += 1
        return summary

    repo_t0 = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(
            prefix="copilot_mut_", dir=str(sandbox_base), ignore_cleanup_errors=True
        ) as tmp_dir:
            sandbox = Path(tmp_dir) / "repo"
            shutil.copytree(
                src_root,
                sandbox,
                ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", ".venv", "venv"),
            )

            # Baseline sanity check: never attribute host environment failures to a mutant
            base_rc, _, _, _, base_to = _run_shell(
                norm_cmd, sandbox, timeout_s=max(5.0, per_mutant_timeout_s)
            )
            if base_to or base_rc != 0:
                for m in mutants[:max_mutants]:
                    m.exec_status = "skipped"
                    summary["skipped"] += 1
                return summary

            for mut in mutants[:max_mutants]:
                if (time.perf_counter() - repo_t0) >= repo_budget_s:
                    mut.exec_status = "skipped"
                    summary["skipped"] += 1
                    continue

                target_file = sandbox / mut.path
                orig_bytes = _apply_mutant_line(
                    target_file, mut.line_no, mut.original_line, mut.mutated_line
                )
                if orig_bytes is None:
                    mut.exec_status = "skipped"
                    summary["skipped"] += 1
                    continue

                try:
                    rc, out, err, elapsed_ms, timed_out = _run_shell(
                        norm_cmd, sandbox, timeout_s=per_mutant_timeout_s
                    )
                    mut.exec_ms = elapsed_ms
                    summary["tested"] += 1

                    if timed_out:
                        mut.exec_status = "timeout"
                        mut.failing_test = "test_suite_timeout"
                        mut.failure_snippet = (
                            f"Timed out after {per_mutant_timeout_s:.1f}s (likely infinite loop or hang)."
                        )
                        summary["timeout"] += 1
                    elif rc != 0:
                        ft, snip = _parse_failure_details(out, err, sandbox)
                        mut.exec_status = "killed"
                        mut.failing_test = ft
                        mut.failure_snippet = snip
                        summary["killed"] += 1
                    else:
                        mut.exec_status = "survived"
                        mut.failing_test = None
                        mut.failure_snippet = None
                        summary["survived"] += 1
                finally:
                    target_file.write_bytes(orig_bytes)
    except (OSError, shutil.Error):
        for m in mutants[:max_mutants]:
            if getattr(m, "exec_status", "not_run") == "not_run":
                m.exec_status = "skipped"
                summary["skipped"] += 1
        return summary

    return summary