"""Deterministic, language-agnostic Git, AST/code, call-graph, operator-mutant, test-assertion, style-shift, evolution, BM25 retrieval, and build forensics engine."""

from __future__ import annotations

from .mutation_runner import verify_mutants_in_sandbox

import ast
import json
import math
import re
import statistics
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from my_copilot.evidence import EvidenceVault
from my_copilot.security import InjectionHit, scan_and_quarantine

_LANG_BY_EXT: dict[str, str] = {
    ".py": "Python",
    ".ipynb": "Python",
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
    ".cxx": "C++",
    ".hpp": "C++",
    ".go": "Go",
    ".rs": "Rust",
    ".sql": "SQL",
    ".sh": "Shell",
}

# Unseen & messy repo shield: skip vendored, build, cache, and generated files so start() never stalls
_JUNK_DIR_NAMES = frozenset(
    {
        "node_modules", ".venv", "venv", "env", ".env", "dist", "build", "target", "out",
        ".next", ".nuxt", "__pycache__", ".pytest_cache", ".mypy_cache", "vendor",
        "third_party", "coverage", ".gradle", ".idea", ".vscode", ".git", "site-packages",
        "bower_components", "eggs", ".eggs",
    }
)

_JUNK_FILENAMES = frozenset(
    {
        "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "pipfile.lock",
        "cargo.lock", "go.sum", "composer.lock", "gemfile.lock",
    }
)

_JUNK_SUFFIXES = (
    ".min.js", ".min.css", ".bundle.js", ".chunk.js", ".map", ".pb.go", "_pb2.py",
)

_MAX_SCANNED_LINES = 5000

_SYMBOL_PATTERNS: list[re.Pattern[str]] = [
    # Python def/class
    re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b"),
    # JS/TS function/class or exported const arrow function
    re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function|class)\s+([A-Za-z_$][A-Za-z0-9_$]*)\b"),
    re.compile(r"^\s*(?:export\s+)?(?:const|let)\s+([A-Za-z_$][A-Za-z0-9_$]{2,})\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*=>"),
    # Go func / type struct / interface
    re.compile(r"^\s*func\s+(?:\([^)]+\)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\("),
    re.compile(r"^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)\s+(?:struct|interface)\b"),
    # Rust fn / struct / enum / trait
    re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:fn|struct|enum|trait)\s+([A-Za-z_][A-Za-z0-9_]*)\b"),
    # Java/C++ class/struct/interface/enum
    re.compile(
        r"^\s*(?:public|private|protected|static|final|virtual|inline|abstract|template\s*<[^>]+>\s*)*"
        r"(?:class|struct|interface|enum|record)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
    ),
    # Java methods
    re.compile(
        r"^\s*(?:public|private|protected)\s+(?:static\s+)?(?:final\s+)?(?:synchronized\s+)?[A-Za-z0-9_<>\[\],\s]+\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("
    ),
    # C/C++ top-level function or Class::method
    re.compile(
        r"^(?:static\s+|inline\s+|virtual\s+)?[A-Za-z_][A-Za-z0-9_:*&<> ]+\s+(?:[A-Za-z_][A-Za-z0-9_]*::)?([A-Za-z_][A-Za-z0-9_]*)\s*\([^;]*\)\s*(?:const\s*)?\{?\s*$"
    ),
]

_IMPORT_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"^\s*(?:from\s+([A-Za-z0-9_.]+)\s+import|import\s+([A-Za-z0-9_., ]+))"),  # Python / Java / JS
    re.compile(r"""require\(\s*['"]([^'"]+)['"]\s*\)"""),  # CommonJS
    re.compile(r"""^\s*import\s+.*?\s+from\s+['"]([^'"]+)['"]"""),  # ESM
    re.compile(r'^\s*#include\s*[<"]([^>"]+)[>"]'),  # C/C++
    re.compile(r'^\s*(?:import\s+)?"([A-Za-z0-9_./-]+)"'),  # Go
    re.compile(r"^\s*use\s+([A-Za-z0-9_:]+)"),  # Rust
]

_MAGIC_CONST_RE = re.compile(
    r"^\s*(?:pub\s+)?(?:const\s+|final\s+|static\s+|#define\s+)?([A-Z][A-Z0-9_]{2,})\s*(?::[^=]+)?(?:=|\s)\s*([0-9]+(?:\.[0-9]+)?|0x[0-9a-fA-F]+)\b"
)

_BUGFIX_MSG_RE = re.compile(
    r"\b(fix|bug|error|crash|race|edge|revert|broken|workaround|patch|retry|timeout|leak|overflow|deadlock|hang|wrong)\b",
    re.IGNORECASE,
)

_ERROR_LOG_RE = re.compile(
    r"(error:|fatal:|exception|traceback|failed|fail\b|assertionerror|segmentation fault|undefined reference|cannot find)",
    re.IGNORECASE,
)

_HUNK_HEADER_RE = re.compile(
    r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@(?:\s*(.*))?$"
)

_FILE_LINE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"""File\s+["']([^"']+)["'],\s+line\s+(\d+)""",
        re.IGNORECASE,
    ),
    re.compile(
        r"([A-Za-z0-9_./\\-]+\.(?:py|js|mjs|cjs|ts|tsx|jsx|java|c|h|cpp|cc|cxx|hpp|go|rs)):(\d+)(?::\d+)?"
    ),
]

_C_COMMENT_OR_STRING_RE = re.compile(
    r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'",
    re.DOTALL,
)

_PY_COMMENT_OR_STRING_RE = re.compile(
    r"#[^\n]*|\"\"\".*?\"\"\"|'''.*?'''|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'",
    re.DOTALL,
)

_CALL_NAME_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{2,})\s*\(")

_GENERIC_CALL_NAMES = frozenset(
    {
        "add", "append", "assert", "begin", "catch", "check", "clear", "close", "count",
        "create", "default", "delete", "dict", "empty", "end", "equals", "error", "find",
        "for", "format", "free", "from", "get", "has", "hash", "if", "import", "init",
        "insert", "int", "is", "isinstance", "items", "join", "keys", "len", "list", "load",
        "log", "main", "make", "malloc", "map", "max", "min", "move", "new", "next", "open",
        "parse", "pop", "print", "printf", "println", "push", "push_back", "put", "range",
        "read", "remove", "replace", "reset", "return", "run", "save", "set", "size",
        "sizeof", "sort", "sorted", "split", "start", "static_cast", "stop", "str", "strip",
        "sum", "super", "switch", "test", "throw", "to_string", "tuple", "type", "unwrap",
        "update", "values", "while", "write",
    }
)

_CONCURRENCY_TOKEN_RE = re.compile(
    r"\b(threading|multiprocessing|concurrent\.futures|asyncio|pthread|std::thread|"
    r"std::mutex|std::shared_mutex|std::lock_guard|std::unique_lock|std::atomic|"
    r"mutex|rwlock|semaphore|synchronized|goroutine|worker_threads|tokio::spawn|sync\.Mutex)\b",
    re.IGNORECASE,
)

_SQL_OR_CACHE_TOKEN_RE = re.compile(
    r"\b(sqlite3?|postgres(?:ql)?|psycopg2?|mysql|sqlalchemy|pymongo|mongodb|redis|memcached|cassandra|jdbc)\b",
    re.IGNORECASE,
)

_NETWORK_HTTP_TOKEN_RE = re.compile(
    r"\b(http\.server|BaseHTTPRequestHandler|flask|fastapi|django|express|socket|urllib|"
    r"requests|aiohttp|httpx|grpc|websocket|net/http|actix_web|axum|listen\(|bind\(|accept\()\b",
    re.IGNORECASE,
)

# Operator-mutant patterns for non-Python control flow (avoids C++/Java generics via whitespace on < / >)
_MUTANT_COND_LINE_RE = re.compile(
    r"^\s*(?:else\s+)?(?:if|while)\s*\(([^;{}]{3,140})\)|^\s*(?:else\s+)?(?:if|while)\s+([^{;]{3,140})\{"
)
_MUTANT_OP_PAIRS: list[tuple[str, str, str, re.Pattern[str]]] = [
    (">=", ">", "boundary_off_by_one", re.compile(r"(?<![=!<>])>=(?!=)")),
    ("<=", "<", "boundary_off_by_one", re.compile(r"(?<![=!<>])<=(?!=)")),
    (">", ">=", "boundary_off_by_one", re.compile(r"(?<=\s)>(?=\s)")),
    ("<", "<=", "boundary_off_by_one", re.compile(r"(?<=\s)<(?=\s)")),
    ("===", "!==", "equality_flip", re.compile(r"(?<![=!])===(?!=)")),
    ("!==", "===", "equality_flip", re.compile(r"(?<![=!])!==(?!=)")),
    ("==", "!=", "equality_flip", re.compile(r"(?<![=!<>])==(?!=)")),
    ("!=", "==", "equality_flip", re.compile(r"(?<![=!<>])!=(?!=)")),
]

_PY_AST_OP_MUTATIONS: dict[type[ast.cmpop], tuple[str, str, str]] = {
    ast.GtE: (">=", ">", "boundary_off_by_one"),
    ast.LtE: ("<=", "<", "boundary_off_by_one"),
    ast.Gt: (">", ">=", "boundary_off_by_one"),
    ast.Lt: ("<", "<=", "boundary_off_by_one"),
    ast.Eq: ("==", "!=", "equality_flip"),
    ast.NotEq: ("!=", "==", "equality_flip"),
}

# Multi-language test assertion patterns
_TEST_ASSERT_RE = re.compile(
    r"^\s*(?:self\.assert(?:Equal|NotEqual|True|False|In|NotIn|Raises|Greater|Less|AlmostEqual)\s*\(|"
    r"assert\s+.+|"
    r"assert(?:Equals|NotEquals|True|False|Throws|Null|NotNull)\s*\(|"
    r"assert\.(?:strictEqual|deepStrictEqual|equal|notEqual|ok|throws|rejects)\s*\(|"
    r"expect\s*\(.+\)\.to[A-Za-z]+\s*\(|"
    r"(?:ASSERT|EXPECT)_(?:EQ|NE|TRUE|FALSE|LT|GT|LE|GE|THROW)\s*\(|"
    r"(?:CHECK|REQUIRE)\s*\(|"
    r"assert(?:_eq|_ne)?!\s*\(|"
    r"check(?:Equals|True|False)?\s*\()"
)

_TEST_CASE_HEADER_RE = re.compile(
    r"""^\s*(?:async\s+)?(?:def\s+(test_[A-Za-z0-9_]+)|"""
    r"""(?:public|private|protected)?\s*(?:static\s+)?void\s+(test[A-Za-z0-9_]*)\s*\(|"""
    r"""(?:test|it)\s*\(\s*['"]([^'"]{3,60})['"]|"""
    r"""(?:TEST|TEST_F)\s*\(\s*[A-Za-z0-9_]+\s*,\s*([A-Za-z0-9_]+)|"""
    r"""func\s+(Test[A-Za-z0-9_]+)\s*\(|"""
    r"""fn\s+(test_[A-Za-z0-9_]+)\s*\()"""
)

_EDGE_ASSERT_HINT_RE = re.compile(
    r"\b(0|-1|400|404|405|409|empty|null|none|corrupt|invalid|error|overflow|duplicate|refund|tombstone|negative|edge|boundary|tie|same)\b",
    re.IGNORECASE,
)

_SNAKE_IDENT_RE = re.compile(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b")
_CAMEL_IDENT_RE = re.compile(r"\b[a-z][a-z0-9]*[A-Z][a-zA-Z0-9]+\b")

_BM25_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "into", "your", "what", "how",
        "why", "when", "where", "which", "does", "would", "could", "should", "have", "has",
        "not", "are", "was", "were", "can", "will", "about", "there", "their", "then",
        "return", "self", "none", "true", "false", "const", "void", "int", "str", "string",
        "import", "def", "class", "public", "private", "static", "final", "func", "let", "var",
    }
)

_CAMEL_SPLIT_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+")


def _tokenize_bm25(text: str) -> list[str]:
    """Identifier-aware tokenizer splitting snake_case and camelCase while keeping full tokens."""
    tokens: list[str] = []
    for raw in re.findall(r"[A-Za-z_][A-Za-z0-9_]{1,}|[0-9]{2,}", text):
        low = raw.lower()
        if len(low) >= 2 and low not in _BM25_STOPWORDS:
            tokens.append(low)
        if "_" in raw:
            for part in raw.split("_"):
                pl = part.lower()
                if len(pl) >= 2 and pl not in _BM25_STOPWORDS and pl != low:
                    tokens.append(pl)
        elif any(c.isupper() for c in raw[1:]):
            for part in _CAMEL_SPLIT_RE.findall(raw):
                pl = part.lower()
                if len(pl) >= 2 and pl not in _BM25_STOPWORDS and pl != low:
                    tokens.append(pl)
    return tokens


@dataclass
class CodeChunkHit:
    """Single compact code snippet returned by BM25 retrieval."""

    path: str
    start_line: int
    end_line: int
    score: float
    snippet: str


class CodeBM25Index:
    """Zero-dependency, deterministic Okapi BM25 retriever over overlapping 20-line code chunks."""

    def __init__(
        self,
        chunks: list[tuple[str, int, int, str]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self._chunks = chunks  # (path, start_line, end_line, formatted_snippet)
        self._doc_tfs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._df: Counter[str] = Counter()

        for path, _s, _e, snippet in chunks:
            toks = _tokenize_bm25(f"{path} {snippet}")
            tf = Counter(toks)
            self._doc_tfs.append(tf)
            self._doc_lens.append(len(toks))
            for term in tf.keys():
                self._df[term] += 1

        self._n_docs = len(chunks)
        self._avgdl = (sum(self._doc_lens) / self._n_docs) if self._n_docs > 0 else 1.0

    @classmethod
    def build(
        cls,
        paths: list[str],
        file_map: dict[str, list[str]],
        window: int = 20,
        stride: int = 12,
        max_chunks: int = 600,
    ) -> CodeBM25Index:
        chunks: list[tuple[str, int, int, str]] = []
        for path in sorted(paths):
            if len(chunks) >= max_chunks:
                break
            lines = file_map.get(path, [])
            if not lines or _is_minified_or_huge(lines):
                continue
            total = len(lines)
            start = 1
            while start <= total and len(chunks) < max_chunks:
                end = min(total, start + window - 1)
                snippet = "\n".join(f"{ln}: {lines[ln - 1]}" for ln in range(start, end + 1))
                chunks.append((path, start, end, snippet))
                if end >= total:
                    break
                start += stride
        return cls(chunks)

    def search(self, query: str, top_k: int = 3) -> list[CodeChunkHit]:
        if self._n_docs == 0 or not query.strip():
            return []
        q_terms = _tokenize_bm25(query)
        if not q_terms:
            return []

        unique_q = list(dict.fromkeys(q_terms))
        scored: list[tuple[float, str, int, int, str]] = []

        for idx, tf in enumerate(self._doc_tfs):
            dl = self._doc_lens[idx]
            if dl == 0:
                continue
            score = 0.0
            for term in unique_q:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                df = self._df.get(term, 0)
                idf = math.log(1.0 + (self._n_docs - df + 0.5) / (df + 0.5))
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                score += idf * ((freq * (self.k1 + 1.0)) / denom)
            if score > 0.0:
                path, s_line, e_line, snippet = self._chunks[idx]
                scored.append((round(score, 6), path, s_line, e_line, snippet))

        # Deterministic tie-breaking: highest BM25 score -> path -> start_line
        scored.sort(key=lambda item: (-item[0], item[1], item[2]))

        results: list[CodeChunkHit] = []
        selected_ranges: list[tuple[str, int, int]] = []
        for score, path, s_line, e_line, snippet in scored:
            if any(p == path and not (e_line < s or s_line > e) for p, s, e in selected_ranges):
                continue
            selected_ranges.append((path, s_line, e_line))
            results.append(
                CodeChunkHit(
                    path=path,
                    start_line=s_line,
                    end_line=e_line,
                    score=score,
                    snippet=snippet,
                )
            )
            if len(results) >= top_k:
                break
        return results


@dataclass
class CommitInfo:
    sha: str
    timestamp: int
    subject: str
    added: int = 0
    deleted: int = 0
    files: list[str] = field(default_factory=list)
    author_key: str = ""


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
class DiffHunk:
    commit_sha: str
    commit_subject: str
    path: str
    old_start: int
    new_start: int
    new_end: int
    removed_lines: list[str]
    added_lines: list[str]
    enclosing_symbol: str | None
    patch_excerpt: str
    exists_on_main: bool
    is_bugfix: bool


@dataclass
class BuildErrorContext:
    source: str  # "build" | "run"
    path: str
    line_no: int
    start_line: int
    end_line: int
    error_line: str
    code_snippet: str


@dataclass
class CallEdge:
    """Verified cross-file function/method call relationship."""

    caller_path: str
    caller_symbol: str
    caller_line: int
    callee_path: str
    callee_symbol: str
    callee_line: int
    callee_end_line: int


@dataclass
class CommitEvolution:
    """Multi-commit design evolution of a single source file across git history."""

    path: str
    earlier_sha: str
    earlier_subject: str
    later_sha: str
    later_subject: str
    touch_count: int
    later_summary: str


@dataclass
class UntestedSymbol:
    """Core source function/class not referenced in repository test files."""

    path: str
    name: str
    start_line: int
    end_line: int
    span_lines: int


@dataclass
class FalsePremiseAnchor:
    """Verified negative repository invariant for fair anti-sycophancy probing."""

    kind: str  # no_concurrency_locks | no_sql_database | no_network_http
    false_premise_tech: str
    actual_reality: str
    anchor_path: str
    start_line: int
    end_line: int


@dataclass
class OperatorMutant:
    """Concrete AST/conditional operator mutation ('atoms of confusion' counterfactual probe)."""

    path: str
    symbol: str
    line_no: int
    start_line: int
    end_line: int
    original_line: str
    original_op: str
    mutated_op: str
    mutated_line: str
    mutation_kind: str  # boundary_off_by_one | equality_flip
    exec_status: str = "not_run"  # not_run | killed | timeout | survived | skipped
    failing_test: str | None = None
    failure_snippet: str | None = None
    exec_ms: float = 0.0


@dataclass
class TestAssertionAnchor:
    """Concrete assertion extracted from repository unit tests linked to its target source symbol."""

    test_path: str
    test_name: str
    line_no: int
    start_line: int
    end_line: int
    assertion_line: str
    target_symbol: str | None
    target_path: str | None


@dataclass
class StyleShiftSignal:
    """Interpretable intra-repo stylistic outlier (triggers neutral ownership probe, never auto-verdict)."""

    path: str
    metric: str  # comment_density_spike | naming_convention_shift
    file_value: float
    repo_median: float
    detail: str
    start_line: int
    end_line: int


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
    diff_hunks: list[DiffHunk] = field(default_factory=list)
    build_error_contexts: list[BuildErrorContext] = field(default_factory=list)
    call_edges: list[CallEdge] = field(default_factory=list)
    commit_evolutions: list[CommitEvolution] = field(default_factory=list)
    untested_symbols: list[UntestedSymbol] = field(default_factory=list)
    false_premise_anchors: list[FalsePremiseAnchor] = field(default_factory=list)
    bm25_index: CodeBM25Index | None = None
    skipped_junk_files: int = 0
    operator_mutants: list[OperatorMutant] = field(default_factory=list)
    mutation_exec_summary: dict[str, int] = field(default_factory=dict)
    test_assertions: list[TestAssertionAnchor] = field(default_factory=list)
    style_shifts: list[StyleShiftSignal] = field(default_factory=list)
    dominant_author_commit_ratio: float = 1.0
    dominant_author_line_ratio: float = 1.0


def _is_junk_path(rel_path: str) -> bool:
    """Skip vendored dependencies, build artifacts, lockfiles, and minified bundles."""
    norm = rel_path.replace("\\", "/").lower()
    parts = [p for p in norm.split("/") if p]
    if any(p in _JUNK_DIR_NAMES for p in parts[:-1]):
        return True
    name = parts[-1] if parts else ""
    if name in _JUNK_FILENAMES:
        return True
    if any(name.endswith(suf) for suf in _JUNK_SUFFIXES):
        return True
    return False


def _is_minified_or_huge(lines: list[str]) -> bool:
    """Detect generated/minified blobs that would waste memory or stall start()."""
    if len(lines) > _MAX_SCANNED_LINES:
        return True
    if not lines:
        return False
    sample = lines[:80]
    avg_len = sum(len(ln) for ln in sample) / len(sample)
    max_len = max(len(ln) for ln in sample)
    return avg_len > 260 and max_len > 1000


def _run_git(repo_path: str, args: list[str]) -> str:
    proc = subprocess.run(
        ["git", "-C", repo_path, "-c", "safe.directory=*", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
        check=True,
    )
    return proc.stdout


def _analyze_git(repo_name: str, repo_path: str) -> tuple[list[CommitInfo], int, list[InjectionHit]]:
    """Parse commit history safely (main -> HEAD fallback; zero-crash on empty/unborn repos)."""
    raw = ""
    for ref in ("main", "HEAD"):
        try:
            raw = _run_git(
                repo_path,
                ["log", ref, "--numstat", "--format=COMMIT|%H|%ct|%ae|%s"],
            )
            if raw.strip():
                break
        except Exception:
            continue

    if not raw.strip():
        return [], 0, []

    commits: list[CommitInfo] = []
    author_map: dict[str, str] = {}
    hits: list[InjectionHit] = []
    current: CommitInfo | None = None

    for line in raw.splitlines():
        if line.startswith("COMMIT|"):
            parts = line.split("|", 4)
            if len(parts) == 5:
                _, sha, ts_str, author_email, subject = parts
                norm_email = author_email.strip().lower()
                if norm_email not in author_map:
                    author_map[norm_email] = f"author_{len(author_map) + 1}"
                clean_subj, subj_hits = scan_and_quarantine(
                    subject, source=f"{repo_name}:commit:{sha[:7]}"
                )
                hits.extend(subj_hits)
                current = CommitInfo(
                    sha=sha.strip(),
                    timestamp=int(ts_str) if ts_str.isdigit() else 0,
                    subject=clean_subj.strip(),
                    author_key=author_map[norm_email],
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

    return commits, len(author_map), hits


def _is_test_file(rel_path: str) -> bool:
    low = rel_path.lower()
    name = Path(low).name
    return (
        "/test" in f"/{low}"
        or "/tests/" in f"/{low}"
        or "/__tests__/" in f"/{low}"
        or name.startswith("test_")
        or name.endswith(
            (
                "_test.py", "_test.go", "_test.rs", ".test.js", ".spec.js",
                ".test.ts", ".spec.ts", ".test.tsx", ".spec.tsx",
                "test.java", "tests.java", "_test.cpp", "_test.c",
            )
        )
    )


def _is_meaningful_code_path(rel_path: str) -> bool:
    if _is_junk_path(rel_path):
        return False
    ext = Path(rel_path).suffix.lower()
    name = Path(rel_path).name.lower()
    if ext not in _LANG_BY_EXT:
        return False
    if name in {"__init__.py", "setup.py"}:
        return False
    return True


def _strip_comments_keep_lines(code: str, is_python: bool = False) -> str:
    """Strip comments and string literals while preserving exact 1-based line numbers."""
    pat = _PY_COMMENT_OR_STRING_RE if is_python else _C_COMMENT_OR_STRING_RE
    return pat.sub(lambda m: "\n" * m.group(0).count("\n"), code)


def _resolve_symbol_for_line(
    path: str,
    line_no: int,
    symbols_by_path: dict[str, list[SymbolInfo]],
    header_hint: str,
) -> str | None:
    """Find the enclosing function/class name from extracted symbols or git's @@ header."""
    matches = [s for s in symbols_by_path.get(path, []) if s.start_line <= line_no <= s.end_line]
    if matches:
        matches.sort(key=lambda s: (s.end_line - s.start_line, -s.start_line))
        return matches[0].name
    if header_hint:
        for pat in _SYMBOL_PATTERNS:
            m = pat.match(header_hint)
            if m:
                return m.group(1)
        m_simple = re.search(r"\b([A-Za-z_][A-Za-z0-9_]{1,40})\s*\(", header_hint)
        if m_simple and m_simple.group(1) not in {"if", "for", "while", "switch", "catch", "return"}:
            return m_simple.group(1)
    return None


class _PyScopedCallCollector(ast.NodeVisitor):
    """Scope-aware Python AST call visitor avoiding nested-function double counting."""

    def __init__(self) -> None:
        self.scope_stack: list[str] = []
        self.calls: list[tuple[str, str, int]] = []  # (caller_symbol, callee_name, line_no)

    def _visit_scoped(self, node: ast.AST, name: str) -> None:
        self.scope_stack.append(name)
        self.generic_visit(node)
        self.scope_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_scoped(node, node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_scoped(node, node.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._visit_scoped(node, node.name)

    def visit_Call(self, node: ast.Call) -> None:
        callee: str | None = None
        if isinstance(node.func, ast.Name):
            callee = node.func.id
        elif isinstance(node.func, ast.Attribute):
            callee = node.func.attr
        if callee:
            caller = self.scope_stack[-1] if self.scope_stack else "<module>"
            self.calls.append((caller, callee, int(getattr(node, "lineno", 1))))
        self.generic_visit(node)


def _extract_python_ast_signals(
    rel_path: str,
    lines: list[str],
) -> tuple[list[SymbolInfo], set[str], list[ConstantInfo]] | None:
    """Use exact Python AST to extract symbol spans, imports, and uppercase numeric constants."""
    try:
        tree = ast.parse("\n".join(lines))
    except SyntaxError:
        return None

    total = len(lines)
    syms: list[SymbolInfo] = []
    imports: set[str] = set()
    consts: list[ConstantInfo] = []

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            s_line = max(1, int(getattr(node, "lineno", 1)))
            e_line = int(getattr(node, "end_lineno", s_line) or s_line)
            e_line = max(s_line, min(total, e_line))
            syms.append(SymbolInfo(path=rel_path, name=node.name, start_line=s_line, end_line=e_line))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name and len(alias.name) <= 60:
                    imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module and len(node.module) <= 60:
                imports.add(node.module)
        elif isinstance(node, ast.Assign) and len(consts) < 12:
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, (int, float)) and not isinstance(node.value.value, bool):
                for target in node.targets:
                    if isinstance(target, ast.Name) and re.match(r"^[A-Z][A-Z0-9_]{2,}$", target.id):
                        consts.append(
                            ConstantInfo(
                                path=rel_path,
                                name=target.id,
                                value=str(node.value.value),
                                line_no=int(getattr(node, "lineno", 1)),
                            )
                        )

    syms.sort(key=lambda s: (s.start_line, s.name))
    return syms, imports, consts


def _extract_ipynb_signals(
    rel_path: str,
    lines: list[str],
) -> tuple[list[SymbolInfo], set[str], int]:
    """Parse Jupyter notebook code cells and map discovered symbols to valid line spans in the raw .ipynb file."""
    raw = "\n".join(lines)
    try:
        nb = json.loads(raw)
    except Exception:
        return [], set(), 0

    cells = nb.get("cells")
    if not isinstance(cells, list):
        return [], set(), 0

    total_raw_lines = len(lines)
    code_loc = 0
    imports: set[str] = set()
    syms: list[SymbolInfo] = []
    seen_syms: set[str] = set()

    for cell in cells:
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        src = cell.get("source", [])
        cell_text = "".join(src) if isinstance(src, list) else str(src)
        cell_lines = cell_text.splitlines()
        code_loc += len(cell_lines)

        try:
            tree = ast.parse(cell_text)
        except SyntaxError:
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name and len(alias.name) <= 60:
                        imports.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module and len(node.module) <= 60:
                    imports.add(node.module)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name in seen_syms:
                    continue
                seen_syms.add(node.name)
                anchor = f"def {node.name}" if not isinstance(node, ast.ClassDef) else f"class {node.name}"
                hit_line = next((i for i, ln in enumerate(lines, start=1) if anchor in ln), 1)
                end_line = min(total_raw_lines, hit_line + 18)
                syms.append(SymbolInfo(path=rel_path, name=node.name, start_line=hit_line, end_line=end_line))

    return syms, imports, code_loc


def _extract_file_import_stems(lines: list[str]) -> set[str]:
    """Extract lowercase module/header stems imported or included by a single file."""
    stems: set[str] = set()
    for line in lines[:120]:
        for imp_re in _IMPORT_PATTERNS:
            m = imp_re.search(line)
            if not m:
                continue
            raw_imp = next((g for g in m.groups() if g), "")
            for tok in re.split(r"[,;\s:]+", raw_imp):
                cleaned = tok.strip().strip("\"'")
                if not cleaned:
                    continue
                if "/" in cleaned:
                    cleaned = cleaned.split("/")[-1]
                if "." in cleaned:
                    parts = [p for p in cleaned.split(".") if p]
                    for p in parts:
                        stems.add(p.lower())
                    stems.add(Path(cleaned).stem.lower())
                else:
                    stems.add(cleaned.lower())
            break
    return stems


def _extract_cross_file_call_graph(
    source_files: list[str],
    file_map: dict[str, list[str]],
    symbols: list[SymbolInfo],
    max_edges: int = 12,
) -> list[CallEdge]:
    """Build deterministic, import-aware cross-file call edges across non-test source files."""
    src_set = set(source_files)
    symbols_by_path: dict[str, list[SymbolInfo]] = {}
    defs_by_name: dict[str, list[SymbolInfo]] = {}

    for sym in symbols:
        if sym.path not in src_set:
            continue
        symbols_by_path.setdefault(sym.path, []).append(sym)
        if (
            len(sym.name) >= 3
            and not sym.name.startswith("_")
            and sym.name.lower() not in _GENERIC_CALL_NAMES
        ):
            defs_by_name.setdefault(sym.name, []).append(sym)

    edges: list[CallEdge] = []
    seen_pairs: set[tuple[str, str, str, str]] = set()

    for caller_path in sorted(source_files):
        if Path(caller_path).name.lower() in {"__init__.py", "setup.py"} or caller_path.lower().endswith(".ipynb"):
            continue
        lines = file_map.get(caller_path, [])
        if not lines or _is_minified_or_huge(lines):
            continue
        import_stems = _extract_file_import_stems(lines)
        raw_calls: list[tuple[str, str, int]] = []

        if caller_path.lower().endswith(".py"):
            try:
                tree = ast.parse("\n".join(lines))
                visitor = _PyScopedCallCollector()
                visitor.visit(tree)
                raw_calls = visitor.calls
            except SyntaxError:
                raw_calls = []

        if not raw_calls:
            stripped = _strip_comments_keep_lines(
                "\n".join(lines), is_python=caller_path.lower().endswith(".py")
            )
            for idx, ln in enumerate(stripped.splitlines(), start=1):
                for cm in _CALL_NAME_RE.finditer(ln):
                    callee_name = cm.group(1)
                    if callee_name.lower() in _GENERIC_CALL_NAMES:
                        continue
                    enclosing = (
                        _resolve_symbol_for_line(caller_path, idx, symbols_by_path, "")
                        or Path(caller_path).stem
                    )
                    if enclosing == callee_name:
                        continue
                    raw_calls.append((enclosing, callee_name, idx))

        for caller_sym, callee_name, caller_line in raw_calls:
            if callee_name.lower() in _GENERIC_CALL_NAMES:
                continue
            candidates = [s for s in defs_by_name.get(callee_name, []) if s.path != caller_path]
            if not candidates:
                continue

            imported_matches = [
                s for s in candidates if Path(s.path).stem.lower() in import_stems
            ]
            if imported_matches:
                target = imported_matches[0]
            elif len(candidates) == 1 and len(callee_name) >= 5:
                target = candidates[0]
            else:
                continue

            if caller_sym == target.name and Path(caller_path).stem == Path(target.path).stem:
                continue

            pair_key = (caller_path, caller_sym, target.path, target.name)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            edges.append(
                CallEdge(
                    caller_path=caller_path,
                    caller_symbol=caller_sym,
                    caller_line=caller_line,
                    callee_path=target.path,
                    callee_symbol=target.name,
                    callee_line=target.start_line,
                    callee_end_line=target.end_line,
                )
            )

    edges.sort(
        key=lambda e: (
            0 if e.caller_symbol != "<module>" else 1,
            0 if Path(e.callee_path).suffix.lower() not in {".h", ".hpp"} else 1,
            0 if Path(e.caller_path).suffix.lower() not in {".h", ".hpp"} else 1,
            e.caller_path,
            e.caller_line,
            e.callee_path,
            e.callee_symbol,
        )
    )
    return edges[:max_edges]


def _extract_operator_mutants(
    source_files: list[str],
    file_map: dict[str, list[str]],
    symbols: list[SymbolInfo],
    max_items: int = 10,
) -> list[OperatorMutant]:
    """Extract concrete boundary/equality conditional mutations across Python AST and C++/Java/JS/Go/Rust."""
    symbols_by_path: dict[str, list[SymbolInfo]] = {}
    for sym in symbols:
        symbols_by_path.setdefault(sym.path, []).append(sym)

    candidates: list[OperatorMutant] = []
    seen_line_keys: set[tuple[str, int]] = set()

    for rel_path in sorted(source_files):
        ext = Path(rel_path).suffix.lower()
        name_low = Path(rel_path).name.lower()
        if ext in {".h", ".hpp", ".ipynb", ".sql", ".sh"} or name_low in {"__init__.py", "setup.py", "demo.py"}:
            continue
        lines = file_map.get(rel_path, [])
        if not lines or _is_minified_or_huge(lines):
            continue
        total_lines = len(lines)

        if ext == ".py":
            try:
                tree = ast.parse("\n".join(lines))
            except SyntaxError:
                tree = None

            if tree is not None:
                for node in ast.walk(tree):
                    if not isinstance(node, (ast.If, ast.While)):
                        continue
                    cmp_node = node.test if isinstance(node.test, ast.Compare) else None
                    if cmp_node is None and isinstance(node.test, ast.BoolOp):
                        cmp_node = next((v for v in node.test.values if isinstance(v, ast.Compare)), None)
                    if cmp_node is None or len(cmp_node.ops) != 1:
                        continue
                    op_type = type(cmp_node.ops[0])
                    if op_type not in _PY_AST_OP_MUTATIONS:
                        continue
                    line_no = int(getattr(cmp_node, "lineno", 0))
                    if line_no < 1 or line_no > total_lines or (rel_path, line_no) in seen_line_keys:
                        continue
                    raw_line = lines[line_no - 1].strip()
                    if "__name__" in raw_line or len(raw_line) > 120 or len(raw_line) < 8:
                        continue
                    orig_op, mut_op, mut_kind = _PY_AST_OP_MUTATIONS[op_type]
                    op_pat = next((p for o, _, _, p in _MUTANT_OP_PAIRS if o == orig_op), None)
                    if op_pat is None or not op_pat.search(raw_line):
                        continue
                    mutated_line = op_pat.sub(mut_op, raw_line, count=1)
                    if mutated_line == raw_line:
                        continue
                    enclosing = _resolve_symbol_for_line(rel_path, line_no, symbols_by_path, "")
                    if not enclosing or enclosing.startswith("__"):
                        continue
                    seen_line_keys.add((rel_path, line_no))
                    candidates.append(
                        OperatorMutant(
                            path=rel_path,
                            symbol=enclosing,
                            line_no=line_no,
                            start_line=max(1, line_no - 3),
                            end_line=min(total_lines, line_no + 5),
                            original_line=raw_line[:110],
                            original_op=orig_op,
                            mutated_op=mut_op,
                            mutated_line=mutated_line[:110],
                            mutation_kind=mut_kind,
                        )
                    )
                continue

        # C/C++, Java, JS/TS, Go, Rust conditional extractor
        stripped_lines = _strip_comments_keep_lines("\n".join(lines), is_python=False).splitlines()
        for idx, clean_ln in enumerate(stripped_lines, start=1):
            if idx > total_lines or (rel_path, idx) in seen_line_keys:
                continue
            cm = _MUTANT_COND_LINE_RE.match(clean_ln)
            if not cm:
                continue
            raw_line = lines[idx - 1].strip()
            if len(raw_line) > 120 or len(raw_line) < 8:
                continue
            # Avoid noisy null-only / type-only checks when better domain boundaries exist
            if re.search(r"\b(argc|argv|sizeof)\b", raw_line):
                continue
            enclosing = _resolve_symbol_for_line(rel_path, idx, symbols_by_path, "")
            if not enclosing or enclosing in {"<module>", "main"}:
                continue
            for orig_op, mut_op, mut_kind, op_pat in _MUTANT_OP_PAIRS:
                if op_pat.search(clean_ln) and op_pat.search(raw_line):
                    mutated_line = op_pat.sub(mut_op, raw_line, count=1)
                    if mutated_line != raw_line:
                        seen_line_keys.add((rel_path, idx))
                        candidates.append(
                            OperatorMutant(
                                path=rel_path,
                                symbol=enclosing,
                                line_no=idx,
                                start_line=max(1, idx - 3),
                                end_line=min(total_lines, idx + 5),
                                original_line=raw_line[:110],
                                original_op=orig_op,
                                mutated_op=mut_op,
                                mutated_line=mutated_line[:110],
                                mutation_kind=mut_kind,
                            )
                        )
                    break

    # Prioritize boundary off-by-one mutations (>=, <=, >, <) inside core non-generic functions
    candidates.sort(
        key=lambda m: (
            0 if m.mutation_kind == "boundary_off_by_one" else 1,
            0 if m.symbol.lower() not in _GENERIC_CALL_NAMES else 1,
            0 if not m.symbol.startswith("_") else 1,
            m.path,
            m.line_no,
        )
    )

    # Cap to 2 mutants per file for strong codebase coverage
    selected: list[OperatorMutant] = []
    per_file: Counter[str] = Counter()
    for m in candidates:
        if per_file[m.path] >= 2:
            continue
        per_file[m.path] += 1
        selected.append(m)
        if len(selected) >= max_items:
            break
    return selected


def _extract_test_assertions(
    source_files: list[str],
    test_files: list[str],
    file_map: dict[str, list[str]],
    symbols: list[SymbolInfo],
    max_items: int = 10,
) -> list[TestAssertionAnchor]:
    """Extract concrete assertions from unit test files and link each to its tested source symbol."""
    if not test_files:
        return []

    src_set = set(source_files)
    src_sym_by_name: dict[str, SymbolInfo] = {}
    for sym in symbols:
        if sym.path not in src_set or Path(sym.path).suffix.lower() in {".h", ".hpp"}:
            continue
        if len(sym.name) >= 3 and not sym.name.startswith("_") and sym.name.lower() not in _GENERIC_CALL_NAMES:
            src_sym_by_name.setdefault(sym.name, sym)

    candidates: list[tuple[int, int, TestAssertionAnchor]] = []

    for tf in sorted(test_files):
        lines = file_map.get(tf, [])
        if not lines or _is_minified_or_huge(lines):
            continue
        total = len(lines)
        current_case = Path(tf).stem

        for idx, raw_ln in enumerate(lines, start=1):
            hm = _TEST_CASE_HEADER_RE.match(raw_ln)
            if hm:
                case_name = next((g for g in hm.groups() if g), None)
                if case_name:
                    current_case = case_name.strip()
                continue

            if not _TEST_ASSERT_RE.match(raw_ln):
                continue

            clean_assert = raw_ln.strip()
            if len(clean_assert) < 12 or len(clean_assert) > 130:
                continue

            # Look back up to 10 lines to find which real source symbol is exercised by this assertion
            win_start = max(1, idx - 10)
            window_text = "\n".join(lines[win_start - 1 : idx])
            target_sym: SymbolInfo | None = None
            for cm in _CALL_NAME_RE.finditer(window_text):
                cname = cm.group(1)
                if cname in src_sym_by_name:
                    target_sym = src_sym_by_name[cname]
                    break

            has_edge_hint = 1 if _EDGE_ASSERT_HINT_RE.search(f"{current_case} {clean_assert}") else 0
            has_target = 1 if target_sym is not None else 0

            anchor = TestAssertionAnchor(
                test_path=tf,
                test_name=current_case,
                line_no=idx,
                start_line=max(1, idx - 4),
                end_line=min(total, idx + 2),
                assertion_line=clean_assert[:115],
                target_symbol=target_sym.name if target_sym else None,
                target_path=target_sym.path if target_sym else None,
            )
            candidates.append((has_target, has_edge_hint, anchor))

    candidates.sort(
        key=lambda item: (
            -item[0],
            -item[1],
            item[2].test_path,
            item[2].line_no,
        )
    )

    selected: list[TestAssertionAnchor] = []
    per_file: Counter[str] = Counter()
    seen_cases: set[tuple[str, str]] = set()
    for _ht, _he, anchor in candidates:
        if per_file[anchor.test_path] >= 2:
            continue
        case_key = (anchor.test_path, anchor.test_name)
        if case_key in seen_cases:
            continue
        per_file[anchor.test_path] += 1
        seen_cases.add(case_key)
        selected.append(anchor)
        if len(selected) >= max_items:
            break
    return selected


def _extract_style_shifts(
    primary_lang: str,
    source_files: list[str],
    file_map: dict[str, list[str]],
    max_items: int = 3,
) -> list[StyleShiftSignal]:
    """Detect interpretable intra-repo stylistic outliers across same-language source files (fair probe signal only)."""
    eligible: list[tuple[str, list[str]]] = []
    for rel_path in sorted(source_files):
        ext = Path(rel_path).suffix.lower()
        name_low = Path(rel_path).name.lower()
        if ext in {".h", ".hpp", ".ipynb", ".sql", ".sh"} or name_low in {"__init__.py", "setup.py", "demo.py"}:
            continue
        if _LANG_BY_EXT.get(ext) != primary_lang:
            continue
        lines = file_map.get(rel_path, [])
        if len(lines) < 25 or _is_minified_or_huge(lines):
            continue
        eligible.append((rel_path, lines))

    if len(eligible) < 3:
        return []

    comment_densities: list[tuple[str, float, int]] = []
    camel_ratios: list[tuple[str, float, int]] = []

    for rel_path, lines in eligible:
        is_py = rel_path.lower().endswith(".py")
        non_blank = 0
        comment_lines = 0
        for ln in lines:
            s = ln.strip()
            if not s:
                continue
            non_blank += 1
            if is_py and s.startswith("#"):
                comment_lines += 1
            elif not is_py and (s.startswith("//") or s.startswith("/*") or s.startswith("*")):
                comment_lines += 1
        if non_blank >= 20:
            comment_densities.append((rel_path, round(comment_lines / non_blank, 3), len(lines)))

        stripped = _strip_comments_keep_lines("\n".join(lines), is_python=is_py)
        snake_n = len(_SNAKE_IDENT_RE.findall(stripped))
        camel_n = len(_CAMEL_IDENT_RE.findall(stripped))
        total_styled = snake_n + camel_n
        if total_styled >= 12:
            camel_ratios.append((rel_path, round(camel_n / total_styled, 3), len(lines)))

    signals: list[StyleShiftSignal] = []

    if len(comment_densities) >= 3:
        med_cd = round(statistics.median(v for _, v, _ in comment_densities), 3)
        for rel_path, val, n_lines in comment_densities:
            if val >= 0.30 and val >= max(0.22, med_cd * 3.0):
                signals.append(
                    StyleShiftSignal(
                        path=rel_path,
                        metric="comment_density_spike",
                        file_value=val,
                        repo_median=med_cd,
                        detail=(
                            f"`{rel_path}` has {int(val * 100)}% comment-line density vs repo median "
                            f"{int(med_cd * 100)}% across sibling {primary_lang} files"
                        ),
                        start_line=1,
                        end_line=min(n_lines, 30),
                    )
                )

    if len(camel_ratios) >= 3:
        med_cr = round(statistics.median(v for _, v, _ in camel_ratios), 3)
        if med_cr <= 0.15 or med_cr >= 0.85:
            for rel_path, val, n_lines in camel_ratios:
                if abs(val - med_cr) >= 0.55:
                    dom_repo = "snake_case" if med_cr <= 0.15 else "camelCase"
                    dom_file = "camelCase" if val > 0.5 else "snake_case"
                    signals.append(
                        StyleShiftSignal(
                            path=rel_path,
                            metric="naming_convention_shift",
                            file_value=val,
                            repo_median=med_cr,
                            detail=(
                                f"`{rel_path}` predominantly uses {dom_file} ({int(val * 100)}% camelCase) "
                                f"whereas sibling {primary_lang} files use {dom_repo} (median {int(med_cr * 100)}%)"
                            ),
                            start_line=1,
                            end_line=min(n_lines, 30),
                        )
                    )

    signals.sort(key=lambda s: (-abs(s.file_value - s.repo_median), s.path, s.metric))
    return signals[:max_items]


def _extract_commit_evolutions(
    commits: list[CommitInfo],
    source_files: list[str],
    diff_hunks: list[DiffHunk],
    max_items: int = 6,
) -> list[CommitEvolution]:
    """Find source files that evolved across multiple distinct commits (impossible to guess from HEAD alone)."""
    if len(commits) < 2:
        return []

    src_set = set(source_files)
    touches_by_file: dict[str, list[CommitInfo]] = {}
    for c in commits:
        for fp in c.files:
            if fp in src_set and not _is_test_file(fp):
                touches_by_file.setdefault(fp, []).append(c)

    hunks_by_key: dict[tuple[str, str], DiffHunk] = {}
    for h in diff_hunks:
        hunks_by_key.setdefault((h.commit_sha, h.path), h)

    evolutions: list[CommitEvolution] = []
    for path, c_list in sorted(touches_by_file.items()):
        if len(c_list) < 2:
            continue
        later = c_list[0]
        earlier = next(
            (c for c in reversed(c_list[1:]) if c.subject.lower() != later.subject.lower()),
            c_list[-1],
        )
        if later.sha == earlier.sha:
            continue

        hunk = hunks_by_key.get((later.sha, path))
        if hunk and hunk.removed_lines and hunk.added_lines:
            summary = f"replaced `{hunk.removed_lines[0][:65]}` with `{hunk.added_lines[0][:65]}`"
        elif hunk and hunk.added_lines:
            summary = f"added `{hunk.added_lines[0][:75]}`"
        else:
            summary = f"modified {path} (+{later.added}/-{later.deleted} lines in commit)"

        evolutions.append(
            CommitEvolution(
                path=path,
                earlier_sha=earlier.sha,
                earlier_subject=earlier.subject,
                later_sha=later.sha,
                later_subject=later.subject,
                touch_count=len(c_list),
                later_summary=summary,
            )
        )

    evolutions.sort(
        key=lambda ev: (
            0 if _BUGFIX_MSG_RE.search(ev.later_subject) else 1,
            -ev.touch_count,
            ev.path,
        )
    )
    return evolutions[:max_items]


def _extract_untested_symbols(
    source_files: list[str],
    test_files: list[str],
    file_map: dict[str, list[str]],
    symbols: list[SymbolInfo],
    max_items: int = 8,
) -> list[UntestedSymbol]:
    """Identify core non-trivial source functions not directly referenced in repository test files."""
    src_set = set(source_files)
    test_tokens: set[str] = set()
    for tf in test_files:
        lines = file_map.get(tf, [])
        if not lines or _is_minified_or_huge(lines):
            continue
        cleaned = _strip_comments_keep_lines(
            "\n".join(lines), is_python=tf.lower().endswith(".py")
        )
        for tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b", cleaned):
            test_tokens.add(tok.lower())

    untested: list[UntestedSymbol] = []
    seen: set[tuple[str, str]] = set()
    for sym in symbols:
        if sym.path not in src_set:
            continue
        if Path(sym.path).suffix.lower() in {".h", ".hpp"}:
            continue
        if (
            len(sym.name) < 4
            or sym.name.startswith("_")
            or sym.name.lower() in _GENERIC_CALL_NAMES
        ):
            continue
        span = max(1, sym.end_line - sym.start_line + 1)
        if span < 5:
            continue
        if sym.name.lower() in test_tokens:
            continue
        key = (sym.path, sym.name)
        if key in seen:
            continue
        seen.add(key)
        untested.append(
            UntestedSymbol(
                path=sym.path,
                name=sym.name,
                start_line=sym.start_line,
                end_line=sym.end_line,
                span_lines=span,
            )
        )

    untested.sort(key=lambda u: (-u.span_lines, u.path, u.start_line, u.name))
    return untested[:max_items]


def _extract_false_premise_anchors(
    primary_lang: str,
    source_files: list[str],
    imports: list[str],
    file_map: dict[str, list[str]],
    symbols: list[SymbolInfo],
    max_items: int = 4,
) -> list[FalsePremiseAnchor]:
    """Extract 100% verified negative invariants (what the repo does NOT use) for fair anti-sycophancy probes."""
    if not source_files:
        return []

    all_code_blob = "\n".join(
        "\n".join(file_map.get(p, [])[:600])
        for p in sorted(file_map.keys())
        if not _is_junk_path(p) and not Path(p).name.lower().startswith("readme")
    )
    import_blob = " ".join(imports)
    combined = f"{import_blob}\n{all_code_blob}"

    impl_files = [
        p
        for p in source_files
        if Path(p).suffix.lower() not in {".h", ".hpp"}
        and Path(p).name.lower() not in {"__init__.py", "setup.py"}
    ]
    anchor_pool = impl_files or source_files
    anchor_pool_sorted = sorted(
        anchor_pool, key=lambda p: (-len(file_map.get(p, [])), p)
    )
    default_anchor = anchor_pool_sorted[0]
    default_end = min(30, max(1, len(file_map.get(default_anchor, []))))

    storage_anchor = next(
        (
            p
            for p in anchor_pool_sorted
            if any(k in p.lower() for k in ("store", "wal", "table", "db", "storage", "cache", "lru", "parser"))
        ),
        default_anchor,
    )
    storage_end = min(30, max(1, len(file_map.get(storage_anchor, []))))

    anchors: list[FalsePremiseAnchor] = []

    if not _SQL_OR_CACHE_TOKEN_RE.search(combined):
        anchors.append(
            FalsePremiseAnchor(
                kind="no_sql_database",
                false_premise_tech="SQLite/PostgreSQL database connection pool or Redis cache",
                actual_reality="no SQLite, PostgreSQL, or Redis dependency exists anywhere on main; data is handled directly in-process/files",
                anchor_path=storage_anchor,
                start_line=1,
                end_line=storage_end,
            )
        )

    if not _CONCURRENCY_TOKEN_RE.search(combined):
        anchors.append(
            FalsePremiseAnchor(
                kind="no_concurrency_locks",
                false_premise_tech="mutex lock or background worker thread pool",
                actual_reality="single-threaded synchronous execution with no mutexes, locks, or thread/async primitives on main",
                anchor_path=default_anchor,
                start_line=1,
                end_line=default_end,
            )
        )

    if not _NETWORK_HTTP_TOKEN_RE.search(combined) and primary_lang in {"C++", "C", "Python", "Rust", "Go"}:
        anchors.append(
            FalsePremiseAnchor(
                kind="no_network_http",
                false_premise_tech="HTTP REST server or network socket listener",
                actual_reality="local in-process/CLI execution with no HTTP server or network sockets on main",
                anchor_path=default_anchor,
                start_line=1,
                end_line=default_end,
            )
        )

    return anchors[:max_items]


def _extract_commit_diffs(
    repo_name: str,
    repo_path: str,
    commits: list[CommitInfo],
    bugfix_commits: list[CommitInfo],
    file_map: dict[str, list[str]],
    symbols: list[SymbolInfo],
    max_commits: int = 6,
    max_hunks: int = 16,
) -> tuple[list[DiffHunk], list[InjectionHit]]:
    """Run real `git show --unified=3` on bugfix and key modification commits to capture exact diffs."""
    if not commits:
        return [], []

    bugfix_shas = {c.sha for c in bugfix_commits}
    target_commits: list[CommitInfo] = []
    seen_shas: set[str] = set()

    for c in bugfix_commits:
        if c.sha not in seen_shas:
            target_commits.append(c)
            seen_shas.add(c.sha)
        if len(target_commits) >= max_commits:
            break

    oldest_sha = commits[-1].sha if len(commits) > 1 else ""
    if len(target_commits) < max_commits:
        mod_candidates = [
            c
            for c in commits
            if c.sha not in seen_shas
            and c.sha != oldest_sha
            and c.deleted > 0
            and c.added > 0
            and any(_is_meaningful_code_path(fp) and not _is_test_file(fp) for fp in c.files)
        ]
        mod_candidates.sort(key=lambda c: (abs(c.added + c.deleted - 25), c.sha))
        for c in mod_candidates:
            target_commits.append(c)
            seen_shas.add(c.sha)
            if len(target_commits) >= max_commits:
                break

    symbols_by_path: dict[str, list[SymbolInfo]] = {}
    for sym in symbols:
        symbols_by_path.setdefault(sym.path, []).append(sym)

    hunks: list[DiffHunk] = []
    hits: list[InjectionHit] = []

    for commit in target_commits:
        if len(hunks) >= max_hunks:
            break
        try:
            raw_patch = _run_git(
                repo_path,
                ["show", "--unified=3", "--no-color", "--format=", commit.sha],
            )
        except Exception:
            continue

        cur_path: str | None = None
        cur_old_start = 0
        cur_new_start = 0
        cur_new_end = 0
        cur_header_ctx = ""
        cur_removed: list[str] = []
        cur_added: list[str] = []
        cur_excerpt_lines: list[str] = []
        in_hunk = False

        def _flush_hunk() -> None:
            nonlocal in_hunk, cur_removed, cur_added, cur_excerpt_lines
            if not in_hunk or not cur_path:
                in_hunk = False
                return
            if _is_meaningful_code_path(cur_path) and (cur_removed or cur_added):
                meaningful_changes = [
                    ln for ln in (cur_removed + cur_added) if ln.strip()
                ]
                if meaningful_changes:
                    raw_excerpt = "\n".join(cur_excerpt_lines[:18])
                    clean_excerpt, patch_hits = scan_and_quarantine(
                        raw_excerpt, source=f"{repo_name}:diff:{commit.sha[:7]}:{cur_path}"
                    )
                    hits.extend(patch_hits)
                    enclosing = _resolve_symbol_for_line(
                        cur_path, cur_new_start, symbols_by_path, cur_header_ctx
                    )
                    hunks.append(
                        DiffHunk(
                            commit_sha=commit.sha,
                            commit_subject=commit.subject,
                            path=cur_path,
                            old_start=cur_old_start,
                            new_start=cur_new_start,
                            new_end=cur_new_end,
                            removed_lines=cur_removed[:8],
                            added_lines=cur_added[:8],
                            enclosing_symbol=enclosing,
                            patch_excerpt=clean_excerpt,
                            exists_on_main=cur_path in file_map,
                            is_bugfix=commit.sha in bugfix_shas,
                        )
                    )
            in_hunk = False
            cur_removed = []
            cur_added = []
            cur_excerpt_lines = []

        for line in raw_patch.splitlines():
            if len(hunks) >= max_hunks:
                break
            if line.startswith("diff --git "):
                _flush_hunk()
                cur_path = None
                continue
            if line.startswith("+++ "):
                target = line[4:].strip()
                if target == "/dev/null":
                    cur_path = None
                elif target.startswith("b/"):
                    cur_path = target[2:].strip().strip('"').replace("\\", "/")
                else:
                    cur_path = target.strip('"').replace("\\", "/")
                continue
            if line.startswith("--- "):
                continue

            hm = _HUNK_HEADER_RE.match(line)
            if hm:
                _flush_hunk()
                if cur_path and _is_meaningful_code_path(cur_path):
                    cur_old_start = int(hm.group(1))
                    cur_new_start = int(hm.group(3))
                    new_len = int(hm.group(4)) if hm.group(4) is not None else 1
                    cur_new_end = max(cur_new_start, cur_new_start + max(1, new_len) - 1)
                    cur_header_ctx = (hm.group(5) or "").strip()
                    in_hunk = True
                    cur_excerpt_lines = [line]
                continue

            if in_hunk:
                if line.startswith("+") and not line.startswith("+++"):
                    body = line[1:].rstrip()
                    if body.strip():
                        cur_added.append(body.strip())
                    if len(cur_excerpt_lines) < 18:
                        cur_excerpt_lines.append(line)
                elif line.startswith("-") and not line.startswith("---"):
                    body = line[1:].rstrip()
                    if body.strip():
                        cur_removed.append(body.strip())
                    if len(cur_excerpt_lines) < 18:
                        cur_excerpt_lines.append(line)
                elif line.startswith(" "):
                    if len(cur_excerpt_lines) < 18:
                        cur_excerpt_lines.append(line)

        _flush_hunk()

    hunks.sort(
        key=lambda h: (
            0 if h.is_bugfix else 1,
            0 if not _is_test_file(h.path) else 1,
            0 if (h.removed_lines and h.added_lines) else 1,
            0 if h.exists_on_main else 1,
            h.commit_sha,
            h.path,
            h.new_start,
        )
    )
    return hunks[:max_hunks], hits


def _extract_build_error_contexts(
    repo_name: str,
    build_error_lines: list[str],
    run_error_lines: list[str],
    file_map: dict[str, list[str]],
) -> list[BuildErrorContext]:
    """Locate exact file:line code context around build or runtime compiler/traceback errors."""
    contexts: list[BuildErrorContext] = []
    seen: set[tuple[str, int]] = set()
    sorted_paths = sorted(file_map.keys())

    def _match_repo_path(raw_path: str) -> str | None:
        norm = raw_path.strip().replace("\\", "/").lstrip("./")
        if norm in file_map:
            return norm
        for cand in sorted_paths:
            if norm.endswith(f"/{cand}") or norm == cand:
                return cand
        return None

    sources: list[tuple[str, list[str]]] = [
        ("build", build_error_lines),
        ("run", run_error_lines),
    ]
    for src_kind, lines_list in sources:
        for err_line in lines_list:
            for pat in _FILE_LINE_PATTERNS:
                m = pat.search(err_line)
                if not m:
                    continue
                matched_path = _match_repo_path(m.group(1))
                if not matched_path:
                    continue
                line_no = int(m.group(2))
                key = (matched_path, line_no)
                if key in seen:
                    continue
                seen.add(key)

                repo_lines = file_map.get(matched_path, [])
                if not repo_lines:
                    continue
                clamped = max(1, min(line_no, len(repo_lines)))
                start_l = max(1, clamped - 3)
                end_l = min(len(repo_lines), clamped + 3)
                snippet_lines = [
                    f"{ln}: {repo_lines[ln - 1]}" for ln in range(start_l, end_l + 1)
                ]
                contexts.append(
                    BuildErrorContext(
                        source=src_kind,
                        path=matched_path,
                        line_no=clamped,
                        start_line=start_l,
                        end_line=end_l,
                        error_line=err_line,
                        code_snippet="\n".join(snippet_lines),
                    )
                )
                break

    return contexts[:6]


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
    int,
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
    skipped_junk = 0

    for rel_path in sorted(file_map.keys()):
        if _is_junk_path(rel_path):
            skipped_junk += 1
            continue

        lines = file_map[rel_path]
        if _is_minified_or_huge(lines):
            skipped_junk += 1
            continue

        ext = Path(rel_path).suffix.lower()

        if Path(rel_path).name.lower().startswith("readme") and readme_path is None:
            readme_path = rel_path
            readme_sanitized, r_hits = scan_and_quarantine(
                "\n".join(lines), source=f"{repo_name}:{rel_path}"
            )
            hits.extend(r_hits)

        if rel_path != readme_path:
            _, file_hits = scan_and_quarantine(
                "\n".join(lines), source=f"{repo_name}:{rel_path}"
            )
            hits.extend(file_hits)

        lang = _LANG_BY_EXT.get(ext)
        if not lang:
            continue

        if ext == ".ipynb":
            nb_syms, nb_imports, nb_loc = _extract_ipynb_signals(rel_path, lines)
            if nb_loc == 0:
                continue
            total_loc += nb_loc
            lang_counts[lang] += nb_loc
            source_files.append(rel_path)
            imports_set.update(nb_imports)
            symbols.extend(nb_syms)
            continue

        total_loc += len(lines)
        lang_counts[lang] += len(lines)
        if _is_test_file(rel_path):
            test_files.append(rel_path)
        else:
            source_files.append(rel_path)

        if ext == ".py":
            ast_res = _extract_python_ast_signals(rel_path, lines)
            if ast_res is not None:
                py_syms, py_imps, py_consts = ast_res
                symbols.extend(py_syms)
                imports_set.update(py_imps)
                if len(constants) < 40:
                    constants.extend(py_consts[: max(0, 40 - len(constants))])
                continue

        file_sym_lines: list[tuple[str, int]] = []
        for idx, line in enumerate(lines, start=1):
            for imp_re in _IMPORT_PATTERNS:
                m = imp_re.search(line)
                if m:
                    raw_imp = next((g for g in m.groups() if g), "")
                    for tok in raw_imp.split(","):
                        cleaned = tok.strip().split(" as ")[0].strip()
                        if cleaned and len(cleaned) <= 60:
                            imports_set.add(cleaned)
                    break

            for sym_re in _SYMBOL_PATTERNS:
                m = sym_re.match(line)
                if m:
                    sym_name = m.group(1)
                    if sym_name not in {"if", "for", "while", "switch", "catch", "return", "else"}:
                        file_sym_lines.append((sym_name, idx))
                    break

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
        skipped_junk,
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
    """Run full deterministic forensics + BM25 indexing + operator-mutant/assertion/style extraction."""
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
        skipped_junk,
    ) = _extract_code_signals(repo_name, file_map)

    primary_lang = next(iter(languages.keys()), "Unknown")

    if len(commits) >= 2:
        timestamps = [c.timestamp for c in commits if c.timestamp > 0]
        span_hours = round((max(timestamps) - min(timestamps)) / 3600.0, 2) if timestamps else 0.0
    else:
        span_hours = 0.0

    total_added = sum(c.added for c in commits)
    max_added = max((c.added for c in commits), default=0)
    bulk_ratio = round(max_added / total_added, 3) if total_added > 0 else 0.0

    author_commit_counts: dict[str, int] = {}
    author_added_counts: dict[str, int] = {}
    for c in commits:
        akey = c.author_key or "author_1"
        author_commit_counts[akey] = author_commit_counts.get(akey, 0) + 1
        author_added_counts[akey] = author_added_counts.get(akey, 0) + c.added
    dominant_commit_ratio = (
        round(max(author_commit_counts.values()) / len(commits), 3)
        if commits and author_commit_counts
        else 1.0
    )
    dominant_line_ratio = (
        round(max(author_added_counts.values()) / total_added, 3)
        if total_added > 0 and author_added_counts
        else dominant_commit_ratio
    )

    bugfix_commits = [c for c in commits if _BUGFIX_MSG_RE.search(c.subject)]

    diff_hunks, diff_hits = _extract_commit_diffs(
        repo_name=repo_name,
        repo_path=repo_path,
        commits=commits,
        bugfix_commits=bugfix_commits,
        file_map=file_map,
        symbols=symbols,
    )

    call_edges = _extract_cross_file_call_graph(source_files, file_map, symbols)
    commit_evolutions = _extract_commit_evolutions(commits, source_files, diff_hunks)
    untested_symbols = _extract_untested_symbols(source_files, test_files, file_map, symbols)
    false_premise_anchors = _extract_false_premise_anchors(
        primary_lang, source_files, imports, file_map, symbols
    )
    operator_mutants = _extract_operator_mutants(source_files, file_map, symbols)
    mutation_exec_summary = verify_mutants_in_sandbox(
        repo_path=repo_path,
        primary_lang=primary_lang,
        build_result=build_info,
        mutants=operator_mutants,
        max_mutants=4,
        per_mutant_timeout_s=4.0,
        repo_budget_s=10.0,
    )
    if mutation_exec_summary.get("tested", 0) > 0:
        _mut_rank = {"killed": 0, "timeout": 1, "survived": 2, "not_run": 3, "skipped": 4}
        operator_mutants.sort(key=lambda m: _mut_rank.get(m.exec_status, 2))
    test_assertions = _extract_test_assertions(source_files, test_files, file_map, symbols)
    style_shifts = _extract_style_shifts(primary_lang, source_files, file_map)

    # Pre-compile deterministic BM25 index over clean source & test files for compact LLM/off-script retrieval
    bm25_index = CodeBM25Index.build(source_files + test_files, file_map)

    all_hits = git_hits + code_hits + diff_hits

    file_touch_counts: Counter[str] = Counter()
    for c in commits:
        for f in c.files:
            if not _is_junk_path(f) and not Path(f).name.lower().startswith("readme"):
                file_touch_counts[f] += 1
    hotspots = sorted(file_touch_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:8]

    b_texts = vault.build_texts.get(repo_name, {})
    build_errors, _ = _extract_log_highlights(b_texts.get("build_log", ""))
    run_errors, run_summaries = _extract_log_highlights(b_texts.get("run_output", ""))
    build_error_contexts = _extract_build_error_contexts(
        repo_name=repo_name,
        build_error_lines=build_errors,
        run_error_lines=run_errors,
        file_map=file_map,
    )

    build_status = build_info.get("status", "unknown")
    build_exit = int(build_info.get("build_exit_code", -1))
    run_exit = build_info.get("run_exit_code")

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

    if style_shifts:
        top_ss = style_shifts[0]
        heuristics.append(
            {
                "name": f"Intra-repo stylistic outlier in {repo_name} ({top_ss.metric})",
                "raw_value": f"{top_ss.path}: {top_ss.file_value} vs median {top_ss.repo_median}",
                "threshold": "comment_density >= 0.30 & 3x median, or naming_convention shift >= 0.55",
                "verdict": "Stylistic outlier detected relative to sibling files; triggers a neutral ownership/collaboration probe, never an automatic verdict.",
                "source": "Explainable intra-repo stylometric profile comparing comment density and identifier naming across same-language files.",
            }
        )

    if unique_authors >= 2 and commits:
        heuristics.append(
            {
                "name": f"Multi-author commit distribution in {repo_name}",
                "raw_value": f"authors={unique_authors}, top_commit_share={dominant_commit_ratio}, top_line_share={dominant_line_ratio}",
                "threshold": "unique_authors >= 2",
                "verdict": "Multiple distinct git contributors detected; triggers a neutral personal-scope ownership probe rather than inferring non-authorship.",
                "source": "Internal design rule: multi-contributor or forked repositories require verifying personal module/commit scope without penalizing collaboration.",
            }
        )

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
        diff_hunks=diff_hunks,
        build_error_contexts=build_error_contexts,
        call_edges=call_edges,
        commit_evolutions=commit_evolutions,
        untested_symbols=untested_symbols,
        false_premise_anchors=false_premise_anchors,
        bm25_index=bm25_index,
        skipped_junk_files=skipped_junk,
        operator_mutants=operator_mutants,
        mutation_exec_summary=mutation_exec_summary,
        test_assertions=test_assertions,
        style_shifts=style_shifts,
        dominant_author_commit_ratio=dominant_commit_ratio,
        dominant_author_line_ratio=dominant_line_ratio,
    )