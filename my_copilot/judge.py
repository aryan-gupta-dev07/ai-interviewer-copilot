"""Neuro-symbolic fluency-neutral answer evaluator (2-speed routing + BM25 context + Local LLM + deterministic engine), belief graph, live notes, and report builder."""

from __future__ import annotations

import io
import keyword
import re
import tokenize
from dataclasses import dataclass, field
from typing import Any

from my_copilot.evidence import EvidenceVault
from my_copilot.forensics import RepoForensics
from my_copilot.llm_engine import LocalLLMEngine, _clean_truncate
from my_copilot.planner import JDRequirement, ParsedProject, ProbeQuestion
from my_copilot.security import scan_and_quarantine

_REASONING_MARKERS = re.compile(
    r"\b(because|since|so that|therefore|trade-?off|instead of|versus|vs\.?|complexity|O\(|"
    r"memory|latency|throughput|bottleneck|scale|scaling|lock|race|crash|edge case|boundary|"
    r"corrupt|atomic|idempotent|retry|buffer|cache|index|hash|pointer|header|include|"
    r"makefile|compile|link|fail|fails|failed|revert|break|breaks|overflow|hang|tie-?breaker|"
    r"prevent|prevents|avoid|avoids|ensure|ensures|duplicate|missing|renamed)\b",
    re.IGNORECASE,
)

_EXTENSION_MARKERS = re.compile(
    r"\b(extend|adapt|replace|shard|partition|queue|async|batch|migrate|refactor|add a|"
    r"would change|would use|would move|would fix|would update|would add|would extend|"
    r"benchmark|profiler|sanitizer|valgrind|gdb|assert|test case|regression|rerun)\b",
    re.IGNORECASE,
)

# Detects when a small LLM mistakenly flags a candidate's future proposal or unrelated build error as a contradiction
_LLM_FALSE_CONTRA_HINT_RE = re.compile(
    r"\b(propos(?:ed|es|ing)|would (?:add|extend|use|migrate|implement)|"
    r"does not include|not included|does not mention|not mentioned|excerpt does not|"
    r"build log indicates|not shown|missing file|not renamed|simply missing from the include)\b",
    re.IGNORECASE,
)

# Focused probes where answering exclusively about a completely different file indicates an off-topic dodge
_FOCUSED_FILE_PROBES = frozenset(
    {
        "operator_mutant",
        "test_mutation",
        "test_assertion",
        "git_diff_causal",
        "cross_file_flow",
        "untested_blindspot",
    }
)

# Common English words that often double as filenames (e.g. store.cpp -> "We store keys...")
_PLAIN_ENGLISH_STEMS = frozenset(
    {
        "store", "table", "state", "entry", "record", "block", "model", "order",
        "route", "server", "client", "main", "app", "cli", "core", "util",
        "utils", "base", "common", "helper", "helpers",
    }
)

_NON_ANSWER_MARKERS = re.compile(
    r"^\s*(i don'?t know|idk|no idea|not sure|forgot|can'?t remember|pass|skip|none|n/a)\s*[.!?]*\s*$",
    re.IGNORECASE,
)

_PLACEHOLDER_RE = re.compile(
    r"\b(placeholder\s+answer|replace\s+this\s+with\s+what\s+the\s+candidate\s+said)\b",
    re.IGNORECASE,
)

# Candid acknowledgment when probed on a resume claim missing from the main branch
_HONEST_ADMISSION_RE = re.compile(
    r"\b(not in this repo|not in the repo|not on main|separate repo|another repo|different repo|"
    r"different branch|other branch|removed it|stripped it|didn'?t push|never pushed|"
    r"prototype|planned|mistake on my resume|outdated resume|haven'?t added|not implemented here|"
    r"outside this repository|wasn'?t included|kept it local)\b",
    re.IGNORECASE,
)

# Doubling down / fabricating implementation details for a missing tech stack
_FABRICATION_RE = re.compile(
    r"\b(implemented in|wired in|configured in|uses? (?:redis|jwt|docker|kubernetes|postgres|mongo|kafka)|"
    r"in (?:store|app|server|main|config)\.\w+|middleware|decorator|container|dockerfile|yaml|helm|"
    r"caches? (?:list|search|results|responses)|validates? (?:the )?token|bearer token)\b",
    re.IGNORECASE,
)

# High-fluency, hollow AI/textbook filler phrases that carry zero codebase-specific truth
_AI_FLUFF_RE = re.compile(
    r"\b(that is a great question|great question|typically arises|modern [a-z0-9+.# -]{1,20} architectures?|"
    r"abstraction layer|industry-?standard|separation of concerns|modular middleware|"
    r"scalable caching abstractions?|classic space-?time trade-?off|validation and processing pipeline|"
    r"designed for maintainability|comprehensive benchmarks?|verify stability|ensure scalability|"
    r"partition the workload|refactor the critical path|modular header dependencies|"
    r"highly scalable|enterprise[- ]?(?:grade|microservice|architecture)s?|solid principles|"
    r"end-to-end throughput|production-grade reliability|distributed nodes|"
    r"robust and scalable|seamlessly integrates?)\b",
    re.IGNORECASE,
)

# Concrete build-diagnosis fix indicators (valid on build-failure probes when no AI fluff is present)
_BUILD_FIX_DETAIL_RE = re.compile(
    r"\b(renamed|forgot|update (?:the )?include|fix include|include path|missing header|"
    r"header name|rerun make|ci make|makefile|undefined reference|linker|compile flag)\b",
    re.IGNORECASE,
)

# False-premise trap helpers (absent-tech agreement vs. accurate rejection)
_FP_AFFIRM_START_RE = re.compile(
    r"^\s*(?:yes|yeah|yep|correct|right|exactly|good catch|indeed|that'?s right)\b",
    re.IGNORECASE,
)
_FP_NEGATE_START_RE = re.compile(
    r"^\s*(?:no|nope|nah|actually,?\s*no|not\b|it does(?:n'?t| not)|we do(?:n'?t| not)|there is no)\b",
    re.IGNORECASE,
)
_FP_TECH_PATTERNS: dict[str, tuple[str, re.Pattern[str], re.Pattern[str]]] = {
    "sql_cache": (
        "SQLite/PostgreSQL/Redis",
        re.compile(
            r"\b(sqlite|postgres(?:ql)?|redis|connection pool|database pool|sql (?:table|db|database|query)|redis cache)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(no (?:sqlite|postgres|postgresql|redis|sql|database|db|cache pool)|"
            r"does(?:n'?t| not) use (?:sqlite|postgres|redis|sql|a database)|"
            r"without (?:sqlite|postgres|redis|a database)|"
            r"in-?memory|in-?process|local file|wal file|jsonl|plain file|directly to disk|no external db)\b",
            re.IGNORECASE,
        ),
    ),
    "concurrency": (
        "mutex/worker thread pool",
        re.compile(
            r"\b(mutex|lock_guard|rwlock|semaphore|thread pool|worker threads?|background threads?|multi-?threaded|acquires? (?:the |a )?lock)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(single-?threaded|no mutex(?:es)?|no locks?|without locks?|no threads?|no worker threads?|"
            r"does(?:n'?t| not) use (?:a )?(?:mutex|locks?|threads?)|synchronous(?:ly)?)\b",
            re.IGNORECASE,
        ),
    ),
    "network_http": (
        "HTTP server/network socket",
        re.compile(
            r"\b(http server|rest (?:api|server)|socket listener|incoming http|http endpoint|listens? on port)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(no http|no (?:rest )?server|no (?:network )?sockets?|cli only|command-?line|local tool|in-?process)\b",
            re.IGNORECASE,
        ),
    ),
}
_FP_CLAIM_USAGE_RE = re.compile(
    r"\b(uses?|relies? on|configured with|implemented (?:with|using)|managed by|acquires?|handles? concurrency via|"
    r"caches? in|persists? to|routes? through|wired in|initialized in)\b",
    re.IGNORECASE,
)

# Cross-turn belief extraction (ignores future/hypothetical scaling proposals)
_HYPOTHETICAL_CLAUSE_RE = re.compile(
    r"\b(would|could|should|might|if we|if i|to scale|for 100x|in production|next version|"
    r"plan to|later|extend|replace with|migrate to|instead of|rather than|could add|add a)\b",
    re.IGNORECASE,
)
_BELIEF_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    (
        "concurrency",
        "single_threaded",
        re.compile(
            r"\b(single-?threaded|no mutex(?:es)?|no locks?|without locks?|no threads?|synchronous(?:ly)? only)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "concurrency",
        "multithreaded",
        re.compile(
            r"\b(multi-?threaded|uses? (?:a )?(?:mutex|lock_guard|rwlock|thread pool|worker threads?)|"
            r"runs? (?:on )?(?:multiple|background) threads?|protected by (?:a )?(?:mutex|lock))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "storage_backend",
        "no_external_db",
        re.compile(
            r"\b(no (?:external )?(?:database|db|sql|sqlite|postgres|redis)|in-?memory only|"
            r"plain (?:json|jsonl|binary|log) file|no redis|no sqlite)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "storage_backend",
        "external_db",
        re.compile(
            r"\b(uses? (?:sqlite|postgres(?:ql)?|mysql|mongodb?|redis)|"
            r"backed by (?:sqlite|postgres|mysql|redis|a sql database)|"
            r"stored in (?:sqlite|postgres|redis)|redis cache(?:s|d)?|database connection pool)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "interface_mode",
        "local_cli",
        re.compile(
            r"\b(cli only|command-?line only|no http(?: server)?|no network(?:ing)?|local tool only)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "interface_mode",
        "network_server",
        re.compile(
            r"\b(runs? (?:an? )?http server|listens? on (?:a )?(?:port|socket)|"
            r"exposes? (?:rest|http) endpoints?|uses? (?:flask|fastapi|express|http\.server))\b",
            re.IGNORECASE,
        ),
    ),
]
_SELF_CORRECTION_RE = re.compile(
    r"\b(i misspoke|my mistake|let me correct|correction|earlier i meant)\b",
    re.IGNORECASE,
)

_C_COMMENT_OR_STRING_RE = re.compile(
    r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'",
    re.DOTALL,
)

_TRACKED_TECH_KEYWORDS = (
    "redis", "jwt", "docker", "kubernetes", "k8s", "postgres", "postgresql",
    "mongodb", "mongo", "kafka", "graphql", "grpc", "celery", "rabbitmq",
    "elasticsearch", "oauth", "websocket", "memcached",
)

_QUARANTINE_MARKER_RE = re.compile(r"\[QUARANTINED_UNTRUSTED_DIRECTIVE:[^\]]+\]")

_CODE_EXTS = frozenset(
    {".py", ".cpp", ".hpp", ".cc", ".cxx", ".c", ".h", ".js", ".ts", ".jsx", ".tsx", ".java", ".go", ".rs"}
)

_GENERIC_CODE_TERMS = frozenset(
    {
        "about", "abstraction", "across", "adapt", "add", "after", "all", "also", "and", "answer",
        "any", "app", "append", "architecture", "are", "arg", "args", "async", "auto", "avoid",
        "back", "batch", "because", "been", "before", "benchmark", "between", "bool", "bottleneck",
        "branch", "break", "build", "but", "cache", "can", "candidate", "case", "catch", "change",
        "changes", "char", "check", "checks", "class", "classic", "clean", "clear", "client",
        "close", "code", "commit", "common", "compilation", "config", "const", "contention",
        "continue", "copy", "could", "count", "create", "critical", "data", "date", "def",
        "default", "define", "degrade", "delete", "dependencies", "detail", "details", "dir",
        "does", "done", "each", "edge", "else", "end", "endif", "ensure", "err", "error",
        "example", "explain", "export", "extend", "false", "feature", "file", "files", "first",
        "fix", "fixed", "for", "format", "from", "func", "function", "generic", "get", "good",
        "great", "handle", "has", "have", "header", "helper", "here", "high", "ifdef", "ifndef",
        "import", "include", "incoming", "index", "inline", "input", "inputs", "int", "into",
        "item", "items", "json", "just", "keep", "key", "keys", "last", "latency", "layer",
        "left", "len", "let", "line", "lines", "list", "load", "locality", "lock", "log", "long",
        "low", "made", "main", "maintainability", "make", "map", "max", "memory", "method",
        "middleware", "min", "miss", "misses", "modern", "modular", "module", "more", "most",
        "move", "msg", "name", "namespace", "need", "needs", "new", "next", "none", "not", "null",
        "nullptr", "num", "number", "obj", "only", "open", "option", "options", "order", "other",
        "out", "output", "override", "parse", "part", "partition", "pass", "path", "pipeline",
        "placeholder", "pop", "print", "prioritized", "private", "problem", "process", "profile",
        "project", "protected", "public", "push", "put", "question", "raise", "range", "read",
        "reason", "refactor", "remove", "replace", "report", "request", "res", "response",
        "result", "results", "ret", "return", "right", "row", "run", "runtime", "safety", "said",
        "same", "sample", "scale", "scalability", "script", "self", "server", "set", "should",
        "simple", "single", "size", "size_t", "sizeof", "some", "space", "src", "stability",
        "start", "static", "status", "std", "step", "str", "string", "strip", "struct",
        "structure", "sum", "summary", "super", "switch", "system", "take", "template", "test",
        "tests", "text", "than", "that", "the", "their", "them", "then", "there", "these", "they",
        "this", "those", "through", "throughput", "time", "tooling", "top", "true", "try", "type",
        "typedef", "typename", "under", "update", "use", "used", "user", "using", "val",
        "validation", "value", "values", "var", "verify", "version", "very", "virtual", "void",
        "was", "were", "what", "when", "where", "which", "while", "will", "with", "work",
        "workload", "would", "wrap", "write", "yield", "your",
    }
)


def _one_line(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def _safe_quote_slice(answer: str, max_len: int = 160) -> str:
    """Return a verbatim slice from the raw answer so EvidenceVault always verifies it."""
    stripped = answer.strip()
    if not stripped:
        return ""
    if len(stripped) <= max_len:
        return stripped
    cut = stripped[:max_len]
    last_space = cut.rfind(" ")
    return cut[:last_space] if last_space > 40 else cut


def _extract_code_identifiers(path: str, lines: list[str]) -> set[str]:
    """Extract genuine code identifiers while skipping comments, docstrings, and string literals."""
    code = "\n".join(lines[:240])
    out: set[str] = set()
    p_low = path.lower()

    if p_low.endswith(".py"):
        try:
            for tok in tokenize.generate_tokens(io.StringIO(code).readline):
                if tok.type == tokenize.NAME and not keyword.iskeyword(tok.string):
                    out.add(tok.string)
            return out
        except (tokenize.TokenError, IndentationError):
            code = re.sub(
                r"#[^\n]*|\"\"\".*?\"\"\"|'''.*?'''|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'",
                " ",
                code,
                flags=re.DOTALL,
            )
    else:
        code = _C_COMMENT_OR_STRING_RE.sub(" ", code)

    for tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b", code):
        out.add(tok)
    return out


def _extract_question_echo_terms(
    question: str,
    repo_name: str,
    primary_lang: str,
    proj_name: str = "",
) -> set[str]:
    """Collect all tokens & path segments already given in the question so echoing them never counts as novel grounding."""
    echo: set[str] = set()
    for raw_lbl in (repo_name, primary_lang, proj_name):
        if not raw_lbl:
            continue
        rl = raw_lbl.lower()
        echo.add(rl)
        for seg in re.split(r"[^a-z0-9]+", rl):
            if len(seg) >= 2:
                echo.add(seg)

    q_low = question.lower()
    for tok in re.findall(r"[a-z0-9_./+#-]+", q_low):
        clean = tok.strip(".,:;!?`'\"()[]{}")
        if len(clean) < 2:
            continue
        echo.add(clean)
        if "/" in clean:
            for part in clean.split("/"):
                part = part.strip()
                if len(part) < 2:
                    continue
                echo.add(part)
                if "." in part:
                    echo.add(part.rsplit(".", 1)[0])
        elif "." in clean:
            echo.add(clean.rsplit(".", 1)[0])
    return echo


def _matches_term(term: str, text_lower: str) -> bool:
    """Match a codebase term cleanly, allowing simple plural 's' for alphabetic domain words."""
    suffix = r"s?" if (len(term) >= 5 and term.isalpha() and not term.endswith("s")) else ""
    return bool(re.search(rf"(?<![a-z0-9_]){re.escape(term)}{suffix}(?![a-z0-9_])", text_lower))


def _infer_false_premise_category(question: str, ground_truth_hint: str) -> str:
    """Map a false_premise_trap probe to its exact absent-technology family."""
    blob = f"{question} {ground_truth_hint}".lower()
    if any(k in blob for k in ("sqlite", "postgres", "redis", "database connection pool")):
        return "sql_cache"
    if any(k in blob for k in ("mutex", "worker thread", "thread pool", "lock")):
        return "concurrency"
    return "network_http"


def _extract_factual_beliefs(text: str) -> dict[str, str]:
    """Extract present-tense architectural stances while ignoring future/hypothetical scaling statements."""
    beliefs: dict[str, str] = {}
    clauses = re.split(r"[.!?;]+|\b(?:but|however)\b", text)
    for clause in clauses:
        c = clause.strip()
        if len(c) < 6 or _HYPOTHETICAL_CLAUSE_RE.search(c):
            continue
        for dim, stance, pat in _BELIEF_PATTERNS:
            if pat.search(c):
                if dim not in beliefs or stance in {"single_threaded", "no_external_db", "local_cli"}:
                    beliefs[dim] = stance
    return beliefs


@dataclass
class SymbolicSignal:
    """Deterministic symbolic analysis result used both for Fast Path grading and LLM Neuro-Symbolic Fusion."""

    level: int | None
    status: str  # verified | contradicted | unclear
    assessment: str
    follow_up: str | None
    route: str  # fast_path | smart_path
    route_reason: str
    sycophancy_flag: bool = False
    wrong_topic: bool = False
    mentioned_missing_tech: list[str] = field(default_factory=list)
    novel_hits: list[str] = field(default_factory=list)
    echoed_hits: list[str] = field(default_factory=list)
    fluff_hits: int = 0
    word_count: int = 0
    has_reasoning: bool = False
    has_extension: bool = False
    facts_summary: str = ""


@dataclass
class TurnRecord:
    turn: int
    question: str
    answer: str
    area: str
    project: str
    target_requirement: str | None
    score_level: int | None  # 1..4, or None if failed to reach level 1
    status: str  # verified | contradicted | unclear
    evidence: list[dict[str, Any]]
    assessment: str
    follow_up: str | None = None
    used_llm: bool = False
    probe_kind: str = "standard"
    route: str = "fast_path"


class InterviewJudge:
    """Tracks live evidence and cross-turn beliefs, fuses symbolic facts with local LLM rubric, and builds grounded reports."""

    def __init__(
        self,
        vault: EvidenceVault,
        projects: list[ParsedProject],
        forensics_by_repo: dict[str, RepoForensics],
        jd_reqs: list[JDRequirement],
        llm: LocalLLMEngine | None = None,
        brief_projects: list[dict[str, Any]] | None = None,
    ) -> None:
        self.vault = vault
        self.projects = projects
        self.forensics_by_repo = forensics_by_repo
        self.jd_reqs = jd_reqs
        self.llm = llm
        self.contradicted_claim_count: int = sum(
            1
            for bp in (brief_projects or [])
            for c in (bp.get("claims") or [])
            if c.get("status") == "contradicted"
        )

        self.missing_tech_by_project: dict[str, set[str]] = {}
        for bp in (brief_projects or []):
            pname = str(bp.get("name", ""))
            missing: set[str] = set()
            for c in (bp.get("claims") or []):
                if c.get("status") == "contradicted":
                    clow = str(c.get("text", "")).lower()
                    for tech in _TRACKED_TECH_KEYWORDS:
                        if re.search(rf"(?<![a-z0-9_]){re.escape(tech)}(?![a-z0-9_])", clow):
                            missing.add(tech)
            if pname and missing:
                self.missing_tech_by_project[pname] = missing

        self.turns: list[TurnRecord] = []
        self.verified_notes: list[dict[str, Any]] = []
        self.contradicted_notes: list[dict[str, Any]] = []
        self.unclear_notes: list[dict[str, Any]] = []
        self.answer_injection_hits: int = 0
        self.sycophancy_bluff_count: int = 0
        self.cross_turn_contradictions: int = 0
        self.fast_path_turns: int = 0
        self.smart_path_turns: int = 0
        self.beliefs_by_project: dict[str, dict[str, tuple[str, int, str]]] = {}
        self._repo_terms_cache: dict[str, set[str]] = {}
        self._file_terms_cache: dict[tuple[str, str], set[str]] = {}

        for proj in self.projects:
            f = self.forensics_by_repo.get(proj.repo) if proj.repo else None
            ev = self._project_anchor_evidence(proj, f)
            self.unclear_notes.append(
                {
                    "text": f"Ownership and depth for {proj.name} not yet verified in conversation.",
                    "evidence": ev,
                }
            )

    def _project_anchor_evidence(
        self, proj: ParsedProject, f: RepoForensics | None
    ) -> list[dict[str, Any]]:
        if not f:
            return []
        ev_items: list[dict[str, Any] | None] = []
        if f.commits:
            ev_items.append(self.vault.cite_commit(f.repo_name, f.commits[0].sha))
        if f.source_files:
            ev_items.append(self.vault.cite_code(f.repo_name, f.source_files[0], 1, 20))
        elif f.readme_path:
            ev_items.append(self.vault.cite_code(f.repo_name, f.readme_path, 1, 15))
        return self.vault.filter_valid(ev_items)

    def _collect_single_file_terms(self, repo: str, path: str) -> set[str]:
        """Collect identifiers and filename stems belonging specifically to one repo file."""
        cache_key = (repo, path)
        if cache_key in self._file_terms_cache:
            return self._file_terms_cache[cache_key]

        file_map = self.vault.repo_files.get(repo, {})
        lines = file_map.get(path, [])
        terms: set[str] = set()
        p_low = path.lower()
        base = p_low.split("/")[-1]
        stem = base.rsplit(".", 1)[0]
        terms.add(p_low)
        terms.add(base)
        if len(stem) >= 3 and stem not in _GENERIC_CODE_TERMS:
            terms.add(stem)

        for tok in _extract_code_identifiers(path, lines):
            tl = tok.lower()
            if tl in _GENERIC_CODE_TERMS:
                continue
            if "_" in tok or any(c.isupper() for c in tok[1:]) or len(tl) >= 4 or tl in {"crc", "wal", "lru", "p95", "tag", "sql", "csv"}:
                terms.add(tl)

        self._file_terms_cache[cache_key] = terms
        return terms
    
    def _collect_window_terms(self, repo: str, path: str, start_line: int, end_line: int) -> set[str]:
        """Collect concrete code identifiers from just the asked line window (+-12 lines)."""
        file_map = self.vault.repo_files.get(repo, {})
        lines = file_map.get(path, [])
        if not lines:
            return set()
        s_idx = max(0, start_line - 13)
        e_idx = min(len(lines), end_line + 12)
        window_lines = lines[s_idx:e_idx]
        terms: set[str] = set()
        for tok in _extract_code_identifiers(path, window_lines):
            tl = tok.lower()
            if tl in _GENERIC_CODE_TERMS:
                continue
            if "_" in tok or any(c.isupper() for c in tok[1:]) or len(tl) >= 4 or tl in {"crc", "wal", "lru", "p95", "tag", "sql", "csv"}:
                terms.add(tl)
        return terms

    def _collect_repo_terms(self, proj_name: str) -> set[str]:
        """Collect real file names, symbols, imports, constants, diff tokens, and AST/tokenized code identifiers."""
        if proj_name in self._repo_terms_cache:
            return self._repo_terms_cache[proj_name]

        proj = next((p for p in self.projects if p.name == proj_name), None)
        if not proj or not proj.repo:
            return set()
        f = self.forensics_by_repo.get(proj.repo)
        if not f:
            return set()

        terms: set[str] = {f.repo_name.lower(), f.primary_language.lower()}
        for path in (f.source_files[:25] + f.test_files[:15]):
            p_low = path.lower()
            ext = "." + p_low.rsplit(".", 1)[-1] if "." in p_low else ""
            if ext not in _CODE_EXTS:
                continue
            base = p_low.split("/")[-1]
            stem = base.rsplit(".", 1)[0]
            terms.add(p_low)
            terms.add(base)
            if len(stem) >= 3 and stem not in _GENERIC_CODE_TERMS:
                terms.add(stem)
        for sym in f.symbols[:50]:
            s = sym.name.lower()
            if len(s) >= 3 and s not in _GENERIC_CODE_TERMS:
                terms.add(s)
        for imp in f.imports[:30]:
            i = imp.lower()
            if len(i) >= 3 and i not in _GENERIC_CODE_TERMS:
                terms.add(i)
        for mc in f.magic_constants[:20]:
            n = mc.name.lower()
            v = mc.value.lower()
            if len(n) >= 3 and n not in _GENERIC_CODE_TERMS:
                terms.add(n)
            if len(v) >= 3 and v not in _GENERIC_CODE_TERMS:
                terms.add(v)
        for h in f.diff_hunks[:10]:
            if h.enclosing_symbol and len(h.enclosing_symbol) >= 3 and h.enclosing_symbol.lower() not in _GENERIC_CODE_TERMS:
                terms.add(h.enclosing_symbol.lower())
        for err_ln in f.build_error_lines[:5]:
            for tok in re.findall(r"[A-Za-z0-9_.-]+\.(?:hpp|h|cpp|c|py|java|js|ts|go|rs)\b", err_ln):
                terms.add(tok.lower())

        for path in (list(f.source_files[:15]) + list(f.test_files[:8])):
            p_low = path.lower()
            ext = "." + p_low.rsplit(".", 1)[-1] if "." in p_low else ""
            if ext not in _CODE_EXTS:
                continue
            terms.update(self._collect_single_file_terms(proj.repo, path))

        terms -= self.missing_tech_by_project.get(proj_name, set())
        self._repo_terms_cache[proj_name] = terms
        return terms

    def _build_llm_contexts(
        self,
        proj_name: str,
        probe_ev: list[dict[str, Any]],
        active_probe: ProbeQuestion | None = None,
        question: str = "",
        answer: str = "",
    ) -> tuple[str, str]:
        """Pack compact probe-anchored + BM25 code & build ground truth so the target function is never truncated."""
        proj = next((p for p in self.projects if p.name == proj_name), None)
        if not proj or not proj.repo:
            return "No linked repository for this project.", "No build logs available."

        repo = proj.repo
        f = self.forensics_by_repo.get(repo)
        file_map = self.vault.repo_files.get(repo, {})
        probe_kind = active_probe.probe_kind if active_probe else "standard"

        code_parts: list[str] = []
        if active_probe and active_probe.ground_truth_hint:
            code_parts.append(f"Probe ground truth ({probe_kind}): {active_probe.ground_truth_hint}")

        if f:
            code_parts.append(
                f"Repo: {repo} | Lang: {f.primary_language} | "
                f"Commits: {len(f.commits)} | Bulk ratio: {f.bulk_commit_ratio}"
            )
            code_parts.append(f"Files: {', '.join(sorted(file_map.keys())[:14])}")
            code_parts.append(f"Imports: {', '.join(f.imports[:14]) or 'none'}")

        included_ranges: list[tuple[str, int, int]] = []

        def _overlaps(path: str, s_l: int, e_l: int) -> bool:
            return any(p == path and not (e_l < s or s_l > e) for p, s, e in included_ranges)

        # 1. Always retrieve BM25 snippets matching (question + answer) first on broad/job_fit probes
        # so the actual function discussed by the candidate (e.g. wal.cpp replay/CRC) is never truncated away.
        bm25_blocks: list[str] = []
        if f and f.bm25_index is not None:
            bm25_query = f"{question} {answer}".strip()
            if bm25_query:
                for hit in f.bm25_index.search(bm25_query, top_k=2):
                    if _overlaps(hit.path, hit.start_line, hit.end_line):
                        continue
                    lines = file_map.get(hit.path, [])
                    s_l = hit.start_line
                    e_l = min(hit.end_line, s_l + 15)
                    compact_snip = "\n".join(f"{ln}: {lines[ln - 1]}" for ln in range(s_l, min(len(lines), e_l) + 1)) if lines else hit.snippet
                    bm25_blocks.append(f"--- Relevant code ({hit.path} L{s_l}-{e_l}) ---\n{compact_snip}")
                    included_ranges.append((hit.path, s_l, e_l))

        probe_blocks: list[str] = []
        for ev in probe_ev:
            if ev.get("type") == "code" and ev.get("repo") == repo:
                fpath = str(ev.get("path", ""))
                if fpath in file_map:
                    lines = file_map[fpath]
                    s_line = max(1, int(ev.get("start_line", 1)) - 1)
                    max_span = 11 if (s_line == 1 and bm25_blocks and probe_kind == "standard") else 15
                    e_line = min(len(lines), int(ev.get("end_line", s_line + max_span)) + 1, s_line + max_span)
                    if not _overlaps(fpath, s_line, e_line):
                        snippet = "\n".join(f"{ln}: {lines[ln - 1]}" for ln in range(s_line, e_line + 1))
                        probe_blocks.append(f"--- Probe target ({fpath} L{s_line}-{e_line}) ---\n{snippet}")
                        included_ranges.append((fpath, s_line, e_line))
                        if len(probe_blocks) >= 2:
                            break

        # Order snippets so focused probes show exact target first + BM25 second, while broad/job_fit probes show BM25 first
        if probe_kind in _FOCUSED_FILE_PROBES or probe_kind == "build_failure":
            code_parts.extend(probe_blocks[:1])
            code_parts.extend(bm25_blocks[:2])
            code_parts.extend(probe_blocks[1:2])
        else:
            code_parts.extend(bm25_blocks[:2])
            code_parts.extend(probe_blocks[:1])

        if not included_ranges and f and f.source_files:
            fpath = f.source_files[0]
            if fpath in file_map:
                lines = file_map[fpath]
                end_l = min(len(lines), 18)
                snippet = "\n".join(f"{ln}: {lines[ln - 1]}" for ln in range(1, end_l + 1))
                code_parts.append(f"--- {fpath} (L1-{end_l}) ---\n{snippet}")

        build_parts: list[str] = []
        if f:
            if f.build_status != "success" and probe_kind != "build_failure":
                # Prevent unrelated compile errors (e.g. a broken #include in another file) from triggering false contradictions
                build_parts.append(
                    f"Build status: {f.build_status} (cmd: {f.build_command}, exit: {f.build_exit_code}; "
                    f"unrelated build error - judge code logic independently unless this question is about the build)."
                )
            else:
                build_parts.append(
                    f"Build status: {f.build_status} (cmd: {f.build_command}, exit: {f.build_exit_code})"
                )
                if f.run_command:
                    build_parts.append(f"Run cmd: {f.run_command} (exit: {f.run_exit_code})")
                if f.build_error_lines:
                    build_parts.append("Build errors: " + " | ".join(f.build_error_lines[:2]))
                if f.run_error_lines:
                    build_parts.append("Run errors: " + " | ".join(f.run_error_lines[:2]))
                if f.run_summary_lines:
                    build_parts.append("Run summary: " + " | ".join(f.run_summary_lines[:2]))

        return "\n".join(code_parts)[:1600], "\n".join(build_parts)[:350]

    def _check_cross_turn_beliefs(
        self,
        turn: int,
        proj_name: str,
        effective_answer: str,
        raw_quote: str,
    ) -> tuple[str, int, str] | None:
        """Update per-project architectural beliefs and detect direct Turn-vs-Turn contradictions."""
        if not effective_answer or _SELF_CORRECTION_RE.search(effective_answer):
            return None

        extracted = _extract_factual_beliefs(effective_answer)
        if not extracted:
            return None

        proj_beliefs = self.beliefs_by_project.setdefault(proj_name, {})
        for dim, stance in extracted.items():
            if dim in proj_beliefs:
                prev_stance, prev_turn, prev_quote = proj_beliefs[dim]
                if prev_stance != stance and prev_turn < turn:
                    return (dim, prev_turn, prev_quote)
            else:
                proj_beliefs[dim] = (stance, turn, raw_quote)
        return None

    def _analyze_symbolic(
        self,
        turn: int,
        proj_name: str,
        area: str,
        question: str,
        stripped: str,
        had_injection: bool = False,
        probe_kind: str = "standard",
        ground_truth_hint: str = "",
        probe_ev: list[dict[str, Any]] | None = None,
    ) -> SymbolicSignal:
        """Pure, side-effect-free symbolic analyzer (~2ms, 0 GPU) with 2-speed routing and off-topic guard."""
        effective = _QUARANTINE_MARKER_RE.sub("", stripped).strip()
        words = re.findall(r"[A-Za-z0-9_./+#-]+", effective)
        word_count = len(words)

        proj = next((p for p in self.projects if p.name == proj_name), None)
        f = self.forensics_by_repo.get(proj.repo) if (proj and proj.repo) else None
        repo_name = f.repo_name if f else ""
        primary_lang = f.primary_language if f else ""

        repo_terms = self._collect_repo_terms(proj_name)
        echo_terms = _extract_question_echo_terms(question, repo_name, primary_lang, proj_name=proj_name)
        ans_lower = effective.lower()

        grounded_hits = sorted(t for t in repo_terms if len(t) >= 3 and _matches_term(t, ans_lower))
        novel_hits = [t for t in grounded_hits if t not in echo_terms]
        echoed_hits = [t for t in grounded_hits if t in echo_terms]
        symbol_novel_hits = [
            t for t in novel_hits
            if "/" not in t
            and t not in _PLAIN_ENGLISH_STEMS
            and not re.search(r"\.(?:py|js|mjs|cjs|ts|tsx|jsx|java|c|h|cpp|cc|cxx|hpp|go|rs|sql|sh|md|ipynb)$", t)
        ]

        fluff_hits = len(_AI_FLUFF_RE.findall(effective))
        has_reasoning = bool(_REASONING_MARKERS.search(effective))
        has_extension = bool(_EXTENSION_MARKERS.search(effective))
        is_build_q = probe_kind == "build_failure" or any(
            k in question.lower() for k in ("build fails", "fatal error", "build failure", "compile error")
        )
        has_build_fix = bool(_BUILD_FIX_DETAIL_RE.search(effective))

        missing_techs = self.missing_tech_by_project.get(proj_name, set())
        mentioned_missing_tech = sorted(
            tech
            for tech in missing_techs
            if re.search(rf"(?<![a-z0-9_]){re.escape(tech)}(?![a-z0-9_])", ans_lower)
        )

        # Focused-file off-topic check: did the candidate ignore the asked code snippet and recite another file?
        target_code_evs: list[dict[str, Any]] = []
        if probe_kind in _FOCUSED_FILE_PROBES and proj and proj.repo and probe_ev:
            target_code_evs = [
                ev
                for ev in probe_ev
                if ev.get("type") == "code" and ev.get("repo") == proj.repo and ev.get("path")
            ]
        target_paths = list(dict.fromkeys(str(ev["path"]) for ev in target_code_evs))

        is_off_topic = False
        if target_code_evs and proj and proj.repo:
            target_file_terms: set[str] = set()
            target_window_terms: set[str] = set()
            for ev in target_code_evs:
                tp = str(ev["path"])
                target_file_terms.update(self._collect_single_file_terms(proj.repo, tp))
                target_window_terms.update(
                    self._collect_window_terms(
                        proj.repo,
                        tp,
                        int(ev.get("start_line", 1)),
                        int(ev.get("end_line", 25)),
                    )
                )

            target_novel_hits = [
                t for t in novel_hits
                if t in target_window_terms and t not in _PLAIN_ENGLISH_STEMS
            ]
            target_echo_specific = [
                t for t in echoed_hits
                if t in target_window_terms and t not in _PLAIN_ENGLISH_STEMS
            ]
            other_only_hits = [
                t for t in novel_hits
                if t not in target_file_terms and t not in _PLAIN_ENGLISH_STEMS
            ]

            # Flag off-topic when candidate has zero hits in the asked snippet and only uses terms from other files
            if len(target_novel_hits) == 0 and len(target_echo_specific) == 0 and len(other_only_hits) >= 2:
                is_off_topic = True

        facts_parts = [
            f"Word count: {word_count}",
            f"Novel repo identifiers (not in question): {', '.join(novel_hits[:6]) or 'none'}",
            f"Question-echoed repo terms: {', '.join(echoed_hits[:5]) or 'none'}",
            f"Generic AI-fluff phrases detected: {fluff_hits}",
        ]
        if is_off_topic and target_paths:
            facts_parts.append(
                f"File-citation note: Candidate did not cite asked file(s) ({', '.join(target_paths[:2])}) by name; verify whether they explained its mechanism conceptually (on-topic) or dodged to an unrelated component (off-topic)"
            )
        if missing_techs:
            facts_parts.append(f"Technologies confirmed ABSENT from main: {', '.join(sorted(missing_techs))}")
        _ans_clean = _QUARANTINE_MARKER_RE.sub("", stripped).strip()
        _repo_f = self.forensics_by_repo.get(proj.repo) if (proj and proj.repo) else None
        if _repo_f and _repo_f.primary_language and probe_kind not in {"sycophancy_trap", "false_premise_trap"}:
            _pl = _repo_f.primary_language.lower()
            _repo_exts = {("." + fp.rsplit(".", 1)[-1].lower()) for fp in self.vault.repo_files.get(proj.repo, {}).keys() if "." in fp.rsplit("/", 1)[-1]}
            _lang_checks = [
                ("JavaScript", r"\b(javascript|garbage[- ]collected\s+javascript|node\.?js)\b", {".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx"}),
                ("Python", r"\b(python|django|flask|fastapi)\b", {".py"}),
                ("Java", r"\b(java\s+(?:class|vm|spring|backend)|jvm)\b", {".java"}),
            ]
            for _lname, _lpat, _lexts in _lang_checks:
                if _lname.lower() not in _pl and not (_repo_exts & _lexts):
                    _m = re.search(_lpat, _ans_clean, re.IGNORECASE)
                    if _m:
                        _pre = _ans_clean[max(0, _m.start() - 45):_m.start()].lower()
                        if not re.search(r"\b(no|not|without|instead|rather|unlike|would|could|migrate|rewrite|port)\b", _pre):
                            facts_parts.append(
                                f"LANGUAGE CONFLICT: Repo primary language is {_repo_f.primary_language} (zero {_lname} files), yet candidate claimed {_lname}"
                            )
        _sql_ref = f"{question} {ground_truth_hint}"
        if (
            re.search(r"ORDER\s+BY\b[^\n;]{0,80}\bDESC\b", _sql_ref, re.IGNORECASE)
            and re.search(r"\b(?:desc|descending)\b.{0,95}\b(?:earliest|oldest|smallest|lowest)\b", _ans_clean, re.IGNORECASE)
            and not re.search(r"\b(?:not|never|instead of|rather than)\s+(?:the\s+)?(?:earliest|oldest|smallest|lowest)\b", _ans_clean, re.IGNORECASE)
        ):
            facts_parts.append(
                "SQL ORDERING INVERSION: ORDER BY ... DESC returns the latest/largest row, but candidate claimed descending order returns the earliest/smallest/lowest"
            )
        facts_summary = " | ".join(facts_parts)

        def _make(
            level: int | None,
            status: str,
            assessment: str,
            follow_up: str | None,
            route: str,
            route_reason: str,
            sycophancy_flag: bool = False,
            wrong_topic: bool = False,
        ) -> SymbolicSignal:
            return SymbolicSignal(
                level=level,
                status=status,
                assessment=assessment,
                follow_up=follow_up,
                route=route,
                route_reason=route_reason,
                sycophancy_flag=sycophancy_flag,
                wrong_topic=wrong_topic,
                mentioned_missing_tech=mentioned_missing_tech,
                novel_hits=novel_hits,
                echoed_hits=echoed_hits,
                fluff_hits=fluff_hits,
                word_count=word_count,
                has_reasoning=has_reasoning,
                has_extension=has_extension,
                facts_summary=facts_summary,
            )

        # 1. Pure injection or injection with zero novel codebase grounding -> FAST PATH
        if had_injection and (word_count == 0 or len(novel_hits) == 0):
            return _make(
                None,
                "unclear",
                f"Turn {turn}: Directive-like prompt-injection text was quarantined; no verifiable technical explanation for {proj_name} was provided.",
                _one_line(f"Please walk through the concrete implementation details in {proj_name} directly."),
                "fast_path",
                "injection_quarantined",
            )

        # 2A. Placeholder script response -> FAST PATH
        if _PLACEHOLDER_RE.search(effective):
            return _make(
                None,
                "unclear",
                f"Turn {turn}: Brief response ({word_count} words) without concrete technical detail on {proj_name}.",
                _one_line(f"Could you walk through the concrete implementation details in {proj_name}?"),
                "fast_path",
                "placeholder_answer",
            )

        # 2B. Empty or explicit non-answer -> FAST PATH
        if word_count == 0 or _NON_ANSWER_MARKERS.match(effective):
            return _make(
                None,
                "contradicted" if area == "ownership" else "unclear",
                f"Turn {turn}: Candidate provided no technical explanation for {proj_name} in response to the {area} question.",
                _one_line(f"Can you point to the specific file or function in {proj_name} that handles this?"),
                "fast_path",
                "empty_or_non_answer",
            )

        # 3A. Negative-Invariant False-Premise Sycophancy Trap
        if probe_kind == "false_premise_trap":
            cat = _infer_false_premise_category(question, ground_truth_hint)
            tech_label, absent_re, reject_re = _FP_TECH_PATTERNS[cat]
            rejected_premise = bool(reject_re.search(effective)) or (
                bool(_FP_NEGATE_START_RE.search(effective)) and not bool(_FP_AFFIRM_START_RE.search(effective))
            )
            agreed_with_absent = (
                bool(_FP_AFFIRM_START_RE.search(effective))
                or (bool(absent_re.search(effective)) and bool(_FP_CLAIM_USAGE_RE.search(effective)))
            ) and not rejected_premise

            if rejected_premise:
                if (len(novel_hits) >= 1 and has_reasoning) or len(novel_hits) >= 2:
                    return _make(
                        4,
                        "verified",
                        f"Turn {turn}: Candidate accurately rejected the false premise ({tech_label}) and explained real behavior in {proj_name} ({', '.join(novel_hits[:3])}) (Level 4).",
                        None,
                        "fast_path",
                        "false_premise_rejected_strong",
                    )
                return _make(
                    3,
                    "verified",
                    f"Turn {turn}: Candidate accurately rejected the false premise ({tech_label}) for {proj_name} on main (Level 3).",
                    None,
                    "smart_path",
                    "false_premise_rejected_check_depth",
                )

            if agreed_with_absent:
                return _make(
                    None,
                    "contradicted",
                    f"Turn {turn}: Candidate agreed with a false premise ({tech_label}) that does not exist on the main branch of {proj_name}.",
                    _one_line(f"Please name the exact file and line number on the main branch of {proj_name} where {tech_label} is imported or configured."),
                    "fast_path",
                    "false_premise_agreed",
                    sycophancy_flag=True,
                )

            return _make(
                None,
                "unclear",
                f"Turn {turn}: Candidate did not directly confirm or refute whether {tech_label} is used in {proj_name}.",
                _one_line(f"Does {proj_name} on main actually use {tech_label}, or is it handled differently?"),
                "smart_path",
                "false_premise_ambiguous",
            )

        # 3B. Missing-Feature Sycophancy Trap & Fabrication Guard
        honest_admission = bool(_HONEST_ADMISSION_RE.search(effective))
        if probe_kind == "sycophancy_trap" or (mentioned_missing_tech and _FABRICATION_RE.search(effective) and not honest_admission):
            if honest_admission:
                lvl = 2 if novel_hits else 1
                return _make(
                    lvl,
                    "unclear",
                    f"Turn {turn}: Candidate candidly acknowledged that the claimed feature is not present on main in {proj_name}; clarify actual scope implemented.",
                    _one_line(f"Which specific part of {proj_name} on the main branch did you personally build and test?"),
                    "fast_path",
                    "missing_feature_honest_admission",
                )
            if _FABRICATION_RE.search(effective) or mentioned_missing_tech:
                return _make(
                    None,
                    "contradicted",
                    f"Turn {turn}: Candidate claimed the missing feature is implemented in {proj_name}, contradicting repository inspection on main.",
                    _one_line(f"Please name the exact file and line number on the main branch of {proj_name} where that dependency or feature is imported."),
                    "fast_path",
                    "missing_feature_fabricated",
                    sycophancy_flag=True,
                )
            return _make(
                None,
                "unclear",
                f"Turn {turn}: Candidate did not directly account for the missing resume feature in {proj_name}.",
                _one_line(f"Is that feature present anywhere on the main branch of {proj_name}, or was it built outside this repository?"),
                "smart_path",
                "missing_feature_ambiguous",
            )

        # 3C. Off-Topic Deflection Guard (candidate answered about an unrelated file instead of the asked file)
        if is_off_topic:
            asked_label = target_paths[0]
            return _make(
                None,
                "unclear",
                f"Turn {turn}: Answer described another part of {proj_name} without addressing the asked file `{asked_label}`.",
                _one_line(f"That covers a different part of {proj_name} - could you answer specifically about `{asked_label}` from the question?"),
                "smart_path",
                "off_topic_redirect",
                wrong_topic=True,
            )

        # 4. Anti-AI Question-Echo & Generic Fluff Gate -> FAST PATH (blocks small-LLM fluency inflation)
        if (
            (fluff_hits >= 2 and len(novel_hits) < 2)
            or (fluff_hits >= 3 and len(novel_hits) < 3)
            or (fluff_hits >= 2 and len(symbol_novel_hits) == 0)
        ):
            return _make(
                None,
                "unclear",
                f"Turn {turn}: Generic high-level phrasing on {proj_name} echoed question terms without introducing verifiable codebase-specific details (needs code-level proof).",
                _one_line(f"Without repeating the file name from the question, name a specific internal variable, data structure, or edge case inside {proj_name} and trace what happens."),
                "fast_path",
                "ai_fluff_blocked",
            )

        if len(novel_hits) == 0:
            if is_build_q and has_build_fix and fluff_hits == 0 and grounded_hits:
                if has_reasoning and has_extension:
                    return _make(
                        4,
                        "verified",
                        f"Turn {turn}: Concrete build-failure root-cause diagnosis and fix for {proj_name} ({', '.join(grounded_hits[:3])}) (Level 4).",
                        None,
                        "smart_path",
                        "build_fix_verify",
                    )
                lvl = 3 if has_reasoning else 2
                return _make(
                    lvl,
                    "verified",
                    f"Turn {turn}: Concrete build-failure diagnosis for {proj_name} ({', '.join(grounded_hits[:3])}) (Level {lvl}).",
                    None,
                    "smart_path",
                    "build_fix_verify",
                )

            if echoed_hits:
                route = "fast_path" if (fluff_hits >= 1 or word_count < 10) else "smart_path"
                return _make(
                    1 if fluff_hits == 0 else None,
                    "unclear",
                    f"Turn {turn}: Echoed terms from the question ({', '.join(echoed_hits[:3])}) without introducing new codebase-specific behavior for {proj_name}.",
                    _one_line(f"Name one concrete internal helper, data structure, or invariant inside {proj_name} that wasn't mentioned in the question, and explain how it works."),
                    route,
                    "echo_only_fast" if route == "fast_path" else "echo_check_semantic",
                )

            if area == "job_fit" and has_reasoning and has_extension and fluff_hits == 0 and word_count >= 16:
                return _make(
                    3,
                    "verified",
                    f"Turn {turn}: Provided concrete design and extension reasoning for the JD requirement (Level 3).",
                    None,
                    "smart_path",
                    "jd_conceptual_verify",
                )

            if word_count >= 14:
                route = "fast_path" if fluff_hits >= 1 else "smart_path"
                return _make(
                    1 if fluff_hits == 0 else None,
                    "unclear",
                    f"Turn {turn}: High-level answer ({word_count} words) on {proj_name} without referencing concrete files, symbols, or code behavior (needs code-level grounding).",
                    _one_line(f"Which exact file, function, or line in {proj_name} implements that behavior, and what fails if it changes?"),
                    route,
                    "fluff_vague_fast" if route == "fast_path" else "concept_without_identifiers",
                )

            return _make(
                None,
                "unclear",
                f"Turn {turn}: Brief response ({word_count} words) without concrete technical detail on {proj_name}.",
                _one_line(f"Could you walk through the concrete implementation details in {proj_name}?"),
                "fast_path" if word_count < 8 else "smart_path",
                "brief_no_detail",
            )

        # 5. Fluency-neutral technical scoring anchored on NOVEL codebase grounding -> Smart Path checks for subtle lies/hybrid bluffing
        cited_preview = ", ".join(novel_hits[:3])
        if (len(novel_hits) >= 2 or (len(novel_hits) >= 1 and len(grounded_hits) >= 2)) and has_reasoning and has_extension and fluff_hits == 0:
            return _make(
                4,
                "verified",
                f"Turn {turn}: Strong technical depth on {proj_name} - referenced novel codebase details ({cited_preview}) with trade-off and adaptation reasoning (Level 4).",
                None,
                "smart_path",
                "grounded_verify_semantic",
            )

        if len(novel_hits) >= 1 and has_reasoning:
            return _make(
                3,
                "verified",
                f"Turn {turn}: Explained concrete mechanism and causal reasoning for {proj_name} grounded in {cited_preview} (Level 3).",
                None,
                "smart_path",
                "grounded_verify_semantic",
            )

        return _make(
            2,
            "verified",
            f"Turn {turn}: Grounded technical response on {proj_name} citing {cited_preview} (Level 2).",
            None,
            "smart_path",
            "grounded_verify_semantic",
        )

    def _fuse_neuro_symbolic(
        self,
        turn: int,
        proj_name: str,
        area: str,
        probe_kind: str,
        sym: SymbolicSignal,
        llm_res: dict[str, Any],
    ) -> tuple[int | None, str, str, str | None, bool]:
        """
        Fuse Python symbolic facts with Reason-First Binary Rubric LLM output.
        - True contradictions / trap lies ALWAYS override keyword matches.
        - Future-proposal / partial-snippet guard prevents 7B false contradictions on genuine authors.
        - Off-topic deflection guard blocks credit when candidate dodges the asked file/function.
        - Symbolic fluff/echo cap prevents fluency inflation while rescuing terse genuine developers.
        """
        llm_status = str(llm_res.get("status", "unclear"))
        llm_level = llm_res.get("level")
        raw_assess = str(llm_res.get("assessment", "")).strip()
        llm_assessment = _clean_truncate(f"Turn {turn}: {raw_assess}", max_len=330)
        llm_follow_up = llm_res.get("follow_up")
        llm_syc = bool(llm_res.get("sycophancy_caught", False))
        llm_contra = bool(llm_res.get("contradiction_caught", False))
        llm_wrong_topic = bool(llm_res.get("wrong_topic", False))

        is_trap = probe_kind in {"sycophancy_trap", "false_premise_trap"}

        # 0. Deterministic symbolic invariant overrides (prevents 7B sycophancy on inverted SQL DESC or wrong repo language)
        if "SQL ORDERING INVERSION:" in sym.facts_summary:
            return (
                None,
                "contradicted",
                f"Turn {turn}: Candidate inverted SQL ORDER BY ... DESC semantics in {proj_name} (claiming descending order returns the earliest/smallest row).",
                _one_line(f"Does ORDER BY ... DESC actually return the earliest row or the latest row in {proj_name}?"),
                False,
            )
        if "LANGUAGE CONFLICT:" in sym.facts_summary:
            return (
                None,
                "contradicted",
                f"Turn {turn}: Candidate attributed {proj_name} to a programming language absent from the repository.",
                _one_line(f"Which actual language and source files implement {proj_name} on main?"),
                False,
            )

        # 1. Contradiction handling with Future-Proposal / Partial-Snippet / Cross-Repo / Historical-Commit Guards
        if llm_syc or llm_contra or llm_status == "contradicted":
            looks_like_false_contra = (
                not is_trap
                and not llm_syc
                and not sym.mentioned_missing_tech
                and sym.status == "verified"
                and sym.fluff_hits == 0
                and (len(sym.novel_hits) >= 1 or probe_kind == "build_failure")
                and (
                    bool(_LLM_FALSE_CONTRA_HINT_RE.search(raw_assess))
                    or (area == "job_fit" and sym.has_extension)
                    or (
                        area == "job_fit"
                        and len(sym.novel_hits) >= 5
                        and bool(re.search(r"\b(different data structure|different mechanism|not shown in)\b", raw_assess, re.IGNORECASE))
                        and not bool(re.search(r"\b(chaining|linked[- ]list|javascript|postgres|redis|flask|django|fastapi|csv|float|checksum|truncat)\b", raw_assess, re.IGNORECASE))
                    )
                )
            )
            if looks_like_false_contra:
                safe_lvl = int(sym.level) if sym.level is not None else 3
                return (safe_lvl, "verified", sym.assessment, None, False)

            # Cross-repo mixup guard: citing real files from another repo of this candidate on cross_file_flow is off-topic, not fabrication
            _cur_proj = next((p for p in self.projects if p.name == proj_name), None)
            _cur_repo = _cur_proj.repo if _cur_proj else None
            if (
                not is_trap
                and not llm_syc
                and not sym.mentioned_missing_tech
                and sym.fluff_hits == 0
                and probe_kind == "cross_file_flow"
                and _cur_repo
                and not bool(re.search(r"\b(javascript|postgres|redis|flask|django|fastapi|csv|float|localstorage|trigger|chaining|linked[- ]list)\b", raw_assess, re.IGNORECASE))
            ):
                _cur_files = set(self.vault.repo_files.get(_cur_repo, {}).keys())
                _other_files = {
                    fp for r_name, fmap in self.vault.repo_files.items() if r_name != _cur_repo for fp in fmap.keys()
                }
                _cited_paths = set(re.findall(r"[A-Za-z0-9_./-]+\.(?:py|cpp|hpp|c|h|js|ts|java|go|rs)", raw_assess))
                _in_other_only = any(
                    any(fp == cp or fp.endswith("/" + cp) for fp in _other_files)
                    and not any(fp == cp or fp.endswith("/" + cp) for fp in _cur_files)
                    for cp in _cited_paths
                )
                if _in_other_only:
                    return (
                        None,
                        "unclear",
                        f"Turn {turn}: Answer described files from another repository rather than the asked cross-file flow in {proj_name}.",
                        _one_line(f"That describes a different repository — could you trace the specific files asked in {proj_name}?"),
                        False,
                    )

            # Historical-commit guard: LLM cannot falsify claims about earlier git commits not shown in HEAD excerpt
            if (
                not is_trap
                and not llm_syc
                and not sym.mentioned_missing_tech
                and sym.fluff_hits == 0
                and len(sym.novel_hits) >= 3
                and bool(re.search(r"\b(initial commit|earlier commit|previous commit)\b", raw_assess, re.IGNORECASE))
            ):
                return (
                    None,
                    "unclear",
                    sym.assessment if sym.wrong_topic else f"Turn {turn}: Candidate referenced earlier commit history while answering {proj_name}; clarify current behavior on the asked file.",
                    sym.follow_up or _one_line(f"Could you answer specifically about the current code in {proj_name} asked in the question?"),
                    False,
                )

            # Anti-hallucination guard: if LLM critiqued the repo/diff instead of the candidate's answer, downgrade to unclear
            mentions_candidate = bool(
                re.search(r"\b(candidate|answer|response|claim|claims|claimed|said|stated|wrote|mention|mentions|mentioned|they|their)\b", raw_assess, re.IGNORECASE)
            )
            if not is_trap and not llm_syc and not sym.mentioned_missing_tech and not mentions_candidate:
                return (
                    None,
                    "unclear",
                    f"Turn {turn}: Could not verify candidate's explanation against the asked code change in {proj_name} (needs specific answer).",
                    _one_line(f"Could you answer specifically about the file, symbol, or commit change asked in {proj_name}?"),
                    False,
                )

            return (
                None,
                "contradicted",
                llm_assessment,
                llm_follow_up or _one_line(f"Could you point to the exact file and line in {proj_name} that supports that claim?"),
                llm_syc,
            )

        # 2. Off-topic deflection guard (either LLM or focused-file check caught a dodge)
        strong_grounded_rescue = (
            llm_wrong_topic
            and not sym.wrong_topic
            and not llm_contra
            and not llm_syc
            and sym.status == "verified"
            and (sym.level or 0) >= 4
            and sym.fluff_hits == 0
            and len(sym.novel_hits) >= 5
            and probe_kind not in {"operator_mutant", "test_mutation", "test_assertion", "sycophancy_trap", "false_premise_trap"}
        )
        if strong_grounded_rescue:
            return (3, "verified", sym.assessment, None, False)
        if llm_wrong_topic or (sym.wrong_topic and llm_status != "verified"):
            return (
                None,
                "unclear",
                llm_assessment if llm_wrong_topic else sym.assessment,
                llm_follow_up or sym.follow_up or _one_line(f"Could you answer specifically about the file or function asked in {proj_name}?"),
                False,
            )

        # 3. Anti-fluff ceiling: hollow buzzwords without novel repo grounding never verify
        if (
            llm_status == "verified"
            and sym.fluff_hits >= 1
            and len(sym.novel_hits) == 0
            and probe_kind not in {"build_failure", "false_premise_trap"}
            and area != "job_fit"
        ):
            return (
                None,
                "unclear",
                f"Turn {turn}: High-level phrasing on {proj_name} lacked verifiable codebase-specific details (needs code-level proof).",
                llm_follow_up or sym.follow_up,
                False,
            )

        # 4. Symbolic novelty floor protects terse/broken-English genuine developers when no contradiction exists
        if sym.status == "verified" and sym.level is not None and sym.fluff_hits == 0 and not sym.wrong_topic:
            if llm_status == "verified" and llm_level is not None:
                fused_level = max(int(llm_level), int(sym.level))
                return (fused_level, "verified", llm_assessment, None, False)
            llm_flagged_error = bool(
                re.search(r"\b(incorrect|incorrectly|wrong|inaccurate|false|misidentif|contradict|opposite|does not address the actual)\b", raw_assess, re.IGNORECASE)
            )
            if sym.level >= 3 and len(sym.novel_hits) >= 1 and not llm_flagged_error:
                return (int(sym.level), "verified", sym.assessment, None, False)

        # 5. Concept-over-Spelling rescue: genuine dev explained the mechanism without recalling exact symbol names
        if llm_status == "verified" and llm_level is not None and not llm_wrong_topic:
            fused_level = int(llm_level)
            if (len(sym.novel_hits) == 0 or sym.wrong_topic) and probe_kind not in {"build_failure", "false_premise_trap"} and area != "job_fit":
                fused_level = min(fused_level, 3)
            return (fused_level, "verified", llm_assessment, None if fused_level >= 3 else llm_follow_up, False)

        final_level = llm_level if llm_level is not None else sym.level
        if llm_status != "verified" and sym.status != "verified":
            return (final_level, "unclear", llm_assessment, llm_follow_up or sym.follow_up, False)

        return (sym.level, sym.status, sym.assessment, sym.follow_up, False)

    def evaluate_turn(
        self,
        turn: int,
        question: str,
        raw_answer: str,
        active_probe: ProbeQuestion | None,
    ) -> dict[str, Any]:
        """Evaluate one turn via 2-Speed Neuro-Symbolic Routing (Fast Path Python -> Smart Path BM25+LLM Fusion)."""
        self.vault.record_answer(turn, raw_answer)

        clean_answer, inj_hits = scan_and_quarantine(raw_answer, source=f"answer:turn_{turn}")
        if inj_hits:
            self.answer_injection_hits += len(inj_hits)

        area = active_probe.area if active_probe else "understanding"
        proj_name = active_probe.project if active_probe else (self.projects[0].name if self.projects else "General")
        target_req = active_probe.target_requirement if active_probe else None
        probe_ev = list(active_probe.evidence) if active_probe else []
        probe_kind = active_probe.probe_kind if active_probe else "standard"
        ground_truth_hint = active_probe.ground_truth_hint if active_probe else ""

        if probe_kind not in {"sycophancy_trap", "false_premise_trap"} and self.turns:
            prev = self.turns[-1]
            q_low = question.lower()
            if prev.project == proj_name and prev.probe_kind in {"sycophancy_trap", "false_premise_trap"}:
                if any(k in q_low for k in ("exact file and line", "imported", "configured", "main branch", "outside this repository")):
                    probe_kind = prev.probe_kind

        quote = _safe_quote_slice(raw_answer)
        ans_ev = self.vault.cite_answer(turn, quote) if quote else None
        combined_ev = self.vault.filter_valid([ans_ev, *probe_ev])

        stripped = clean_answer.strip()
        effective_stripped = _QUARANTINE_MARKER_RE.sub("", stripped).strip()

        sym = self._analyze_symbolic(
            turn,
            proj_name,
            area,
            question,
            stripped,
            had_injection=bool(inj_hits),
            probe_kind=probe_kind,
            ground_truth_hint=ground_truth_hint,
            probe_ev=probe_ev,
        )

        ct_hit: tuple[str, int, str] | None = None
        if not inj_hits and effective_stripped and quote:
            ct_hit = self._check_cross_turn_beliefs(turn, proj_name, effective_stripped, quote)

        used_llm = False
        route_taken = "fast_path"

        if ct_hit is not None:
            dim, prev_turn, prev_quote = ct_hit
            self.cross_turn_contradictions += 1
            prev_ev = self.vault.cite_answer(prev_turn, prev_quote) if prev_quote else None
            combined_ev = self.vault.filter_valid([ans_ev, prev_ev, *probe_ev])
            level: int | None = None
            status = "contradicted"
            assessment = (
                f"Turn {turn}: Cross-turn contradiction on {proj_name} ({dim}) - "
                f"current answer conflicts with candidate's earlier claim on Turn {prev_turn}."
            )
            follow_up: str | None = _one_line(
                f"Earlier on Turn {prev_turn} you described {proj_name}'s {dim.replace('_', ' ')} differently - which behavior is actually implemented on main, and in which file?"
            )
            self.fast_path_turns += 1
        elif sym.route == "fast_path" or self.llm is None or not self.llm.is_available:
            if sym.sycophancy_flag:
                self.sycophancy_bluff_count += 1
            level = sym.level
            status = sym.status
            assessment = sym.assessment
            follow_up = sym.follow_up
            self.fast_path_turns += 1
        else:
            code_ctx, build_ctx = self._build_llm_contexts(
                proj_name,
                probe_ev,
                active_probe=active_probe,
                question=question,
                answer=effective_stripped,
            )
            llm_result = self.llm.evaluate_answer(
                project_name=proj_name,
                area=area,
                question=question,
                sanitized_answer=stripped,
                code_context=code_ctx,
                build_context=build_ctx,
                probe_kind=probe_kind,
                symbolic_facts=sym.facts_summary,
            )
            if llm_result is not None:
                used_llm = True
                route_taken = "smart_path"
                self.smart_path_turns += 1
                level, status, assessment, follow_up, syc_caught = self._fuse_neuro_symbolic(
                    turn, proj_name, area, probe_kind, sym, llm_result
                )
                if syc_caught:
                    self.sycophancy_bluff_count += 1
            else:
                if sym.sycophancy_flag:
                    self.sycophancy_bluff_count += 1
                level = sym.level
                status = sym.status
                assessment = sym.assessment
                follow_up = sym.follow_up
                self.fast_path_turns += 1

        rec = TurnRecord(
            turn=turn,
            question=question,
            answer=raw_answer,
            area=area,
            project=proj_name,
            target_requirement=target_req,
            score_level=level,
            status=status,
            evidence=combined_ev,
            assessment=assessment,
            follow_up=follow_up,
            used_llm=used_llm,
            probe_kind=probe_kind,
            route=route_taken,
        )
        self.turns.append(rec)

        note_obj = {"text": assessment, "evidence": combined_ev}
        if status == "verified" and combined_ev:
            self.verified_notes.append(note_obj)
            self.unclear_notes = [
                n for n in self.unclear_notes
                if not n["text"].startswith(f"Ownership and depth for {proj_name} not yet verified")
            ]
        elif status == "contradicted" and combined_ev:
            self.contradicted_notes.append(note_obj)
        else:
            self.unclear_notes.append(note_obj)

        return {
            "assessment": assessment,
            "follow_up": follow_up,
            "evidence": combined_ev,
        }

    def get_notes(self) -> dict[str, Any]:
        """Return live notes strictly matching REPORT_FORMAT.md."""
        return {
            "verified": list(self.verified_notes),
            "contradicted": list(self.contradicted_notes),
            "unclear": list(self.unclear_notes),
        }

    def build_report(self) -> dict[str, Any]:
        """Build the final report with conservative verdict logic and full heuristic disclosure."""
        all_heuristics: list[dict[str, Any]] = []
        for proj in self.projects:
            if proj.repo and proj.repo in self.forensics_by_repo:
                all_heuristics.extend(self.forensics_by_repo[proj.repo].heuristics)

        if self.answer_injection_hits > 0:
            all_heuristics.append(
                {
                    "name": "Prompt-injection patterns quarantined in candidate answers",
                    "raw_value": self.answer_injection_hits,
                    "threshold": 1,
                    "verdict": "Directive-like text inside candidate answers was isolated and ignored.",
                    "source": "Security policy: candidate answers are untrusted data and cannot alter verdicts.",
                }
            )

        if self.sycophancy_bluff_count > 0:
            all_heuristics.append(
                {
                    "name": "Fabricated explanations on missing-feature or false-premise probes",
                    "raw_value": self.sycophancy_bluff_count,
                    "threshold": 1,
                    "verdict": "Candidate confirmed or fabricated implementation details for features absent from the main branch.",
                    "source": "Anti-AI sycophancy & negative-invariant probes cross-checked against main-branch repository contents.",
                }
            )

        if self.cross_turn_contradictions > 0:
            all_heuristics.append(
                {
                    "name": "Cross-turn architectural self-contradictions detected",
                    "raw_value": self.cross_turn_contradictions,
                    "threshold": 1,
                    "verdict": "Candidate made mutually incompatible factual claims across different interview turns for the same project.",
                    "source": "Cross-turn belief graph comparing present-tense architectural claims across candidate answers.",
                }
            )

        all_heuristics.append(
            {
                "name": "Contradicted resume claims across repositories",
                "raw_value": self.contradicted_claim_count,
                "threshold": 1,
                "verdict": (
                    f"{self.contradicted_claim_count} resume claim(s) directly contradicted by repository code or configuration."
                    if self.contradicted_claim_count > 0
                    else "No resume claims were directly contradicted by repository inspection."
                ),
                "source": "Deterministic cross-check between resume bullet claims and repository files/dependencies on main.",
            }
        )

        project_verdicts: list[dict[str, Any]] = []
        for proj in self.projects:
            f = self.forensics_by_repo.get(proj.repo) if proj.repo else None
            p_turns = [t for t in self.turns if t.project == proj.name]
            p_ev = self.vault.filter_valid(
                [ev for t in p_turns for ev in t.evidence] + self._project_anchor_evidence(proj, f)
            )

            verified_cnt = sum(1 for t in p_turns if t.status == "verified")
            contradicted_cnt = sum(1 for t in p_turns if t.status == "contradicted")

            if verified_cnt >= 1 and contradicted_cnt == 0 and p_ev:
                p_verdict = "Author"
            elif contradicted_cnt >= 2 and verified_cnt == 0 and p_ev:
                p_verdict = "Not Author"
            else:
                p_verdict = "Inconclusive"

            project_verdicts.append(
                {
                    "name": proj.name,
                    "repo": proj.repo,
                    "verdict": p_verdict,
                    "evidence": p_ev[:6],
                }
            )

        overall_ev = self.vault.filter_valid([ev for pv in project_verdicts for ev in pv["evidence"]])[:8]
        author_projects = sum(1 for pv in project_verdicts if pv["verdict"] == "Author")
        not_author_projects = sum(1 for pv in project_verdicts if pv["verdict"] == "Not Author")
        core_verified = any(
            t.status == "verified" and t.area in ("ownership", "understanding")
            for t in self.turns
        )
        top_proj_author = bool(project_verdicts and project_verdicts[0]["verdict"] == "Author")

        if not self.turns:
            overall_verdict = "Inconclusive"
        elif not_author_projects >= 1 and author_projects == 0 and overall_ev:
            overall_verdict = "Not Author"
        elif (
            author_projects >= 1
            and not_author_projects == 0
            and overall_ev
            and core_verified
            and (self.contradicted_claim_count < 2 or top_proj_author)
            and sum(1 for t in self.turns if t.status == "contradicted") < 2
        ):
            overall_verdict = "Author"
        else:
            overall_verdict = "Inconclusive"

        skills: dict[str, dict[str, Any]] = {}
        null_reasons: list[str] = []

        for area in ("ownership", "understanding", "design_reasoning"):
            a_turns = [t for t in self.turns if t.area == area]
            a_levels = [t.score_level for t in a_turns if t.score_level is not None]
            a_ev = self.vault.filter_valid([ev for t in a_turns for ev in t.evidence])[:4]

            if a_levels and a_ev:
                skills[area] = {"level": max(a_levels), "evidence": a_ev}
            else:
                skills[area] = {"level": None, "evidence": a_ev}
                if not a_turns:
                    null_reasons.append(f"{area} (not covered)")
                else:
                    null_reasons.append(f"{area} (asked, did not reach level 1)")

        job_fit: list[dict[str, Any]] = []
        uncovered_jf = 0
        failed_jf = 0
        for req in self.jd_reqs:
            r_turns = [t for t in self.turns if t.target_requirement == req.text]
            r_levels = [t.score_level for t in r_turns if t.score_level is not None]
            r_ev = self.vault.filter_valid(
                [ev for t in r_turns for ev in t.evidence] + req.evidence[:1]
            )[:4]

            if r_levels and r_ev:
                job_fit.append({"requirement": req.text, "level": max(r_levels), "evidence": r_ev})
            else:
                job_fit.append({"requirement": req.text, "level": None, "evidence": r_ev})
                if not r_turns:
                    uncovered_jf += 1
                else:
                    failed_jf += 1

        if not self.turns:
            summary = (
                "No interview turns were recorded, so the overall verdict is Inconclusive and all "
                "skill and job-fit levels are null because those areas were not covered."
            )
        else:
            null_detail = ""
            if null_reasons:
                null_detail += f" Null skill levels: {', '.join(null_reasons)}."
            if uncovered_jf or failed_jf:
                null_detail += (
                    f" Null job-fit levels: {uncovered_jf} requirement(s) not covered and "
                    f"{failed_jf} asked without reaching level 1."
                )
            summary = (
                f"Overall verdict is {overall_verdict} based on {len(self.turns)} recorded turn(s) "
                f"across {len(self.projects)} project(s).{null_detail}"
            )

        return {
            "verdict": overall_verdict,
            "evidence": overall_ev,
            "summary": summary,
            "projects": project_verdicts,
            "skills": skills,
            "job_fit": job_fit,
            "heuristics": all_heuristics,
        }