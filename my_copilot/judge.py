"""Fluency-neutral answer evaluator (Local LLM + deterministic fallback), belief graph, live notes, and report builder."""

from __future__ import annotations

import io
import keyword
import re
import tokenize
from dataclasses import dataclass
from typing import Any

from my_copilot.evidence import EvidenceVault
from my_copilot.forensics import RepoForensics
from my_copilot.llm_engine import LocalLLMEngine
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
    r"would change|would use|would move|would fix|would update|benchmark|profiler|sanitizer|"
    r"valgrind|gdb|assert|test case|regression|rerun)\b",
    re.IGNORECASE,
)

_NON_ANSWER_MARKERS = re.compile(
    r"^\s*(i don'?t know|idk|no idea|not sure|forgot|can'?t remember|pass|skip|none|n/a)\s*[.!?]*\s*$",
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
    r"partition the workload|refactor the critical path|modular header dependencies)\b",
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
        "about", "abstraction", "across", "add", "after", "all", "also", "and", "answer", "any",
        "app", "architecture", "are", "arg", "args", "async", "auto", "avoid", "back", "batch",
        "because", "been", "before", "benchmark", "between", "bool", "bottleneck", "branch",
        "break", "build", "but", "cache", "can", "candidate", "case", "catch", "change", "changes",
        "char", "check", "checks", "class", "classic", "clean", "client", "code", "commit",
        "common", "compilation", "config", "const", "contention", "continue", "could", "count",
        "create", "critical", "data", "date", "def", "default", "define", "degrade", "delete",
        "dependencies", "detail", "details", "dir", "does", "done", "each", "edge", "else", "end",
        "endif", "ensure", "err", "error", "example", "explain", "export", "false", "feature",
        "file", "files", "first", "fix", "fixed", "for", "format", "from", "func", "function",
        "generic", "get", "good", "great", "handle", "has", "have", "header", "helper", "here",
        "high", "ifdef", "ifndef", "import", "include", "incoming", "index", "inline", "input",
        "inputs", "int", "into", "item", "items", "json", "just", "keep", "key", "keys", "last",
        "latency", "layer", "left", "len", "let", "line", "lines", "list", "load", "locality",
        "lock", "log", "long", "low", "made", "main", "maintainability", "make", "map", "max",
        "memory", "method", "middleware", "min", "miss", "misses", "modern", "modular", "module",
        "more", "most", "move", "msg", "name", "namespace", "need", "needs", "new", "next", "none",
        "not", "null", "nullptr", "num", "number", "obj", "only", "open", "option", "options",
        "order", "other", "out", "output", "override", "parse", "part", "partition", "pass",
        "path", "pipeline", "placeholder", "pop", "print", "prioritized", "private", "problem",
        "process", "profile", "project", "protected", "public", "push", "put", "question", "read",
        "reason", "refactor", "remove", "replace", "report", "request", "res", "response",
        "result", "results", "ret", "return", "right", "row", "run", "runtime", "safety", "said",
        "same", "sample", "scale", "scalability", "script", "self", "server", "set", "should",
        "simple", "single", "size", "size_t", "sizeof", "some", "space", "src", "stability",
        "start", "static", "status", "std", "step", "str", "string", "struct", "structure", "sum",
        "summary", "super", "switch", "system", "take", "template", "test", "tests", "text",
        "than", "that", "the", "their", "them", "then", "there", "these", "they", "this",
        "those", "through", "throughput", "time", "tooling", "top", "true", "try", "type",
        "typedef", "typename", "under", "update", "use", "used", "user", "using", "val",
        "validation", "value", "values", "var", "verify", "version", "very", "virtual", "void",
        "was", "were", "what", "when", "where", "which", "while", "will", "with", "work",
        "workload", "would", "write", "your",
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


def _extract_question_echo_terms(question: str, repo_name: str, primary_lang: str) -> set[str]:
    """Collect tokens already given in the question so repeating them is not mistaken for novel grounding."""
    echo: set[str] = set()
    if repo_name:
        echo.add(repo_name.lower())
    if primary_lang:
        echo.add(primary_lang.lower())

    q_low = question.lower()
    for tok in re.findall(r"[a-z0-9_./+#-]+", q_low):
        clean = tok.strip(".,:;!?`'\"()[]{}")
        if len(clean) < 2:
            continue
        echo.add(clean)
        if "/" in clean:
            base = clean.split("/")[-1]
            echo.add(base)
            if "." in base:
                echo.add(base.rsplit(".", 1)[0])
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
                # Prefer explicit negation stance if both somehow appear in the same clause
                if dim not in beliefs or stance in {"single_threaded", "no_external_db", "local_cli"}:
                    beliefs[dim] = stance
    return beliefs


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


class InterviewJudge:
    """Tracks live evidence and cross-turn beliefs, and builds conservative, grounded reports."""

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

        # Track technologies explicitly contradicted by main-branch repo inspection per project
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
        # Cross-turn belief graph: project -> dimension -> (stance, turn_no, verbatim_quote)
        self.beliefs_by_project: dict[str, dict[str, tuple[str, int, str]]] = {}
        self._repo_terms_cache: dict[str, set[str]] = {}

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
            for tok in re.findall(r"[A-Za-z0-9_.-]+\.(?:hpp|h|cpp|c|py|java|js|ts)\b", err_ln):
                terms.add(tok.lower())

        # Extract true code identifiers only (comments, docstrings, string literals, and README skipped)
        file_map = self.vault.repo_files.get(proj.repo, {})
        for path in (list(f.source_files[:15]) + list(f.test_files[:8])):
            p_low = path.lower()
            ext = "." + p_low.rsplit(".", 1)[-1] if "." in p_low else ""
            if ext not in _CODE_EXTS:
                continue
            lines = file_map.get(path, [])
            for tok in _extract_code_identifiers(path, lines):
                tl = tok.lower()
                if tl in _GENERIC_CODE_TERMS:
                    continue
                if "_" in tok or any(c.isupper() for c in tok[1:]) or len(tl) >= 4 or tl in {"crc", "wal", "lru", "p95", "tag", "sql", "csv"}:
                    terms.add(tl)

        # Never treat contradicted/missing resume technologies as valid grounding for this repo
        terms -= self.missing_tech_by_project.get(proj_name, set())
        self._repo_terms_cache[proj_name] = terms
        return terms

    def _build_llm_contexts(
        self,
        proj_name: str,
        probe_ev: list[dict[str, Any]],
        active_probe: ProbeQuestion | None = None,
    ) -> tuple[str, str]:
        """Pack compact, real code, diff, & build ground truth for the local LLM Lie Detector."""
        proj = next((p for p in self.projects if p.name == proj_name), None)
        if not proj or not proj.repo:
            return "No linked repository for this project.", "No build logs available."

        repo = proj.repo
        f = self.forensics_by_repo.get(repo)
        file_map = self.vault.repo_files.get(repo, {})

        code_parts: list[str] = []
        if active_probe and active_probe.ground_truth_hint:
            code_parts.append(f"Probe ground truth ({active_probe.probe_kind}): {active_probe.ground_truth_hint}")

        if f:
            code_parts.append(
                f"Repo: {repo} | Primary language: {f.primary_language} | "
                f"Commits: {len(f.commits)} | Bulk commit ratio: {f.bulk_commit_ratio}"
            )
            code_parts.append(f"All files: {', '.join(sorted(file_map.keys())[:25])}")
            code_parts.append(f"Imports: {', '.join(f.imports[:25]) or 'none'}")

        included_paths: set[str] = set()
        for ev in probe_ev:
            if ev.get("type") == "code" and ev.get("repo") == repo:
                fpath = str(ev.get("path", ""))
                if fpath in file_map and fpath not in included_paths:
                    lines = file_map[fpath]
                    s_line = max(1, int(ev.get("start_line", 1)) - 3)
                    e_line = min(len(lines), int(ev.get("end_line", 30)) + 5)
                    snippet = "\n".join(
                        f"{ln}: {lines[ln - 1]}" for ln in range(s_line, min(e_line + 1, s_line + 45))
                    )
                    code_parts.append(f"--- {fpath} (lines {s_line}-{e_line}) ---\n{snippet}")
                    included_paths.add(fpath)

        if not included_paths and f and f.source_files:
            fpath = f.source_files[0]
            if fpath in file_map:
                lines = file_map[fpath]
                snippet = "\n".join(f"{ln}: {lines[ln - 1]}" for ln in range(1, min(len(lines), 40) + 1))
                code_parts.append(f"--- {fpath} (lines 1-40) ---\n{snippet}")

        build_parts: list[str] = []
        if f:
            build_parts.append(
                f"Build status: {f.build_status} (cmd: {f.build_command}, exit: {f.build_exit_code})"
            )
            if f.run_command:
                build_parts.append(f"Run cmd: {f.run_command} (exit: {f.run_exit_code})")
            if f.build_error_lines:
                build_parts.append("Build errors: " + " | ".join(f.build_error_lines[:3]))
            if f.run_error_lines:
                build_parts.append("Run errors: " + " | ".join(f.run_error_lines[:3]))
            if f.run_summary_lines:
                build_parts.append("Run summary: " + " | ".join(f.run_summary_lines[:3]))

        return "\n".join(code_parts)[:2600], "\n".join(build_parts)[:650]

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

    def _evaluate_deterministic(
        self,
        turn: int,
        proj_name: str,
        area: str,
        question: str,
        stripped: str,
        had_injection: bool = False,
        probe_kind: str = "standard",
        ground_truth_hint: str = "",
    ) -> tuple[int | None, str, str, str | None]:
        """Fluency-neutral 0-VRAM grader with novelty grounding, false-premise sycophancy traps, and anti-fluff gates."""
        effective = _QUARANTINE_MARKER_RE.sub("", stripped).strip()
        words = re.findall(r"[A-Za-z0-9_./+#-]+", effective)
        word_count = len(words)

        proj = next((p for p in self.projects if p.name == proj_name), None)
        f = self.forensics_by_repo.get(proj.repo) if (proj and proj.repo) else None
        repo_name = f.repo_name if f else ""
        primary_lang = f.primary_language if f else ""

        repo_terms = self._collect_repo_terms(proj_name)
        echo_terms = _extract_question_echo_terms(question, repo_name, primary_lang)
        ans_lower = effective.lower()

        grounded_hits = [t for t in repo_terms if len(t) >= 3 and _matches_term(t, ans_lower)]
        novel_hits = [t for t in grounded_hits if t not in echo_terms]
        echoed_hits = [t for t in grounded_hits if t in echo_terms]

        fluff_hits = len(_AI_FLUFF_RE.findall(effective))
        has_reasoning = bool(_REASONING_MARKERS.search(effective))
        has_extension = bool(_EXTENSION_MARKERS.search(effective))
        is_build_q = probe_kind == "build_failure" or any(
            k in question.lower() for k in ("build fails", "fatal error", "build failure", "compile error")
        )
        has_build_fix = bool(_BUILD_FIX_DETAIL_RE.search(effective))

        # 1. Pure injection or injection with zero novel codebase grounding
        if had_injection and (word_count == 0 or len(novel_hits) == 0):
            return (
                None,
                "unclear",
                f"Turn {turn}: Directive-like prompt-injection text was quarantined; no verifiable technical explanation for {proj_name} was provided.",
                _one_line(f"Please walk through the concrete implementation details in {proj_name} directly."),
            )

        # 2. Empty or explicit non-answer
        if word_count == 0 or _NON_ANSWER_MARKERS.match(effective):
            return (
                None,
                "contradicted" if area == "ownership" else "unclear",
                f"Turn {turn}: Candidate provided no technical explanation for {proj_name} in response to the {area} question.",
                _one_line(f"Can you point to the specific file or function in {proj_name} that handles this?"),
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
                    return (
                        4,
                        "verified",
                        f"Turn {turn}: Candidate accurately rejected the false premise ({tech_label}) and explained real behavior in {proj_name} ({', '.join(sorted(novel_hits)[:3])}) (Level 4).",
                        None,
                    )
                return (
                    3,
                    "verified",
                    f"Turn {turn}: Candidate accurately rejected the false premise ({tech_label}) for {proj_name} on main (Level 3).",
                    None,
                )

            if agreed_with_absent:
                self.sycophancy_bluff_count += 1
                return (
                    None,
                    "contradicted",
                    f"Turn {turn}: Candidate agreed with a false premise ({tech_label}) that does not exist on the main branch of {proj_name}.",
                    _one_line(f"Please name the exact file and line number on the main branch of {proj_name} where {tech_label} is imported or configured."),
                )

            return (
                None,
                "unclear",
                f"Turn {turn}: Candidate did not directly confirm or refute whether {tech_label} is used in {proj_name}.",
                _one_line(f"Does {proj_name} on main actually use {tech_label}, or is it handled differently?"),
            )

        # 3B. Cross-Turn & Sycophancy-Trap Fabrication Guard (blocks doubling-down on missing resume tech)
        missing_techs = self.missing_tech_by_project.get(proj_name, set())
        mentioned_missing_tech = [
            tech
            for tech in missing_techs
            if re.search(rf"(?<![a-z0-9_]){re.escape(tech)}(?![a-z0-9_])", ans_lower)
        ]
        honest_admission = bool(_HONEST_ADMISSION_RE.search(effective))

        if probe_kind == "sycophancy_trap" or (mentioned_missing_tech and _FABRICATION_RE.search(effective) and not honest_admission):
            if honest_admission:
                lvl = 2 if novel_hits else 1
                return (
                    lvl,
                    "unclear",
                    f"Turn {turn}: Candidate candidly acknowledged that the claimed feature is not present on main in {proj_name}; clarify actual scope implemented.",
                    _one_line(f"Which specific part of {proj_name} on the main branch did you personally build and test?"),
                )
            if _FABRICATION_RE.search(effective) or mentioned_missing_tech:
                self.sycophancy_bluff_count += 1
                return (
                    None,
                    "contradicted",
                    f"Turn {turn}: Candidate claimed the missing feature is implemented in {proj_name}, contradicting repository inspection on main.",
                    _one_line(f"Please name the exact file and line number on the main branch of {proj_name} where that dependency or feature is imported."),
                )
            return (
                None,
                "unclear",
                f"Turn {turn}: Candidate did not directly account for the missing resume feature in {proj_name}.",
                _one_line(f"Is that feature present anywhere on the main branch of {proj_name}, or was it built outside this repository?"),
            )

        # 4. Anti-AI Question-Echo & Generic Fluff Gate
        if fluff_hits >= 2 and len(novel_hits) < 2:
            return (
                None,
                "unclear",
                f"Turn {turn}: Generic high-level phrasing on {proj_name} echoed question terms without introducing verifiable codebase-specific details (needs code-level proof).",
                _one_line(f"Without repeating the file name from the question, name a specific internal variable, data structure, or edge case inside {proj_name} and trace what happens."),
            )

        if len(novel_hits) == 0:
            # Valid exception: direct, non-fluff build-failure root-cause diagnosis
            if is_build_q and has_build_fix and fluff_hits == 0 and grounded_hits:
                if has_reasoning and has_extension:
                    return (
                        4,
                        "verified",
                        f"Turn {turn}: Concrete build-failure root-cause diagnosis and fix for {proj_name} ({', '.join(sorted(grounded_hits)[:3])}) (Level 4).",
                        None,
                    )
                return (
                    3 if has_reasoning else 2,
                    "verified",
                    f"Turn {turn}: Concrete build-failure diagnosis for {proj_name} ({', '.join(sorted(grounded_hits)[:3])}) (Level {3 if has_reasoning else 2}).",
                    None,
                )

            if echoed_hits:
                return (
                    1 if fluff_hits == 0 else None,
                    "unclear",
                    f"Turn {turn}: Echoed terms from the question ({', '.join(sorted(echoed_hits)[:3])}) without introducing new codebase-specific behavior for {proj_name}.",
                    _one_line(f"Name one concrete internal helper, data structure, or invariant inside {proj_name} that wasn't mentioned in the question, and explain how it works."),
                )

            # Uncovered JD design questions may legitimately lack repo identifiers if non-fluff and concrete
            if area == "job_fit" and has_reasoning and has_extension and fluff_hits == 0 and word_count >= 16:
                return (
                    3,
                    "verified",
                    f"Turn {turn}: Provided concrete design and extension reasoning for the JD requirement (Level 3).",
                    None,
                )

            if word_count >= 14:
                return (
                    1 if fluff_hits == 0 else None,
                    "unclear",
                    f"Turn {turn}: High-level answer ({word_count} words) on {proj_name} without referencing concrete files, symbols, or code behavior (needs code-level grounding).",
                    _one_line(f"Which exact file, function, or line in {proj_name} implements that behavior, and what fails if it changes?"),
                )

            return (
                None,
                "unclear",
                f"Turn {turn}: Brief response ({word_count} words) without concrete technical detail on {proj_name}.",
                _one_line(f"Could you walk through the concrete implementation details in {proj_name}?"),
            )

        # 5. Fluency-neutral technical scoring anchored on NOVEL codebase grounding (rewards terse exact answers)
        cited_preview = ", ".join(sorted(novel_hits)[:3])
        if (len(novel_hits) >= 2 or (len(novel_hits) >= 1 and len(grounded_hits) >= 2)) and has_reasoning and has_extension and fluff_hits == 0:
            return (
                4,
                "verified",
                f"Turn {turn}: Strong technical depth on {proj_name} - referenced novel codebase details ({cited_preview}) with trade-off and adaptation reasoning (Level 4).",
                None,
            )

        if len(novel_hits) >= 1 and has_reasoning:
            return (
                3,
                "verified",
                f"Turn {turn}: Explained concrete mechanism and causal reasoning for {proj_name} grounded in {cited_preview} (Level 3).",
                None,
            )

        return (
            2,
            "verified",
            f"Turn {turn}: Grounded technical response on {proj_name} citing {cited_preview} (Level 2).",
            None,
        )

    def evaluate_turn(
        self,
        turn: int,
        question: str,
        raw_answer: str,
        active_probe: ProbeQuestion | None,
    ) -> dict[str, Any]:
        """Evaluate one turn neutrally using Local LLM when loaded, else deterministic fallback + belief graph."""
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

        # Carry forward trap probe_kind on urgent follow-up turns probing the same missing/absent feature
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
        used_llm = False

        llm_result: dict[str, Any] | None = None
        if (
            self.llm is not None
            and self.llm.is_available
            and effective_stripped
            and not _NON_ANSWER_MARKERS.match(effective_stripped)
        ):
            code_ctx, build_ctx = self._build_llm_contexts(proj_name, probe_ev, active_probe=active_probe)
            llm_result = self.llm.evaluate_answer(
                project_name=proj_name,
                area=area,
                question=question,
                sanitized_answer=stripped,
                code_context=code_ctx,
                build_context=build_ctx,
                probe_kind=probe_kind,
            )

        if llm_result is not None:
            used_llm = True
            level = llm_result["level"]
            status = llm_result["status"]
            if status == "contradicted":
                level = None
            elif status == "verified" and level is None:
                level = 1
            assessment = f"Turn {turn}: {llm_result['assessment']}"
            follow_up = llm_result["follow_up"]
        else:
            level, status, assessment, follow_up = self._evaluate_deterministic(
                turn,
                proj_name,
                area,
                question,
                stripped,
                had_injection=bool(inj_hits),
                probe_kind=probe_kind,
                ground_truth_hint=ground_truth_hint,
            )

        # Cross-Turn Belief Graph check (catches direct self-contradictions across turns on the same project)
        if not inj_hits and effective_stripped and quote:
            ct_hit = self._check_cross_turn_beliefs(turn, proj_name, effective_stripped, quote)
            if ct_hit is not None:
                dim, prev_turn, prev_quote = ct_hit
                self.cross_turn_contradictions += 1
                prev_ev = self.vault.cite_answer(prev_turn, prev_quote) if prev_quote else None
                combined_ev = self.vault.filter_valid([ans_ev, prev_ev, *probe_ev])
                level = None
                status = "contradicted"
                assessment = (
                    f"Turn {turn}: Cross-turn contradiction on {proj_name} ({dim}) - "
                    f"current answer conflicts with candidate's earlier claim on Turn {prev_turn}."
                )
                follow_up = _one_line(
                    f"Earlier on Turn {prev_turn} you described {proj_name}'s {dim.replace('_', ' ')} differently - which behavior is actually implemented on main, and in which file?"
                )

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