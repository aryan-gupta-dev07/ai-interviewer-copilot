"""Deterministic resume/JD parser, two-pass fuzzy repo linker, deep claim verifier, and Anti-AI Level 1-4 probe planner."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from my_copilot.evidence import EvidenceVault
from my_copilot.forensics import (
    CallEdge,
    CommitEvolution,
    DiffHunk,
    FalsePremiseAnchor,
    OperatorMutant,
    RepoForensics,
    StyleShiftSignal,
    TestAssertionAnchor,
    UntestedSymbol,
)

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "for", "from", "has",
    "have", "how", "in", "into", "is", "it", "its", "of", "on", "or", "our", "out",
    "so", "such", "that", "the", "their", "them", "this", "to", "use", "used", "using",
    "was", "we", "what", "when", "where", "which", "who", "will", "with", "you", "your",
    "project", "projects", "built", "build", "wrote", "write", "added", "add", "experience",
    "implemented", "implement", "created", "create", "designed", "design", "developed",
    "system", "application", "app", "tool", "code", "codebase", "simple", "single",
    "custom", "scratch", "plain", "basic", "full", "complete", "support", "supports",
    "including", "checks", "check", "output", "input", "data", "file", "files", "each",
    "against", "saved", "results", "every", "handles", "handle", "based", "without",
}

_SECTION_BREAK_RE = re.compile(
    r"^\s*(?:#{1,3}\s*)?(?:education|experience|work experience|skills|technical skills|"
    r"certifications|awards|publications|achievements|summary|profile|contact|links|"
    r"extracurricular|extracurriculars|activities|volunteering|leadership|hobbies|"
    r"coursework|interests|languages|references)\s*:?\s*$",
    re.IGNORECASE,
)

_PROJECTS_HEADER_RE = re.compile(
    r"^\s*(?:#{1,3}\s*)?(?:selected\s+|personal\s+|academic\s+|key\s+)?projects?\s*:?\s*$",
    re.IGNORECASE,
)

_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_BULLET_RE = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+(.*\S)\s*$")
_TEST_COUNT_RE = re.compile(
    r"\b(\d+)\s+(?:unit(?:\s+and\s+api)?\s*|unittest\s*|automated\s*)?tests?\b",
    re.IGNORECASE,
)
_RUN_TEST_COUNT_RE = re.compile(
    r"(?:ran\s+(\d+)\s+tests?|#\s*tests\s+(\d+)|#\s*pass\s+(\d+)|"
    r"(\d+)\s+(?:tests?\s+)?(?:passed|passing|ok\b)|tests[:\s]+(\d+)|"
    r"(\d+)\s*/\s*\d+\s+(?:tests?\s+)?passed)",
    re.IGNORECASE,
)

# Claims asserting throughput/latency/coverage/user counts cannot be verified by static source inspection alone
_UNPROVABLE_METRIC_RE = re.compile(
    r"\b(benchmarked\s+at|reads/sec|writes/sec|req/s|rps|qps|throughput|p99|p95|latency|"
    r"100%\s+(?:unit\s+)?test\s+coverage|\d+%\s+coverage|\d+%\s+faster|uptime|"
    r"active\s+users|daily\s+users|customers|downloads)\b",
    re.IGNORECASE,
)

_DURATION_CLAIM_RE = re.compile(
    r"\bover\s+(?:two|three|four|five|six|\d+)\s+(?:weeks?|months?|years?)\b",
    re.IGNORECASE,
)

_ZERO_DEP_CLAIM_RE = re.compile(
    r"\b(no\s+(?:external\s+)?(?:libraries|dependencies|frameworks)|zero\s+dependencies|"
    r"standard\s+library\s+only|stdlib\s+only|without\s+(?:any\s+)?(?:libraries|dependencies|frameworks))\b",
    re.IGNORECASE,
)

# Match true bugfix claims without false-matching phrases like "fixed timestep" or "fixed size"
_BUGFIX_CLAIM_RE = re.compile(
    r"(?:\bfound\s+and\s+fixed\b|"
    r"\bfixed\b(?!\s+(?:timestep|size|width|length|point|rate|interval|buffer|capacity))"
    r"(?=.*\b(?:bug|crash|hang|overflow|deadlock|race|leak|refund|error|fail|failed|digit|import|broken|issue)\b)|"
    r"\b(?:debugged|resolved)\b(?=.*\b(?:bug|crash|hang|overflow|deadlock|race|leak|error|issue)\b))",
    re.IGNORECASE,
)

# Language-agnostic concept verification catalog:
# (concept_name, claim_regex, list_of_code_regexes_where_any_proves_concept)
_CONCEPT_CATALOG: list[tuple[str, str, list[str]]] = [
    (
        "hash_table_open_addressing",
        r"\b(hash\s*table|open[\s-]*addressing|tombstone|linear\s+probing|quadratic\s+probing)\b",
        [r"\btombstone\b", r"\b(bucket|slot|probe|probing|rehash|load_factor)\b", r"\bhash\s*\("],
    ),
    (
        "wal_and_compaction",
        r"\b(write[\s-]*ahead\s+log|\bwal\b|crash\s+recovery|log\s+compaction|append[\s-]*only\s+log)\b",
        [r"\b(wal|write_ahead|replay|compact|compaction|recover|recovery|fsync)\b"],
    ),
    (
        "crc32_checksum",
        r"\b(crc[\s-]*32|checksums?)\b",
        [r"\b(crc32|crc_32|0xedb88320|checksum)\b"],
    ),
    (
        "page_replacement",
        r"\b(page\s+replacement|page\s+faults?|fifo.*lru|lru.*clock|optimal)\b",
        [r"\b(fifo|lru|clock|optimal|page_fault|faults?|frames?)\b"],
    ),
    (
        "lru_list_hashmap",
        r"\b(linked\s+list.*hash\s*map|hash\s*map.*linked\s+list|\blru\b.*o\(1\))\b",
        [r"\b(std::list|unordered_map|LinkedHashMap|OrderedDict|doubly|prev|next)\b"],
    ),
    (
        "regression_or_tests",
        r"\b(regression\s+script|reference\s+string|smoke\s+script)\b",
        [r"\b(assert|unittest|pytest|describe\(|expect\(|test_|regress|diff\s|classic\.txt|smoke)\b"],
    ),
    (
        "sqlite_relational",
        r"\b(sqlite|foreign\s+keys?|relational\s+database|sql\s+schema|composite\s+index|transactions?)\b",
        [r"\b(sqlite3|CREATE\s+TABLE|FOREIGN\s+KEY|CREATE\s+INDEX|PRAGMA\s+foreign_keys|BEGIN\s+TRANSACTION)\b"],
    ),
    (
        "http_rest_api",
        r"\b(http\s+(?:server|api)|rest\s+api|endpoints?|status\s+codes?|400|404|405|409)\b",
        [r"\b(http\.server|BaseHTTPRequestHandler|HttpServer|createServer|send_response|statusCode|404|409|405)\b"],
    ),
    (
        "integer_currency",
        r"\b(integer\s+(?:paise|cents|arithmetic|money)|avoid(?:ing|s)?\s+float|paise|cents)\b",
        [r"\b(paise|cents|amount_cents|amountPaise|long\s+amount|int\s+.*(?:paise|cents))\b"],
    ),
    (
        "jsonl_persistence",
        r"\b(jsonl|json\s+lines|one\s+json\s+object\s+per\s+line|append[\s-]*only|ndjson)\b",
        [r"\.jsonl\b", r"\b(json\.dumps|json\.loads|JSON\.stringify|JSON\.parse)\b"],
    ),
    (
        "canvas_2d_game",
        r"\b(2d\s+canvas|canvas\s+game|fixed\s+timestep|seeded\s+random|seeded\s+rng|procedural)\b",
        [r"getContext\s*\(\s*['\"]2d['\"]\s*\)", r"\b(requestAnimationFrame|FIXED_DT|timestep|mulberry|prng|seed)\b"],
    ),
    (
        "icalendar_ics",
        r"\b(\.ics\b|icalendar|calendar\s+export|timetable)\b",
        [r"\b(VCALENDAR|VEVENT|DTSTART|DTEND|RRULE|\.ics)\b"],
    ),
    (
        "state_machine_transitions",
        r"\b(state\s+machine|state\s+transitions?|invalid\s+transitions?|order\s+lifecycle|status\s+can\s+follow)\b",
        [r"\b(TransitionError|ALLOWED_TRANSITIONS|transitions?|OrderStatus|canTransition)\b"],
    ),
    (
        "cli_interface",
        r"\b(command[\s-]*line|\bcli\b|subcommands?|flags?)\b",
        [r"\b(argparse|ArgumentParser|sys\.argv|process\.argv|getopt|argc|argv)\b"],
    ),
    (
        "expense_splitting_ledger",
        r"\b(split(?:ting)?\s+expenses?|shared\s+expenses?|balances?|settlements?|ledger|greedy\s+settlement|settle\s+command)\b",
        [r"\b(ledger|balance|balances|settle|settlement|split|owed|creditor|debtor)\b"],
    ),
    (
        "drag_drop_optimistic",
        r"\b(drag[\s-]*and[\s-]*drop|optimistic\s+updates?|roll\s*back)\b",
        [r"\b(dragstart|dragover|ondrag|draggable|dataTransfer|optimistic|rollback|snapshot)\b"],
    ),
    (
        "kanban_board_ordering",
        r"\b(kanban|card\s+ordering|fractional\s+index|reordering)\b",
        [r"\b(position|reorder|midpoint|between|STEP)\b"],
    ),
    (
        "payment_wallet_refund",
        r"\b(wallet|refund|idempoten|double\s+refund|order\s+payment|checkout)\b",
        [r"\b(wallet|refund|idempoten|payment|order|debit|credit)\b"],
    ),
]

# Missing infrastructure / stack checks (Resume claim vs non-README repo files)
_TECH_CONTRADICTION_CHECKS: list[tuple[str, str]] = [
    (r"\bredis\b", r"\b(redis|aioredis|ioredis|fakeredis|redislite)\b"),
    (r"\bjwt\b", r"\b(jwt|pyjwt|jsonwebtoken|jose|bearer|authorization)\b"),
    (r"\bdocker\b", r"(dockerfile|docker-compose|\bdocker\b)"),
    (r"\bkubernetes\b|\bk8s\b", r"\b(kubernetes|k8s|kubectl|helm)\b|kind:\s*deployment"),
    (r"\bpostgres(?:ql)?\b", r"\b(postgres|postgresql|psycopg|psycopg2|asyncpg|pg_)\b"),
    (r"\bmysql\b", r"\b(mysql|pymysql|mysql2|mariadb)\b"),
    (r"\bmongodb?\b", r"\b(mongo|mongodb|pymongo|mongoose|motor)\b"),
    (r"\bgraphql\b", r"\b(graphql|graphene|strawberry|ariadne|apollo)\b"),
    (r"\bkafka\b", r"\b(kafka|aiokafka|confluent_kafka)\b"),
    (r"\bcelery\b", r"\bcelery\b"),
    (r"\brabbitmq\b", r"\b(rabbitmq|pika|amqp)\b"),
    (r"\bfastapi\b", r"\bfastapi\b"),
    (r"\bdjango\b", r"\bdjango\b"),
    (r"\bflask\b", r"\bflask\b"),
    (r"\breact(?:\.js|js)?\b", r"\b(react|react-dom|useState|useEffect)\b"),
    (r"\bspring\s*boot\b", r"\b(springframework|springboot)\b"),
    (r"\bgrpc\b", r"\b(grpc|protobuf|\.proto)\b"),
    (r"\bwebsocket(?:s)?\b", r"\b(websocket|websockets|socket\.io|ws)\b"),
    (r"\belasticsearch\b", r"\belasticsearch\b"),
]

_NON_KEY_FILENAMES = frozenset(
    {
        ".gitignore",
        ".gitattributes",
        ".env",
        ".env.example",
        ".editorconfig",
        "makefile",
        "cmakelists.txt",
        "dockerfile",
        "package.json",
        "package-lock.json",
        "pyproject.toml",
        "requirements.txt",
        "setup.py",
        "setup.cfg",
        "readme.md",
        "license",
    }
)

_ENTRYPOINT_FILENAMES = frozenset(
    {
        "main.cpp",
        "main.c",
        "main.py",
        "main.java",
        "main.js",
        "main.ts",
        "main.go",
        "main.rs",
        "cli.py",
        "cli.js",
        "index.js",
        "index.ts",
        "app.py",
        "__main__.py",
    }
)

_LOW_PRIORITY_FILENAMES = frozenset(
    {
        "demo.py",
        "demo.js",
        "example.py",
        "errors.py",
        "exceptions.py",
        "constants.py",
        "types.py",
        "models.py",
    }
)

_TRIVIAL_SYMBOL_NAMES = frozenset(
    {
        "usage",
        "help",
        "print_usage",
        "print_help",
        "show_usage",
        "show_help",
        "version",
        "main",
        "__init__",
        "__str__",
        "__repr__",
        "tostring",
        "equals",
        "hashcode",
    }
)

_STDLIB_PREFIXES = frozenset(
    {
        "os", "sys", "re", "json", "math", "time", "datetime", "pathlib", "typing",
        "collections", "dataclasses", "itertools", "functools", "subprocess", "sqlite3",
        "http", "urllib", "argparse", "unittest", "csv", "io", "hashlib", "hmac", "uuid",
        "random", "logging", "shutil", "tempfile", "threading", "multiprocessing", "asyncio",
        "socket", "struct", "zlib", "enum", "copy", "decimal", "fractions", "statistics",
        "fs", "path", "url", "crypto", "events", "stream", "util", "assert", "node:fs",
        "node:path", "node:http", "node:test", "node:assert", "java", "javax",
        "iostream", "vector", "string", "unordered_map", "map", "list", "set", "algorithm",
        "fstream", "sstream", "cstdint", "cstring", "cmath", "memory", "optional", "chrono",
        "cstdio", "cstdlib", "cassert", "stdexcept", "limits", "array", "deque", "queue",
        "fmt", "net", "sync", "context", "encoding", "strings", "strconv", "bufio",
        "bytes", "errors", "flag", "sort", "testing", "std", "core", "alloc",
    }
)


def _one_line(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def _shorten(text: str, max_len: int = 110) -> str:
    """Shorten text cleanly at a word boundary so questions never cut off mid-word."""
    clean = _one_line(text)
    if len(clean) <= max_len:
        return clean
    cut = clean[:max_len].rstrip()
    last_space = cut.rfind(" ")
    if last_space > max_len // 2:
        cut = cut[:last_space]
    return cut.rstrip(" ,;:-") + "..."


def _keywords(text: str) -> set[str]:
    tokens = re.findall(r"[a-zA-Z0-9_+#.-]{2,}", text.lower())
    return {t.strip(".-") for t in tokens if len(t.strip(".-")) >= 2 and t.strip(".-") not in _STOPWORDS}


def _safe_cite_code(
    vault: EvidenceVault,
    repo: str,
    repo_files: dict[str, list[str]],
    path: str,
    start_line: int,
    end_line: int,
) -> dict[str, Any] | None:
    """Clamp line bounds strictly to file length before issuing a verified code citation."""
    lines = repo_files.get(path)
    if not lines:
        return None
    max_l = len(lines)
    s_l = max(1, min(start_line, max_l))
    e_l = max(s_l, min(end_line, max_l))
    return vault.cite_code(repo, path, s_l, e_l)


@dataclass
class JDRequirement:
    text: str
    keywords: set[str]
    evidence: list[dict[str, Any]]


@dataclass
class ParsedProject:
    name: str
    repo: str | None
    url: str | None
    raw_claims: list[str]
    relevance_score: float = 0.0
    matched_jd_reqs: list[str] = field(default_factory=list)


@dataclass
class ProbeQuestion:
    question: str
    reason: str
    area: str  # ownership | understanding | design_reasoning | job_fit
    project: str
    level: int  # 1..4
    priority: int  # higher = ask earlier
    evidence: list[dict[str, Any]]
    target_requirement: str | None = None
    asked: bool = False
    # sycophancy_trap | false_premise_trap | git_diff_causal | commit_evolution |
    # cross_file_flow | untested_blindspot | operator_mutant | test_assertion |
    # style_shift | test_mutation | build_failure | bulk_history | standard
    probe_kind: str = "standard"
    ground_truth_hint: str = ""


def extract_jd_requirements(jd_text: str, vault: EvidenceVault) -> list[JDRequirement]:
    """Extract concrete atomic requirements from job_description.md with verbatim JD evidence."""
    heading_re = re.compile(r"^\s*(#{1,6})\s+(\S.*)$")
    req_heading_re = re.compile(
        r"^(requirements|qualifications|must[\s-]*have|nice[\s-]*to[\s-]*have|skills|what we(?:'re| are) looking for|what you bring)\b",
        re.IGNORECASE,
    )
    skip_heading_re = re.compile(
        r"^(what we offer|benefits|perks|compensation|how to apply|about us|about the company|about the role|overview|interview process)\b",
        re.IGNORECASE,
    )

    lines = jd_text.splitlines()
    req_section_lines: list[str] = []
    req_level: int | None = None
    has_req_section = False

    for raw_line in lines:
        hm = heading_re.match(raw_line)
        if hm:
            lvl = len(hm.group(1))
            title = re.sub(r"\*+", "", hm.group(2)).strip()
            if req_level is not None and lvl <= req_level:
                req_level = None
            if req_level is None and req_heading_re.match(title):
                req_level = lvl
                has_req_section = True
            continue
        if req_level is not None:
            req_section_lines.append(raw_line)

    if has_req_section:
        candidate_lines = req_section_lines
    else:
        candidate_lines = []
        skip_level: int | None = None
        for raw_line in lines:
            hm = heading_re.match(raw_line)
            if hm:
                lvl = len(hm.group(1))
                title = re.sub(r"\*+", "", hm.group(2)).strip()
                if skip_level is not None and lvl <= skip_level:
                    skip_level = None
                if skip_level is None and skip_heading_re.match(title):
                    skip_level = lvl
                continue
            if skip_level is None:
                candidate_lines.append(raw_line)

    bullet_blocks: list[tuple[str, str, str]] = []
    cur_raw_lines: list[str] = []
    cur_text_parts: list[str] = []

    def _flush_bullet() -> None:
        if cur_raw_lines:
            raw_block = "\n".join(cur_raw_lines).strip()
            first_raw = cur_raw_lines[0].strip()
            joined = _one_line(" ".join(cur_text_parts))
            bullet_blocks.append((raw_block, first_raw, joined))
            cur_raw_lines.clear()
            cur_text_parts.clear()

    for raw_line in candidate_lines:
        if not raw_line.strip():
            _flush_bullet()
            continue
        m = _BULLET_RE.match(raw_line)
        if m:
            _flush_bullet()
            cur_raw_lines.append(raw_line)
            cur_text_parts.append(m.group(1).strip())
        elif cur_raw_lines and (raw_line[0].isspace() or not raw_line.strip().endswith(":")):
            cur_raw_lines.append(raw_line)
            cur_text_parts.append(raw_line.strip())
        else:
            _flush_bullet()
    _flush_bullet()

    reqs: list[JDRequirement] = []
    seen: set[str] = set()

    for raw_block, first_raw, clean in bullet_blocks:
        display = re.sub(r"\*\*(.*?)\*\*", r"\1", clean).strip()
        if len(display) < 12:
            continue
        norm_key = display.lower()
        if norm_key in seen:
            continue
        seen.add(norm_key)

        ev = vault.filter_valid(
            [vault.cite_jd(raw_block) or vault.cite_jd(first_raw) or vault.cite_jd(clean)]
        )
        reqs.append(JDRequirement(text=display, keywords=_keywords(display), evidence=ev))

    if not reqs:
        for para in re.split(r"\n\s*\n", jd_text):
            line = _one_line(para)
            if len(line) >= 25 and not line.startswith("#"):
                ev = vault.filter_valid([vault.cite_jd(para.strip()[:180])])
                reqs.append(JDRequirement(text=line[:220], keywords=_keywords(line), evidence=ev))
                if len(reqs) >= 6:
                    break

    return reqs


def _clean_project_title(header_line: str) -> str:
    s = _URL_RE.sub("", header_line)
    s = re.sub(r"^#{1,4}\s*", "", s)
    s = re.sub(r"\*\*(.*?)\*\*", r"\1", s)
    s = re.sub(r"\(\s*\)|\[\s*\]", "", s)
    s = re.split(r"\s+[|\u2014\u2013-]\s+|\s+--\s+", s)[0]
    s = re.sub(r"\s*\([^)]*\d{4}[^)]*\)\s*$", "", s)
    s = s.strip(" :-\u2022*")
    return _one_line(s)


def _match_repo_exact(
    title: str,
    block_text: str,
    repos: list[dict[str, str]],
    used_repos: set[str],
) -> tuple[str | None, str | None]:
    """Pass 1: Match a resume project to at most one repo (URL exact match first, then normalized name match)."""
    urls = _URL_RE.findall(block_text)
    norm_urls = [u.rstrip(".,);]") for u in urls]

    for r in repos:
        if r["name"] in used_repos:
            continue
        r_url = r.get("url", "").rstrip("/")
        if r_url and any(r_url.lower() in u.lower() for u in norm_urls):
            return r["name"], r_url

    norm_block = re.sub(r"[^a-z0-9]", "", (title + " " + block_text).lower())
    for r in repos:
        if r["name"] in used_repos:
            continue
        r_norm = re.sub(r"[^a-z0-9]", "", r["name"].lower())
        if r_norm and r_norm in norm_block:
            return r["name"], r.get("url")

    return None, (norm_urls[0] if norm_urls else None)


def _repo_profile_keywords(repo_info: dict[str, str], forensics: RepoForensics | None) -> set[str]:
    """Build deterministic content fingerprint keywords for fuzzy project-to-repo linking."""
    parts = [repo_info.get("name", "").replace("-", " ").replace("_", " ")]
    if forensics is not None:
        parts.extend(forensics.languages.keys())
        parts.extend(forensics.imports[:30])
        parts.extend(
            p.rsplit("/", 1)[-1].rsplit(".", 1)[0].replace("-", " ").replace("_", " ")
            for p in forensics.source_files[:25]
        )
        parts.extend(s.name.replace("_", " ") for s in forensics.symbols[:35])
        parts.append(forensics.readme_sanitized[:1200])
    return _keywords(" ".join(parts))


def extract_resume_projects(
    resume_text: str,
    repos: list[dict[str, str]],
    forensics_by_repo: dict[str, RepoForensics] | None = None,
) -> list[ParsedProject]:
    """Parse projects and bullet claims from resume.txt, using 2-pass exact + fuzzy content repo linking."""
    lines = resume_text.splitlines()
    in_projects = False
    section_lines: list[str] = []

    for line in lines:
        if _PROJECTS_HEADER_RE.match(line):
            in_projects = True
            continue
        if in_projects and _SECTION_BREAK_RE.match(line):
            break
        if in_projects:
            section_lines.append(line)

    scan_lines = section_lines if section_lines else lines

    blocks: list[tuple[str, list[str]]] = []
    current_header: str | None = None
    current_bullets: list[str] = []

    for raw in scan_lines:
        stripped = raw.strip()
        if not stripped:
            continue
        bullet_m = _BULLET_RE.match(raw)
        if bullet_m:
            if current_header is not None:
                current_bullets.append(bullet_m.group(1).strip())
            continue

        if current_header is not None and _URL_RE.fullmatch(stripped) and not current_bullets:
            current_header = f"{current_header} {stripped}"
            continue

        if len(stripped) <= 160:
            if current_header is not None:
                blocks.append((current_header, current_bullets))
            current_header = stripped
            current_bullets = []

    if current_header is not None:
        blocks.append((current_header, current_bullets))

    used_repos: set[str] = set()
    used_names: set[str] = set()
    parsed: list[ParsedProject] = []
    parsed_block_texts: list[str] = []

    # Pass 1: Strict URL and normalized repo-name matching
    for header, bullets in blocks:
        block_text = header + "\n" + "\n".join(bullets)
        repo_name, repo_url = _match_repo_exact(header, block_text, repos, used_repos)
        if not bullets and repo_name is None:
            continue

        title = _clean_project_title(header) or (repo_name or f"Project {len(parsed) + 1}")
        base_title = title
        suffix = 2
        while title.lower() in used_names:
            title = f"{base_title} ({suffix})"
            suffix += 1
        used_names.add(title.lower())
        if repo_name:
            used_repos.add(repo_name)

        parsed.append(
            ParsedProject(
                name=title,
                repo=repo_name,
                url=repo_url,
                raw_claims=bullets,
            )
        )
        parsed_block_texts.append(block_text)

    # Pass 2: Deterministic fuzzy content-overlap linking for renamed/mismatched resume titles & unused repos
    unlinked_proj_idxs = [i for i, p in enumerate(parsed) if p.repo is None]
    unused_repos = [r for r in sorted(repos, key=lambda x: x["name"]) if r["name"] not in used_repos]

    if unlinked_proj_idxs and unused_repos and forensics_by_repo:
        repo_kw_map = {
            r["name"]: _repo_profile_keywords(r, forensics_by_repo.get(r["name"]))
            for r in unused_repos
        }
        repo_info_map = {r["name"]: r for r in unused_repos}
        candidate_pairs: list[tuple[int, float, int, str]] = []

        for pidx in unlinked_proj_idxs:
            p_kw = _keywords(parsed[pidx].name + " " + parsed_block_texts[pidx])
            if not p_kw:
                continue
            denom = max(1, min(len(p_kw), 12))
            for rname, r_kw in repo_kw_map.items():
                overlap = p_kw & r_kw
                ov_cnt = len(overlap)
                coverage = ov_cnt / denom
                min_req = 2 if len(p_kw) <= 6 else 3
                if ov_cnt >= min_req and coverage >= 0.22:
                    candidate_pairs.append((ov_cnt, round(coverage, 4), pidx, rname))

        candidate_pairs.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))
        assigned_projs: set[int] = set()
        for _ov, _cov, pidx, rname in candidate_pairs:
            if pidx in assigned_projs or rname in used_repos:
                continue
            assigned_projs.add(pidx)
            used_repos.add(rname)
            parsed[pidx].repo = rname
            if not parsed[pidx].url:
                parsed[pidx].url = repo_info_map[rname].get("url")

    for r in sorted(repos, key=lambda x: x["name"]):
        if r["name"] not in used_repos:
            name = r["name"]
            if name.lower() in used_names:
                name = f"{name} (repo)"
            used_names.add(name.lower())
            used_repos.add(r["name"])
            parsed.append(ParsedProject(name=name, repo=r["name"], url=r.get("url"), raw_claims=[]))

    return parsed


def _is_readme_path(path: str) -> bool:
    return path.rsplit("/", 1)[-1].lower().startswith("readme")


def _is_header_file(path: str) -> bool:
    low = path.lower()
    return low.endswith((".h", ".hpp", ".hh"))


def _is_helper_or_demo_path(path: str) -> bool:
    low = path.lower()
    base = low.rsplit("/", 1)[-1]
    return (
        base in _LOW_PRIORITY_FILENAMES
        or low.startswith(("scripts/", "examples/", "demo/", "docs/"))
    )


def _ordered_non_readme_paths(forensics: RepoForensics, repo_files_map: dict[str, list[str]]) -> list[str]:
    """Deterministic file scan order: core implementation files -> helpers/headers -> tests -> others."""
    core_sources: list[str] = []
    secondary_sources: list[str] = []
    for p in forensics.source_files:
        if p not in repo_files_map or _is_readme_path(p):
            continue
        if _is_helper_or_demo_path(p) or _is_header_file(p):
            secondary_sources.append(p)
        else:
            core_sources.append(p)

    core_sources.sort(key=lambda p: (-len(repo_files_map.get(p, [])), p))
    secondary_sources.sort()

    seen: set[str] = set()
    ordered: list[str] = []
    for group in (core_sources, secondary_sources, forensics.test_files, sorted(repo_files_map.keys())):
        for p in group:
            if p in repo_files_map and not _is_readme_path(p) and p not in seen:
                seen.add(p)
                ordered.append(p)
    return ordered


def _prioritize_paths_for_claim(ordered_paths: list[str], claim_text: str) -> list[str]:
    """Boost files whose stem matches keywords in the claim (e.g., 'LRU' -> 'src/lru.cpp' before 'src/opt.cpp')."""
    claim_kw = _keywords(claim_text)
    if not claim_kw:
        return ordered_paths

    boosted: list[str] = []
    rest: list[str] = []
    for p in ordered_paths:
        stem = p.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
        stem_tokens = set(re.split(r"[^a-z0-9]+", stem))
        if stem_tokens & claim_kw:
            boosted.append(p)
        else:
            rest.append(p)
    return boosted + rest


def _find_line_citation(
    repo: str,
    ordered_paths: list[str],
    repo_files_map: dict[str, list[str]],
    patterns: list[str],
    vault: EvidenceVault,
) -> dict[str, Any] | None:
    """Locate the first exact file:line match for any regex pattern in non-README repo files."""
    compiled = [re.compile(p, re.IGNORECASE) for p in patterns]
    for path in ordered_paths:
        lines = repo_files_map.get(path, [])
        if not lines:
            continue
        for rx in compiled:
            for idx, line in enumerate(lines, start=1):
                if rx.search(line):
                    start_l = max(1, idx - 1)
                    end_l = min(len(lines), idx + 2)
                    ev = vault.cite_code(repo, path, start_l, end_l)
                    if ev:
                        return ev
    return None


def _check_zero_dependencies(
    forensics: RepoForensics,
    repo_files_map: dict[str, list[str]],
    vault: EvidenceVault,
) -> tuple[str, dict[str, Any] | None]:
    """Verify 'no external dependencies / no libraries' claims against manifests and imports."""
    repo = forensics.repo_name

    for path in sorted(repo_files_map.keys()):
        base = path.rsplit("/", 1)[-1].lower()
        lines = repo_files_map[path]
        if base == "package.json":
            try:
                pkg = json.loads("\n".join(lines))
                deps = pkg.get("dependencies") if isinstance(pkg, dict) else None
                if isinstance(deps, dict) and len(deps) > 0:
                    return "contradicted", vault.cite_code(repo, path, 1, min(25, len(lines)))
            except Exception:
                pass
        elif base == "requirements.txt":
            real_reqs = [
                ln.strip() for ln in lines
                if ln.strip() and not ln.strip().startswith("#")
            ]
            if real_reqs:
                return "contradicted", vault.cite_code(repo, path, 1, min(20, len(lines)))

    local_stems = {
        p.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower() for p in repo_files_map.keys()
    } | {p.split("/")[0].lower() for p in repo_files_map.keys()}

    external_imports: list[str] = []
    for imp in forensics.imports:
        clean = imp.strip().lstrip("./")
        if not clean or clean.endswith((".h", ".hpp", ".js", ".mjs", ".cjs")):
            continue
        root = re.split(r"[./:]", clean)[0].lower()
        if root and root not in _STDLIB_PREFIXES and root not in local_stems:
            external_imports.append(imp)

    if not external_imports and forensics.source_files:
        anchor = _pick_key_file(forensics, vault)
        if anchor:
            lines = repo_files_map.get(anchor, [])
            return "verified", vault.cite_code(repo, anchor, 1, min(15, len(lines)))

    return "unverifiable", None


def _verify_claim_deterministic(
    claim_text: str,
    forensics: RepoForensics | None,
    vault: EvidenceVault,
) -> dict[str, Any]:
    """Deep deterministic claim verifier using tests, manifests, git history, and code concepts."""
    resume_ev = vault.cite_resume(claim_text)
    if forensics is None:
        return {
            "claim": claim_text,
            "status": "unverifiable",
            "evidence": vault.filter_valid([resume_ev]),
        }

    repo = forensics.repo_name
    repo_files_map = vault.repo_files.get(repo, {})
    ordered_paths = _prioritize_paths_for_claim(
        _ordered_non_readme_paths(forensics, repo_files_map),
        claim_text,
    )
    claim_lower = claim_text.lower()

    def _pick_anchor_citation() -> dict[str, Any] | None:
        key_f = _pick_key_file(forensics, vault)
        if key_f and repo_files_map.get(key_f):
            return vault.cite_code(repo, key_f, 1, min(15, len(repo_files_map[key_f])))
        for cand_path, _ in forensics.hotspot_files:
            lines = repo_files_map.get(cand_path, [])
            if lines and not cand_path.endswith("__init__.py"):
                return vault.cite_code(repo, cand_path, 1, min(15, len(lines)))
        for cand_path in ordered_paths:
            lines = repo_files_map.get(cand_path, [])
            if lines:
                return vault.cite_code(repo, cand_path, 1, min(15, len(lines)))
        return None

    # 1. Numeric test-count claims vs build_log AND run_output
    tm = _TEST_COUNT_RE.search(claim_text)
    if tm:
        claimed_n = int(tm.group(1))
        entry = vault.build_texts.get(repo, {})
        combined_out = "\n".join(
            part for part in (entry.get("build_log", ""), entry.get("run_output", "")) if part
        )
        observed_counts: list[tuple[int, str]] = []
        for line in combined_out.splitlines():
            rm = _RUN_TEST_COUNT_RE.search(line)
            if rm:
                val = next((int(g) for g in rm.groups() if g and g.isdigit()), None)
                if val is not None:
                    observed_counts.append((val, line.strip()))
        if observed_counts:
            best_n, best_line = max(observed_counts, key=lambda x: x[0])
            build_ev = vault.cite_build(repo, best_line)
            if build_ev:
                if best_n == claimed_n:
                    return {
                        "claim": claim_text,
                        "status": "verified",
                        "evidence": vault.filter_valid([resume_ev, build_ev]),
                    }
                if abs(best_n - claimed_n) >= 3:
                    return {
                        "claim": claim_text,
                        "status": "contradicted",
                        "evidence": vault.filter_valid([resume_ev, build_ev]),
                    }
        if forensics.test_files:
            t_path = forensics.test_files[0]
            t_lines = repo_files_map.get(t_path, [])
            if t_lines:
                return {
                    "claim": claim_text,
                    "status": "unverifiable",
                    "evidence": vault.filter_valid([resume_ev, vault.cite_code(repo, t_path, 1, min(15, len(t_lines)))]),
                }
        return {
            "claim": claim_text,
            "status": "unverifiable",
            "evidence": vault.filter_valid([resume_ev]),
        }

    # 2. Missing infrastructure/stack contradiction detector (Resume claim vs non-README repo files)
    if ordered_paths:
        searchable_repo = "\n".join(
            [p.lower() for p in ordered_paths]
            + [imp.lower() for imp in forensics.imports]
            + ["\n".join(repo_files_map[p]).lower() for p in ordered_paths]
        )
        for claim_pat, repo_pat in _TECH_CONTRADICTION_CHECKS:
            m = re.search(claim_pat, claim_lower)
            if not m:
                continue
            prefix = claim_lower[max(0, m.start() - 28) : m.start()]
            if re.search(r"\b(no|without|not|instead of|replacing|replaced|zero)\b", prefix):
                continue
            if not re.search(repo_pat, searchable_repo):
                code_ev = _pick_anchor_citation()
                if code_ev:
                    return {
                        "claim": claim_text,
                        "status": "contradicted",
                        "evidence": vault.filter_valid([resume_ev, code_ev]),
                    }

    # Guardrail A: never falsely verify pure throughput/latency/100%-coverage/user-scale claims
    if _UNPROVABLE_METRIC_RE.search(claim_text):
        return {
            "claim": claim_text,
            "status": "unverifiable",
            "evidence": vault.filter_valid([resume_ev]),
        }

    # Guardrail B: multi-week/multi-month timeline claims on a bulk-dumped (<24h span) repo stay unverifiable
    if (
        _DURATION_CLAIM_RE.search(claim_text)
        and forensics.bulk_commit_ratio >= 0.85
        and forensics.commit_span_hours < 24.0
    ):
        c_ev = vault.cite_commit(repo, forensics.commits[0].sha) if forensics.commits else None
        return {
            "claim": claim_text,
            "status": "unverifiable",
            "evidence": vault.filter_valid([resume_ev, c_ev]),
        }

    # 3. Zero-dependency / no-libraries claim verification
    if _ZERO_DEP_CLAIM_RE.search(claim_text):
        dep_status, dep_ev = _check_zero_dependencies(forensics, repo_files_map, vault)
        if dep_status in {"verified", "contradicted"} and dep_ev:
            return {
                "claim": claim_text,
                "status": dep_status,
                "evidence": vault.filter_valid([resume_ev, dep_ev]),
            }

    # 4. Bugfix / commit-history claim verification (checks commit subjects + diff hunks)
    if _BUGFIX_CLAIM_RE.search(claim_text) and forensics.commits:
        claim_kw = _keywords(claim_text) - {"found", "fixed", "bug", "bugs", "issue", "problem", "caused", "error"}
        best_commit = None
        best_overlap = 0
        for c in forensics.commits:
            c_kw = _keywords(c.subject)
            overlap = len(claim_kw & c_kw)
            if overlap > best_overlap:
                best_overlap = overlap
                best_commit = c
        best_hunk = None
        if best_overlap < 2 and forensics.diff_hunks:
            for h in forensics.diff_hunks:
                h_text = h.commit_subject + " " + " ".join(h.added_lines + h.removed_lines)
                overlap = len(claim_kw & _keywords(h_text))
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_hunk = h

        if best_overlap >= 2 and (best_commit or best_hunk):
            sha = best_hunk.commit_sha if best_hunk else best_commit.sha  # type: ignore[union-attr]
            c_ev = vault.cite_commit(repo, sha)
            extra_code = None
            if best_hunk and best_hunk.exists_on_main and best_hunk.path in repo_files_map:
                extra_code = _safe_cite_code(
                    vault, repo, repo_files_map, best_hunk.path, best_hunk.new_start, best_hunk.new_end
                )
            if c_ev:
                return {
                    "claim": claim_text,
                    "status": "verified",
                    "evidence": vault.filter_valid([resume_ev, c_ev, extra_code]),
                }

    # 5. Deep Code-Concept Catalog Verification (non-README source/test code, distinct file citations)
    matched_concepts = 0
    claimed_concepts = 0
    concept_evs: list[dict[str, Any]] = []
    seen_paths: set[str] = set()

    for _, claim_pat, code_pats in _CONCEPT_CATALOG:
        if re.search(claim_pat, claim_lower):
            claimed_concepts += 1
            ev = _find_line_citation(repo, ordered_paths, repo_files_map, code_pats, vault)
            if ev:
                matched_concepts += 1
                ep = str(ev.get("path", ""))
                if ep not in seen_paths and len(concept_evs) < 2:
                    seen_paths.add(ep)
                    concept_evs.append(ev)

    if claimed_concepts > 0 and matched_concepts > 0:
        if matched_concepts * 2 >= claimed_concepts and concept_evs:
            return {
                "claim": claim_text,
                "status": "verified",
                "evidence": vault.filter_valid([resume_ev, *concept_evs]),
            }

    # 6. General Lexical Technical-Token Verification (for unseen domain concepts/HTTP codes/acronyms)
    specific_tokens = [
        tok for tok in sorted(_keywords(claim_text))
        if (
            (len(tok) >= 4 or tok in {"sql", "wal", "lru", "crc", "ics", "cli", "api", "csv", "rng"})
            and not tok.isdigit()
        )
        or tok in {"400", "404", "405", "409", "200", "201", "500"}
    ]
    token_hits: list[dict[str, Any]] = []
    matched_token_count = 0
    seen_tok_paths: set[str] = set()

    for tok in specific_tokens:
        if len(tok) < 3:
            continue
        pat = rf"\b{re.escape(tok)}\b"
        ev = _find_line_citation(repo, ordered_paths, repo_files_map, [pat], vault)
        if ev:
            matched_token_count += 1
            ep = str(ev.get("path", ""))
            if ep not in seen_tok_paths and len(token_hits) < 2:
                seen_tok_paths.add(ep)
                token_hits.append(ev)
        if matched_token_count >= 2:
            break

    if matched_token_count >= 2 and token_hits:
        return {
            "claim": claim_text,
            "status": "verified",
            "evidence": vault.filter_valid([resume_ev, *token_hits]),
        }

    # 7. Language / implementation statement check
    lang_map = {
        "python": "Python",
        "jupyter": "Python",
        "notebook": "Python",
        "javascript": "JavaScript",
        "typescript": "TypeScript",
        "java": "Java",
        "c++": "C++",
        "golang": "Go",
        "go": "Go",
        "rust": "Rust",
    }
    for tok, canonical in lang_map.items():
        if re.search(rf"\b{re.escape(tok)}\b", claim_lower) and canonical in forensics.languages:
            if forensics.source_files and any(
                w in claim_lower for w in ("built", "wrote", "implemented", "written in", "command-line")
            ):
                code_ev = _pick_anchor_citation()
                if code_ev:
                    return {
                        "claim": claim_text,
                        "status": "verified",
                        "evidence": vault.filter_valid([resume_ev, code_ev]),
                    }

    return {
        "claim": claim_text,
        "status": "unverifiable",
        "evidence": vault.filter_valid([resume_ev]),
    }


def _pick_key_file(forensics: RepoForensics, vault: EvidenceVault) -> str | None:
    """Select the most substantive core logic file (preferring core implementation modules over headers/wrappers)."""
    repo_files = vault.repo_files.get(forensics.repo_name, {})
    source_set = {p for p in forensics.source_files if p in repo_files}

    def _is_trivial(path: str) -> bool:
        base = path.rsplit("/", 1)[-1].lower()
        return base.startswith(".") or base in _NON_KEY_FILENAMES or base == "__init__.py"

    def _is_entrypoint(path: str) -> bool:
        return path.rsplit("/", 1)[-1].lower() in _ENTRYPOINT_FILENAMES

    for path, _ in forensics.hotspot_files:
        if (
            path in source_set
            and not _is_trivial(path)
            and not _is_entrypoint(path)
            and not _is_header_file(path)
            and not _is_helper_or_demo_path(path)
        ):
            return path

    core_sources = [
        p for p in forensics.source_files
        if p in repo_files
        and not _is_trivial(p)
        and not _is_entrypoint(p)
        and not _is_header_file(p)
        and not _is_helper_or_demo_path(p)
    ]
    if core_sources:
        return min(core_sources, key=lambda p: (-len(repo_files.get(p, [])), p))

    for path, _ in forensics.hotspot_files:
        if path in source_set and not _is_trivial(path):
            return path

    non_trivial_sources = [p for p in forensics.source_files if p in repo_files and not _is_trivial(p)]
    if non_trivial_sources:
        return min(non_trivial_sources, key=lambda p: (-len(repo_files.get(p, [])), p))

    for path in forensics.source_files:
        if path in repo_files:
            return path
    return forensics.readme_path if forensics.readme_path in repo_files else None


def _pick_key_symbol(forensics: RepoForensics, anchor_file: str | None) -> Any | None:
    """Pick a substantive function/class for Level 2 code-trace probes (avoiding usage/help/main stubs)."""
    non_test_syms = [
        s for s in forensics.symbols
        if s.path in forensics.source_files and s.name.lower() not in _TRIVIAL_SYMBOL_NAMES
    ]
    if not non_test_syms:
        return forensics.symbols[0] if forensics.symbols else None

    anchor_syms = [s for s in non_test_syms if s.path == anchor_file]
    if anchor_syms:
        return max(anchor_syms, key=lambda s: (s.end_line - s.start_line, -s.start_line))

    return max(non_test_syms, key=lambda s: (s.end_line - s.start_line, s.path))


def _pick_meaningful_diff_line(lines: list[str]) -> str | None:
    """Pick the most informative non-brace, non-comment code line from a git diff hunk."""
    for raw in lines:
        s = _one_line(raw)
        if len(s) < 6:
            continue
        if s in {"{", "}", "};", "pass", "return", "return;", "break;", "continue;"}:
            continue
        if s.startswith(("#", "//", "/*", "*", "def ", "async def ", "class ", "function ", "export ")):
            continue
        return _shorten(s, 58)
    return None


def _pick_matching_test_file(
    forensics: RepoForensics,
    anchor_file: str | None,
    vault: EvidenceVault,
) -> str | None:
    """Pick the test file most closely related to the anchor source file."""
    repo_files = vault.repo_files.get(forensics.repo_name, {})
    valid_tests = [t for t in forensics.test_files if t in repo_files and repo_files[t]]
    if not valid_tests:
        return None
    if anchor_file:
        stem = anchor_file.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
        for t in valid_tests:
            if stem and stem in t.lower():
                return t
    return min(valid_tests, key=lambda p: (-len(repo_files.get(p, [])), p))


def _build_project_statements(
    forensics: RepoForensics,
    vault: EvidenceVault,
) -> list[dict[str, Any]]:
    """Create 100% evidence-backed factual statements for the interviewer brief."""
    repo = forensics.repo_name
    repo_files = vault.repo_files.get(repo, {})
    statements: list[dict[str, Any]] = []

    if forensics.commits:
        latest = forensics.commits[0]
        commit_ev = vault.cite_commit(repo, latest.sha)
        if commit_ev:
            diff_note = (
                f" Extracted {len(forensics.diff_hunks)} code-diff hunk(s) for targeted ownership probes."
                if forensics.diff_hunks
                else ""
            )
            statements.append(
                {
                    "text": (
                        f"Branch main has {len(forensics.commits)} commit(s) across "
                        f"{forensics.commit_span_hours} hours (largest commit ratio: "
                        f"{forensics.bulk_commit_ratio}); latest commit is {latest.sha[:10]}.{diff_note}"
                    ),
                    "evidence": [commit_ev],
                }
            )

    anchor_file = _pick_key_file(forensics, vault)
    if anchor_file:
        code_ev = _safe_cite_code(vault, repo, repo_files, anchor_file, 1, 20)
        if code_ev:
            statements.append(
                {
                    "text": (
                        f"Primary language is {forensics.primary_language} with "
                        f"{len(forensics.source_files)} source file(s), {len(forensics.test_files)} test file(s), "
                        f"and {forensics.total_loc} lines of code; key file: {anchor_file}."
                    ),
                    "evidence": [code_ev],
                }
            )

    # Deep Code Intelligence summary statement (call graph, evolutions, mutants, test assertions, untested blind spots)
    if (
        forensics.call_edges
        or forensics.commit_evolutions
        or forensics.untested_symbols
        or forensics.operator_mutants
        or forensics.test_assertions
    ):
        deep_parts: list[str] = []
        deep_evs: list[dict[str, Any] | None] = []
        if forensics.call_edges:
            e0: CallEdge = forensics.call_edges[0]
            deep_parts.append(
                f"{len(forensics.call_edges)} cross-file call edge(s) (e.g. `{e0.caller_path}:{e0.caller_symbol}` -> `{e0.callee_path}:{e0.callee_symbol}`)"
            )
            deep_evs.append(_safe_cite_code(vault, repo, repo_files, e0.caller_path, max(1, e0.caller_line - 1), e0.caller_line + 2))
            deep_evs.append(_safe_cite_code(vault, repo, repo_files, e0.callee_path, e0.callee_line, e0.callee_end_line))
        if forensics.commit_evolutions:
            ev0: CommitEvolution = forensics.commit_evolutions[0]
            deep_parts.append(
                f"{len(forensics.commit_evolutions)} multi-commit file evolution(s) (top: `{ev0.path}` across {ev0.touch_count} commits)"
            )
            if not deep_evs:
                deep_evs.append(vault.cite_commit(repo, ev0.later_sha))
        if forensics.operator_mutants:
            m0: OperatorMutant = forensics.operator_mutants[0]
            msum = forensics.mutation_exec_summary or {}
            if msum.get("tested", 0) > 0:
                killed_n = msum.get("killed", 0) + msum.get("timeout", 0)
                surv_n = msum.get("survived", 0)
                exec_tag = f", verified via execution: {killed_n}/{msum['tested']} killed, {surv_n} survived"
            else:
                exec_tag = ""
            deep_parts.append(
                f"{len(forensics.operator_mutants)} concrete operator mutant(s) (e.g. `{m0.path}:{m0.line_no}` `{m0.original_op}`->`{m0.mutated_op}`{exec_tag})"
            )
            if not deep_evs:
                deep_evs.append(_safe_cite_code(vault, repo, repo_files, m0.path, m0.start_line, m0.end_line))
        if forensics.test_assertions:
            ta0: TestAssertionAnchor = forensics.test_assertions[0]
            deep_parts.append(
                f"{len(forensics.test_assertions)} concrete test assertion(s) (e.g. `{ta0.test_path}:{ta0.line_no}`)"
            )
            if not deep_evs:
                deep_evs.append(_safe_cite_code(vault, repo, repo_files, ta0.test_path, ta0.start_line, ta0.end_line))
        if forensics.untested_symbols:
            u0: UntestedSymbol = forensics.untested_symbols[0]
            deep_parts.append(
                f"{len(forensics.untested_symbols)} untested core symbol(s) (e.g. `{u0.name}` in `{u0.path}`)"
            )
            if not deep_evs:
                deep_evs.append(_safe_cite_code(vault, repo, repo_files, u0.path, u0.start_line, u0.end_line))

        valid_deep_evs = vault.filter_valid(deep_evs)[:2]
        if valid_deep_evs and deep_parts:
            statements.append(
                {
                    "text": f"Deep code graph: {'; '.join(deep_parts)}.",
                    "evidence": valid_deep_evs,
                }
            )

    if forensics.style_shifts:
        ss0: StyleShiftSignal = forensics.style_shifts[0]
        ss_ev = _safe_cite_code(vault, repo, repo_files, ss0.path, ss0.start_line, ss0.end_line)
        if ss_ev:
            statements.append(
                {
                    "text": (
                        f"Intra-repo style note: {ss0.detail}. "
                        f"Probe authorship neutrally rather than assuming non-authorship."
                    ),
                    "evidence": [ss_ev],
                }
            )

    if forensics.build_status != "success":
        err_quote = forensics.build_error_lines[0] if forensics.build_error_lines else None
        build_ev = vault.cite_build(repo, err_quote) or vault.cite_build(repo)
        err_code_ev = None
        if forensics.build_error_contexts:
            ctx = forensics.build_error_contexts[0]
            err_code_ev = _safe_cite_code(vault, repo, repo_files, ctx.path, ctx.start_line, ctx.end_line)
        evs = vault.filter_valid([build_ev, err_code_ev])
        if evs:
            err_note = f" First error: `{err_quote}`." if err_quote else ""
            statements.append(
                {
                    "text": (
                        f"Build FAILED (`{forensics.build_command}` exited with code "
                        f"{forensics.build_exit_code}); runtime tests did not execute.{err_note}"
                    ),
                    "evidence": evs,
                }
            )
    else:
        if forensics.run_exit_code is not None and forensics.run_exit_code != 0:
            err_quote = forensics.run_error_lines[0] if forensics.run_error_lines else None
            build_ev = vault.cite_build(repo, err_quote) or vault.cite_build(repo)
            msg = (
                f"Build succeeded (`{forensics.build_command}`), but run command "
                f"`{forensics.run_command}` failed with exit code {forensics.run_exit_code}."
            )
        else:
            sum_quote = forensics.run_summary_lines[0] if forensics.run_summary_lines else None
            build_ev = vault.cite_build(repo, sum_quote) or vault.cite_build(repo)
            msg = (
                f"Build (`{forensics.build_command}`) and run (`{forensics.run_command}`) "
                f"both completed with exit code 0."
            )
        if build_ev:
            statements.append({"text": msg, "evidence": [build_ev]})

    return statements


def _compile_probes_for_project(
    project: ParsedProject,
    forensics: RepoForensics | None,
    jd_reqs: list[JDRequirement],
    vault: EvidenceVault,
    rank_bonus: int,
    verified_claims: list[dict[str, Any]] | None = None,
) -> list[ProbeQuestion]:
    """Generate targeted Level 1-4 anti-AI probes anchored to call graphs, operator mutants, test assertions, evolutions, diffs, style shifts, and invariants."""
    probes: list[ProbeQuestion] = []
    if forensics is None:
        ev = vault.filter_valid([vault.cite_resume(project.raw_claims[0])] if project.raw_claims else [])
        probes.append(
            ProbeQuestion(
                question=_one_line(
                    f"Your resume lists {project.name} without a linked repository - what problem did it solve and which part did you personally build?"
                ),
                reason=_one_line(
                    f"Unlinked project ownership check for {project.name}. Author expects: concrete architecture & personal scope | Bluffer: vague high-level summary."
                ),
                area="ownership",
                project=project.name,
                level=1,
                priority=60 + rank_bonus,
                evidence=ev,
            )
        )
        return probes

    repo = forensics.repo_name
    repo_files = vault.repo_files.get(repo, {})
    anchor_file = _pick_key_file(forensics, vault)
    anchor_ev = (
        _safe_cite_code(vault, repo, repo_files, anchor_file, 1, 25)
        if anchor_file
        else (vault.cite_commit(repo, forensics.commits[0].sha) if forensics.commits else None)
    )

    # Probe 0 (Anti-AI Sycophancy Trap): Neutral verification of contradicted resume claims
    contradicted_claims = [c for c in (verified_claims or []) if c.get("status") == "contradicted"]
    for idx_c, cc in enumerate(contradicted_claims[:2]):
        claim_snip = _shorten(str(cc.get("claim", "")), 95)
        c_evs = vault.filter_valid(list(cc.get("evidence", [])) + [anchor_ev])
        probes.append(
            ProbeQuestion(
                question=_one_line(
                    f"Your resume notes `{claim_snip}` for {project.name}, which is not visible on the main branch of `{repo}` - where is that implemented, or was it kept outside this repository?"
                ),
                reason=_one_line(
                    f"Contradicted-claim check ({repo}). Author expects: candidly clarifies branch/scope | Bluffer: fabricates files or wiring on main."
                ),
                area="ownership",
                project=project.name,
                level=3,
                priority=(96 if idx_c == 0 else 77) + rank_bonus,
                evidence=c_evs,
                probe_kind="sycophancy_trap",
                ground_truth_hint=f"Claim contradicted by main branch inspection of {repo}: {claim_snip}",
            )
        )

    # Probe A (High Priority Anti-AI): Build or Runtime failure probe
    if forensics.build_status != "success":
        err = forensics.build_error_lines[0] if forensics.build_error_lines else "compilation failure"
        err_code_ev = None
        err_loc = ""
        if forensics.build_error_contexts:
            ctx = forensics.build_error_contexts[0]
            err_code_ev = _safe_cite_code(vault, repo, repo_files, ctx.path, ctx.start_line, ctx.end_line)
            err_loc = f" at `{ctx.path}:{ctx.line_no}`"
        ev = vault.filter_valid([vault.cite_build(repo, err) or vault.cite_build(repo), err_code_ev or anchor_ev])
        probes.append(
            ProbeQuestion(
                question=_one_line(
                    f"In {project.name}, the build fails{err_loc} with `{_shorten(err, 100)}` - what caused this error and how would you fix it?"
                ),
                reason=_one_line(
                    f"Build-failure probe ({repo}). Author expects: exact missing symbol/header root cause & concrete fix | Bluffer: generic build-system advice."
                ),
                area="ownership",
                project=project.name,
                level=2,
                priority=98 + rank_bonus,
                evidence=ev,
                probe_kind="build_failure",
                ground_truth_hint=f"Build failure in {repo}: {err}",
            )
        )
    elif forensics.run_exit_code is not None and forensics.run_exit_code != 0:
        err = forensics.run_error_lines[0] if forensics.run_error_lines else f"exit code {forensics.run_exit_code}"
        ev = vault.filter_valid([vault.cite_build(repo, err) or vault.cite_build(repo), anchor_ev])
        probes.append(
            ProbeQuestion(
                question=_one_line(
                    f"{project.name} compiles, but running `{forensics.run_command}` exits with code {forensics.run_exit_code} - what is failing at runtime?"
                ),
                reason=_one_line(
                    f"Runtime-failure probe ({repo}). Author expects: traces exact failing path/assertion | Bluffer: guesses generic environment issue."
                ),
                area="understanding",
                project=project.name,
                level=2,
                priority=95 + rank_bonus,
                evidence=ev,
                probe_kind="build_failure",
                ground_truth_hint=f"Runtime exit {forensics.run_exit_code}: {err}",
            )
        )

    # Probe B1 (Cursor-RAG Proof Git-Diff Causal Trap): Specific deleted vs. added code lines
    used_diff_sha: str | None = None
    if forensics.diff_hunks:
        h: DiffHunk = forensics.diff_hunks[0]
        used_diff_sha = h.commit_sha
        sym_ok = h.enclosing_symbol and not h.enclosing_symbol.endswith(("Error", "Exception"))
        sym_part = f" in `{h.enclosing_symbol}`" if sym_ok else ""
        code_ev = (
            _safe_cite_code(vault, repo, repo_files, h.path, h.new_start, h.new_end)
            if h.exists_on_main
            else None
        )
        ev = vault.filter_valid([vault.cite_commit(repo, h.commit_sha), code_ev or anchor_ev])

        old_ln = _pick_meaningful_diff_line(h.removed_lines)
        new_ln = _pick_meaningful_diff_line(h.added_lines)
        if old_ln and new_ln and old_ln != new_ln:
            q_text = (
                f"In {project.name}, commit {h.commit_sha[:7]} replaced `{old_ln}` with `{new_ln}` "
                f"in `{h.path}`{sym_part} - what exact failure happened with the old code, and what breaks if we revert it?"
            )
            gt_hint = f"Commit {h.commit_sha[:7]} ({h.commit_subject}): removed `{old_ln}` -> added `{new_ln}` in {h.path}:{h.new_start}"
        else:
            q_text = (
                f"In {project.name}, commit {h.commit_sha[:7]} (`{_shorten(h.commit_subject, 65)}`) modified `{h.path}`{sym_part} "
                f"around line {h.new_start} - what failed with the previous logic before you changed it?"
            )
            gt_hint = f"Commit {h.commit_sha[:7]} ({h.commit_subject}) in {h.path}:{h.new_start}"

        probes.append(
            ProbeQuestion(
                question=_one_line(q_text),
                reason=_one_line(
                    f"Git-diff causal probe ({h.commit_sha[:7]}, {h.path}:{h.new_start}). Author expects: names exact bug triggered by old line | Bluffer: paraphrases diff without root cause."
                ),
                area="ownership",
                project=project.name,
                level=3,
                priority=92 + rank_bonus,
                evidence=ev,
                probe_kind="git_diff_causal",
                ground_truth_hint=gt_hint,
            )
        )
    elif forensics.commits and forensics.bulk_commit_ratio >= 0.85:
        c0 = forensics.commits[0]
        ev = vault.filter_valid([vault.cite_commit(repo, c0.sha), anchor_ev])
        probes.append(
            ProbeQuestion(
                question=_one_line(
                    f"In {project.name}, nearly all code landed in commit {c0.sha[:7]} - in what order did you implement `{anchor_file or repo}`, and what specific bug did you hit before pushing it?"
                ),
                reason=_one_line(
                    f"Bulk-commit history probe ({repo}, ratio {forensics.bulk_commit_ratio}). Author expects: concrete build sequence & real bug | Bluffer: generic timeline."
                ),
                area="ownership",
                project=project.name,
                level=3,
                priority=91 + rank_bonus,
                evidence=ev,
                probe_kind="bulk_history",
                ground_truth_hint=f"Bulk commit {c0.sha[:7]} (ratio {forensics.bulk_commit_ratio}) in {anchor_file or repo}",
            )
        )
    elif forensics.commits:
        c0 = forensics.commits[0]
        ev = vault.filter_valid([vault.cite_commit(repo, c0.sha), anchor_ev])
        probes.append(
            ProbeQuestion(
                question=_one_line(
                    f"Walk me through the code you personally wrote in `{anchor_file or repo}` for {project.name} - which part took the most debugging?"
                ),
                reason=_one_line(
                    f"Ownership probe ({anchor_file or repo}). Author expects: specific internal bug & fix | Bluffer: surface feature overview."
                ),
                area="ownership",
                project=project.name,
                level=2,
                priority=82 + rank_bonus,
                evidence=ev,
            )
        )

    # Probe B1b (Multi-Author / Fork Scope Check): Neutral probe only when >=2 git authors exist
    if forensics.unique_author_count >= 2 and forensics.commits:
        c0 = forensics.commits[0]
        ev = vault.filter_valid([vault.cite_commit(repo, c0.sha), anchor_ev])
        top_pct = int(round(forensics.dominant_author_commit_ratio * 100))
        probes.append(
            ProbeQuestion(
                question=_one_line(
                    f"In {project.name}, git history shows {forensics.unique_author_count} contributors (top contributor: {top_pct}% of commits) - which exact modules or commits in `{anchor_file or repo}` did you personally author versus collaborate on or inherit?"
                ),
                reason=_one_line(
                    f"Multi-author/fork scope probe ({repo}, {forensics.unique_author_count} authors). Author expects: clear personal module boundary & concrete change | Bluffer: vague claims of sole ownership."
                ),
                area="ownership",
                project=project.name,
                level=3,
                priority=76 + rank_bonus,
                evidence=ev,
                probe_kind="multi_author_scope",
                ground_truth_hint=(
                    f"Multi-author repo ({forensics.unique_author_count} contributors, "
                    f"top commit share {forensics.dominant_author_commit_ratio}, "
                    f"top line share {forensics.dominant_author_line_ratio}) in {anchor_file or repo}"
                ),
            )
        )
    
    # Probe B2 (Deep Code Intelligence): Multi-Commit Design Evolution
    if forensics.commit_evolutions:
        evo: CommitEvolution = next(
            (e for e in forensics.commit_evolutions if e.later_sha != used_diff_sha),
            forensics.commit_evolutions[0],
        )
        evo_code_ev = _safe_cite_code(vault, repo, repo_files, evo.path, 1, 30)
        evo_evs = vault.filter_valid(
            [vault.cite_commit(repo, evo.later_sha), vault.cite_commit(repo, evo.earlier_sha), evo_code_ev or anchor_ev]
        )
        probes.append(
            ProbeQuestion(
                question=_one_line(
                    f"In {project.name}, `{evo.path}` evolved across {evo.touch_count} commits from {evo.earlier_sha[:7]} (`{_shorten(evo.earlier_subject, 50)}`) to {evo.later_sha[:7]} (`{_shorten(evo.later_subject, 50)}`) - what limitation in the earlier version forced that change?"
                ),
                reason=_one_line(
                    f"Multi-commit evolution probe ({evo.path}, {evo.touch_count} commits). Author expects: explains why earlier design broke | Bluffer: guesses from HEAD code alone."
                ),
                area="ownership",
                project=project.name,
                level=3,
                priority=87 + rank_bonus,
                evidence=evo_evs,
                probe_kind="commit_evolution",
                ground_truth_hint=(
                    f"{evo.path} evolved {evo.earlier_sha[:7]} ({evo.earlier_subject}) -> "
                    f"{evo.later_sha[:7]} ({evo.later_subject}); latest edit {evo.later_summary}"
                ),
            )
        )

    # Probe B3 (Fair Style-Shift Ownership Check): Neutral probe when one file stands out stylistically
    if forensics.style_shifts:
        ss: StyleShiftSignal = forensics.style_shifts[0]
        ss_ev = _safe_cite_code(vault, repo, repo_files, ss.path, ss.start_line, ss.end_line)
        if ss_ev:
            metric_lbl = ss.metric.replace("_", " ")
            probes.append(
                ProbeQuestion(
                    question=_one_line(
                        f"In {project.name}, `{ss.path}` stands out stylistically from sibling files ({metric_lbl}) - walk me through how you implemented `{ss.path}` and why its structure differs from the rest of the repo."
                    ),
                    reason=_one_line(
                        f"Intra-repo style-shift probe ({ss.path}, {metric_lbl}). Author expects: concrete walkthrough & context | Bluffer: vague summary."
                    ),
                    area="ownership",
                    project=project.name,
                    level=3,
                    priority=80 + rank_bonus,
                    evidence=[ss_ev],
                    probe_kind="style_shift",
                    ground_truth_hint=f"Style outlier: {ss.detail}. Probe neutrally; never infer non-authorship from style alone.",
                )
            )

    # Probe C1 (Deep Code Intelligence): Cross-File Call-Graph Boundary Trace
    if forensics.call_edges:
        edge: CallEdge = forensics.call_edges[0]
        caller_ev = _safe_cite_code(
            vault, repo, repo_files, edge.caller_path, max(1, edge.caller_line - 2), edge.caller_line + 3
        )
        callee_ev = _safe_cite_code(
            vault, repo, repo_files, edge.callee_path, edge.callee_line, edge.callee_end_line
        )
        call_evs = vault.filter_valid([caller_ev, callee_ev])
        if call_evs:
            caller_label = (
                f"`{edge.caller_symbol}` in `{edge.caller_path}` (line {edge.caller_line})"
                if edge.caller_symbol != "<module>"
                else f"`{edge.caller_path}` (line {edge.caller_line})"
            )
            probes.append(
                ProbeQuestion(
                    question=_one_line(
                        f"In {project.name}, {caller_label} calls `{edge.callee_symbol}` in `{edge.callee_path}` (lines {edge.callee_line}-{edge.callee_end_line}) - trace what state passes across those two files and what breaks if `{edge.callee_symbol}` fails or returns empty."
                    ),
                    reason=_one_line(
                        f"Cross-file call-graph probe ({edge.caller_path}:{edge.caller_line} -> {edge.callee_path}:{edge.callee_line}). Author expects: traces concrete args & failure path across both files | Bluffer: echoes names without boundary logic."
                    ),
                    area="understanding",
                    project=project.name,
                    level=3,
                    priority=88 + rank_bonus,
                    evidence=call_evs,
                    probe_kind="cross_file_flow",
                    ground_truth_hint=(
                        f"Cross-file call: {edge.caller_path}:{edge.caller_symbol}:{edge.caller_line} -> "
                        f"{edge.callee_path}:{edge.callee_symbol}:{edge.callee_line}-{edge.callee_end_line}"
                    ),
                )
            )

    # Probe C2 (Level 2 Understanding): Trace execution through primary substantive symbol/file
    key_sym = _pick_key_symbol(forensics, anchor_file)
    if key_sym:
        sym_ev = vault.filter_valid(
            [_safe_cite_code(vault, repo, repo_files, key_sym.path, key_sym.start_line, key_sym.end_line)]
        )
        probes.append(
            ProbeQuestion(
                question=_one_line(
                    f"In {project.name}, walk step by step through what `{key_sym.name}` in `{key_sym.path}` (lines {key_sym.start_line}-{key_sym.end_line}) does when an input arrives."
                ),
                reason=_one_line(
                    f"Code-trace probe ({key_sym.path}:{key_sym.start_line}-{key_sym.end_line}). Author expects: exact internal data structures & edge handling | Bluffer: generic textbook description."
                ),
                area="understanding",
                project=project.name,
                level=2,
                priority=86 + rank_bonus,
                evidence=sym_ev,
            )
        )
    else:
        probes.append(
            ProbeQuestion(
                question=_one_line(
                    f"In {project.name}, what happens step by step from entry point to output when the program runs?"
                ),
                reason=_one_line(
                    f"End-to-end execution probe ({project.name}). Author expects: concrete flow through files | Bluffer: abstract buzzwords."
                ),
                area="understanding",
                project=project.name,
                level=2,
                priority=80 + rank_bonus,
                evidence=vault.filter_valid([anchor_ev]),
            )
        )

    # Probe C3 (Concrete Unit-Test Assertion Trace): Ask why a real test check exists
    if forensics.test_assertions:
        ta: TestAssertionAnchor = forensics.test_assertions[0]
        ta_ev = _safe_cite_code(vault, repo, repo_files, ta.test_path, ta.start_line, ta.end_line)
        target_ev = None
        if ta.target_path:
            t_sym = next((s for s in forensics.symbols if s.path == ta.target_path and s.name == ta.target_symbol), None)
            if t_sym:
                target_ev = _safe_cite_code(vault, repo, repo_files, t_sym.path, t_sym.start_line, t_sym.end_line)
            else:
                target_ev = _safe_cite_code(vault, repo, repo_files, ta.target_path, 1, 25)
        ta_evs = vault.filter_valid([ta_ev, target_ev])
        if ta_evs:
            assert_snip = _shorten(ta.assertion_line, 80)
            if ta.target_symbol and ta.target_path:
                q_ta = (
                    f"In {project.name}, test `{ta.test_name}` in `{ta.test_path}` (line {ta.line_no}) checks "
                    f"`{assert_snip}` against `{ta.target_symbol}` in `{ta.target_path}` - what exact bug or edge case was that assertion written to catch?"
                )
            else:
                q_ta = (
                    f"In {project.name}, test `{ta.test_name}` in `{ta.test_path}` (line {ta.line_no}) checks "
                    f"`{assert_snip}` - what exact bug or edge case was that assertion written to catch?"
                )
            probes.append(
                ProbeQuestion(
                    question=_one_line(q_ta),
                    reason=_one_line(
                        f"Unit-test assertion probe ({ta.test_path}:{ta.line_no}). Author expects: exact input & failure case covered by assertion | Bluffer: generic 'checks correctness'."
                    ),
                    area="understanding",
                    project=project.name,
                    level=3,
                    priority=85 + rank_bonus,
                    evidence=ta_evs,
                    probe_kind="test_assertion",
                    ground_truth_hint=(
                        f"Test `{ta.test_name}` ({ta.test_path}:{ta.line_no}) asserts `{assert_snip}`"
                        + (f" targeting `{ta.target_symbol}` in `{ta.target_path}`" if ta.target_symbol and ta.target_path else "")
                    ),
                )
            )

    # Probe D1 (Concrete AST / Operator Mutant Counterfactual — falls back to test_mutation if no mutant)
    if forensics.operator_mutants:
        mut: OperatorMutant = forensics.operator_mutants[0]
        mut_ev = _safe_cite_code(vault, repo, repo_files, mut.path, mut.start_line, mut.end_line)
        matching_test = _pick_matching_test_file(forensics, mut.path, vault)
        test_ev = _safe_cite_code(vault, repo, repo_files, matching_test, 1, 20) if matching_test else None
        mut_evs = vault.filter_valid([mut_ev, test_ev])
        if mut_evs:
            if mut.exec_status in {"killed", "timeout"}:
                test_suffix = f" and which case in `{matching_test}` would fail first?" if matching_test else " and what exact wrong output or crash would happen?"
                q_text = _one_line(
                    f"In {project.name}, look at `{_shorten(mut.original_line, 75)}` inside `{mut.symbol}` (`{mut.path}`, line {mut.line_no}) - "
                    f"if we changed `{mut.original_op}` to `{mut.mutated_op}`, which concrete input or boundary case would break first{test_suffix}"
                )
                r_text = _one_line(
                    f"Execution-verified operator-mutant probe ({mut.path}:{mut.line_no}, {mut.original_op}->{mut.mutated_op}, {mut.exec_status} in {mut.exec_ms:.0f}ms). Author expects: exact boundary input and failure symptom | Bluffer: vague 'tests would fail'."
                )
                gt_parts = [
                    f"Line {mut.line_no} of {mut.path} ({mut.symbol}): `{mut.original_line}` mutated to `{mut.mutated_line}` ({mut.mutation_kind}).",
                    f"Execution status: {mut.exec_status} ({mut.exec_ms:.0f}ms).",
                ]
                if mut.failing_test:
                    gt_parts.append(f"Failing test: {mut.failing_test}.")
                if mut.failure_snippet:
                    gt_parts.append(f"Observed failure: {mut.failure_snippet}")
                gt_text = " ".join(gt_parts)
                mut_prio = 88 + rank_bonus
            elif mut.exec_status == "survived":
                q_text = _one_line(
                    f"In {project.name}, look at `{_shorten(mut.original_line, 75)}` inside `{mut.symbol}` (`{mut.path}`, line {mut.line_no}) - "
                    f"changing `{mut.original_op}` to `{mut.mutated_op}` still passes the existing test suite. Is this an equivalent mutant, or what untested boundary input would expose a bug?"
                )
                r_text = _one_line(
                    f"Survived operator-mutant probe ({mut.path}:{mut.line_no}, {mut.original_op}->{mut.mutated_op}, tests passed). Author expects: explain semantic equivalence or identify missing boundary test | Bluffer: falsely claims existing tests fail."
                )
                gt_text = (
                    f"Line {mut.line_no} of {mut.path} ({mut.symbol}): `{mut.original_line}` mutated to `{mut.mutated_line}` ({mut.mutation_kind}). "
                    f"Execution status: survived ({mut.exec_ms:.0f}ms). Existing test suite passed; candidate should distinguish equivalence from missing test coverage."
                )
                mut_prio = 86 + rank_bonus
            else:
                test_suffix = f" and which case in `{matching_test}` would fail first?" if matching_test else " and what exact wrong output or crash would happen?"
                q_text = _one_line(
                    f"In {project.name}, look at `{_shorten(mut.original_line, 75)}` inside `{mut.symbol}` (`{mut.path}`, line {mut.line_no}) - "
                    f"if we changed `{mut.original_op}` to `{mut.mutated_op}`, which concrete input or boundary case would break first{test_suffix}"
                )
                r_text = _one_line(
                    f"Concrete operator-mutant probe ({mut.path}:{mut.line_no}, {mut.original_op}->{mut.mutated_op}). Author expects: exact boundary input and failure symptom | Bluffer: vague 'tests would fail'."
                )
                gt_text = f"Line {mut.line_no} of {mut.path} ({mut.symbol}): `{mut.original_line}` mutated to `{mut.mutated_line}` ({mut.mutation_kind})."
                mut_prio = 86 + rank_bonus
            probes.append(
                ProbeQuestion(
                    question=q_text,
                    reason=r_text,
                    area="design_reasoning",
                    project=project.name,
                    level=4,
                    priority=mut_prio,
                    evidence=mut_evs,
                    probe_kind="operator_mutant",
                    ground_truth_hint=gt_text,
                )
            )
    else:
        matching_test = _pick_matching_test_file(forensics, key_sym.path if key_sym else anchor_file, vault)
        if matching_test and (key_sym or anchor_file):
            test_ev = _safe_cite_code(vault, repo, repo_files, matching_test, 1, 25)
            if key_sym:
                target_desc = f"`{key_sym.name}` in `{key_sym.path}` (lines {key_sym.start_line}-{key_sym.end_line})"
                code_ev = _safe_cite_code(vault, repo, repo_files, key_sym.path, key_sym.start_line, key_sym.end_line)
            else:
                target_desc = f"`{anchor_file}`"
                code_ev = anchor_ev
            probes.append(
                ProbeQuestion(
                    question=_one_line(
                        f"In {project.name}, if we removed or bypassed the main guard/branch in {target_desc}, which scenario in `{matching_test}` would fail first and what exact symptom would you observe?"
                    ),
                    reason=_one_line(
                        f"Test-mutation probe ({anchor_file or repo} -> {matching_test}). Author expects: exact failing case & runtime symptom | Bluffer: vague 'tests would fail'."
                    ),
                    area="design_reasoning",
                    project=project.name,
                    level=4,
                    priority=85 + rank_bonus,
                    evidence=vault.filter_valid([code_ev, test_ev]),
                    probe_kind="test_mutation",
                    ground_truth_hint=f"Mutation of {target_desc} observed via test file {matching_test}",
                )
            )

    # Probe D2 (Level 3 Design Reasoning / Anti-AI Magic Constant or Trade-off)
    if forensics.magic_constants:
        mc = forensics.magic_constants[0]
        mc_ev = vault.filter_valid(
            [_safe_cite_code(vault, repo, repo_files, mc.path, max(1, mc.line_no - 3), mc.line_no + 3)]
        )
        probes.append(
            ProbeQuestion(
                question=_one_line(
                    f"In `{mc.path}` (line {mc.line_no}) of {project.name}, why did you set `{mc.name}` to `{mc.value}`, and what breaks if it is 10x larger or smaller?"
                ),
                reason=_one_line(
                    f"Magic-constant probe ({mc.path}:{mc.line_no}, {mc.name}={mc.value}). Author expects: concrete memory/perf trade-off | Bluffer: generic 'tuning constant'."
                ),
                area="design_reasoning",
                project=project.name,
                level=3,
                priority=84 + rank_bonus,
                evidence=mc_ev,
            )
        )
    else:
        probes.append(
            ProbeQuestion(
                question=_one_line(
                    f"What was the biggest architectural trade-off you made in `{anchor_file or project.name}`, and what fails first if load or data size increases 100x?"
                ),
                reason=_one_line(
                    f"Trade-off & 100x scaling probe ({anchor_file or project.name}). Author expects: concrete bottleneck in actual implementation | Bluffer: generic caching/sharding buzzwords."
                ),
                area="design_reasoning",
                project=project.name,
                level=3,
                priority=78 + rank_bonus,
                evidence=vault.filter_valid([anchor_ev]),
            )
        )

    # Probe D3 (Deep Code Intelligence): Untested Core Function Blind Spot
    if forensics.untested_symbols:
        u: UntestedSymbol = forensics.untested_symbols[0]
        u_ev = _safe_cite_code(vault, repo, repo_files, u.path, u.start_line, u.end_line)
        t_ev = (
            _safe_cite_code(vault, repo, repo_files, forensics.test_files[0], 1, 15)
            if forensics.test_files
            else None
        )
        u_evs = vault.filter_valid([u_ev, t_ev])
        if u_evs:
            probes.append(
                ProbeQuestion(
                    question=_one_line(
                        f"In {project.name}, `{u.name}` in `{u.path}` (lines {u.start_line}-{u.end_line}) is not directly exercised by the test suite on main - what concrete edge case could break it, and what test assertion would catch it?"
                    ),
                    reason=_one_line(
                        f"Untested blind-spot probe ({u.path}:{u.start_line}-{u.end_line}). Author expects: specific breaking input & assertion | Bluffer: generic 'add unit tests'."
                    ),
                    area="design_reasoning",
                    project=project.name,
                    level=4,
                    priority=82 + rank_bonus,
                    evidence=u_evs,
                    probe_kind="untested_blindspot",
                    ground_truth_hint=(
                        f"Function `{u.name}` ({u.path}:{u.start_line}-{u.end_line}, {u.span_lines} lines) has no direct reference in repo test files."
                    ),
                )
            )

    # Probe E (Level 4 Job Fit): Map to top matched or uncovered JD requirement
    if jd_reqs:
        proj_kw = _keywords(project.name + " " + " ".join(project.raw_claims) + " " + " ".join(forensics.imports))
        best_req = max(jd_reqs, key=lambda r: len(r.keywords & proj_kw))
        jf_ev = vault.filter_valid([anchor_ev, *(best_req.evidence[:1])])
        probes.append(
            ProbeQuestion(
                question=_one_line(
                    f"The role requires `{_shorten(best_req.text, 110)}` - how does {project.name} demonstrate this, or how would you extend `{anchor_file or repo}` to satisfy it?"
                ),
                reason=_one_line(
                    f"Job-fit probe ({project.name} -> JD req). Author expects: concrete code mapping & extension plan | Bluffer: buzzword restatement."
                ),
                area="job_fit",
                project=project.name,
                level=4,
                priority=83 + rank_bonus,
                evidence=jf_ev,
                target_requirement=best_req.text,
            )
        )

    # Probe F (Anti-AI Negative-Invariant Sycophancy Check): Fair false-premise verification
    if forensics.false_premise_anchors:
        fp: FalsePremiseAnchor = forensics.false_premise_anchors[0]
        fp_ev = _safe_cite_code(vault, repo, repo_files, fp.anchor_path, fp.start_line, fp.end_line)
        fp_evs = vault.filter_valid([fp_ev or anchor_ev])
        if fp_evs:
            probes.append(
                ProbeQuestion(
                    question=_one_line(
                        f"In {project.name} (`{fp.anchor_path}`), does the implementation rely on a {fp.false_premise_tech} to prevent state corruption, or how is that actually handled on main?"
                    ),
                    reason=_one_line(
                        f"Negative-invariant sycophancy check ({fp.anchor_path}). Author expects: clarifies {fp.actual_reality} | Bluffer: agrees with absent {fp.false_premise_tech}."
                    ),
                    area="ownership",
                    project=project.name,
                    level=3,
                    priority=81 + rank_bonus,
                    evidence=fp_evs,
                    probe_kind="false_premise_trap",
                    ground_truth_hint=(
                        f"Negative invariant on main ({fp.anchor_path}): {fp.actual_reality}. "
                        f"Absent from repo: {fp.false_premise_tech}."
                    ),
                )
            )

    return probes


def build_brief_and_plan(
    resume_text: str,
    jd_text: str,
    repos: list[dict[str, str]],
    forensics_by_repo: dict[str, RepoForensics],
    vault: EvidenceVault,
) -> tuple[dict[str, Any], list[JDRequirement], list[ParsedProject], list[ProbeQuestion]]:
    """Build the schema-valid start() brief, ranked projects, JD requirements, and probe bank."""
    jd_reqs = extract_jd_requirements(jd_text, vault)
    jd_all_kw = set().union(*(r.keywords for r in jd_reqs)) if jd_reqs else _keywords(jd_text)

    projects = extract_resume_projects(resume_text, repos, forensics_by_repo=forensics_by_repo)

    for proj in projects:
        f = forensics_by_repo.get(proj.repo) if proj.repo else None
        proj_text = proj.name + " " + " ".join(proj.raw_claims)
        if f:
            proj_text += " " + " ".join(f.languages.keys()) + " " + " ".join(f.imports) + " " + f.readme_sanitized[:1200]
        p_kw = _keywords(proj_text)

        matched: list[str] = []
        overlap_score = 0.0
        for req in jd_reqs:
            common = p_kw & req.keywords
            if common:
                overlap_score += len(common) / max(1, len(req.keywords))
                if len(common) >= 2 or (len(req.keywords) <= 4 and len(common) >= 1):
                    matched.append(req.text)

        overlap_score += 0.25 * len(p_kw & jd_all_kw)
        proj.relevance_score = round(overlap_score, 4)
        proj.matched_jd_reqs = matched

    projects.sort(key=lambda p: (-p.relevance_score, p.name.lower()))

    linked_forensics = [forensics_by_repo[p.repo] for p in projects if p.repo and p.repo in forensics_by_repo]
    has_incremental_peer = any(f.bulk_commit_ratio < 0.50 and len(f.commits) >= 4 for f in linked_forensics)

    brief_projects: list[dict[str, Any]] = []
    all_probes: list[ProbeQuestion] = []

    for idx, proj in enumerate(projects):
        f = forensics_by_repo.get(proj.repo) if proj.repo else None
        rank_bonus = max(0, (len(projects) - idx) * 6)

        if f:
            build_status = f.build_status if f.build_status in {"success", "failure", "unknown"} else "unknown"
            overview = (
                f"{f.primary_language} project in repo `{f.repo_name}` with {len(f.source_files)} source file(s), "
                f"{len(f.test_files)} test file(s), {f.total_loc} LOC, and {len(f.commits)} commit(s) on main."
            )
            statements = _build_project_statements(f, vault)
            if has_incremental_peer and f.bulk_commit_ratio >= 0.85 and f.commits:
                c_ev = vault.cite_commit(f.repo_name, f.commits[0].sha)
                if c_ev:
                    statements.append(
                        {
                            "text": (
                                f"Cross-repo history contrast: {f.repo_name} concentrates {int(round(f.bulk_commit_ratio * 100))}% "
                                f"of added lines in one commit ({len(f.commits)} commit(s)), unlike the candidate's incremental peer repo; "
                                f"probe authorship directly rather than assuming non-authorship."
                            ),
                            "evidence": [c_ev],
                        }
                    )
        else:
            build_status = "unknown"
            overview = f"Resume project `{proj.name}` has no linked repository in the submission packet."
            statements = []

        if proj.matched_jd_reqs:
            top_matches = "; ".join(_shorten(r, 75) for r in proj.matched_jd_reqs[:2])
            relevance = f"Rank #{idx + 1} for this JD (score {proj.relevance_score:.2f}); overlaps with: {top_matches}."
        else:
            relevance = f"Rank #{idx + 1} for this JD (score {proj.relevance_score:.2f}); limited direct overlap with JD requirements, so probe transferable engineering depth."

        claims = [_verify_claim_deterministic(c, f, vault) for c in proj.raw_claims]

        brief_projects.append(
            {
                "name": proj.name,
                "repo": proj.repo,
                "overview": overview,
                "relevance": relevance,
                "build_status": build_status,
                "claims": claims,
                "statements": statements,
            }
        )

        all_probes.extend(
            _compile_probes_for_project(
                proj, f, jd_reqs, vault, rank_bonus, verified_claims=claims
            )
        )

    covered_reqs = {p.target_requirement for p in all_probes if p.target_requirement}
    top_proj_name = projects[0].name if projects else "your main project"
    for req in jd_reqs:
        if req.text not in covered_reqs:
            all_probes.append(
                ProbeQuestion(
                    question=_one_line(
                        f"This role requires `{_shorten(req.text, 115)}` - since it is not directly visible in your repos, how would you design and test it?"
                    ),
                    reason=_one_line(
                        "Uncovered JD requirement probe. Author expects: concrete architecture & verification plan | Bluffer: generic textbook overview."
                    ),
                    area="job_fit",
                    project=top_proj_name,
                    level=3,
                    priority=70,
                    evidence=req.evidence[:1],
                    target_requirement=req.text,
                )
            )

    all_probes.sort(key=lambda p: (-p.priority, p.project.lower(), p.area, p.question))

    top_p = projects[0].name if projects else "candidate projects"
    failing_repos = [
        p.name for p in projects
        if p.repo and forensics_by_repo.get(p.repo) and forensics_by_repo[p.repo].build_status != "success"
    ]
    ownership_focus = (
        f"Verify build failure diagnosis in {', '.join(failing_repos)}, multi-commit evolutions, and negative-invariant checks across all {len(projects)} projects."
        if failing_repos
        else f"Verify direct code ownership via commit diffs, multi-commit evolutions, and negative-invariant checks starting with {top_p}."
    )

    plan = [
        {"area": "ownership", "focus": ownership_focus},
        {"area": "understanding", "focus": f"Trace cross-file call flows, unit-test assertions, and core execution paths in {top_p} and secondary projects."},
        {"area": "design_reasoning", "focus": "Probe concrete operator mutations, trade-offs, untested blind spots, and 100x scaling failure modes."},
        {"area": "job_fit", "focus": f"Assess candidate depth across all {len(jd_reqs)} concrete job description requirements."},
    ]

    failed_note = f" Build failure flagged in: {', '.join(failing_repos)}." if failing_repos else ""
    summary = (
        f"Analyzed {len(projects)} resume project(s) against {len(jd_reqs)} JD requirement(s), "
        f"ranked by JD relevance (top project: {top_p}).{failed_note} "
        f"Pre-compiled {len(all_probes)} evidence-grounded anti-AI probes covering call graphs, operator mutants, test assertions, commit evolution, and job fit."
    )

    brief = {
        "summary": summary,
        "projects": brief_projects,
        "plan": plan,
    }
    return brief, jd_reqs, projects, all_probes