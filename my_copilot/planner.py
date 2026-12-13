"""Deterministic resume/JD parser, project ranker, claim checker, and Level 1-4 probe planner."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from my_copilot.evidence import EvidenceVault
from my_copilot.forensics import RepoForensics

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "for", "from", "has",
    "have", "how", "in", "into", "is", "it", "its", "of", "on", "or", "our", "out",
    "so", "such", "that", "the", "their", "them", "this", "to", "use", "used", "using",
    "was", "we", "what", "when", "where", "which", "who", "will", "with", "you", "your",
    "project", "projects", "built", "build", "wrote", "write", "added", "add", "experience",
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
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*\S)\s*$")
_TEST_COUNT_RE = re.compile(r"\b(\d+)\s+(?:unit\s*|unittest\s*|automated\s*)?tests?\b", re.IGNORECASE)
_RUN_TEST_COUNT_RE = re.compile(
    r"(?:ran\s+(\d+)\s+tests?|(\d+)\s+(?:tests?\s+)?(?:passed|passing|ok\b)|tests\s+(\d+))",
    re.IGNORECASE,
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

    # Group multi-line wrapped bullets into (raw_block, first_raw_line, joined_text)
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
    s = re.split(r"\s+[|—–-]\s+|\s+--\s+", s)[0]
    s = re.sub(r"\s*\([^)]*\d{4}[^)]*\)\s*$", "", s)
    s = s.strip(" :-•*")
    return _one_line(s)


def _match_repo(
    title: str,
    block_text: str,
    repos: list[dict[str, str]],
    used_repos: set[str],
) -> tuple[str | None, str | None]:
    """Match a resume project to at most one repo (URL exact match first, then name match)."""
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


def extract_resume_projects(
    resume_text: str,
    repos: list[dict[str, str]],
) -> list[ParsedProject]:
    """Parse projects and bullet claims from resume.txt, matching linked repos cleanly."""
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

    for header, bullets in blocks:
        block_text = header + "\n" + "\n".join(bullets)
        repo_name, repo_url = _match_repo(header, block_text, repos, used_repos)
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

    for r in sorted(repos, key=lambda x: x["name"]):
        if r["name"] not in used_repos:
            name = r["name"]
            if name.lower() in used_names:
                name = f"{name} (repo)"
            used_names.add(name.lower())
            used_repos.add(r["name"])
            parsed.append(ParsedProject(name=name, repo=r["name"], url=r.get("url"), raw_claims=[]))

    return parsed


def _verify_claim_deterministic(
    claim_text: str,
    forensics: RepoForensics | None,
    vault: EvidenceVault,
) -> dict[str, Any]:
    """Check verifiable resume claims (tests, missing tech stack, languages) with exact citations."""
    resume_ev = vault.cite_resume(claim_text)
    if forensics is None:
        return {
            "claim": claim_text,
            "status": "unverifiable",
            "evidence": vault.filter_valid([resume_ev]),
        }

    repo = forensics.repo_name
    repo_files_map = vault.repo_files.get(repo, {})

    def _pick_anchor_citation() -> dict[str, Any] | None:
        for cand_path in list(forensics.hotspot_files) + list(forensics.source_files):
            lines = repo_files_map.get(cand_path, [])
            if lines and not cand_path.endswith("__init__.py"):
                return vault.cite_code(repo, cand_path, 1, min(15, len(lines)))
        for cand_path, lines in repo_files_map.items():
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

    # 2. Missing infrastructure/stack detector (Resume claim vs non-README repo files)
    claim_lower = claim_text.lower()
    non_readme_items = [
        (p, lines)
        for p, lines in repo_files_map.items()
        if "readme" not in p.lower().split("/")[-1]
    ]
    if non_readme_items:
        searchable_repo = "\n".join(
            [p.lower() for p, _ in non_readme_items]
            + [imp.lower() for imp in getattr(forensics, "imports", [])]
            + ["\n".join(lines).lower() for _, lines in non_readme_items]
        )
        tech_checks = [
            (r"\bredis\b", r"\b(redis|aioredis|ioredis|fakeredis|redislite)\b"),
            (r"\bjwt\b", r"\b(jwt|pyjwt|jsonwebtoken|jose|bearer|authorization)\b"),
            (r"\bdocker\b", r"(dockerfile|docker-compose|\bdocker\b)"),
            (r"\bkubernetes\b|\bk8s\b", r"\b(kubernetes|k8s|kubectl|helm)\b|kind:\s*deployment"),
            (r"\bpostgres(?:ql)?\b", r"\b(postgres|postgresql|psycopg|psycopg2|asyncpg|pg_)\b"),
            (r"\bmongodb?\b", r"\b(mongo|mongodb|pymongo|mongoose|motor)\b"),
            (r"\bgraphql\b", r"\b(graphql|graphene|strawberry|ariadne)\b"),
            (r"\bkafka\b", r"\b(kafka|aiokafka|confluent_kafka)\b"),
            (r"\bcelery\b", r"\bcelery\b"),
            (r"\brabbitmq\b", r"\b(rabbitmq|pika|amqp)\b"),
        ]
        for claim_pat, repo_pat in tech_checks:
            m = re.search(claim_pat, claim_lower)
            if not m:
                continue
            prefix = claim_lower[max(0, m.start() - 25) : m.start()]
            if re.search(r"\b(no|without|not|instead of|replacing|replaced)\b", prefix):
                continue
            if not re.search(repo_pat, searchable_repo):
                code_ev = _pick_anchor_citation()
                return {
                    "claim": claim_text,
                    "status": "contradicted",
                    "evidence": vault.filter_valid([resume_ev, code_ev]),
                }

    # 3. Language / tech token check in repo files
    lang_map = {
        "python": "Python",
        "javascript": "JavaScript",
        "typescript": "TypeScript",
        "java": "Java",
        "c++": "C++",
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


def _pick_key_file(forensics: RepoForensics, vault: EvidenceVault) -> str | None:
    """Select the most meaningful source file for brief statements and code probes."""
    repo_files = vault.repo_files.get(forensics.repo_name, {})
    source_set = {p for p in forensics.source_files if p in repo_files}

    def _is_trivial(path: str) -> bool:
        base = path.rsplit("/", 1)[-1].lower()
        return base.startswith(".") or base in _NON_KEY_FILENAMES or base == "__init__.py"

    # 1. Prefer hotspot files that are real, non-trivial source files
    for path, _ in forensics.hotspot_files:
        if path in source_set and not _is_trivial(path):
            return path

    # 2. Fall back to the largest non-trivial source file (deterministic tie-break by path)
    non_trivial_sources = [p for p in forensics.source_files if p in repo_files and not _is_trivial(p)]
    if non_trivial_sources:
        return min(non_trivial_sources, key=lambda p: (-len(repo_files.get(p, [])), p))

    # 3. Final fallbacks
    for path in forensics.source_files:
        if path in repo_files:
            return path
    for path, _ in forensics.hotspot_files:
        if path in repo_files and not _is_trivial(path):
            return path
    return forensics.readme_path if forensics.readme_path in repo_files else None


def _build_project_statements(
    forensics: RepoForensics,
    vault: EvidenceVault,
) -> list[dict[str, Any]]:
    """Create 100% evidence-backed factual statements for the interviewer brief."""
    repo = forensics.repo_name
    statements: list[dict[str, Any]] = []

    # 1. Commit history statement
    if forensics.commits:
        latest = forensics.commits[0]
        commit_ev = vault.cite_commit(repo, latest.sha)
        if commit_ev:
            statements.append(
                {
                    "text": (
                        f"Branch main has {len(forensics.commits)} commit(s) across "
                        f"{forensics.commit_span_hours} hours (largest commit ratio: "
                        f"{forensics.bulk_commit_ratio}); latest commit is {latest.sha[:10]}."
                    ),
                    "evidence": [commit_ev],
                }
            )

    # 2. Codebase structure & hotspot statement
    anchor_file = _pick_key_file(forensics, vault)
    if anchor_file:
        code_ev = vault.cite_code(repo, anchor_file, 1, 20)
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

    # 3. Build & runtime statement
    if forensics.build_status != "success":
        err_quote = forensics.build_error_lines[0] if forensics.build_error_lines else None
        build_ev = vault.cite_build(repo, err_quote) or vault.cite_build(repo)
        if build_ev:
            err_note = f" First error: `{err_quote}`." if err_quote else ""
            statements.append(
                {
                    "text": (
                        f"Build FAILED (`{forensics.build_command}` exited with code "
                        f"{forensics.build_exit_code}); runtime tests did not execute.{err_note}"
                    ),
                    "evidence": [build_ev],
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
) -> list[ProbeQuestion]:
    """Generate targeted Level 1-4 anti-AI probes anchored to real code, commits, and build logs."""
    probes: list[ProbeQuestion] = []
    if forensics is None:
        ev = vault.filter_valid([vault.cite_resume(project.raw_claims[0])] if project.raw_claims else [])
        probes.append(
            ProbeQuestion(
                question=_one_line(
                    f"Your resume lists {project.name} without a linked repository—what problem did it solve and which part did you personally build?"
                ),
                reason=_one_line(f"Verify ownership and core understanding for unlinked project {project.name}."),
                area="ownership",
                project=project.name,
                level=1,
                priority=60 + rank_bonus,
                evidence=ev,
            )
        )
        return probes

    repo = forensics.repo_name
    anchor_file = _pick_key_file(forensics, vault)
    anchor_ev = (
        vault.cite_code(repo, anchor_file, 1, 25)
        if anchor_file
        else (vault.cite_commit(repo, forensics.commits[0].sha) if forensics.commits else None)
    )

    # Probe A (High Priority Anti-AI): Build or Runtime failure probe
    if forensics.build_status != "success":
        err = forensics.build_error_lines[0] if forensics.build_error_lines else "compilation failure"
        ev = vault.filter_valid([vault.cite_build(repo, err) or vault.cite_build(repo), anchor_ev])
        probes.append(
            ProbeQuestion(
                question=_one_line(
                    f"In {project.name}, the build fails with `{_shorten(err, 110)}`—what caused this error and how would you fix it?"
                ),
                reason=_one_line(f"Build failed on main; genuine authors can diagnose their own build breakage in {repo}."),
                area="ownership",
                project=project.name,
                level=2,
                priority=98 + rank_bonus,
                evidence=ev,
            )
        )
    elif forensics.run_exit_code is not None and forensics.run_exit_code != 0:
        err = forensics.run_error_lines[0] if forensics.run_error_lines else f"exit code {forensics.run_exit_code}"
        ev = vault.filter_valid([vault.cite_build(repo, err) or vault.cite_build(repo), anchor_ev])
        probes.append(
            ProbeQuestion(
                question=_one_line(
                    f"{project.name} compiles, but running `{forensics.run_command}` exits with code {forensics.run_exit_code}—what is failing at runtime?"
                ),
                reason=_one_line(f"Probe runtime failure detected in {repo} run_output.txt."),
                area="understanding",
                project=project.name,
                level=2,
                priority=95 + rank_bonus,
                evidence=ev,
            )
        )

    # Probe B (Anti-AI Evolution Probe): Bugfix / refactor commit history
    if forensics.bugfix_commits:
        bc = forensics.bugfix_commits[0]
        code_files = [
            fp for fp in bc.files
            if not fp.endswith(("__init__.py", ".gitignore", ".md", ".txt"))
            and fp.rsplit("/", 1)[-1].lower() not in _NON_KEY_FILENAMES
            and fp in vault.repo_files.get(repo, {})
        ]
        target_f = code_files[0] if code_files else (bc.files[0] if bc.files else anchor_file)
        ev = vault.filter_valid(
            [
                vault.cite_commit(repo, bc.sha),
                vault.cite_code(repo, target_f, 1, 25) if target_f else None,
            ]
        )
        probes.append(
            ProbeQuestion(
                question=_one_line(
                    f"In {project.name}, commit {bc.sha[:7]} (`{_shorten(bc.subject, 80)}`) changed `{target_f or 'the codebase'}`—what bug or edge case broke before that change?"
                ),
                reason=_one_line(f"Commit-history ownership probe on bugfix commit {bc.sha[:7]} in {repo}."),
                area="ownership",
                project=project.name,
                level=3,
                priority=90 + rank_bonus,
                evidence=ev,
            )
        )
    elif forensics.commits:
        c0 = forensics.commits[0]
        ev = vault.filter_valid([vault.cite_commit(repo, c0.sha), anchor_ev])
        probes.append(
            ProbeQuestion(
                question=_one_line(
                    f"Walk me through the code you personally wrote in `{anchor_file or repo}` for {project.name}—which part took the most debugging?"
                ),
                reason=_one_line(f"Probe direct code ownership in hotspot file {anchor_file or repo}."),
                area="ownership",
                project=project.name,
                level=2,
                priority=82 + rank_bonus,
                evidence=ev,
            )
        )

    # Probe C (Level 2 Understanding): Trace execution through primary symbol/file
    key_sym = next((s for s in forensics.symbols if s.path == anchor_file), None) or (
        forensics.symbols[0] if forensics.symbols else None
    )
    if key_sym:
        sym_ev = vault.filter_valid([vault.cite_code(repo, key_sym.path, key_sym.start_line, key_sym.end_line)])
        probes.append(
            ProbeQuestion(
                question=_one_line(
                    f"In {project.name}, walk step by step through what `{key_sym.name}` in `{key_sym.path}` (lines {key_sym.start_line}-{key_sym.end_line}) does when an input arrives."
                ),
                reason=_one_line(f"Level 2 understanding probe anchored to {key_sym.path}:{key_sym.start_line}-{key_sym.end_line}."),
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
                reason=_one_line(f"Level 1-2 understanding probe for {project.name}."),
                area="understanding",
                project=project.name,
                level=2,
                priority=80 + rank_bonus,
                evidence=vault.filter_valid([anchor_ev]),
            )
        )

    # Probe D (Level 3 Design Reasoning / Anti-AI Magic Constant or Trade-off)
    if forensics.magic_constants:
        mc = forensics.magic_constants[0]
        mc_ev = vault.filter_valid([vault.cite_code(repo, mc.path, max(1, mc.line_no - 3), mc.line_no + 3)])
        probes.append(
            ProbeQuestion(
                question=_one_line(
                    f"In `{mc.path}` (line {mc.line_no}) of {project.name}, why did you set `{mc.name}` to `{mc.value}`, and what breaks if it is 10x larger or smaller?"
                ),
                reason=_one_line(f"Level 3-4 design reasoning and anti-AI quirk probe on {mc.name} in {mc.path}:{mc.line_no}."),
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
                reason=_one_line(f"Level 3-4 trade-off and scaling counterfactual probe for {project.name}."),
                area="design_reasoning",
                project=project.name,
                level=3,
                priority=78 + rank_bonus,
                evidence=vault.filter_valid([anchor_ev]),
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
                    f"The role requires `{_shorten(best_req.text, 110)}`—how does {project.name} demonstrate this, or how would you extend `{anchor_file or repo}` to satisfy it?"
                ),
                reason=_one_line(f"Job-fit Level 3-4 probe mapping {project.name} to concrete JD requirement."),
                area="job_fit",
                project=project.name,
                level=4,
                priority=83 + rank_bonus,
                evidence=jf_ev,
                target_requirement=best_req.text,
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

    projects = extract_resume_projects(resume_text, repos)

    # Score & rank projects by JD relevance (most relevant first, deterministic tie-break)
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

        all_probes.extend(_compile_probes_for_project(proj, f, jd_reqs, vault, rank_bonus))

    # Add dedicated probes for uncovered JD requirements
    covered_reqs = {p.target_requirement for p in all_probes if p.target_requirement}
    top_proj_name = projects[0].name if projects else "your main project"
    for req in jd_reqs:
        if req.text not in covered_reqs:
            all_probes.append(
                ProbeQuestion(
                    question=_one_line(
                        f"This role requires `{_shorten(req.text, 115)}`—since it is not directly visible in your repos, how would you design and test it?"
                    ),
                    reason=_one_line("Cover concrete JD requirement not directly demonstrated in linked repos."),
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
        f"Verify build failure diagnosis in {', '.join(failing_repos)} and probe commit-history bugs across all {len(projects)} projects."
        if failing_repos
        else f"Verify direct code ownership via commit history, bug fixes, and hotspot files starting with {top_p}."
    )

    plan = [
        {"area": "ownership", "focus": ownership_focus},
        {"area": "understanding", "focus": f"Trace core execution paths and key functions in {top_p} and secondary projects."},
        {"area": "design_reasoning", "focus": "Probe concrete trade-offs, hardcoded constants, and 100x scaling failure modes."},
        {"area": "job_fit", "focus": f"Assess candidate depth across all {len(jd_reqs)} concrete job description requirements."},
    ]

    failed_note = f" Build failure flagged in: {', '.join(failing_repos)}." if failing_repos else ""
    summary = (
        f"Analyzed {len(projects)} resume project(s) against {len(jd_reqs)} JD requirement(s), "
        f"ranked by JD relevance (top project: {top_p}).{failed_note} "
        f"Pre-compiled {len(all_probes)} evidence-grounded anti-AI probes covering ownership, understanding, design reasoning, and job fit."
    )

    brief = {
        "summary": summary,
        "projects": brief_projects,
        "plan": plan,
    }
    return brief, jd_reqs, projects, all_probes