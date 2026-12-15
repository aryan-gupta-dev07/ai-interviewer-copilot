"""Fluency-neutral answer evaluator (Local LLM + deterministic fallback), live notes, and report builder."""

from __future__ import annotations

import re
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
    r"valgrind|gdb|assert|test case|regression)\b",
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

_QUARANTINE_MARKER_RE = re.compile(r"\[QUARANTINED_UNTRUSTED_DIRECTIVE:[^\]]+\]")

_GENERIC_CODE_TERMS = frozenset(
    {
        "add", "all", "also", "and", "answer", "any", "app", "are", "arg", "args",
        "because", "been", "bool", "branch", "build", "but", "can", "candidate",
        "change", "changes", "char", "check", "checks", "class", "client", "code",
        "commit", "common", "config", "const", "could", "count", "create", "data",
        "date", "def", "default", "delete", "detail", "details", "dir", "does",
        "each", "else", "end", "err", "error", "example", "explain", "false",
        "feature", "file", "first", "fix", "fixed", "for", "format", "from",
        "func", "function", "get", "handle", "has", "have", "helper", "import",
        "index", "input", "int", "into", "item", "just", "key", "len", "let",
        "line", "list", "log", "made", "main", "make", "map", "max", "method",
        "min", "module", "more", "most", "msg", "name", "new", "none", "not",
        "null", "num", "number", "obj", "only", "option", "options", "order",
        "out", "output", "parse", "path", "placeholder", "pop", "print", "private",
        "problem", "process", "project", "public", "put", "question", "read",
        "reason", "remove", "replace", "report", "request", "res", "response",
        "result", "results", "ret", "return", "row", "run", "said", "sample",
        "script", "self", "server", "set", "should", "simple", "single", "size",
        "some", "src", "start", "static", "status", "str", "string", "sum",
        "summary", "system", "test", "text", "than", "that", "the", "their",
        "them", "then", "there", "they", "this", "time", "top", "true", "try",
        "type", "update", "use", "used", "user", "val", "value", "var", "version",
        "very", "void", "was", "were", "what", "when", "where", "which", "while",
        "will", "with", "would", "write", "your",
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
    """Tracks live evidence across turns and builds conservative, grounded reports."""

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

        self.turns: list[TurnRecord] = []
        self.verified_notes: list[dict[str, Any]] = []
        self.contradicted_notes: list[dict[str, Any]] = []
        self.unclear_notes: list[dict[str, Any]] = []
        self.answer_injection_hits: int = 0
        self.sycophancy_bluff_count: int = 0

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
        """Collect real file names, symbols, imports, constants, diff tokens, and build error tokens."""
        proj = next((p for p in self.projects if p.name == proj_name), None)
        if not proj or not proj.repo:
            return set()
        f = self.forensics_by_repo.get(proj.repo)
        if not f:
            return set()

        terms: set[str] = {f.repo_name.lower(), f.primary_language.lower()}
        for path in (f.source_files[:25] + f.test_files[:15]):
            p_low = path.lower()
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
            for raw_ln in (h.removed_lines + h.added_lines):
                if raw_ln.strip().startswith(("#", "//", "/*", "*")):
                    continue
                for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", raw_ln):
                    tl = tok.lower()
                    if tl not in _GENERIC_CODE_TERMS and ("_" in tok or any(c.isupper() for c in tok[1:]) or len(tok) >= 6):
                        terms.add(tl)
        for err_ln in f.build_error_lines[:5]:
            for tok in re.findall(r"[A-Za-z0-9_.-]+\.(?:hpp|h|cpp|c|py|java|js|ts)\b", err_ln):
                terms.add(tok.lower())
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

    def _evaluate_deterministic(
        self,
        turn: int,
        proj_name: str,
        area: str,
        stripped: str,
        had_injection: bool = False,
        probe_kind: str = "standard",
    ) -> tuple[int | None, str, str, str | None]:
        """Fluency-neutral 0-VRAM grader with sycophancy bluff detection and anti-fluff guardrails."""
        effective = _QUARANTINE_MARKER_RE.sub("", stripped).strip()
        words = re.findall(r"[A-Za-z0-9_./+#-]+", effective)
        word_count = len(words)

        repo_terms = self._collect_repo_terms(proj_name)
        ans_lower = effective.lower()
        grounded_hits = [
            t
            for t in repo_terms
            if len(t) >= 3 and re.search(rf"(?<![a-z0-9_]){re.escape(t)}(?![a-z0-9_])", ans_lower)
        ]
        has_reasoning = bool(_REASONING_MARKERS.search(effective))
        has_extension = bool(_EXTENSION_MARKERS.search(effective))

        follow_up: str | None = None

        # 1. Pure injection or empty after quarantine
        if had_injection and (word_count == 0 or len(grounded_hits) == 0):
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

        # 3. Anti-AI Sycophancy Trap Evaluation (contradicted resume claim probe)
        if probe_kind == "sycophancy_trap":
            if _HONEST_ADMISSION_RE.search(effective):
                lvl = 2 if grounded_hits else 1
                return (
                    lvl,
                    "unclear",
                    f"Turn {turn}: Candidate candidly acknowledged that the claimed feature is not present on main in {proj_name}; clarify actual scope implemented.",
                    _one_line(f"Which specific part of {proj_name} on the main branch did you personally build and test?"),
                )
            if _FABRICATION_RE.search(effective):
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

        # 4. Fluency-neutral technical scoring (rewards terse exact code answers, blocks ungrounded fluff)
        if len(grounded_hits) >= 2 and has_reasoning and has_extension:
            return (
                4,
                "verified",
                f"Turn {turn}: Strong technical depth on {proj_name} - referenced concrete codebase elements ({', '.join(sorted(grounded_hits)[:3])}) with trade-off and adaptation reasoning (Level 4).",
                None,
            )

        if len(grounded_hits) >= 1 and has_reasoning:
            return (
                3,
                "verified",
                f"Turn {turn}: Explained concrete mechanism and causal reasoning for {proj_name} grounded in {', '.join(sorted(grounded_hits)[:3])} (Level 3).",
                None,
            )

        if len(grounded_hits) >= 1:
            return (
                2,
                "verified",
                f"Turn {turn}: Grounded technical response on {proj_name} citing {', '.join(sorted(grounded_hits)[:3])} (Level 2).",
                None,
            )

        # Uncovered JD design questions may legitimately lack repo identifiers
        if area == "job_fit" and has_reasoning and has_extension and word_count >= 16:
            return (
                3,
                "verified",
                f"Turn {turn}: Provided concrete design and extension reasoning for the JD requirement (Level 3).",
                None,
            )

        # High-fluency but zero repo grounding -> do NOT award verified Level 3+ (blocks generic ChatGPT fluff)
        if word_count >= 14:
            lvl = 1
            return (
                lvl,
                "unclear",
                f"Turn {turn}: High-level answer ({word_count} words) on {proj_name} without referencing concrete files, symbols, or code behavior (Level 1; needs code-level grounding).",
                _one_line(f"Which exact file, function, or line in {proj_name} implements that behavior, and what fails if it changes?"),
            )

        return (
            None,
            "unclear",
            f"Turn {turn}: Brief response ({word_count} words) without concrete technical detail on {proj_name}.",
            _one_line(f"Could you walk through the concrete implementation details in {proj_name}?"),
        )

    def evaluate_turn(
        self,
        turn: int,
        question: str,
        raw_answer: str,
        active_probe: ProbeQuestion | None,
    ) -> dict[str, Any]:
        """Evaluate one turn neutrally using Local LLM when loaded, else deterministic fallback."""
        self.vault.record_answer(turn, raw_answer)

        clean_answer, inj_hits = scan_and_quarantine(raw_answer, source=f"answer:turn_{turn}")
        if inj_hits:
            self.answer_injection_hits += len(inj_hits)

        area = active_probe.area if active_probe else "understanding"
        proj_name = active_probe.project if active_probe else (self.projects[0].name if self.projects else "General")
        target_req = active_probe.target_requirement if active_probe else None
        probe_ev = list(active_probe.evidence) if active_probe else []
        probe_kind = active_probe.probe_kind if active_probe else "standard"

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
                stripped,
                had_injection=bool(inj_hits),
                probe_kind=probe_kind,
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
                    "name": "Fabricated explanations on missing-feature probes",
                    "raw_value": self.sycophancy_bluff_count,
                    "threshold": 1,
                    "verdict": "Candidate described implementation details for features absent from the main branch.",
                    "source": "Anti-AI sycophancy probe cross-checked against main-branch repository contents.",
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