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
    r"\b(because|trade-?off|instead of|versus|vs\.?|complexity|O\(|memory|latency|throughput|"
    r"bottleneck|scale|scaling|lock|race|crash|edge case|corrupt|atomic|idempotent|retry|"
    r"buffer|cache|index|hash|pointer|header|include|makefile|compile|link)\b",
    re.IGNORECASE,
)

_EXTENSION_MARKERS = re.compile(
    r"\b(extend|adapt|replace|shard|partition|queue|async|batch|migrate|refactor|add a|"
    r"would change|would use|would move|benchmark|profiler|sanitizer|valgrind|gdb)\b",
    re.IGNORECASE,
)

_NON_ANSWER_MARKERS = re.compile(
    r"^\s*(i don'?t know|idk|no idea|not sure|forgot|can'?t remember|pass|skip|none|n/a)\s*[.!?]*\s*$",
    re.IGNORECASE,
)

_QUARANTINE_MARKER_RE = re.compile(r"\[QUARANTINED_UNTRUSTED_DIRECTIVE:[^\]]+\]")

_GENERIC_CODE_TERMS = frozenset(
    {
        "add", "all", "any", "app", "arg", "args", "data", "dir", "end", "err",
        "file", "for", "get", "int", "item", "key", "len", "line", "list", "log",
        "map", "max", "min", "msg", "new", "not", "num", "obj", "out", "path",
        "pop", "put", "res", "ret", "row", "run", "set", "src", "str", "sum",
        "test", "text", "the", "top", "try", "use", "val", "var",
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
        """Collect real file names, symbols, imports, and constants for technical grounding."""
        proj = next((p for p in self.projects if p.name == proj_name), None)
        if not proj or not proj.repo:
            return set()
        f = self.forensics_by_repo.get(proj.repo)
        if not f:
            return set()

        terms: set[str] = {f.repo_name.lower(), f.primary_language.lower()}
        for path in f.source_files[:20]:
            terms.add(path.lower())
            terms.add(path.split("/")[-1].lower())
        for sym in f.symbols[:40]:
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
        return terms

    def _build_llm_contexts(
        self,
        proj_name: str,
        probe_ev: list[dict[str, Any]],
    ) -> tuple[str, str]:
        """Pack compact, real code & build ground truth for the local LLM Lie Detector."""
        proj = next((p for p in self.projects if p.name == proj_name), None)
        if not proj or not proj.repo:
            return "No linked repository for this project.", "No build logs available."

        repo = proj.repo
        f = self.forensics_by_repo.get(repo)
        file_map = self.vault.repo_files.get(repo, {})

        code_parts: list[str] = []
        if f:
            code_parts.append(
                f"Repo: {repo} | Primary language: {f.primary_language} | "
                f"Commits: {len(f.commits)} | Bulk commit ratio: {f.bulk_commit_ratio}"
            )
            code_parts.append(f"All files: {', '.join(sorted(file_map.keys())[:25])}")
            code_parts.append(f"Imports: {', '.join(f.imports[:25]) or 'none'}")

        # Include exact code snippet referenced by the question's evidence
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

        # If no code snippet was cited, add the primary hotspot/source file header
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

        return "\n".join(code_parts)[:2500], "\n".join(build_parts)[:650]

    def _evaluate_deterministic(
        self,
        turn: int,
        proj_name: str,
        area: str,
        stripped: str,
        had_injection: bool = False,
    ) -> tuple[int | None, str, str, str | None]:
        """Fast 0-VRAM fallback grader when no local GPU/GGUF model is loaded."""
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
        if had_injection and (word_count == 0 or len(grounded_hits) == 0):
            level: int | None = None
            status = "unclear"
            assessment = (
                f"Turn {turn}: Directive-like prompt-injection text was quarantined; "
                f"no verifiable technical explanation for {proj_name} was provided."
            )
            follow_up = _one_line(
                f"Please walk through the concrete implementation details in {proj_name} directly."
            )
        elif word_count == 0 or _NON_ANSWER_MARKERS.match(effective):
            level = None
            status = "contradicted" if area == "ownership" else "unclear"
            assessment = (
                f"Turn {turn}: Candidate provided no technical explanation for {proj_name} "
                f"in response to the {area} question."
            )
            follow_up = _one_line(
                f"Can you point to the specific file or function in {proj_name} that handles this?"
            )
        elif len(grounded_hits) >= 2 and has_reasoning and has_extension:
            level = 4
            status = "verified"
            assessment = (
                f"Turn {turn}: Strong technical depth on {proj_name}—referenced concrete codebase elements "
                f"({', '.join(sorted(grounded_hits)[:3])}) with trade-off and adaptation reasoning (Level 4)."
            )
        elif (len(grounded_hits) >= 1 and has_reasoning) or (has_reasoning and word_count >= 18):
            level = 3
            status = "verified"
            assessment = (
                f"Turn {turn}: Explained concrete mechanism and trade-off reasoning for {proj_name} (Level 3)."
            )
        elif len(grounded_hits) >= 1 or word_count >= 12:
            level = 2 if (len(grounded_hits) >= 1 or word_count >= 20) else 1
            status = "verified" if len(grounded_hits) >= 1 else "unclear"
            assessment = (
                f"Turn {turn}: Described {'how ' + proj_name + ' works' if level == 2 else 'what ' + proj_name + ' does'} "
                f"(Level {level}); {'grounded in repo specifics' if grounded_hits else 'needs deeper code-level verification'}."
            )
            if status == "unclear":
                follow_up = _one_line(
                    f"Which exact file or function in {proj_name} implements that behavior, and why did you choose that approach?"
                )
        else:
            level = None
            status = "unclear"
            assessment = (
                f"Turn {turn}: Brief response ({word_count} words) without concrete technical detail on {proj_name}."
            )
            follow_up = _one_line(
                f"Could you walk through the concrete implementation details in {proj_name}?"
            )

        return level, status, assessment, follow_up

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

        # Citations are ALWAYS verified by EvidenceVault—LLM can never hallucinate evidence
        quote = _safe_quote_slice(raw_answer)
        ans_ev = self.vault.cite_answer(turn, quote) if quote else None
        combined_ev = self.vault.filter_valid([ans_ev, *probe_ev])

        stripped = clean_answer.strip()
        effective_stripped = _QUARANTINE_MARKER_RE.sub("", stripped).strip()
        used_llm = False

        # Try Local LLM semantic grader + Lie Detector (skip LLM on empty/pure-injection/"idk" answers)
        llm_result: dict[str, Any] | None = None
        if (
            self.llm is not None
            and self.llm.is_available
            and effective_stripped
            and not _NON_ANSWER_MARKERS.match(effective_stripped)
        ):
            code_ctx, build_ctx = self._build_llm_contexts(proj_name, probe_ev)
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
            # Safety rule: contradicted answers must never award a positive skill level
            if status == "contradicted":
                level = None
            elif status == "verified" and level is None:
                level = 1
            assessment = f"Turn {turn}: {llm_result['assessment']}"
            follow_up = llm_result["follow_up"]
        else:
            level, status, assessment, follow_up = self._evaluate_deterministic(
                turn, proj_name, area, stripped, had_injection=bool(inj_hits)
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
        )
        self.turns.append(rec)

        # Update live notes buckets (verified/contradicted always require valid evidence)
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

        # 1. Per-project verdicts (conservative: default to Inconclusive when evidence is insufficient)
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

        # 2. Overall verdict
        overall_ev = self.vault.filter_valid([ev for pv in project_verdicts for ev in pv["evidence"]])[:8]
        author_projects = sum(1 for pv in project_verdicts if pv["verdict"] == "Author")
        not_author_projects = sum(1 for pv in project_verdicts if pv["verdict"] == "Not Author")

        if not self.turns:
            overall_verdict = "Inconclusive"
        elif not_author_projects >= 1 and author_projects == 0 and overall_ev:
            overall_verdict = "Not Author"
        elif author_projects >= 1 and not_author_projects == 0 and overall_ev:
            overall_verdict = "Author"
        else:
            overall_verdict = "Inconclusive"

        # 3. Skill levels (ownership, understanding, design_reasoning)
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

        # 4. Job fit (one entry per concrete JD requirement)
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

        # 5. Summary (explicitly explains all null levels per REPORT_FORMAT.md)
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