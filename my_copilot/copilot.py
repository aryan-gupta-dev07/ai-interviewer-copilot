"""Main MyCopilot class implementing all 7 harness protocol methods with adaptive interview state machine."""

from __future__ import annotations

import re
from typing import Any

from my_copilot.evidence import EvidenceVault
from my_copilot.forensics import RepoForensics, analyze_repository
from my_copilot.judge import InterviewJudge
from my_copilot.llm_engine import LocalLLMEngine
from my_copilot.planner import (
    JDRequirement,
    ParsedProject,
    ProbeQuestion,
    build_brief_and_plan,
)
from my_copilot.ranker import rank_candidates


def _one_line(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


class MyCopilot:
    """Evidence-backed adaptive AI interview copilot (lazy LLM load keeps rank() at 0 VRAM and <1s)."""

    def __init__(self) -> None:
        self.mode: str = "copilot"
        self.llm: LocalLLMEngine = LocalLLMEngine()
        self.vault: EvidenceVault | None = None
        self.forensics_by_repo: dict[str, RepoForensics] = {}
        self.jd_reqs: list[JDRequirement] = []
        self.projects: list[ParsedProject] = []
        self.probes: list[ProbeQuestion] = []
        self.judge: InterviewJudge | None = None

        self.turn: int = 0
        self.last_suggested_probe: ProbeQuestion | None = None
        self.current_probe: ProbeQuestion | None = None
        self.current_question: str = ""
        self.asked_areas: set[str] = set()
        self.asked_projects: set[str] = set()
        self.asked_jd_reqs: set[str] = set()
        self.urgent_followup_questions: set[str] = set()
        self.adaptive_followups_added: int = 0
        self.last_turn_level: int | None = None
        self.last_turn_status: str = ""

    # 1. START
    def start(
        self,
        resume: dict[str, str],
        repos: list[dict[str, str]],
        job_description: dict[str, str],
        build_results: list[dict[str, Any]],
        mode: str = "copilot",
    ) -> dict[str, Any]:
        self.mode = mode or "copilot"
        self.turn = 0
        self.last_suggested_probe = None
        self.current_probe = None
        self.current_question = ""
        self.asked_areas = set()
        self.asked_projects = set()
        self.asked_jd_reqs = set()
        self.urgent_followup_questions = set()
        self.adaptive_followups_added = 0
        self.last_turn_level = None
        self.last_turn_status = ""

        # Lazy-load local GGUF model once here (never inside __init__ or rank)
        self.llm.ensure_loaded()

        # Index all ground truth for zero-hallucination citations
        self.vault = EvidenceVault()
        self.vault.load_start_inputs(resume, repos, job_description, build_results)

        # Run deterministic forensics on every repo
        br_by_repo = {b["repo"]: b for b in build_results}
        self.forensics_by_repo = {}
        for r in sorted(repos, key=lambda x: x["name"]):
            br = br_by_repo.get(r["name"], {"repo": r["name"], "status": "unknown", "build_exit_code": -1})
            self.forensics_by_repo[r["name"]] = analyze_repository(r, br, self.vault)

        # Build interviewer brief + ranked projects + anti-AI probe bank
        brief, self.jd_reqs, self.projects, self.probes = build_brief_and_plan(
            self.vault.resume_text,
            self.vault.jd_text,
            repos,
            self.forensics_by_repo,
            self.vault,
        )

        self.judge = InterviewJudge(
            vault=self.vault,
            projects=self.projects,
            forensics_by_repo=self.forensics_by_repo,
            jd_reqs=self.jd_reqs,
            llm=self.llm,
            brief_projects=brief.get("projects", []),
        )
        return brief

    # 2. SUGGEST (Adaptive State Machine)
    # 2. SUGGEST (Adaptive State Machine)
    def suggest(self) -> dict[str, Any]:
        remaining = [p for p in self.probes if not p.asked]

        all_areas_covered = {"ownership", "understanding", "design_reasoning", "job_fit"}.issubset(self.asked_areas)
        all_projects_covered = all(p.name in self.asked_projects for p in self.projects)
        has_urgent_fu = any(p.question in self.urgent_followup_questions for p in remaining)

        if not remaining or (
            self.mode == "ai_only"
            and self.turn >= 6
            and all_areas_covered
            and all_projects_covered
            and not has_urgent_fu
        ):
            self.last_suggested_probe = None
            return {
                "question": None,
                "reason": "Sufficient evidence gathered across core skill areas and projects.",
                "area": None,
                "project": None,
                "evidence": [],
            }

        # Adaptive difficulty: if candidate just demonstrated Level 3-4 depth, escalate to Level 3-4 probes
        escalate_difficulty = self.last_turn_status == "verified" and (self.last_turn_level or 0) >= 3

        def _probe_sort_key(p: ProbeQuestion) -> tuple[int, int, int, int, str]:
            urgent_bonus = 1 if p.question in self.urgent_followup_questions else 0
            unasked_area_bonus = 1 if p.area not in self.asked_areas else 0
            unasked_proj_bonus = 1 if p.project not in self.asked_projects else 0
            effective_priority = p.priority
            if p.target_requirement and p.target_requirement not in self.asked_jd_reqs:
                effective_priority += 5
            if escalate_difficulty and p.level >= 3:
                effective_priority += 4
            return (
                -urgent_bonus,
                -unasked_area_bonus,
                -unasked_proj_bonus,
                -effective_priority,
                p.question,
            )

        remaining.sort(key=_probe_sort_key)
        chosen = remaining[0]
        self.last_suggested_probe = chosen

        return {
            "question": _one_line(chosen.question),
            "reason": _one_line(chosen.reason),
            "area": chosen.area,
            "project": chosen.project,
            "evidence": list(chosen.evidence),
        }

    def _infer_offscript_probe(self, question: str) -> ProbeQuestion:
        """Ground an interviewer-supplied custom question to the exact project, code file/symbol, and JD requirement."""
        q_low = question.lower()
        q_tokens = set(re.findall(r"[a-z0-9_+#.-]{3,}", q_low))

        matched_proj_obj = self.projects[0] if self.projects else None
        matched_ev: list[dict[str, Any]] = []

        # 1. Match project by name, repo name, or mentioned file/symbol
        for p in self.projects:
            if p.name.lower() in q_low or (p.repo and p.repo.lower() in q_low):
                matched_proj_obj = p
                break
            if p.repo and p.repo in self.forensics_by_repo and self.vault:
                f = self.forensics_by_repo[p.repo]
                for fp in f.source_files + f.test_files:
                    base = fp.rsplit("/", 1)[-1].lower()
                    if base in q_low or fp.lower() in q_low:
                        matched_proj_obj = p
                        lines = self.vault.repo_files.get(p.repo, {}).get(fp, [])
                        if lines:
                            ev = self.vault.cite_code(p.repo, fp, 1, min(25, len(lines)))
                            if ev:
                                matched_ev.append(ev)
                        break
                if matched_ev:
                    break

        # 2. If matched project has a repo and no file was cited yet, match mentioned symbol or anchor file
        if matched_proj_obj and matched_proj_obj.repo and self.vault and not matched_ev:
            repo = matched_proj_obj.repo
            f = self.forensics_by_repo.get(repo)
            if f:
                for sym in f.symbols:
                    if len(sym.name) >= 3 and re.search(rf"\b{re.escape(sym.name.lower())}\b", q_low):
                        ev = self.vault.cite_code(repo, sym.path, sym.start_line, sym.end_line)
                        if ev:
                            matched_ev.append(ev)
                            break
                if not matched_ev and f.source_files:
                    fp = f.source_files[0]
                    lines = self.vault.repo_files.get(repo, {}).get(fp, [])
                    if lines:
                        ev = self.vault.cite_code(repo, fp, 1, min(20, len(lines)))
                        if ev:
                            matched_ev.append(ev)

        # 3. Match JD requirement if the custom question overlaps strongly with one
        matched_req: str | None = None
        if self.jd_reqs:
            best_req = max(self.jd_reqs, key=lambda r: len(r.keywords & q_tokens))
            if len(best_req.keywords & q_tokens) >= 2:
                matched_req = best_req.text
                if best_req.evidence:
                    matched_ev.extend(best_req.evidence[:1])

        if any(w in q_low for w in ("why ", "trade-off", "tradeoff", "instead of", "scale", "100x", "design", "choose", "revert", "bypass")):
            area = "design_reasoning"
        elif any(w in q_low for w in ("commit", "wrote", "personally", "your part", "bug", "longest", "build fail", "resume")):
            area = "ownership"
        elif matched_req is not None or any(w in q_low for w in ("job", "role", "requirement", "extend")):
            area = "job_fit"
        else:
            area = "understanding"

        clean_ev = self.vault.filter_valid(matched_ev) if self.vault else []
        return ProbeQuestion(
            question=_one_line(question),
            reason="Interviewer-supplied question grounded to repository context.",
            area=area,
            project=matched_proj_obj.name if matched_proj_obj else "General",
            level=2,
            priority=0,
            evidence=clean_ev,
            target_requirement=matched_req,
        )

    # 3. ASKED
    def asked(self, question: str) -> dict[str, Any]:
        self.turn += 1
        self.current_question = _one_line(question or "")

        if self.last_suggested_probe and _one_line(self.last_suggested_probe.question) == self.current_question:
            self.last_suggested_probe.asked = True
            self.current_probe = self.last_suggested_probe
        else:
            bank_match = next(
                (p for p in self.probes if not p.asked and _one_line(p.question) == self.current_question),
                None,
            )
            if bank_match is not None:
                bank_match.asked = True
                self.current_probe = bank_match
            elif self.last_suggested_probe:
                sugg_words = set(re.findall(r"[a-z0-9_]+", self.last_suggested_probe.question.lower()))
                asked_words = set(re.findall(r"[a-z0-9_]+", self.current_question.lower()))
                overlap = len(sugg_words & asked_words) / max(1, len(sugg_words))
                if overlap >= 0.55:
                    self.last_suggested_probe.asked = True
                    self.current_probe = self.last_suggested_probe
                else:
                    self.current_probe = self._infer_offscript_probe(self.current_question)
            else:
                self.current_probe = self._infer_offscript_probe(self.current_question)

        if self.current_probe:
            self.asked_areas.add(self.current_probe.area)
            self.asked_projects.add(self.current_probe.project)
            if self.current_probe.target_requirement:
                self.asked_jd_reqs.add(self.current_probe.target_requirement)

        return {}

    # 4. RECORD
    def record(self, candidate_answer: str) -> dict[str, Any]:
        assert self.judge is not None, "start() must be called before record()"
        asked_was_followup = (
            self.current_probe is not None
            and self.current_probe.question in self.urgent_followup_questions
        )

        feedback = self.judge.evaluate_turn(
            turn=self.turn,
            question=self.current_question,
            raw_answer=candidate_answer or "",
            active_probe=self.current_probe,
        )

        last_rec = self.judge.turns[-1] if self.judge.turns else None
        if last_rec is not None:
            self.last_turn_level = last_rec.score_level
            self.last_turn_status = last_rec.status

        # Adaptive Follow-up Trap (works in BOTH deterministic and LLM modes):
        # Queue a sharp follow-up whenever a contradiction or sycophancy bluff is caught.
        if (
            last_rec is not None
            and last_rec.status == "contradicted"
            and last_rec.follow_up
            and not asked_was_followup
            and self.adaptive_followups_added < 2
            and self.turn <= 8
        ):
            fu_q = _one_line(last_rec.follow_up)
            if fu_q not in self.urgent_followup_questions:
                self.urgent_followup_questions.add(fu_q)
                self.adaptive_followups_added += 1
                self.probes.append(
                    ProbeQuestion(
                        question=fu_q,
                        reason=_one_line(
                            f"Adaptive follow-up to verify contradiction caught on turn {last_rec.turn} for {last_rec.project}."
                        ),
                        area=last_rec.area,
                        project=last_rec.project,
                        level=3,
                        priority=110,
                        evidence=list(last_rec.evidence[:3]),
                        target_requirement=last_rec.target_requirement,
                        probe_kind="adaptive_followup",
                    )
                )

        self.last_suggested_probe = None
        self.current_probe = None
        return feedback

    # 5. NOTES
    def notes(self) -> dict[str, Any]:
        assert self.judge is not None, "start() must be called before notes()"
        return self.judge.get_notes()

    # 6. REPORT
    def report(self) -> dict[str, Any]:
        assert self.judge is not None, "start() must be called before report()"
        return self.judge.build_report()

    # 7. RANK
    def rank(
        self,
        job_description: dict[str, str],
        reports: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return rank_candidates(job_description, reports)