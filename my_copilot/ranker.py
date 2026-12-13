"""Pure-Python, 100% deterministic candidate ranker (0 VRAM, <1 second)."""

from __future__ import annotations

from typing import Any

_VERDICT_POINTS: dict[str, float] = {
    "Author": 100.0,
    "Inconclusive": 45.0,
    "Not Author": 0.0,
}

_CONTRADICTED_CLAIM_HEURISTIC = "Contradicted resume claims across repositories"


def _extract_contradicted_claims(report: dict[str, Any]) -> int:
    """Read the deterministic contradicted-claim count from report heuristics."""
    for h in report.get("heuristics", []) or []:
        if h.get("name") == _CONTRADICTED_CLAIM_HEURISTIC:
            raw = h.get("raw_value", 0)
            try:
                return max(0, int(raw))
            except (TypeError, ValueError):
                return 0
    return 0


def _score_report(report: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    """Compute a transparent, deterministic fit score from a candidate's final report."""
    verdict = str(report.get("verdict", "Inconclusive"))
    base_score = _VERDICT_POINTS.get(verdict, 45.0)

    # Skills: ownership, understanding, design_reasoning (levels 1..4 or None)
    skills = report.get("skills", {}) or {}
    skill_vals: list[int] = []
    for area in ("ownership", "understanding", "design_reasoning"):
        lvl = (skills.get(area) or {}).get("level")
        if isinstance(lvl, int):
            skill_vals.append(lvl)
    avg_skill = sum(skill_vals) / 3.0  # Missing/null skills count as 0

    # Job fit: levels 1..4 or None across JD requirements
    job_fit = report.get("job_fit", []) or []
    jf_vals = [int(item["level"]) for item in job_fit if isinstance(item.get("level"), int)]
    avg_jf = (sum(jf_vals) / len(job_fit)) if job_fit else 0.0

    # Project authorship balance
    projects = report.get("projects", []) or []
    author_proj = sum(1 for p in projects if p.get("verdict") == "Author")
    not_author_proj = sum(1 for p in projects if p.get("verdict") == "Not Author")

    # Resume-claim contradiction penalty (-6 pts per contradicted claim, capped at -30)
    contradicted_claims = _extract_contradicted_claims(report)
    contradiction_penalty = min(contradicted_claims, 5) * 6.0

    total = round(
        base_score
        + (avg_skill * 12.0)
        + (avg_jf * 15.0)
        + (author_proj * 4.0)
        - (not_author_proj * 15.0)
        - contradiction_penalty,
        3,
    )

    breakdown = {
        "verdict": verdict,
        "avg_skill": round(avg_skill, 2),
        "avg_job_fit": round(avg_jf, 2),
        "assessed_skills": len(skill_vals),
        "assessed_job_fit": len(jf_vals),
        "total_job_fit": len(job_fit),
        "contradicted_claims": contradicted_claims,
    }
    return total, breakdown


def rank_candidates(
    job_description: dict[str, str],
    reports: list[dict[str, Any]],
) -> dict[str, Any]:
    """Rank candidates from best fit to worst fit deterministically."""
    scored: list[tuple[float, str, dict[str, Any]]] = []

    for entry in reports:
        cid = str(entry["candidate"])
        rep = entry.get("report", {}) or {}
        score, info = _score_report(rep)
        scored.append((score, cid, info))

    # Highest score first; alphabetical candidate id as 100% deterministic tie-breaker
    scored.sort(key=lambda item: (-item[0], item[1]))

    ranking_list: list[dict[str, Any]] = []
    for pos, (score, cid, info) in enumerate(scored, start=1):
        contradiction_note = (
            f" Penalized for {info['contradicted_claims']} contradicted resume claim(s)."
            if info["contradicted_claims"] > 0
            else ""
        )
        uncertain_note = (
            " Verdict is Inconclusive, so confidence in this placement is limited."
            if info["verdict"] == "Inconclusive"
            else ""
        )
        reason = (
            f"Rank #{pos} (score {score:.1f}): overall verdict is {info['verdict']}, "
            f"average skill level {info['avg_skill']}/4 ({info['assessed_skills']}/3 assessed), "
            f"and average job-fit level {info['avg_job_fit']}/4 "
            f"({info['assessed_job_fit']}/{info['total_job_fit']} requirements assessed)."
            f"{contradiction_note}{uncertain_note}"
        )
        ranking_list.append(
            {
                "candidate": cid,
                "reason": reason,
            }
        )

    summary = (
        f"Ranked {len(ranking_list)} candidate(s) deterministically using authorship verdict, "
        f"core skill levels, job-fit scores, and resume-claim contradiction penalties."
    )
    return {
        "ranking": ranking_list,
        "summary": summary,
    }