"""Pure-Python, 100% deterministic JD-aware Bayesian candidate ranker (0 VRAM, <1 second)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_VERDICT_POINTS: dict[str, float] = {
    "Author": 100.0,
    "Inconclusive": 45.0,
    "Not Author": 0.0,
}

_CONTRADICTED_CLAIM_HEURISTIC = "Contradicted resume claims across repositories"
_SYCOPHANCY_BLUFF_HEURISTICS = (
    "Fabricated explanations on missing-feature or false-premise probes",
    "Fabricated explanations on missing-feature probes",
)
_CROSS_TURN_CONTRADICTION_HEURISTIC = "Cross-turn architectural self-contradictions detected"
_ANSWER_INJECTION_HEURISTIC = "Prompt-injection patterns quarantined in candidate answers"
_BUILD_HEALTH_PREFIX = "Build and runtime execution health for "

_NICE_TO_HAVE_HEADING_RE = re.compile(
    r"^\s*#{1,6}\s*(?:nice[\s-]*to[\s-]*have|bonus|preferred|optional|plus|good\s+to\s+have)\b",
    re.IGNORECASE,
)
_ANY_HEADING_RE = re.compile(r"^\s*#{1,6}\s+\S")


def _load_jd_text(job_description: dict[str, Any] | None) -> str:
    """Safely extract JD text from either inline `text` or a file `path`."""
    if not isinstance(job_description, dict):
        return ""
    if isinstance(job_description.get("text"), str) and job_description["text"].strip():
        return job_description["text"]
    raw_path = job_description.get("path")
    if isinstance(raw_path, str) and raw_path.strip():
        p = Path(raw_path)
        if p.is_file():
            try:
                return p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return ""
    return ""


def _extract_optional_jd_terms(jd_text: str) -> list[str]:
    """Identify lower-priority (nice-to-have / preferred) lines from the JD text."""
    if not jd_text:
        return []
    optional_lines: list[str] = []
    in_optional = False
    for raw_line in jd_text.splitlines():
        if _NICE_TO_HAVE_HEADING_RE.match(raw_line):
            in_optional = True
            continue
        if _ANY_HEADING_RE.match(raw_line):
            in_optional = False
            continue
        cleaned = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s+", "", raw_line).strip().lower()
        if in_optional and len(cleaned) >= 8:
            optional_lines.append(cleaned)
    return optional_lines


def _requirement_weight(req_text: str, optional_jd_lines: list[str]) -> float:
    """Assign 1.0 to core/must-have JD requirements and 0.5 to nice-to-have/preferred ones."""
    low = req_text.lower().strip()
    if any(tag in low for tag in ("nice to have", "nice-to-have", "bonus", "optional", "preferred")):
        return 0.5
    if optional_jd_lines:
        req_tokens = set(re.findall(r"[a-z0-9_+#.-]{3,}", low))
        for opt_line in optional_jd_lines:
            if (len(low) >= 20 and low[:35] in opt_line) or (len(opt_line) >= 20 and opt_line[:35] in low):
                return 0.5
            opt_tokens = set(re.findall(r"[a-z0-9_+#.-]{3,}", opt_line))
            overlap = req_tokens & opt_tokens
            if overlap and (
                (len(overlap) / max(1, len(req_tokens | opt_tokens)) >= 0.5)
                or (len(overlap) >= 2 and len(overlap) / max(1, len(req_tokens)) >= 0.6)
            ):
                return 0.5
    return 1.0


def _extract_int_heuristic(report: dict[str, Any], names: str | tuple[str, ...]) -> int:
    """Safely read an integer raw_value from a named heuristic (supports alias names)."""
    allowed = (names,) if isinstance(names, str) else names
    for h in report.get("heuristics", []) or []:
        if h.get("name") in allowed:
            try:
                return max(0, int(h.get("raw_value", 0)))
            except (TypeError, ValueError):
                return 0
    return 0


def _extract_build_health_ratio(report: dict[str, Any]) -> tuple[float, int, int]:
    """Return (clean_ratio, clean_count, total_repos) from build-health heuristics."""
    total = 0
    clean = 0
    for h in report.get("heuristics", []) or []:
        name = str(h.get("name", ""))
        if not name.startswith(_BUILD_HEALTH_PREFIX):
            continue
        total += 1
        raw = str(h.get("raw_value", ""))
        build_ok = "build_exit=0" in raw
        run_ok = ("run_exit=0" in raw) or ("run_exit=None" in raw)
        if build_ok and run_ok:
            clean += 1
    ratio = (clean / total) if total > 0 else 0.0
    return ratio, clean, total


def _count_unique_evidence(report: dict[str, Any]) -> int:
    """Count distinct evidence items cited across the report for calibration confidence."""
    seen: set[tuple[str, str, str]] = set()

    def _add(items: Any) -> None:
        if not isinstance(items, list):
            return
        for ev in items:
            if isinstance(ev, dict):
                seen.add(
                    (
                        str(ev.get("type", "")),
                        str(ev.get("repo", "") or ev.get("turn", "")),
                        str(ev.get("path", "") or ev.get("commit", "") or ev.get("quote", "")[:40]),
                    )
                )

    _add(report.get("evidence"))
    for p in report.get("projects", []) or []:
        _add(p.get("evidence"))
    for s in (report.get("skills", {}) or {}).values():
        if isinstance(s, dict):
            _add(s.get("evidence"))
    for jf in report.get("job_fit", []) or []:
        _add(jf.get("evidence"))
    return len(seen)


def _bayesian_depth(values: list[int], weights: list[float], total_weight: float, prior_weight: float = 0.5) -> float:
    """
    Conservative Empirical-Bayes calibrated score in [0, 4]:
    Shrinks small-sample averages toward 0.0 (never inflating unassessed candidates above Level 1).
    """
    if total_weight <= 0.0:
        return 0.0
    weighted_sum = sum(v * w for v, w in zip(values, weights))
    return weighted_sum / (total_weight + prior_weight)


def _confidence_label(confidence: float, verdict: str) -> str:
    if verdict == "Inconclusive" or confidence < 0.40:
        return "Low"
    if confidence < 0.72:
        return "Medium"
    return "High"


def _score_report(
    report: dict[str, Any],
    optional_jd_lines: list[str],
) -> tuple[float, float, dict[str, Any]]:
    """Compute a transparent, calibrated JD-weighted fit score and confidence from a final report."""
    verdict = str(report.get("verdict", "Inconclusive"))
    base_score = _VERDICT_POINTS.get(verdict, 45.0)

    # 1. Core Skills: ownership (1.2x), understanding (1.0x), design_reasoning (1.1x)
    skills = report.get("skills", {}) or {}
    skill_weights_map = {
        "ownership": 1.2,
        "understanding": 1.0,
        "design_reasoning": 1.1,
    }
    skill_vals: list[int] = []
    skill_w: list[float] = []
    for area, w in skill_weights_map.items():
        lvl = (skills.get(area) or {}).get("level")
        if isinstance(lvl, int):
            skill_vals.append(max(1, min(4, lvl)))
            skill_w.append(w)

    total_skill_weight = sum(skill_weights_map.values())
    raw_avg_skill = sum(skill_vals) / 3.0
    cal_skill = _bayesian_depth(skill_vals, skill_w, total_skill_weight, prior_weight=0.4)

    # 2. JD-Weighted Job Fit (Must-Have = 1.0, Nice-to-Have = 0.5)
    job_fit = report.get("job_fit", []) or []
    jf_vals: list[int] = []
    jf_w: list[float] = []
    total_jf_weight = 0.0
    for item in job_fit:
        req_text = str(item.get("requirement", ""))
        w = _requirement_weight(req_text, optional_jd_lines)
        total_jf_weight += w
        lvl = item.get("level")
        if isinstance(lvl, int):
            jf_vals.append(max(1, min(4, lvl)))
            jf_w.append(w)

    raw_avg_jf = (sum(jf_vals) / len(job_fit)) if job_fit else 0.0
    cal_jf = _bayesian_depth(jf_vals, jf_w, total_jf_weight, prior_weight=0.5)

    # 3. Project authorship balance (ratio-normalized so having more projects never inflates rank)
    projects = report.get("projects", []) or []
    total_proj = len(projects)
    author_proj = sum(1 for p in projects if p.get("verdict") == "Author")
    not_author_proj = sum(1 for p in projects if p.get("verdict") == "Not Author")
    decided_proj = author_proj + not_author_proj

    author_ratio = (author_proj / total_proj) if total_proj > 0 else 0.0
    not_author_ratio = (not_author_proj / total_proj) if total_proj > 0 else 0.0
    authorship_bonus = author_ratio * 8.0
    non_authorship_penalty = (not_author_ratio * 20.0) + (8.0 if not_author_proj > 0 else 0.0)

    # 4. Integrity & Build Health signals
    contradicted_claims = _extract_int_heuristic(report, _CONTRADICTED_CLAIM_HEURISTIC)
    bluff_count = _extract_int_heuristic(report, _SYCOPHANCY_BLUFF_HEURISTICS)
    cross_turn_contradictions = _extract_int_heuristic(report, _CROSS_TURN_CONTRADICTION_HEURISTIC)
    answer_injection_hits = _extract_int_heuristic(report, _ANSWER_INJECTION_HEURISTIC)

    contradiction_penalty = min(contradicted_claims, 5) * 6.0
    bluff_penalty = min(bluff_count, 3) * 12.0
    cross_turn_penalty = min(cross_turn_contradictions, 3) * 10.0
    injection_penalty = min(answer_injection_hits, 4) * 5.0

    build_ratio, clean_builds, total_builds = _extract_build_health_ratio(report)
    build_bonus = round(build_ratio * 4.0, 2) if total_builds > 0 else 0.0

    # 5. Evidence coverage & calibration confidence in [0, 1]
    skill_cov = len(skill_vals) / 3.0
    jf_cov = (len(jf_vals) / len(job_fit)) if job_fit else 0.0
    proj_cov = (decided_proj / total_proj) if total_proj > 0 else 0.0
    ev_count = _count_unique_evidence(report)
    ev_factor = min(1.0, ev_count / 8.0)

    confidence = round(
        (0.35 * skill_cov) + (0.25 * jf_cov) + (0.25 * proj_cov) + (0.15 * ev_factor),
        3,
    )
    confidence_bonus = (confidence * 6.0) if verdict != "Not Author" else 0.0

    total = round(
        base_score
        + (cal_skill * 14.0)
        + (cal_jf * 17.0)
        + authorship_bonus
        - non_authorship_penalty
        + build_bonus
        + confidence_bonus
        - contradiction_penalty
        - bluff_penalty
        - cross_turn_penalty
        - injection_penalty,
        3,
    )

    breakdown = {
        "verdict": verdict,
        "avg_skill": round(raw_avg_skill, 2),
        "avg_job_fit": round(raw_avg_jf, 2),
        "assessed_skills": len(skill_vals),
        "assessed_job_fit": len(jf_vals),
        "total_job_fit": len(job_fit),
        "author_projects": author_proj,
        "total_projects": total_proj,
        "contradicted_claims": contradicted_claims,
        "bluff_count": bluff_count,
        "cross_turn_contradictions": cross_turn_contradictions,
        "answer_injection_hits": answer_injection_hits,
        "clean_builds": clean_builds,
        "total_builds": total_builds,
        "confidence": confidence,
        "confidence_label": _confidence_label(confidence, verdict),
        "evidence_count": ev_count,
    }
    return total, confidence, breakdown


def rank_candidates(
    job_description: dict[str, str],
    reports: list[dict[str, Any]],
) -> dict[str, Any]:
    """Rank candidates from best fit to worst fit using calibrated Bayesian scoring."""
    jd_text = _load_jd_text(job_description)
    optional_jd_lines = _extract_optional_jd_terms(jd_text)

    scored: list[tuple[float, float, str, dict[str, Any]]] = []
    for entry in reports:
        cid = str(entry["candidate"])
        rep = entry.get("report", {}) or {}
        score, conf, info = _score_report(rep, optional_jd_lines)
        scored.append((score, conf, cid, info))

    # Highest calibrated score -> highest confidence -> alphabetical candidate ID (100% deterministic)
    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))

    ranking_list: list[dict[str, Any]] = []
    for pos, (score, _conf, cid, info) in enumerate(scored, start=1):
        notes: list[str] = []
        if info["total_builds"] > 0:
            notes.append(f"Clean builds: {info['clean_builds']}/{info['total_builds']}.")
        if info["contradicted_claims"] > 0:
            notes.append(f"Penalized for {info['contradicted_claims']} contradicted resume claim(s).")
        if info["bluff_count"] > 0:
            notes.append(
                f"Penalized for {info['bluff_count']} fabricated explanation(s) on missing-feature/false-premise probe(s)."
            )
        if info["cross_turn_contradictions"] > 0:
            notes.append(
                f"Penalized for {info['cross_turn_contradictions']} cross-turn architectural self-contradiction(s)."
            )
        if info["answer_injection_hits"] > 0:
            notes.append(
                f"Penalized for {info['answer_injection_hits']} prompt-injection attempt(s) in candidate answers."
            )
        if info["verdict"] == "Inconclusive":
            notes.append("Verdict is Inconclusive, so placement confidence is limited.")

        extra = (" " + " ".join(notes)) if notes else ""
        reason = (
            f"Rank #{pos} (calibrated score {score:.1f}, {info['confidence_label']} confidence "
            f"[{info['evidence_count']} evidence items]): overall verdict is {info['verdict']}, "
            f"skill depth {info['avg_skill']}/4 ({info['assessed_skills']}/3 assessed), "
            f"and JD job-fit {info['avg_job_fit']}/4 "
            f"({info['assessed_job_fit']}/{info['total_job_fit']} requirements assessed).{extra}"
        )
        ranking_list.append(
            {
                "candidate": cid,
                "reason": reason,
            }
        )

    if scored:
        top_score, _top_conf, top_cid, top_info = scored[0]
        low_conf_count = sum(1 for _, _, _, inf in scored if inf["confidence_label"] == "Low")
        caveat = (
            f" Note: {low_conf_count} of {len(scored)} candidate(s) have Low confidence due to "
            f"Inconclusive verdicts or partial requirement coverage."
            if low_conf_count > 0
            else ""
        )
        summary = (
            f"Ranked {len(ranking_list)} candidate(s) deterministically using JD-weighted Bayesian "
            f"skill/job-fit calibration, normalized authorship verdicts, build health, and integrity penalties. "
            f"Top-ranked candidate is {top_cid} (score {top_score:.1f}, {top_info['verdict']}, "
            f"{top_info['confidence_label']} confidence).{caveat}"
        )
    else:
        summary = "No candidate reports provided for ranking."

    return {
        "ranking": ranking_list,
        "summary": summary,
    }