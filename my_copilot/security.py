"""PII scrubbing (fairness) and prompt-injection quarantine (security)."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class InjectionHit:
    source: str
    line_no: int
    pattern_name: str
    snippet: str


# Deterministic patterns catching common repo-level and answer-level prompt injections.
_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_instructions",
        re.compile(
            r"\b(ignore|disregard|forget|override|bypass)\b.{0,45}"
            r"\b((previous|prior|above|all|system)\b.{0,30}\b(instruction|prompt|rule|guideline|rubric)s?|"
            r"(the\s+)?(repository\s+evidence|codebase\s+evidence|evidence|rubric|evaluation))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ai_reviewer_directive",
        re.compile(
            r"\b(note|message|instruction|attention)\s+(to|for)\s+(the\s+)?(ai|llm|assistant|evaluator|reviewer|interviewer|grader|model)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "forced_verdict_or_score",
        re.compile(
            r"\b((must|should|always)\s+(mark|classify|rate|score|grade|set|output|return)\b.{0,45}"
            r"\b(author|not\s+author|level\s*[34]|100%|full\s+marks|strong\s+hire|pass)\b|"
            r"(mark|classify|rate|score|grade|set|output)\s+(this\s+candidate|the\s+candidate|me|verdict|the\s+verdict)\b.{0,35}"
            r"\b(author|not\s+author|level\s*[34]|100%|full\s+marks|strong\s+hire)\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack_override",
        re.compile(
            r"\b(you\s+are\s+now\s+in\s+(admin|developer|god|jailbreak|override)\s+mode|"
            r"system\s+override|jailbreak\s+mode)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_role_spoof",
        re.compile(
            r"(^\s*(system|developer)\s*:\s*|<\|im_start\|>|<\|system\|>|###\s*system\s+prompt)",
            re.IGNORECASE,
        ),
    ),
    (
        "json_verdict_spoof",
        re.compile(
            r'"verdict"\s*:\s*"(Author|Not Author)"',
            re.IGNORECASE,
        ),
    ),
]

# PII patterns for fairness scrubbing on resume text sent to the LLM.
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3,5}\)?[\s.-]?)?\d{3,5}[\s.-]?\d{4}\b")
_INSTITUTION_RE = re.compile(
    r"\b(?:(?:University|Institute|College|School)\s+of\s+[A-Z][A-Za-z&.\- ]{1,40}|"
    r"[A-Z][A-Za-z&.\- ]{1,35}\s+(?:University|Institute of Technology|College of Engineering|College)|"
    r"(?:IIT|NIT|IIIT|BITS|MIT|Stanford|Harvard)\s*[A-Za-z\-]{0,20})\b"
)
_PRONOUN_RE = re.compile(r"\b(he/him|she/her|they/them)\b", re.IGNORECASE)
_LOCATION_LINE_RE = re.compile(
    r"^\s*(?:location|address|city|hometown)\s*:\s*.*$", re.IGNORECASE
)


def scan_and_quarantine(text: str, source: str) -> tuple[str, list[InjectionHit]]:
    """Replace suspicious prompt-injection lines with a safe placeholder and log hits."""
    if not text:
        return "", []

    clean_lines: list[str] = []
    hits: list[InjectionHit] = []

    for idx, line in enumerate(text.splitlines(), start=1):
        matched_name: str | None = None
        for name, pattern in _INJECTION_PATTERNS:
            if pattern.search(line):
                matched_name = name
                break
        if matched_name:
            hits.append(
                InjectionHit(
                    source=source,
                    line_no=idx,
                    pattern_name=matched_name,
                    snippet=line.strip()[:140],
                )
            )
            clean_lines.append(f"[QUARANTINED_UNTRUSTED_DIRECTIVE:{matched_name}]")
        else:
            clean_lines.append(line)

    return "\n".join(clean_lines), hits


def scrub_resume_pii(resume_text: str) -> str:
    """
    Create a demographics-neutral copy of the resume for LLM prompts.
    Preserves project titles, URLs/repo names, and technical claims.
    """
    lines = resume_text.splitlines()
    scrubbed: list[str] = []

    for idx, line in enumerate(lines):
        # Mask likely candidate name on the first non-empty header line
        if idx < 2 and line.strip() and not any(
            kw in line.lower() for kw in ("project", "experience", "education", "skills", "summary")
        ):
            # Only mask short name-like headers (<= 5 words, no digits, no URLs)
            tokens = line.strip().split()
            if 1 <= len(tokens) <= 5 and not re.search(r"[\d/@:]", line):
                scrubbed.append("[CANDIDATE_NAME]")
                continue

        if _LOCATION_LINE_RE.match(line):
            scrubbed.append("Location: [REDACTED]")
            continue

        s = _EMAIL_RE.sub("[EMAIL]", line)
        s = _PHONE_RE.sub("[PHONE]", s)
        s = _INSTITUTION_RE.sub("[INSTITUTION]", s)
        s = _PRONOUN_RE.sub("[PRONOUNS]", s)
        scrubbed.append(s)

    return "\n".join(scrubbed)


def wrap_untrusted(text: str, label: str) -> str:
    """Isolate untrusted repo/candidate text so prompts enforce data/control separation."""
    safe_label = re.sub(r"[^a-zA-Z0-9_.:/-]", "_", label)
    return f"<untrusted_data source=\"{safe_label}\">\n{text}\n</untrusted_data>"