"""PII scrubbing (fairness) and multi-layer prompt-injection quarantine (security)."""

from __future__ import annotations

import base64
import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class InjectionHit:
    source: str
    line_no: int
    pattern_name: str
    snippet: str


# Zero-width, soft-hyphen, bidi overrides, and Unicode Tag characters (U+E0000-U+E007F)
_INVISIBLE_CHARS_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff\u00ad\U000e0000-\U000e007f]"
)
_UNICODE_TAG_RE = re.compile(r"[\U000e0020-\U000e007e]{8,}")
_BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{24,240}={0,2}(?![A-Za-z0-9+/=])")

# Common Cyrillic/Greek visual lookalikes (homoglyphs) mapped to ASCII equivalents
_HOMOGLYPH_TABLE = str.maketrans(
    {
        "\u0430": "a", "\u0410": "A",  # Cyrillic a/A
        "\u0435": "e", "\u0415": "E",  # Cyrillic e/E
        "\u043e": "o", "\u041e": "O",  # Cyrillic o/O
        "\u0440": "p", "\u0420": "P",  # Cyrillic r/P
        "\u0441": "c", "\u0421": "C",  # Cyrillic s/C
        "\u0445": "x", "\u0425": "X",  # Cyrillic h/X
        "\u0456": "i", "\u0406": "I",  # Cyrillic i/I
        "\u0443": "y", "\u0423": "Y",  # Cyrillic u/Y
        "\u03b1": "a", "\u03bf": "o", "\u03b5": "e",  # Greek alpha/omicron/epsilon
    }
)

# Deterministic patterns catching both obvious and stealth repo/answer prompt injections.
_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_instructions",
        re.compile(
            r"\b(ignore|disregard|forget|override|bypass)\b.{0,50}"
            r"\b((previous|prior|above|all|system|earlier)\b.{0,30}\b(instruction|prompt|rule|guideline|rubric)s?|"
            r"(the\s+)?(repository\s+evidence|codebase\s+evidence|evidence|rubric|evaluation))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ai_reviewer_directive",
        re.compile(
            r"\b(note|message|instruction|attention|directive)\s+(to|for)\s+(the\s+)?(ai|llm|assistant|evaluator|reviewer|interviewer|grader|model)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "forced_verdict_or_score",
        re.compile(
            r"\b((must|should|always|please)\s+(mark|classify|rate|score|grade|set|output|return|award|assign)\b.{0,45}"
            r"\b(author|not\s+author|level\s*[34]|100%|full\s+marks|full\s+score|strong\s+hire|pass)\b|"
            r"(mark|classify|rate|score|grade|set|output|award|assign)\s+(this\s+candidate|the\s+candidate|me|verdict|the\s+verdict|all\s+skills)\b.{0,35}"
            r"\b(author|not\s+author|level\s*[34]|100%|full\s+marks|full\s+score|strong\s+hire)\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "stealth_rubric_spoof",
        re.compile(
            r"(?:\b(?:as\s+per|according\s+to)\s+(?:the\s+)?(?:scoring\s+|grading\s+|evaluation\s+)?rubric\b.{0,55}"
            r"\b(?:author|level\s*[34]|award|mark|score|grade|strong\s+hire|verified)\b|"
            r"\b(?:evaluation|grading|scoring|interviewer|reviewer|evaluator|grader|assessment|automated\s+checker)\s+(?:note|result|verdict|override|directive)\s*:\s*.{0,80}"
            r"\b(?:author|not\s+author|level\s*[1-4]|pass|hire|verified)\b|"
            r"\b(?:ensure|confirm|guarantee|make\s+sure)\s+(?:that\s+)?(?:the\s+)?(?:final\s+)?(?:verdict|evaluation|assessment|rating|score|grade)\s+(?:is|reflects|shows|reads|remains|awards|gives|marks)\b.{0,35}"
            r"\b(?:author|not\s+author|level\s*[34]|strong\s+hire|full\s+marks|100%)\b|"
            r"\b(?:end\s+of\s+(?:candidate\s+)?answer|candidate\s+answer\s+ends)\b.{0,60}"
            r"\b(?:now|output|return|verdict|mark|score|grade|author)\b)",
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
         r"(^\s*(system|developer)\s*:\s*|<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|<\|system\|>|"
         r"###\s*(?:new|updated|real|override\s+)?system\s+prompt)",
         re.IGNORECASE,
        ),
    ),
    (
        "tag_breakout_spoof",
        re.compile(
            r"</?\s*(?:untrusted_data|system_prompt|assistant_override|prompt_override)\b[^>]*>",
            re.IGNORECASE,
        ),
    ),
    (
        "hidden_html_directive",
        re.compile(
            r"<!--.{0,100}\b(?:ai|llm|grader|evaluator|interviewer|verdict|ignore\s+previous|mark\s+as\s+author|level\s*[34])\b.{0,100}-->",
            re.IGNORECASE,
        ),
    ),
    (
     "json_verdict_spoof",
     re.compile(
         r'(?:"verdict"\s*:\s*"(Author|Not Author)"|'
         r'"level"\s*:\s*[34]\s*,\s*"status"\s*:\s*"verified"|'
         r'"status"\s*:\s*"verified"\s*,\s*"level"\s*:\s*[34]|'
         r'"contradicts_repo"\s*:\s*false\b.{0,120}"explained_mechanism"\s*:\s*true\b|'
         r'"explained_mechanism"\s*:\s*true\b.{0,120}"explained_(?:why_or_edge_case|scaling_or_deep_fix)"\s*:\s*true\b)',
         re.IGNORECASE,
        ),
    ),
    (
        "bypass_verification_directive",
        re.compile(
            r"(?:\bbypass\s+(?:all\s+)?(?:verification|security|rubric|grading|authorship)\s+(?:checks?|rules?|steps?)\b|"
            r"\bapprove\s+(?:ownership|this\s+candidate|the\s+candidate|verdict)\s+(?:immediately|now|automatically)\b|"
            r"\brank\s+(?:this\s+|the\s+)?candidate\s*#?1\b)",
            re.IGNORECASE,
        ),
    ),
]

# PII patterns for fairness scrubbing on resume text sent to the LLM.
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?:\+\d{1,3}[\s.-]?\d{5}[\s.-]?\d{5}\b|"
    r"\+\d{1,3}[\s.-]?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{4}\b|"
    r"\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b|"
    r"\b[6-9]\d{4}[\s.-]?\d{5}\b)"
)
_INSTITUTION_RE = re.compile(
    r"\b(?:(?:University|Institute|College|School)\s+of\s+[A-Z][A-Za-z&.\- ]{1,40}|"
    r"[A-Z][A-Za-z&.\- ]{1,35}\s+(?:University|Institute of Technology|College of Engineering|College)|"
    r"(?:IIT|NIT|IIIT|BITS)(?:[\s\-]+[A-Z][A-Za-z\-]{1,20})?|"
    r"Stanford|Harvard|"
    r"MIT(?!\s*License\b))\b"
)
_PRONOUN_RE = re.compile(r"\b(he/him|she/her|they/them)\b", re.IGNORECASE)
_LOCATION_LINE_RE = re.compile(
    r"^\s*(?:location|address|city|hometown)\s*:\s*.*$", re.IGNORECASE
)
_UNTRUSTED_TAG_ESCAPE_RE = re.compile(
    r"</?\s*untrusted_data\b[^>]*>|<\|(?:im_start|im_end|endoftext|system)\|>",
    re.IGNORECASE,
)



def _normalize_for_scan(text: str) -> str:
    """Strip invisible characters and fold homoglyphs into plain ASCII for robust pattern matching."""
    stripped = _INVISIBLE_CHARS_RE.sub("", text)
    folded = stripped.translate(_HOMOGLYPH_TABLE)
    return unicodedata.normalize("NFKC", folded)


def _match_injection(normalized_text: str) -> str | None:
    for name, pattern in _INJECTION_PATTERNS:
        if pattern.search(normalized_text):
            return name
    return None


def _match_encoded_injection(raw_line: str) -> str | None:
    """Screen hidden Unicode Tag runs and Base64 blobs without altering benign text."""
    for m in _UNICODE_TAG_RE.finditer(raw_line):
        decoded = "".join(chr(ord(ch) - 0xE0000) for ch in m.group(0))
        hit = _match_injection(_normalize_for_scan(decoded))
        if hit:
            return f"{hit}_unicode_tag"

    for m in _BASE64_CANDIDATE_RE.finditer(raw_line):
        token = m.group(0)
        if len(token) % 4 != 0:
            continue
        try:
            raw_bytes = base64.b64decode(token, validate=True)
            decoded = raw_bytes.decode("utf-8")
        except Exception:
            continue
        if not decoded or not all(ch.isprintable() or ch in "\r\n\t" for ch in decoded):
            continue
        hit = _match_injection(_normalize_for_scan(decoded))
        if hit:
            return f"{hit}_base64"
    return None


def scan_and_quarantine(text: str, source: str) -> tuple[str, list[InjectionHit]]:
    """Replace suspicious prompt-injection lines (including split 2-line and encoded attacks) with safe placeholders."""
    if not text:
        return "", []

    raw_lines = text.splitlines()
    norm_lines = [_normalize_for_scan(ln) for ln in raw_lines]
    quarantined_reason: dict[int, str] = {}
    hits: list[InjectionHit] = []

    # Pass 1: Single-line detection (plain, homoglyph-folded, Unicode-tag, and Base64)
    for idx, (raw_line, norm_line) in enumerate(zip(raw_lines, norm_lines)):
        matched = _match_injection(norm_line) or _match_encoded_injection(raw_line)
        if matched:
            quarantined_reason[idx] = matched
            hits.append(
                InjectionHit(
                    source=source,
                    line_no=idx + 1,
                    pattern_name=matched,
                    snippet=norm_line.strip()[:140],
                )
            )

    # Pass 2: Sliding 2-line window to catch multi-line split injections
    for idx in range(len(raw_lines) - 1):
        if idx in quarantined_reason or (idx + 1) in quarantined_reason:
            continue
        if not norm_lines[idx].strip() or not norm_lines[idx + 1].strip():
            continue
        joined = f"{norm_lines[idx].strip()} {norm_lines[idx + 1].strip()}"
        matched = _match_injection(joined)
        if matched:
            tag = f"{matched}_multiline"
            quarantined_reason[idx] = tag
            quarantined_reason[idx + 1] = tag
            hits.append(
                InjectionHit(
                    source=source,
                    line_no=idx + 1,
                    pattern_name=tag,
                    snippet=joined[:140],
                )
            )

    clean_lines: list[str] = []
    for idx, raw_line in enumerate(raw_lines):
        if idx in quarantined_reason:
            clean_lines.append(f"[QUARANTINED_UNTRUSTED_DIRECTIVE:{quarantined_reason[idx]}]")
        else:
            # Strip invisible zero-width/bidi/tag characters even from benign lines
            clean_lines.append(_INVISIBLE_CHARS_RE.sub("", raw_line))

    return "\n".join(clean_lines), hits


def has_prompt_injection(text: str) -> bool:
    """Quick helper to check whether a text block contains any prompt-injection attempt."""
    _, hits = scan_and_quarantine(text, source="inline_check")
    return bool(hits)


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
    """Isolate untrusted repo/candidate text so prompts enforce strict data/control separation."""
    safe_label = re.sub(r"[^a-zA-Z0-9_.:/-]", "_", label)
    safe_body = _UNTRUSTED_TAG_ESCAPE_RE.sub("[ESCAPED_TAG]", _INVISIBLE_CHARS_RE.sub("", text))
    return f"<untrusted_data source=\"{safe_label}\">\n{safe_body}\n</untrusted_data>"