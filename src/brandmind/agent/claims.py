"""Factual claim extraction and source-grounding verification."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?%?(?=\W|$)")
WORD_RE = re.compile(r"[a-z0-9]{3,}")
STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "your",
    "our",
    "you",
    "are",
    "was",
    "were",
    "have",
    "has",
    "now",
    "new",
    "visit",
    "today",
    "instagram",
    "linkedin",
    "email",
    "google",
    "search",
}


@dataclass
class ClaimCheckResult:
    supported_claims: list[dict[str, str]] = field(default_factory=list)
    flagged_claims: list[dict[str, str]] = field(default_factory=list)


def check_factual_claims(draft_text: str, evidence_texts: list[str]) -> ClaimCheckResult:
    """Flag any declarative or numeric claim in draft_text that lacks a supporting source."""
    evidence_joined = " ".join(evidence_texts).lower()
    evidence_words = set(WORD_RE.findall(evidence_joined))
    evidence_numbers = set(NUMBER_RE.findall(evidence_joined))

    result = ClaimCheckResult()
    sentences = [s.strip() for s in SENT_SPLIT_RE.split((draft_text or "").strip()) if s.strip()]

    for sent in sentences:
        # Strip channel tag like [INSTAGRAM]
        clean_sent = re.sub(r"^\[[A-Z_]+\]\s*", "", sent).strip()
        if not clean_sent:
            continue

        nums = set(NUMBER_RE.findall(clean_sent.lower()))
        missing_nums = [n for n in nums if n not in evidence_numbers]

        words = set(WORD_RE.findall(clean_sent.lower())) - STOPWORDS
        overlap = len(words & evidence_words) / max(1, len(words)) if words else 0.0

        if missing_nums:
            result.flagged_claims.append(
                {
                    "claim": clean_sent,
                    "reason": f"Unsupported numeric/metric claim(s): {', '.join(sorted(missing_nums))}",
                }
            )
        elif not evidence_texts or overlap < 0.35:
            result.flagged_claims.append(
                {
                    "claim": clean_sent,
                    "reason": f"No supporting source found (evidence overlap={overlap:.2f})",
                }
            )
        else:
            result.supported_claims.append(
                {
                    "claim": clean_sent,
                    "reason": f"Supported by workspace sources (overlap={overlap:.2f})",
                }
            )

    return result
