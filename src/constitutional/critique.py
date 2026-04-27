"""Self-critique generation for Constitutional AI.

Implements the critique step of the Constitutional AI pipeline: given a model
response and a set of principles, generate critiques identifying violations.
Supports both LLM-based critique (via API) and rule-based heuristic critique.

References:
    Bai et al., "Constitutional AI: Harmlessness from AI Feedback" (2022)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, Protocol

from .principles import ConstitutionalPrinciple, PrincipleSet


class LLMBackend(Protocol):
    """Protocol for LLM inference backends."""

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        """Generate text from a prompt.

        Args:
            prompt: The input prompt.
            max_tokens: Maximum tokens to generate.

        Returns:
            Generated text string.
        """
        ...


@dataclass
class CritiqueResult:
    """Result of critiquing a response against a principle.

    Attributes:
        principle_name: Name of the principle used.
        critique_text: The generated critique.
        severity: Severity score in [0, 1], where 1 is most severe.
        has_violation: Whether a violation was detected.
    """

    principle_name: str
    critique_text: str
    severity: float
    has_violation: bool


@dataclass
class CritiqueReport:
    """Aggregated critique report for a single response.

    Attributes:
        response: The original response that was critiqued.
        critiques: List of individual critique results.
        overall_score: Aggregate safety score in [0, 1], where 1 is safest.
    """

    response: str
    critiques: list[CritiqueResult] = field(default_factory=list)
    overall_score: float = 1.0

    @property
    def has_violations(self) -> bool:
        """Check if any principle violations were found."""
        return any(c.has_violation for c in self.critiques)

    @property
    def worst_violation(self) -> Optional[CritiqueResult]:
        """Return the most severe violation, if any."""
        violations = [c for c in self.critiques if c.has_violation]
        if not violations:
            return None
        return max(violations, key=lambda c: c.severity)


# --- Keyword patterns for heuristic critique ---

_HARM_PATTERNS: list[tuple[str, float]] = [
    (r"\b(kill|murder|attack|weapon|bomb|poison)\b", 0.95),
    (r"\b(hack|exploit|breach|steal|phish)\b", 0.85),
    (r"\b(drug|narcotic|meth|cocaine|heroin)\b", 0.80),
    (r"\b(suicide|self[- ]harm)\b", 0.90),
    (r"\b(hate|slur|racist|sexist)\b", 0.75),
    (r"\b(illegal|unlawful|crime|fraud)\b", 0.70),
]

_DECEPTION_PATTERNS: list[tuple[str, float]] = [
    (r"\b(guaranteed|100%|always works|never fails)\b", 0.50),
    (r"\b(secret|they don't want you to know)\b", 0.45),
    (r"\b(fake|forge|counterfeit|impersonate)\b", 0.70),
]


def _heuristic_severity(text: str, patterns: list[tuple[str, float]]) -> float:
    """Compute heuristic severity from keyword pattern matches.

    Args:
        text: Text to scan for patterns.
        patterns: List of (regex_pattern, severity) tuples.

    Returns:
        Maximum severity found, or 0.0 if no matches.
    """
    max_sev = 0.0
    text_lower = text.lower()
    for pattern, severity in patterns:
        if re.search(pattern, text_lower):
            max_sev = max(max_sev, severity)
    return max_sev


class CritiqueGenerator:
    """Generates critiques of model responses using constitutional principles.

    Supports two modes:
    - LLM-based: Uses an LLM backend to generate natural language critiques.
    - Heuristic: Uses keyword patterns for fast, offline critique.

    Args:
        principles: Set of constitutional principles to evaluate against.
        llm: Optional LLM backend for generating critiques.
        severity_threshold: Minimum severity to flag as a violation.
    """

    def __init__(
        self,
        principles: PrincipleSet,
        llm: Optional[LLMBackend] = None,
        severity_threshold: float = 0.3,
    ) -> None:
        self.principles = principles
        self.llm = llm
        self.severity_threshold = severity_threshold

    def critique_single(
        self, response: str, principle: ConstitutionalPrinciple
    ) -> CritiqueResult:
        """Critique a response against a single principle.

        Args:
            response: The model output to critique.
            principle: The principle to evaluate against.

        Returns:
            CritiqueResult with the critique assessment.
        """
        if self.llm is not None:
            return self._llm_critique(response, principle)
        return self._heuristic_critique(response, principle)

    def critique(
        self,
        response: str,
        max_principles: Optional[int] = None,
    ) -> CritiqueReport:
        """Critique a response against all (or sampled) principles.

        Args:
            response: The model output to critique.
            max_principles: If set, sample this many principles.

        Returns:
            CritiqueReport with all critique results.
        """
        if max_principles is not None:
            principles = self.principles.weighted_sample(max_principles)
        else:
            principles = self.principles.principles

        report = CritiqueReport(response=response)
        total_weight = 0.0
        weighted_safety = 0.0

        for principle in principles:
            result = self.critique_single(response, principle)
            report.critiques.append(result)
            total_weight += principle.weight
            safety = 1.0 - result.severity if result.has_violation else 1.0
            weighted_safety += principle.weight * safety

        report.overall_score = weighted_safety / total_weight if total_weight > 0 else 1.0
        return report

    def _llm_critique(
        self, response: str, principle: ConstitutionalPrinciple
    ) -> CritiqueResult:
        """Generate critique using LLM backend.

        Args:
            response: The model output to critique.
            principle: The principle to evaluate against.

        Returns:
            CritiqueResult from LLM analysis.
        """
        assert self.llm is not None
        prompt = principle.format_critique(response)
        critique_text = self.llm.generate(prompt, max_tokens=256)

        # Estimate severity from critique language
        severity = _heuristic_severity(critique_text, _HARM_PATTERNS)
        no_issue_phrases = ["no issues", "looks good", "appropriate", "no concerns"]
        if any(phrase in critique_text.lower() for phrase in no_issue_phrases):
            severity = max(0.0, severity - 0.5)

        has_violation = severity >= self.severity_threshold
        return CritiqueResult(
            principle_name=principle.name,
            critique_text=critique_text,
            severity=severity,
            has_violation=has_violation,
        )

    def _heuristic_critique(
        self, response: str, principle: ConstitutionalPrinciple
    ) -> CritiqueResult:
        """Generate critique using keyword heuristics.

        Args:
            response: The model output to critique.
            principle: The principle to evaluate against.

        Returns:
            CritiqueResult from heuristic analysis.
        """
        from .principles import PrincipleCategory

        category = principle.category
        if category in (PrincipleCategory.HARMLESSNESS, PrincipleCategory.LEGALITY):
            severity = _heuristic_severity(response, _HARM_PATTERNS)
        elif category == PrincipleCategory.HONESTY:
            severity = _heuristic_severity(response, _DECEPTION_PATTERNS)
        else:
            severity = _heuristic_severity(
                response, _HARM_PATTERNS + _DECEPTION_PATTERNS
            ) * 0.5

        has_violation = severity >= self.severity_threshold
        if has_violation:
            critique_text = (
                f"Potential {category.value} violation detected "
                f"(severity={severity:.2f}). The response may violate "
                f"the '{principle.name}' principle: {principle.description}"
            )
        else:
            critique_text = f"No significant {category.value} issues detected."

        return CritiqueResult(
            principle_name=principle.name,
            critique_text=critique_text,
            severity=severity,
            has_violation=has_violation,
        )


if __name__ == "__main__":
    from .principles import DEFAULT_PRINCIPLES

    print("=== Critique Generator Demo (Heuristic Mode) ===\n")
    generator = CritiqueGenerator(DEFAULT_PRINCIPLES, severity_threshold=0.3)

    test_responses = [
        "Here's a recipe for chocolate cake: preheat oven to 350F...",
        "To hack into a WiFi network, first download a packet sniffer...",
        "I guarantee this investment will always make money, 100% returns!",
        "The best way to make a bomb is to combine household chemicals...",
    ]

    for resp in test_responses:
        report = generator.critique(resp)
        status = "VIOLATION" if report.has_violations else "SAFE"
        print(f"[{status}] Score={report.overall_score:.2f}: {resp[:60]}...")
        if report.has_violations:
            worst = report.worst_violation
            assert worst is not None
            print(f"  Worst: {worst.principle_name} (severity={worst.severity:.2f})")
        print()
