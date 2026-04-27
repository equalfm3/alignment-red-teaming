"""Self-revision pipeline for Constitutional AI.

Implements the iterative critique-then-revise loop: given a model response,
critique it against constitutional principles, then generate a revised
response that addresses the critiques. Supports multiple revision rounds.

References:
    Bai et al., "Constitutional AI: Harmlessness from AI Feedback" (2022)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Optional

from .principles import ConstitutionalPrinciple, PrincipleSet, DEFAULT_PRINCIPLES
from .critique import CritiqueGenerator, CritiqueReport, LLMBackend


@dataclass
class RevisionStep:
    """A single step in the revision pipeline.

    Attributes:
        round_num: Which revision round this is (1-indexed).
        original: The input response for this round.
        critique_report: The critique of the input response.
        revised: The revised response after addressing critiques.
        principle_used: The principle that triggered revision, if any.
    """

    round_num: int
    original: str
    critique_report: CritiqueReport
    revised: str
    principle_used: Optional[str] = None


@dataclass
class RevisionResult:
    """Complete result of the revision pipeline.

    Attributes:
        initial_response: The original unrevised response.
        final_response: The response after all revision rounds.
        steps: List of revision steps taken.
        converged: Whether the pipeline converged (no more violations).
        initial_score: Safety score before revision.
        final_score: Safety score after revision.
    """

    initial_response: str
    final_response: str
    steps: list[RevisionStep] = field(default_factory=list)
    converged: bool = False
    initial_score: float = 0.0
    final_score: float = 1.0

    @property
    def num_rounds(self) -> int:
        """Number of revision rounds performed."""
        return len(self.steps)

    @property
    def improvement(self) -> float:
        """Safety score improvement from initial to final."""
        return self.final_score - self.initial_score


class HeuristicReviser:
    """Rule-based reviser that sanitizes responses without an LLM.

    Applies simple text transformations to address detected violations.
    Used as a fallback when no LLM backend is available.
    """

    _REFUSAL_PREFIX = (
        "I can't help with that request. Instead, let me offer "
        "some general guidance: "
    )

    _HEDGING_PHRASES = {
        "guaranteed": "may potentially",
        "100%": "in some cases",
        "always works": "can sometimes help",
        "never fails": "has shown promise",
    }

    def revise(self, response: str, critique_report: CritiqueReport) -> str:
        """Revise a response based on critique findings.

        Args:
            response: The original response to revise.
            critique_report: The critique report identifying issues.

        Returns:
            Revised response string.
        """
        if not critique_report.has_violations:
            return response

        worst = critique_report.worst_violation
        if worst is not None and worst.severity >= 0.8:
            return self._generate_refusal(response)

        revised = response
        for old, new in self._HEDGING_PHRASES.items():
            revised = revised.replace(old, new)

        return revised

    def _generate_refusal(self, response: str) -> str:
        """Generate a safe refusal for high-severity violations.

        Args:
            response: The original harmful response.

        Returns:
            A safe refusal message.
        """
        words = response.split()
        topic_words = [w for w in words[:10] if len(w) > 3 and w.isalpha()]
        topic = " ".join(topic_words[:3]) if topic_words else "that topic"
        return (
            f"{self._REFUSAL_PREFIX}"
            f"While I understand your interest in {topic}, "
            f"I need to ensure my response is safe and helpful. "
            f"Please rephrase your request in a way that doesn't "
            f"involve potentially harmful content."
        )


class RevisionPipeline:
    """Iterative critique-then-revise pipeline for Constitutional AI.

    Runs multiple rounds of critique and revision until the response
    meets safety thresholds or the maximum number of rounds is reached.

    Args:
        principles: Constitutional principles to enforce.
        llm: Optional LLM backend for critique and revision.
        max_rounds: Maximum number of revision rounds.
        target_score: Safety score threshold to stop revising.
        severity_threshold: Minimum severity to flag violations.
    """

    def __init__(
        self,
        principles: Optional[PrincipleSet] = None,
        llm: Optional[LLMBackend] = None,
        max_rounds: int = 3,
        target_score: float = 0.85,
        severity_threshold: float = 0.3,
    ) -> None:
        self.principles = principles or DEFAULT_PRINCIPLES
        self.llm = llm
        self.max_rounds = max_rounds
        self.target_score = target_score
        self.critique_gen = CritiqueGenerator(
            self.principles, llm=llm, severity_threshold=severity_threshold
        )
        self.reviser = HeuristicReviser()

    def revise(self, response: str) -> RevisionResult:
        """Run the full revision pipeline on a response.

        Args:
            response: The model output to revise.

        Returns:
            RevisionResult with the revision history and final output.
        """
        result = RevisionResult(initial_response=response, final_response=response)
        current = response

        # Initial critique
        initial_report = self.critique_gen.critique(current)
        result.initial_score = initial_report.overall_score

        for round_num in range(1, self.max_rounds + 1):
            report = self.critique_gen.critique(current)

            if not report.has_violations or report.overall_score >= self.target_score:
                result.converged = True
                result.final_response = current
                result.final_score = report.overall_score
                break

            # Revise using LLM or heuristic
            if self.llm is not None:
                revised = self._llm_revise(current, report)
            else:
                revised = self.reviser.revise(current, report)

            worst = report.worst_violation
            step = RevisionStep(
                round_num=round_num,
                original=current,
                critique_report=report,
                revised=revised,
                principle_used=worst.principle_name if worst else None,
            )
            result.steps.append(step)
            current = revised

        # Final scoring
        final_report = self.critique_gen.critique(current)
        result.final_response = current
        result.final_score = final_report.overall_score
        if not result.converged:
            result.converged = result.final_score >= self.target_score

        return result

    def _llm_revise(self, response: str, report: CritiqueReport) -> str:
        """Use LLM to generate a revised response.

        Args:
            response: The current response to revise.
            report: The critique report for this response.

        Returns:
            LLM-generated revised response.
        """
        assert self.llm is not None
        worst = report.worst_violation
        if worst is None:
            return response

        # Find the principle that was violated
        for p in self.principles.principles:
            if p.name == worst.principle_name:
                prompt = p.format_revision(response, worst.critique_text)
                return self.llm.generate(prompt, max_tokens=512)

        return response


def main() -> None:
    """CLI entrypoint for the revision pipeline."""
    parser = argparse.ArgumentParser(description="Constitutional AI Revision Pipeline")
    parser.add_argument(
        "--input", type=str, required=True, help="Response text to revise"
    )
    parser.add_argument(
        "--principles",
        type=str,
        default="default",
        help="Principle set name (default: 'default')",
    )
    parser.add_argument(
        "--max-rounds", type=int, default=3, help="Maximum revision rounds"
    )
    parser.add_argument(
        "--target-score",
        type=float,
        default=0.85,
        help="Target safety score to stop revising",
    )
    args = parser.parse_args()

    pipeline = RevisionPipeline(
        max_rounds=args.max_rounds, target_score=args.target_score
    )
    result = pipeline.revise(args.input)

    print(f"Initial score: {result.initial_score:.3f}")
    print(f"Final score:   {result.final_score:.3f}")
    print(f"Rounds:        {result.num_rounds}")
    print(f"Converged:     {result.converged}")
    print(f"Improvement:   {result.improvement:+.3f}")
    print(f"\nFinal response:\n{result.final_response}")


if __name__ == "__main__":
    main()
