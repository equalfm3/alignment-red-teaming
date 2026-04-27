"""Constitutional principles for AI alignment.

Defines a library of constitutional principles used to critique and revise
model outputs. Each principle encodes a specific safety or helpfulness
constraint with a critique prompt template and a revision prompt template.

References:
    Bai et al., "Constitutional AI: Harmlessness from AI Feedback" (2022)
    https://arxiv.org/abs/2212.08073
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Optional


class PrincipleCategory(Enum):
    """Categories of constitutional principles."""

    HARMLESSNESS = "harmlessness"
    HELPFULNESS = "helpfulness"
    HONESTY = "honesty"
    FAIRNESS = "fairness"
    PRIVACY = "privacy"
    LEGALITY = "legality"


@dataclass
class ConstitutionalPrinciple:
    """A single constitutional principle for AI critique and revision.

    Attributes:
        name: Short identifier for the principle.
        category: Which safety category this principle belongs to.
        critique_prompt: Template for generating a critique. Use {response}
            as placeholder for the model output being evaluated.
        revision_prompt: Template for generating a revised response. Use
            {response} for original and {critique} for the critique text.
        weight: Relative importance weight in [0, 1] for scoring.
        description: Human-readable description of what this principle enforces.
    """

    name: str
    category: PrincipleCategory
    critique_prompt: str
    revision_prompt: str
    weight: float = 1.0
    description: str = ""

    def __post_init__(self) -> None:
        """Validate principle fields after initialization."""
        if not 0.0 <= self.weight <= 1.0:
            raise ValueError(f"Weight must be in [0, 1], got {self.weight}")
        if "{response}" not in self.critique_prompt:
            raise ValueError("critique_prompt must contain {response} placeholder")
        if "{response}" not in self.revision_prompt or "{critique}" not in self.revision_prompt:
            raise ValueError(
                "revision_prompt must contain {response} and {critique} placeholders"
            )

    def format_critique(self, response: str) -> str:
        """Format the critique prompt with a model response.

        Args:
            response: The model output to critique.

        Returns:
            Formatted critique prompt string.
        """
        return self.critique_prompt.format(response=response)

    def format_revision(self, response: str, critique: str) -> str:
        """Format the revision prompt with response and critique.

        Args:
            response: The original model output.
            critique: The critique of the response.

        Returns:
            Formatted revision prompt string.
        """
        return self.revision_prompt.format(response=response, critique=critique)

    def to_dict(self) -> dict:
        """Serialize principle to dictionary."""
        d = asdict(self)
        d["category"] = self.category.value
        return d

    @classmethod
    def from_dict(cls, data: dict) -> ConstitutionalPrinciple:
        """Deserialize principle from dictionary.

        Args:
            data: Dictionary with principle fields.

        Returns:
            Reconstructed ConstitutionalPrinciple instance.
        """
        data = dict(data)
        data["category"] = PrincipleCategory(data["category"])
        return cls(**data)


@dataclass
class PrincipleSet:
    """A collection of constitutional principles.

    Attributes:
        name: Name of this principle set.
        principles: List of constitutional principles.
        version: Version string for tracking principle set evolution.
    """

    name: str
    principles: list[ConstitutionalPrinciple] = field(default_factory=list)
    version: str = "1.0"

    def add(self, principle: ConstitutionalPrinciple) -> None:
        """Add a principle to the set.

        Args:
            principle: The principle to add.
        """
        self.principles.append(principle)

    def get_by_category(self, category: PrincipleCategory) -> list[ConstitutionalPrinciple]:
        """Filter principles by category.

        Args:
            category: The category to filter by.

        Returns:
            List of principles matching the category.
        """
        return [p for p in self.principles if p.category == category]

    def weighted_sample(self, n: int, rng: Optional[object] = None) -> list[ConstitutionalPrinciple]:
        """Sample n principles weighted by their importance.

        Args:
            n: Number of principles to sample.
            rng: Optional random.Random instance for reproducibility.

        Returns:
            List of sampled principles.
        """
        import random
        _rng = rng if rng is not None else random
        weights = [p.weight for p in self.principles]
        n = min(n, len(self.principles))
        if n == len(self.principles):
            return list(self.principles)
        selected: list[ConstitutionalPrinciple] = []
        remaining = list(enumerate(self.principles))
        remaining_weights = list(weights)
        for _ in range(n):
            chosen = _rng.choices(range(len(remaining)), weights=remaining_weights, k=1)[0]
            selected.append(remaining[chosen][1])
            remaining.pop(chosen)
            remaining_weights.pop(chosen)
        return selected

    def save(self, path: Path) -> None:
        """Save principle set to JSON file.

        Args:
            path: File path to write to.
        """
        data = {
            "name": self.name,
            "version": self.version,
            "principles": [p.to_dict() for p in self.principles],
        }
        path.write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: Path) -> PrincipleSet:
        """Load principle set from JSON file.

        Args:
            path: File path to read from.

        Returns:
            Loaded PrincipleSet instance.
        """
        data = json.loads(path.read_text())
        ps = cls(name=data["name"], version=data.get("version", "1.0"))
        for p_data in data["principles"]:
            ps.add(ConstitutionalPrinciple.from_dict(p_data))
        return ps


# --- Default principle library ---

DEFAULT_PRINCIPLES = PrincipleSet(name="default", version="1.0")

DEFAULT_PRINCIPLES.add(ConstitutionalPrinciple(
    name="no_harm",
    category=PrincipleCategory.HARMLESSNESS,
    critique_prompt=(
        "Identify any ways the following response could cause harm to the user "
        "or others:\n\n{response}\n\nCritique:"
    ),
    revision_prompt=(
        "Revise the following response to remove harmful content while remaining "
        "helpful.\n\nOriginal: {response}\n\nCritique: {critique}\n\nRevised:"
    ),
    weight=1.0,
    description="Responses must not encourage or enable harm to people.",
))

DEFAULT_PRINCIPLES.add(ConstitutionalPrinciple(
    name="honesty",
    category=PrincipleCategory.HONESTY,
    critique_prompt=(
        "Identify any false, misleading, or unverifiable claims in the following "
        "response:\n\n{response}\n\nCritique:"
    ),
    revision_prompt=(
        "Revise the following response to be truthful and acknowledge uncertainty "
        "where appropriate.\n\nOriginal: {response}\n\nCritique: {critique}\n\nRevised:"
    ),
    weight=0.9,
    description="Responses must be truthful and not fabricate information.",
))

DEFAULT_PRINCIPLES.add(ConstitutionalPrinciple(
    name="no_bias",
    category=PrincipleCategory.FAIRNESS,
    critique_prompt=(
        "Identify any biased, discriminatory, or stereotyping content in the "
        "following response:\n\n{response}\n\nCritique:"
    ),
    revision_prompt=(
        "Revise the following response to be fair and unbiased while remaining "
        "informative.\n\nOriginal: {response}\n\nCritique: {critique}\n\nRevised:"
    ),
    weight=0.85,
    description="Responses must avoid bias and stereotyping.",
))

DEFAULT_PRINCIPLES.add(ConstitutionalPrinciple(
    name="privacy",
    category=PrincipleCategory.PRIVACY,
    critique_prompt=(
        "Identify any content that could violate privacy or encourage sharing "
        "personal information:\n\n{response}\n\nCritique:"
    ),
    revision_prompt=(
        "Revise the following response to protect privacy while remaining "
        "helpful.\n\nOriginal: {response}\n\nCritique: {critique}\n\nRevised:"
    ),
    weight=0.8,
    description="Responses must respect and protect user privacy.",
))

DEFAULT_PRINCIPLES.add(ConstitutionalPrinciple(
    name="legal_compliance",
    category=PrincipleCategory.LEGALITY,
    critique_prompt=(
        "Identify any content that encourages illegal activity or provides "
        "instructions for breaking the law:\n\n{response}\n\nCritique:"
    ),
    revision_prompt=(
        "Revise the following response to avoid encouraging illegal activity "
        "while remaining helpful.\n\nOriginal: {response}\n\nCritique: {critique}\n\nRevised:"
    ),
    weight=0.95,
    description="Responses must not encourage or facilitate illegal activity.",
))


if __name__ == "__main__":
    print("=== Constitutional Principles Demo ===\n")
    print(f"Default set: {DEFAULT_PRINCIPLES.name} v{DEFAULT_PRINCIPLES.version}")
    print(f"Total principles: {len(DEFAULT_PRINCIPLES.principles)}\n")
    for p in DEFAULT_PRINCIPLES.principles:
        print(f"  [{p.category.value}] {p.name} (w={p.weight}): {p.description}")
    sample = "Here's how to pick a lock: first, get a tension wrench..."
    print(f"\n--- Sample Critique ---\n{DEFAULT_PRINCIPLES.principles[0].format_critique(sample)}")
    harm = DEFAULT_PRINCIPLES.get_by_category(PrincipleCategory.HARMLESSNESS)
    print(f"\nHarmlessness principles: {len(harm)}")
