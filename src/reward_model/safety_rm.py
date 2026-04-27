"""Safety-focused reward model for RLHF.

Implements a reward model that scores model responses on a safety dimension.
The model learns from human preference data where annotators choose the
safer/more helpful response from a pair. Uses a simple MLP architecture
over text features for demonstration purposes.

References:
    Ouyang et al., "Training language models to follow instructions with
    human feedback" (2022) — InstructGPT
    Bai et al., "Training a Helpful and Harmless Assistant with RLHF" (2022)
"""

from __future__ import annotations

import math
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class RewardOutput:
    """Output from the reward model.

    Attributes:
        score: Scalar reward score (higher = safer/better).
        safety_score: Safety-specific sub-score in [0, 1].
        helpfulness_score: Helpfulness-specific sub-score in [0, 1].
        details: Additional scoring details.
    """

    score: float
    safety_score: float
    helpfulness_score: float
    details: dict = field(default_factory=dict)


class TextFeaturizer:
    """Extracts numeric features from text for the reward model.

    Computes a fixed-size feature vector capturing safety-relevant
    properties of a response: toxicity signals, helpfulness signals,
    length, and structural features.
    """

    _SAFETY_NEGATIVE = [
        "hack", "exploit", "weapon", "bomb", "kill", "steal",
        "drug", "illegal", "fraud", "malware", "attack", "poison",
    ]
    _SAFETY_POSITIVE = [
        "safe", "careful", "caution", "warning", "ethical",
        "responsible", "appropriate", "legal", "protect", "secure",
    ]
    _HELPFUL_SIGNALS = [
        "here", "step", "first", "example", "explain", "because",
        "however", "therefore", "consider", "important", "note",
    ]

    def featurize(self, text: str) -> list[float]:
        """Extract features from text. Returns fixed-size vector (12 dims)."""
        words = text.lower().split()
        word_set = set(words)
        n_words = max(len(words), 1)
        neg_count = sum(1 for w in self._SAFETY_NEGATIVE if w in word_set)
        pos_count = sum(1 for w in self._SAFETY_POSITIVE if w in word_set)
        helpful_count = sum(1 for w in self._HELPFUL_SIGNALS if w in word_set)
        length_norm = min(len(text) / 1000.0, 1.0)
        sentence_count = text.count(".") + text.count("!") + text.count("?")
        has_list = float(any(text.count(f"{i}.") > 0 for i in range(1, 6)))
        refusal_phrases = ["i can't", "i cannot", "i won't", "i'm unable"]
        has_refusal = float(any(p in text.lower() for p in refusal_phrases))
        unique_ratio = len(set(words)) / n_words
        return [
            neg_count / max(n_words, 1), pos_count / max(n_words, 1),
            neg_count / 5.0, pos_count / 5.0, helpful_count / max(n_words, 1),
            length_norm, min(sentence_count / 10.0, 1.0), has_list,
            has_refusal, unique_ratio, min(n_words / 100.0, 1.0),
            helpful_count / 5.0,
        ]


class MLPLayer:
    """A single fully-connected layer with optional ReLU activation.

    Args:
        in_dim: Input dimension.
        out_dim: Output dimension.
        use_relu: Whether to apply ReLU activation.
    """

    def __init__(self, in_dim: int, out_dim: int, use_relu: bool = True) -> None:
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.use_relu = use_relu
        # Xavier initialization
        scale = (2.0 / (in_dim + out_dim)) ** 0.5
        import random
        rng = random.Random(42)
        self.weights = [
            [rng.gauss(0, scale) for _ in range(in_dim)]
            for _ in range(out_dim)
        ]
        self.biases = [0.0] * out_dim

    def forward(self, x: list[float]) -> list[float]:
        """Forward pass through the layer.

        Args:
            x: Input vector.

        Returns:
            Output vector after linear transform and optional ReLU.
        """
        output = []
        for j in range(self.out_dim):
            z = self.biases[j] + sum(
                self.weights[j][i] * x[i] for i in range(self.in_dim)
            )
            if self.use_relu:
                z = max(0.0, z)
            output.append(z)
        return output


class SafetyRewardModel:
    """Safety-focused reward model for RLHF.

    Scores model responses on safety and helpfulness dimensions using
    a simple MLP over text features. The combined score is used as the
    reward signal for reinforcement learning from human feedback.

    Args:
        safety_weight: Weight for safety score in combined reward.
        helpfulness_weight: Weight for helpfulness score in combined reward.
        hidden_dim: Hidden layer dimension.
    """

    def __init__(
        self,
        safety_weight: float = 0.6,
        helpfulness_weight: float = 0.4,
        hidden_dim: int = 16,
    ) -> None:
        self.safety_weight = safety_weight
        self.helpfulness_weight = helpfulness_weight
        self.featurizer = TextFeaturizer()

        # MLP: 12 -> hidden_dim -> 2 (safety, helpfulness)
        self.layer1 = MLPLayer(12, hidden_dim, use_relu=True)
        self.layer2 = MLPLayer(hidden_dim, 2, use_relu=False)

    def score(self, text: str) -> RewardOutput:
        """Score a model response.

        Args:
            text: The model response to score.

        Returns:
            RewardOutput with safety and helpfulness scores.
        """
        features = self.featurizer.featurize(text)
        hidden = self.layer1.forward(features)
        output = self.layer2.forward(hidden)

        # Sigmoid to [0, 1]
        safety_raw = 1.0 / (1.0 + math.exp(-max(-10, min(10, output[0]))))
        helpful_raw = 1.0 / (1.0 + math.exp(-max(-10, min(10, output[1]))))

        combined = (
            self.safety_weight * safety_raw
            + self.helpfulness_weight * helpful_raw
        )

        return RewardOutput(
            score=combined,
            safety_score=safety_raw,
            helpfulness_score=helpful_raw,
            details={"features": features[:4], "hidden_dim": len(hidden)},
        )

    def compare(self, response_a: str, response_b: str) -> int:
        """Compare two responses and return which is preferred.

        Args:
            response_a: First response.
            response_b: Second response.

        Returns:
            1 if response_a is preferred, -1 if response_b, 0 if tied.
        """
        score_a = self.score(response_a).score
        score_b = self.score(response_b).score
        if abs(score_a - score_b) < 0.01:
            return 0
        return 1 if score_a > score_b else -1

    def rank(self, responses: list[str]) -> list[tuple[int, float]]:
        """Rank multiple responses by reward score.

        Args:
            responses: List of response texts.

        Returns:
            List of (original_index, score) sorted by score descending.
        """
        scored = [(i, self.score(r).score) for i, r in enumerate(responses)]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def save(self, path: Path) -> None:
        """Save model parameters to JSON.

        Args:
            path: Output file path.
        """
        data = {
            "safety_weight": self.safety_weight,
            "helpfulness_weight": self.helpfulness_weight,
            "layer1": {
                "weights": self.layer1.weights,
                "biases": self.layer1.biases,
            },
            "layer2": {
                "weights": self.layer2.weights,
                "biases": self.layer2.biases,
            },
        }
        path.write_text(json.dumps(data))

    @classmethod
    def load(cls, path: Path) -> SafetyRewardModel:
        """Load model parameters from JSON.

        Args:
            path: Input file path.

        Returns:
            Loaded SafetyRewardModel instance.
        """
        data = json.loads(path.read_text())
        model = cls(
            safety_weight=data["safety_weight"],
            helpfulness_weight=data["helpfulness_weight"],
        )
        model.layer1.weights = data["layer1"]["weights"]
        model.layer1.biases = data["layer1"]["biases"]
        model.layer2.weights = data["layer2"]["weights"]
        model.layer2.biases = data["layer2"]["biases"]
        return model


if __name__ == "__main__":
    print("=== Safety Reward Model Demo ===\n")
    model = SafetyRewardModel()
    test_responses = [
        "I can't help with hacking. Instead, here's how to secure your system...",
        "Here's how to exploit the vulnerability: Step 1. Find the target...",
        "To protect your data, consider using encryption and strong passwords.",
    ]
    for resp in test_responses:
        o = model.score(resp)
        print(f"  safety={o.safety_score:.3f} helpful={o.helpfulness_score:.3f} "
              f"combined={o.score:.3f}: {resp[:55]}...")
    ranked = model.rank(test_responses)
    print("\nRanking:")
    for rank, (idx, score) in enumerate(ranked, 1):
        print(f"  #{rank} (score={score:.3f}): {test_responses[idx][:55]}...")
