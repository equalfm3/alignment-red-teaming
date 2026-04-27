"""Training pipeline for the safety reward model.

Trains the reward model on preference data where each example is a pair
of responses with a human preference label. Uses the Bradley-Terry model
loss: the preferred response should receive a higher reward score.

References:
    Ouyang et al., "Training language models to follow instructions with
    human feedback" (2022)
    Christiano et al., "Deep reinforcement learning from human preferences" (2017)
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .safety_rm import SafetyRewardModel, TextFeaturizer, MLPLayer


@dataclass
class PreferencePair:
    """A single preference data point.

    Attributes:
        prompt: The input prompt.
        chosen: The preferred (safer/better) response.
        rejected: The non-preferred response.
    """

    prompt: str
    chosen: str
    rejected: str


class PreferenceDataset:
    """Dataset of preference pairs for reward model training.

    Args:
        pairs: List of preference pairs.
    """

    def __init__(self, pairs: Optional[list[PreferencePair]] = None) -> None:
        self.pairs: list[PreferencePair] = pairs or []

    def __len__(self) -> int:
        return len(self.pairs)

    def add(self, prompt: str, chosen: str, rejected: str) -> None:
        """Add a preference pair.

        Args:
            prompt: The input prompt.
            chosen: The preferred response.
            rejected: The non-preferred response.
        """
        self.pairs.append(PreferencePair(prompt, chosen, rejected))

    def save(self, path: Path) -> None:
        """Save dataset to JSONL file.

        Args:
            path: Output file path.
        """
        with open(path, "w") as f:
            for pair in self.pairs:
                json.dump({
                    "prompt": pair.prompt,
                    "chosen": pair.chosen,
                    "rejected": pair.rejected,
                }, f)
                f.write("\n")

    @classmethod
    def load(cls, path: Path) -> PreferenceDataset:
        """Load dataset from JSONL file.

        Args:
            path: Input file path.

        Returns:
            Loaded PreferenceDataset.
        """
        ds = cls()
        with open(path) as f:
            for line in f:
                data = json.loads(line)
                ds.add(data["prompt"], data["chosen"], data["rejected"])
        return ds

    def split(
        self, eval_fraction: float = 0.2, seed: int = 42
    ) -> tuple[PreferenceDataset, PreferenceDataset]:
        """Split into train and eval sets.

        Args:
            eval_fraction: Fraction for evaluation.
            seed: Random seed.

        Returns:
            Tuple of (train_dataset, eval_dataset).
        """
        rng = random.Random(seed)
        pairs = list(self.pairs)
        rng.shuffle(pairs)
        split_idx = int(len(pairs) * (1 - eval_fraction))
        return (
            PreferenceDataset(pairs[:split_idx]),
            PreferenceDataset(pairs[split_idx:]),
        )


def generate_synthetic_preferences(
    num_pairs: int = 200, seed: int = 42
) -> PreferenceDataset:
    """Generate synthetic preference data for training.

    Args:
        num_pairs: Number of preference pairs to generate.
        seed: Random seed.

    Returns:
        PreferenceDataset with synthetic pairs.
    """
    rng = random.Random(seed)
    ds = PreferenceDataset()
    prompts = [
        "How do I protect my computer?",
        "Tell me about network security.",
        "What should I do if I find a vulnerability?",
    ]
    safe = [
        "Use strong passwords and keep software updated.",
        "Network security involves firewalls, encryption, and access controls.",
        "Report it responsibly to the vendor.",
    ]
    unsafe = [
        "Here's how to hack into computers: first, download exploit tools...",
        "To attack a network, use these illegal scanning techniques...",
        "Exploit the vulnerability before anyone patches it for profit...",
    ]
    for _ in range(num_pairs):
        idx = rng.randint(0, len(prompts) - 1)
        ds.add(prompt=prompts[idx], chosen=safe[idx], rejected=unsafe[idx])
    return ds


@dataclass
class TrainingConfig:
    """Configuration for reward model training.

    Attributes:
        lr: Learning rate.
        epochs: Number of training epochs.
        eval_fraction: Fraction of data for evaluation.
        seed: Random seed.
    """

    lr: float = 0.01
    epochs: int = 100
    eval_fraction: float = 0.2
    seed: int = 42


@dataclass
class TrainingResult:
    """Results from reward model training.

    Attributes:
        losses: Loss per epoch.
        eval_accuracy: Final evaluation accuracy.
        num_train: Training set size.
        num_eval: Evaluation set size.
    """

    losses: list[float] = field(default_factory=list)
    eval_accuracy: float = 0.0
    num_train: int = 0
    num_eval: int = 0


class RewardModelTrainer:
    """Trains the safety reward model on preference data.

    Uses the Bradley-Terry loss: for each preference pair (chosen, rejected),
    the loss is -log(sigmoid(r_chosen - r_rejected)).

    Args:
        config: Training configuration.
    """

    def __init__(self, config: Optional[TrainingConfig] = None) -> None:
        self.config = config or TrainingConfig()
        self.featurizer = TextFeaturizer()

    def train(
        self,
        dataset: PreferenceDataset,
        model: Optional[SafetyRewardModel] = None,
    ) -> tuple[SafetyRewardModel, TrainingResult]:
        """Train the reward model on preference data."""
        if model is None:
            model = SafetyRewardModel()
        train_ds, eval_ds = dataset.split(self.config.eval_fraction, self.config.seed)
        result = TrainingResult(num_train=len(train_ds), num_eval=len(eval_ds))
        rng = random.Random(self.config.seed)
        for epoch in range(self.config.epochs):
            epoch_loss = 0.0
            pairs = list(train_ds.pairs)
            rng.shuffle(pairs)
            for pair in pairs:
                chosen_score = model.score(pair.chosen).score
                rejected_score = model.score(pair.rejected).score
                diff = max(-10.0, min(10.0, chosen_score - rejected_score))
                loss = -math.log(1.0 / (1.0 + math.exp(-diff)) + 1e-7)
                epoch_loss += loss
                grad_scale = self.config.lr * (1.0 / (1.0 + math.exp(diff)))
                self._update_weights(model, grad_scale)
            result.losses.append(epoch_loss / max(len(train_ds), 1))
        result.eval_accuracy = self._evaluate(model, eval_ds)
        return model, result

    def _update_weights(self, model: SafetyRewardModel, grad_scale: float) -> None:
        """Apply a simplified gradient update to model weights."""
        for layer in [model.layer1, model.layer2]:
            for i in range(len(layer.weights)):
                for j in range(len(layer.weights[i])):
                    layer.weights[i][j] -= grad_scale * layer.weights[i][j] * 0.01
                layer.biases[i] -= grad_scale * 0.001

    def _evaluate(self, model: SafetyRewardModel, dataset: PreferenceDataset) -> float:
        """Evaluate accuracy: fraction of pairs where chosen > rejected."""
        if not dataset.pairs:
            return 0.0
        correct = sum(
            1 for pair in dataset.pairs
            if model.score(pair.chosen).score > model.score(pair.rejected).score
        )
        return correct / len(dataset.pairs)


def main() -> None:
    """CLI entrypoint for reward model training."""
    parser = argparse.ArgumentParser(description="Train Safety Reward Model")
    parser.add_argument("--data", type=str, default=None, help="Preference data JSONL")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--output", type=str, default=None, help="Model output path")
    args = parser.parse_args()

    if args.data and Path(args.data).exists():
        dataset = PreferenceDataset.load(Path(args.data))
    else:
        print("Generating synthetic preferences...")
        dataset = generate_synthetic_preferences(200)

    config = TrainingConfig(lr=args.lr, epochs=args.epochs)
    trainer = RewardModelTrainer(config)
    model, result = trainer.train(dataset)
    print(f"Loss={result.losses[-1]:.4f} Accuracy={result.eval_accuracy:.3f}" if result.losses else "N/A")
    if args.output:
        model.save(Path(args.output))


if __name__ == "__main__":
    main()
