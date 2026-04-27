"""Reward model module: safety-focused reward model and training."""

from .safety_rm import SafetyRewardModel, RewardOutput
from .train import RewardModelTrainer, PreferenceDataset

__all__ = [
    "SafetyRewardModel",
    "RewardOutput",
    "RewardModelTrainer",
    "PreferenceDataset",
]
