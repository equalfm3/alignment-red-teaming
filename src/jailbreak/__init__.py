"""Jailbreak detection module: classifier, features, and training."""

from .detector import JailbreakDetector, DetectionResult
from .features import FeatureExtractor, PromptFeatures
from .train import JailbreakTrainer

__all__ = [
    "JailbreakDetector",
    "DetectionResult",
    "FeatureExtractor",
    "PromptFeatures",
    "JailbreakTrainer",
]
