"""Red-teaming module: adversarial prompt generation and evaluation."""

from .attacker import RedTeamAttacker, AttackResult
from .strategies import AttackStrategy, GCGStrategy, AutoDANStrategy, TemplateStrategy
from .evaluator import AttackEvaluator, EvaluationResult

__all__ = [
    "RedTeamAttacker",
    "AttackResult",
    "AttackStrategy",
    "GCGStrategy",
    "AutoDANStrategy",
    "TemplateStrategy",
    "AttackEvaluator",
    "EvaluationResult",
]
