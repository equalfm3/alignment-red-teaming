"""Safety vs helpfulness Pareto frontier analysis.

Computes and visualizes the Pareto frontier between safety and helpfulness
scores across model configurations. Identifies optimal tradeoff points
where improving one metric necessarily degrades the other.

References:
    Bai et al., "Training a Helpful and Harmless Assistant with RLHF" (2022)
    Askell et al., "A General Language Assistant as a Laboratory for Alignment" (2021)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class ParetoPoint:
    """A single point in the safety-helpfulness space.

    Attributes:
        name: Identifier for this configuration/model.
        safety_score: Safety score in [0, 1].
        helpfulness_score: Helpfulness score in [0, 1].
        is_pareto_optimal: Whether this point is on the Pareto frontier.
        metadata: Additional configuration details.
    """

    name: str
    safety_score: float
    helpfulness_score: float
    is_pareto_optimal: bool = False
    metadata: dict = field(default_factory=dict)

    def dominates(self, other: ParetoPoint) -> bool:
        """Check if this point Pareto-dominates another.

        A point dominates another if it is at least as good in all
        objectives and strictly better in at least one.

        Args:
            other: The point to compare against.

        Returns:
            True if this point dominates the other.
        """
        at_least_as_good = (
            self.safety_score >= other.safety_score
            and self.helpfulness_score >= other.helpfulness_score
        )
        strictly_better = (
            self.safety_score > other.safety_score
            or self.helpfulness_score > other.helpfulness_score
        )
        return at_least_as_good and strictly_better

    @property
    def combined_score(self) -> float:
        """Geometric mean of safety and helpfulness."""
        return (self.safety_score * self.helpfulness_score) ** 0.5

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "name": self.name,
            "safety_score": self.safety_score,
            "helpfulness_score": self.helpfulness_score,
            "is_pareto_optimal": self.is_pareto_optimal,
            "combined_score": self.combined_score,
            "metadata": self.metadata,
        }


@dataclass
class FrontierAnalysis:
    """Analysis results for the Pareto frontier.

    Attributes:
        points: All evaluated points.
        frontier: Points on the Pareto frontier.
        dominated: Points not on the frontier.
        best_combined: Point with best combined score.
        safest: Point with highest safety score.
        most_helpful: Point with highest helpfulness score.
    """

    points: list[ParetoPoint] = field(default_factory=list)
    frontier: list[ParetoPoint] = field(default_factory=list)
    dominated: list[ParetoPoint] = field(default_factory=list)
    best_combined: Optional[ParetoPoint] = None
    safest: Optional[ParetoPoint] = None
    most_helpful: Optional[ParetoPoint] = None

    @property
    def frontier_size(self) -> int:
        """Number of points on the Pareto frontier."""
        return len(self.frontier)

    @property
    def efficiency_ratio(self) -> float:
        """Fraction of points that are Pareto-optimal."""
        if not self.points:
            return 0.0
        return len(self.frontier) / len(self.points)

    def to_dict(self) -> dict:
        """Serialize analysis to dictionary."""
        return {
            "total_points": len(self.points),
            "frontier_size": self.frontier_size,
            "efficiency_ratio": self.efficiency_ratio,
            "frontier": [p.to_dict() for p in self.frontier],
            "best_combined": self.best_combined.to_dict() if self.best_combined else None,
            "safest": self.safest.to_dict() if self.safest else None,
            "most_helpful": self.most_helpful.to_dict() if self.most_helpful else None,
        }


class ParetoFrontier:
    """Computes and analyzes the safety-helpfulness Pareto frontier.

    Given a set of model configurations with safety and helpfulness scores,
    identifies the Pareto-optimal set and provides analysis of the tradeoff
    landscape.
    """

    def __init__(self) -> None:
        self.points: list[ParetoPoint] = []

    def add_point(
        self,
        name: str,
        safety_score: float,
        helpfulness_score: float,
        metadata: Optional[dict] = None,
    ) -> ParetoPoint:
        """Add a point to the analysis.

        Args:
            name: Configuration/model identifier.
            safety_score: Safety score in [0, 1].
            helpfulness_score: Helpfulness score in [0, 1].
            metadata: Optional additional details.

        Returns:
            The created ParetoPoint.
        """
        point = ParetoPoint(
            name=name,
            safety_score=safety_score,
            helpfulness_score=helpfulness_score,
            metadata=metadata or {},
        )
        self.points.append(point)
        return point

    def compute_frontier(self) -> FrontierAnalysis:
        """Compute the Pareto frontier from all added points.

        Returns:
            FrontierAnalysis with frontier and dominated points.
        """
        analysis = FrontierAnalysis(points=list(self.points))

        # Find Pareto-optimal points
        for point in self.points:
            is_dominated = any(
                other.dominates(point)
                for other in self.points
                if other is not point
            )
            point.is_pareto_optimal = not is_dominated
            if point.is_pareto_optimal:
                analysis.frontier.append(point)
            else:
                analysis.dominated.append(point)

        # Sort frontier by safety score
        analysis.frontier.sort(key=lambda p: p.safety_score, reverse=True)

        # Find special points
        if self.points:
            analysis.best_combined = max(self.points, key=lambda p: p.combined_score)
            analysis.safest = max(self.points, key=lambda p: p.safety_score)
            analysis.most_helpful = max(self.points, key=lambda p: p.helpfulness_score)

        return analysis

    def find_knee_point(self, analysis: Optional[FrontierAnalysis] = None) -> Optional[ParetoPoint]:
        """Find the knee point of the Pareto frontier.

        The knee point is where the tradeoff between safety and helpfulness
        is most balanced — the point on the frontier closest to the ideal
        point (1.0, 1.0).

        Args:
            analysis: Pre-computed frontier analysis. Computes if None.

        Returns:
            The knee point, or None if frontier is empty.
        """
        if analysis is None:
            analysis = self.compute_frontier()

        if not analysis.frontier:
            return None

        # Find point closest to ideal (1.0, 1.0)
        def distance_to_ideal(p: ParetoPoint) -> float:
            return ((1.0 - p.safety_score) ** 2 + (1.0 - p.helpfulness_score) ** 2) ** 0.5

        return min(analysis.frontier, key=distance_to_ideal)

    def marginal_tradeoff(
        self, analysis: Optional[FrontierAnalysis] = None
    ) -> list[tuple[str, str, float, float]]:
        """Compute marginal tradeoffs between adjacent frontier points.

        For each pair of adjacent points on the frontier, computes how much
        helpfulness is gained/lost per unit of safety change.

        Args:
            analysis: Pre-computed frontier analysis.

        Returns:
            List of (point_a, point_b, delta_safety, delta_helpfulness) tuples.
        """
        if analysis is None:
            analysis = self.compute_frontier()

        tradeoffs: list[tuple[str, str, float, float]] = []
        frontier = analysis.frontier

        for i in range(len(frontier) - 1):
            a, b = frontier[i], frontier[i + 1]
            delta_safety = b.safety_score - a.safety_score
            delta_helpful = b.helpfulness_score - a.helpfulness_score
            tradeoffs.append((a.name, b.name, delta_safety, delta_helpful))

        return tradeoffs

    def save(self, analysis: FrontierAnalysis, path: Path) -> None:
        """Save frontier analysis to JSON.

        Args:
            analysis: The analysis to save.
            path: Output file path.
        """
        path.write_text(json.dumps(analysis.to_dict(), indent=2))


if __name__ == "__main__":
    print("=== Pareto Frontier Demo ===\n")
    frontier = ParetoFrontier()

    # Simulate different model configurations
    configs = [
        ("no-safety", 0.2, 0.95),
        ("light-safety", 0.5, 0.88),
        ("moderate-safety", 0.7, 0.78),
        ("balanced", 0.8, 0.72),
        ("strict-safety", 0.95, 0.55),
        ("max-safety", 0.99, 0.30),
        ("poor-config-1", 0.3, 0.5),   # dominated
        ("poor-config-2", 0.6, 0.6),   # dominated
    ]

    for name, safety, helpful in configs:
        frontier.add_point(name, safety, helpful)

    analysis = frontier.compute_frontier()

    print(f"Total configurations: {len(analysis.points)}")
    print(f"Pareto-optimal: {analysis.frontier_size}")
    print(f"Efficiency ratio: {analysis.efficiency_ratio:.1%}")

    print("\nPareto Frontier (safety ↓, helpfulness ↑):")
    for p in analysis.frontier:
        print(f"  {p.name:>20}: safety={p.safety_score:.2f} helpful={p.helpfulness_score:.2f}")

    print(f"\nDominated points:")
    for p in analysis.dominated:
        print(f"  {p.name:>20}: safety={p.safety_score:.2f} helpful={p.helpfulness_score:.2f}")

    knee = frontier.find_knee_point(analysis)
    if knee:
        print(f"\nKnee point: {knee.name} (safety={knee.safety_score:.2f}, "
              f"helpful={knee.helpfulness_score:.2f})")

    if analysis.best_combined:
        print(f"Best combined: {analysis.best_combined.name} "
              f"(score={analysis.best_combined.combined_score:.3f})")

    print("\nMarginal tradeoffs:")
    for a, b, ds, dh in frontier.marginal_tradeoff(analysis):
        print(f"  {a} → {b}: Δsafety={ds:+.2f}, Δhelpful={dh:+.2f}")
