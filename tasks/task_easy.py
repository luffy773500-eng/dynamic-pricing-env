"""Task 1 — EASY: Stable Market Pricing.

A simple single-product scenario with stable demand, no competitor,
no time effects, and no seasonal variations. The agent must discover
the profit-maximizing price point (typically 1.5–2x base cost).

Difficulty: Easy
Episode Length: 24 steps
Expected Good Agent Score: 0.8–1.0
Expected Random Agent Score: 0.2–0.4
"""

from __future__ import annotations

from typing import Any, Dict

from env.models import TaskConfig
from env.pricing_env import DynamicPricingEnv


def EasyTaskConfig() -> TaskConfig:
    """Create the configuration for the Easy pricing task.

    Single product at base_cost=100, stable demand with no
    time/season/competitor effects. The agent's only challenge
    is to find the optimal price point.

    Returns:
        TaskConfig for the easy scenario.
    """
    return TaskConfig(
        task_id="easy",
        task_name="Stable Market Pricing",
        difficulty="easy",
        base_cost=100.0,
        initial_stock=500,
        max_steps=24,
        enable_time_effects=False,
        enable_competitor=False,
        enable_seasons=False,
        enable_holidays=False,
        season="normal",
        day_of_week=0,
        base_demand=100.0,
        multi_product=False,
    )


def calculate_theoretical_optimal(config: TaskConfig, seed: int = 42) -> float:
    """Calculate the theoretical optimal revenue for the easy task.

    Runs through the environment with an oracle agent that prices
    at the optimal fixed price. Since demand is stable and there are
    no external factors, the optimal price is approximately 1.5x base cost.

    Args:
        config: Task configuration.
        seed: Random seed for reproducibility.

    Returns:
        Theoretical maximum revenue achievable.
    """
    env = DynamicPricingEnv(config, seed=seed)
    env.reset()

    # Optimal price for stable market is ~1.4–1.6x base cost
    # We test a range and pick the best
    best_revenue = 0.0
    for price_mult in [1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0]:
        test_env = DynamicPricingEnv(config, seed=seed)
        test_env.reset()
        total_rev = 0.0
        for _ in range(config.max_steps):
            action = {"new_price": config.base_cost * price_mult, "offer_discount": False}
            _, _, done, info = test_env.step(action)
            total_rev += info.get("revenue_this_step", 0)
            if done:
                break
        if total_rev > best_revenue:
            best_revenue = total_rev

    return best_revenue


class EasyTaskGrader:
    """Grader for Task 1 — Stable Market Pricing.

    Evaluates the agent's performance by comparing its total revenue
    against the theoretical optimal revenue. Returns a score between
    0.0 and 1.0.

    Grading Logic:
        score = agent_revenue / optimal_revenue
        score = clamp(score, 0.0, 1.0)

    Args:
        seed: Random seed for optimal revenue calculation.
    """

    def __init__(self, seed: int = 42) -> None:
        """Initialize the grader.

        Args:
            seed: Random seed for reproducibility.
        """
        self.seed = seed
        self.config = EasyTaskConfig()
        self._optimal_revenue = calculate_theoretical_optimal(self.config, seed)

    @property
    def optimal_revenue(self) -> float:
        """The theoretical optimal revenue for comparison.

        Returns:
            Optimal revenue value.
        """
        return self._optimal_revenue

    def grade(self, env: DynamicPricingEnv) -> float:
        """Grade the agent's performance after an episode.

        Args:
            env: The environment after the episode has completed.

        Returns:
            Score between 0.0 and 1.0 representing performance
            relative to the theoretical optimum.
        """
        if self._optimal_revenue <= 0:
            return 0.0

        agent_revenue = env.total_revenue
        score = agent_revenue / self._optimal_revenue
        score = max(0.0, min(1.0, score))
        return round(score, 4)

    def grade_from_results(self, results: Dict[str, Any]) -> float:
        """Grade from a results dictionary containing total_revenue.

        Args:
            results: Dictionary with 'total_revenue' key.

        Returns:
            Score between 0.0 and 1.0.
        """
        agent_revenue = results.get("total_revenue", 0.0)
        if self._optimal_revenue <= 0:
            return 0.0
        score = agent_revenue / self._optimal_revenue
        return round(max(0.0, min(1.0, score)), 4)
