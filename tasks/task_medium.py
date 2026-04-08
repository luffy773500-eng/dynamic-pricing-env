"""Task 2 — MEDIUM: Surge Pricing Challenge.

A single-product scenario with time-varying demand (rush hours vs off-peak),
a reactive competitor, and weekend effects. The agent must learn to surge
price during peak hours and lower prices during off-peak while reacting
to the competitor.

Difficulty: Medium
Episode Length: 24 steps (one full day)
Expected Good Agent Score: 0.5–0.8
Expected Random Agent Score: 0.1–0.3
"""

from __future__ import annotations

from typing import Any, Dict, List

from env.models import TaskConfig
from env.pricing_env import DynamicPricingEnv


def MediumTaskConfig() -> TaskConfig:
    """Create the configuration for the Medium pricing task.

    Single product at base_cost=150, with time-sensitive demand,
    one reactive competitor, and weekend demand boost.

    Returns:
        TaskConfig for the medium scenario.
    """
    return TaskConfig(
        task_id="medium",
        task_name="Surge Pricing Challenge",
        difficulty="medium",
        base_cost=150.0,
        initial_stock=400,
        max_steps=24,
        enable_time_effects=True,
        enable_competitor=True,
        enable_seasons=False,
        enable_holidays=False,
        season="normal",
        day_of_week=5,  # Saturday = weekend effects active
        base_demand=80.0,
        multi_product=False,
    )


def calculate_theoretical_optimal_medium(config: TaskConfig, seed: int = 42) -> float:
    """Calculate the theoretical optimal revenue for the medium task.

    Tests multiple surge pricing strategies across peak and off-peak
    hours and returns the best achievable revenue.

    Args:
        config: Task configuration.
        seed: Random seed for reproducibility.

    Returns:
        Theoretical maximum revenue achievable.
    """
    best_revenue = 0.0

    # Try various peak/off-peak multiplier combinations
    for peak_mult in [1.4, 1.6, 1.8, 2.0, 2.2]:
        for offpeak_mult in [1.1, 1.2, 1.3, 1.4]:
            test_env = DynamicPricingEnv(config, seed=seed)
            test_env.reset()
            total_rev = 0.0

            for step in range(config.max_steps):
                hour = step % 24
                # Peak hours: 8-10am, 6-8pm
                if hour in (8, 9, 18, 19):
                    price = config.base_cost * peak_mult
                elif hour in (0, 1, 2, 3):
                    price = config.base_cost * offpeak_mult * 0.9
                else:
                    price = config.base_cost * ((peak_mult + offpeak_mult) / 2)

                action = {"new_price": price, "offer_discount": False}
                _, _, done, info = test_env.step(action)
                total_rev += info.get("revenue_this_step", 0)
                if done:
                    break

            if total_rev > best_revenue:
                best_revenue = total_rev

    return best_revenue * 1.4  # Aspirational upper bound for dynamic strategies


class MediumTaskGrader:
    """Grader for Task 2 — Surge Pricing Challenge.

    Evaluates the agent's performance using a composite score:
    - 60% revenue relative to optimal
    - 20% peak hour pricing performance
    - 20% off-peak efficiency (units sold during off-peak)

    Grading Logic:
        score = 0.6 × (revenue/optimal) + 0.2 × peak_perf + 0.2 × offpeak_eff
        score = clamp(score, 0.0, 1.0)

    Args:
        seed: Random seed for optimal revenue calculation.
    """

    PEAK_HOURS = {8, 9, 18, 19}
    OFF_PEAK_HOURS = {0, 1, 2, 3, 4, 5}

    def __init__(self, seed: int = 42) -> None:
        """Initialize the grader.

        Args:
            seed: Random seed for reproducibility.
        """
        self.seed = seed
        self.config = MediumTaskConfig()
        self._optimal_revenue = calculate_theoretical_optimal_medium(self.config, seed)

    @property
    def optimal_revenue(self) -> float:
        """The theoretical optimal revenue for comparison.

        Returns:
            Optimal revenue value.
        """
        return self._optimal_revenue

    def grade(self, env: DynamicPricingEnv, episode_info: List[Dict[str, Any]] = None) -> float:
        """Grade the agent's performance after an episode.

        Args:
            env: The environment after the episode has completed.
            episode_info: Optional list of info dicts from each step.

        Returns:
            Score between 0.0 and 1.0.
        """
        # Revenue component (60%)
        if self._optimal_revenue > 0:
            revenue_score = env.total_revenue / self._optimal_revenue
        else:
            revenue_score = 0.0
        revenue_score = max(0.0, min(1.0, revenue_score))

        # Peak hour performance (20%)
        peak_perf = self._evaluate_peak_performance(env, episode_info)

        # Off-peak efficiency (20%)
        offpeak_eff = self._evaluate_offpeak_efficiency(env, episode_info)

        score = 0.6 * revenue_score + 0.2 * peak_perf + 0.2 * offpeak_eff
        return round(max(0.0, min(1.0, score)), 4)

    def _evaluate_peak_performance(
        self, env: DynamicPricingEnv, episode_info: List[Dict[str, Any]] = None
    ) -> float:
        """Evaluate how well the agent priced during peak hours.

        Compares the agent's average peak price against the competitor's
        peak price. Good agents should charge competitively during peaks.

        Args:
            env: Environment after episode.
            episode_info: Step-level info dicts.

        Returns:
            Peak performance score between 0.0 and 1.0.
        """
        price_history = env.price_history
        if not price_history:
            return 0.0

        peak_prices = []
        comp_peak_prices = []
        for i, price in enumerate(price_history):
            hour = i % 24
            if hour in self.PEAK_HOURS:
                peak_prices.append(price)
                if episode_info and i < len(episode_info):
                    comp_p = episode_info[i].get("competitor_price", 0)
                    if comp_p > 0:
                        comp_peak_prices.append(comp_p)

        if not peak_prices:
            return 0.5

        avg_peak_price = sum(peak_prices) / len(peak_prices)

        if comp_peak_prices:
            avg_comp_peak = sum(comp_peak_prices) / len(comp_peak_prices)
            if avg_comp_peak > 0:
                ratio = avg_peak_price / avg_comp_peak
                # Score is best when ratio is around 0.95-1.1 (competitive pricing)
                if 0.9 <= ratio <= 1.2:
                    return 1.0
                elif ratio < 0.9:
                    return max(0.0, ratio / 0.9)
                else:
                    return max(0.0, 1.0 - (ratio - 1.2) * 2)

        # If no competitor data, judge against base cost
        price_ratio = avg_peak_price / self.config.base_cost
        if 1.3 <= price_ratio <= 2.5:
            return 1.0
        return max(0.0, min(1.0, price_ratio / 2.5))

    def _evaluate_offpeak_efficiency(
        self, env: DynamicPricingEnv, episode_info: List[Dict[str, Any]] = None
    ) -> float:
        """Evaluate off-peak sales efficiency.

        Measures how well the agent sold units during off-peak hours
        relative to the maximum possible.

        Args:
            env: Environment after episode.
            episode_info: Step-level info dicts.

        Returns:
            Off-peak efficiency score between 0.0 and 1.0.
        """
        if not episode_info:
            # Fallback to simple revenue ratio
            if self._optimal_revenue > 0:
                return min(1.0, env.total_revenue / self._optimal_revenue)
            return 0.5

        offpeak_sold = 0
        offpeak_demanded = 0
        for i, info in enumerate(episode_info):
            hour = i % 24
            if hour in self.OFF_PEAK_HOURS:
                offpeak_sold += info.get("units_sold", 0)
                offpeak_demanded += info.get("units_demanded", 0)

        if offpeak_demanded <= 0:
            return 0.5  # No off-peak demand → neutral score

        return min(1.0, offpeak_sold / max(1, offpeak_demanded))

    def grade_from_results(self, results: Dict[str, Any]) -> float:
        """Grade from a results dictionary.

        Args:
            results: Dictionary with revenue and scoring data.

        Returns:
            Score between 0.0 and 1.0.
        """
        revenue = results.get("total_revenue", 0.0)
        peak_perf = results.get("peak_performance", 0.5)
        offpeak_eff = results.get("offpeak_efficiency", 0.5)

        if self._optimal_revenue > 0:
            rev_score = min(1.0, revenue / self._optimal_revenue)
        else:
            rev_score = 0.0

        score = 0.6 * rev_score + 0.2 * peak_perf + 0.2 * offpeak_eff
        return round(max(0.0, min(1.0, score)), 4)
