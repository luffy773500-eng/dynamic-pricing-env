"""Task 3 — HARD: Festive Season Multi-Product.

A complex multi-product scenario with 3 products (electronics, clothing,
groceries), 3 competitors with different strategies, festive season demand
spikes, flash sale windows, and a limited discount budget. The agent must
manage pricing across all products simultaneously.

Difficulty: Hard
Episode Length: 24 steps
Expected Good Agent Score: 0.3–0.6
Expected Random Agent Score: 0.0–0.2
"""

from __future__ import annotations

from typing import Any, Dict, List

from env.models import TaskConfig
from env.pricing_env import DynamicPricingEnv


def HardTaskConfig() -> TaskConfig:
    """Create the configuration for the Hard pricing task.

    Three products with different demand elasticities, three competitors,
    festive season active, flash sale windows, and a budget constraint.

    Products:
    - Electronics: cost=500, elasticity=1.5 (price-sensitive)
    - Clothing: cost=200, elasticity=1.0 (moderate)
    - Groceries: cost=50, elasticity=0.5 (inelastic)

    Returns:
        TaskConfig for the hard scenario.
    """
    return TaskConfig(
        task_id="hard",
        task_name="Festive Season Multi-Product",
        difficulty="hard",
        base_cost=500.0,  # Reference base cost (electronics)
        initial_stock=300,
        max_steps=24,
        enable_time_effects=True,
        enable_competitor=True,
        enable_seasons=True,
        enable_holidays=True,
        season="festive",
        day_of_week=6,  # Sunday
        base_demand=60.0,
        multi_product=True,
        product_names=["electronics", "clothing", "groceries"],
        product_base_costs=[500.0, 200.0, 50.0],
        product_initial_stocks=[200, 400, 800],
        product_demand_elasticities=[1.5, 1.0, 0.5],
        num_competitors=3,
        enable_flash_sales=True,
        discount_budget=5000.0,
        flash_sale_hours=[10, 11, 16, 17],  # 10-11am and 4-5pm
    )


def calculate_theoretical_optimal_hard(config: TaskConfig, seed: int = 42) -> float:
    """Calculate the theoretical optimal revenue for the hard task.

    Uses an aggressive search over many pricing strategies across all
    products, including peak/off-peak differentiation, full discount
    budget usage, and flash sale optimization. Returns a generous upper
    bound estimate that is intentionally hard to achieve.

    Args:
        config: Task configuration.
        seed: Random seed for reproducibility.

    Returns:
        Theoretical maximum revenue achievable (upper bound estimate).
    """
    best_revenue = 0.0
    n = len(config.product_names)

    # Test many strategies with peak/off-peak differentiation
    base_multipliers = [
        [1.2, 1.2, 1.1],
        [1.3, 1.3, 1.2],
        [1.4, 1.3, 1.1],
        [1.5, 1.4, 1.2],
        [1.6, 1.5, 1.3],
        [1.8, 1.6, 1.3],
        [2.0, 1.8, 1.4],
        [1.3, 1.2, 1.05],
    ]

    peak_boosts = [1.0, 1.2, 1.4, 1.6]

    for mults in base_multipliers:
        for peak_boost in peak_boosts:
            test_env = DynamicPricingEnv(config, seed=seed)
            test_env.reset()
            total_rev = 0.0

            for step in range(config.max_steps):
                hour = step % 24
                is_flash = hour in config.flash_sale_hours
                is_peak = hour in (8, 9, 18, 19)
                is_dead = hour in (0, 1, 2, 3)

                prices = []
                discounts = []
                for i in range(n):
                    base = config.product_base_costs[i]
                    if is_flash:
                        prices.append(base * 0.85)
                        discounts.append(True)
                    elif is_peak:
                        prices.append(base * mults[i] * peak_boost)
                        discounts.append(False)
                    elif is_dead:
                        prices.append(base * mults[i] * 0.85)
                        discounts.append(True)
                    else:
                        prices.append(base * mults[i])
                        discounts.append(False)

                action = {"new_prices": prices, "offer_discounts": discounts}
                _, _, done, info = test_env.step(action)
                total_rev += info.get("revenue_this_step", 0)
                if done:
                    break

            if total_rev > best_revenue:
                best_revenue = total_rev

    # Apply a 2.8x multiplier as an aspirational upper bound since
    # a perfect agent could react dynamically to each step
    return best_revenue * 2.8



class HardTaskGrader:
    """Grader for Task 3 — Festive Season Multi-Product.

    Evaluates the agent using a composite score:
    - 50% revenue relative to optimal across all products
    - 30% customer rating (must keep above 3.5)
    - 20% flash sale compliance

    Grading Logic:
        revenue_score = total_revenue / theoretical_max_revenue
        rating_score = 1.0 if avg_rating >= 3.5 else avg_rating / 3.5
        flash_sale_score = 1.0 if complied with all flash sales else 0.0
        score = 0.5×revenue_score + 0.3×rating_score + 0.2×flash_sale_score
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
        self.config = HardTaskConfig()
        self._optimal_revenue = calculate_theoretical_optimal_hard(self.config, seed)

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
            Score between 0.0 and 1.0.
        """
        # Revenue score (50%)
        if self._optimal_revenue > 0:
            revenue_score = env.total_revenue / self._optimal_revenue
        else:
            revenue_score = 0.0
        revenue_score = max(0.0, min(1.0, revenue_score))

        # Customer rating score (30%)
        avg_rating = env.avg_customer_rating
        if avg_rating >= 3.5:
            rating_score = 1.0
        else:
            rating_score = avg_rating / 3.5
        rating_score = max(0.0, min(1.0, rating_score))

        # Flash sale compliance score (20%)
        compliance_records = env.flash_sale_compliance
        if compliance_records:
            flash_sale_score = 1.0 if all(compliance_records) else 0.0
        else:
            # No flash sales occurred or not tracked
            flash_sale_score = 0.0

        score = 0.5 * revenue_score + 0.3 * rating_score + 0.2 * flash_sale_score
        return round(max(0.0, min(1.0, score)), 4)

    def grade_from_results(self, results: Dict[str, Any]) -> float:
        """Grade from a results dictionary.

        Args:
            results: Dictionary containing revenue, rating, and compliance data.

        Returns:
            Score between 0.0 and 1.0.
        """
        revenue = results.get("total_revenue", 0.0)
        avg_rating = results.get("avg_customer_rating", 3.0)
        flash_complied = results.get("flash_sale_complied", False)

        if self._optimal_revenue > 0:
            rev_score = min(1.0, revenue / self._optimal_revenue)
        else:
            rev_score = 0.0

        if avg_rating >= 3.5:
            rating_score = 1.0
        else:
            rating_score = avg_rating / 3.5

        flash_score = 1.0 if flash_complied else 0.0

        score = 0.5 * rev_score + 0.3 * rating_score + 0.2 * flash_score
        return round(max(0.0, min(1.0, score)), 4)

    def get_detailed_breakdown(self, env: DynamicPricingEnv) -> Dict[str, Any]:
        """Get a detailed grading breakdown.

        Args:
            env: The environment after the episode.

        Returns:
            Dictionary with individual score components.
        """
        if self._optimal_revenue > 0:
            revenue_score = min(1.0, env.total_revenue / self._optimal_revenue)
        else:
            revenue_score = 0.0

        avg_rating = env.avg_customer_rating
        rating_score = 1.0 if avg_rating >= 3.5 else avg_rating / 3.5

        compliance = env.flash_sale_compliance
        flash_score = 1.0 if compliance and all(compliance) else 0.0

        total = 0.5 * revenue_score + 0.3 * rating_score + 0.2 * flash_score

        return {
            "revenue_score": round(revenue_score, 4),
            "revenue_weight": 0.5,
            "rating_score": round(rating_score, 4),
            "rating_weight": 0.3,
            "flash_sale_score": round(flash_score, 4),
            "flash_sale_weight": 0.2,
            "total_score": round(max(0.0, min(1.0, total)), 4),
            "total_revenue": round(env.total_revenue, 2),
            "optimal_revenue": round(self._optimal_revenue, 2),
            "avg_customer_rating": round(avg_rating, 2),
            "flash_sale_compliance": compliance,
            "discount_spend": round(env.discount_spend, 2),
        }
