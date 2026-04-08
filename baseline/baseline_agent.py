"""Baseline rule-based agent and runner for the Dynamic Pricing RL Environment.

Provides a deterministic rule-based agent that uses simple heuristics to
set prices, along with a runner that evaluates the agent on all three tasks
and outputs scores in JSON format.

The baseline agent serves as a reference point for evaluating learned RL policies.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from env.models import TaskConfig
from env.pricing_env import DynamicPricingEnv
from tasks.task_easy import EasyTaskConfig, EasyTaskGrader
from tasks.task_medium import MediumTaskConfig, MediumTaskGrader
from tasks.task_hard import HardTaskConfig, HardTaskGrader


class RuleBasedAgent:
    """A deterministic rule-based pricing agent.

    Uses simple heuristics to set prices based on market conditions:
    1. Always ensure 20% minimum profit margin
    2. During high demand (>0.7): price = base_cost × 1.5
    3. If our price > competitor: price = competitor × 0.95
    4. Default: price = base_cost × 1.3
    5. Offer discount only when cart_abandonment > 0.6

    This agent is designed to provide a reasonable baseline score
    without any learning, demonstrating what a simple strategy can achieve.
    """

    def __init__(self, name: str = "RuleBasedAgent") -> None:
        """Initialize the rule-based agent.

        Args:
            name: Human-readable identifier for this agent.
        """
        self.name = name

    def act_single(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """Decide an action for a single-product observation.

        Applies the rule-based pricing logic to determine the new price
        and whether to offer a discount.

        Args:
            observation: Dictionary representation of ObservationModel.

        Returns:
            Action dictionary with 'new_price' and 'offer_discount'.
        """
        base_cost = observation.get("base_cost", 100.0)
        demand_level = observation.get("demand_level", 0.5)
        competitor_price = observation.get("competitor_price", 0.0)
        current_price = observation.get("current_price", base_cost * 1.3)
        cart_abandonment = observation.get("cart_abandonment_rate", 0.0)
        hour = observation.get("hour_of_day", 12)

        # Rule 1: Start with default pricing (30% margin)
        new_price = base_cost * 1.3

        # Rule 2: High demand → increase price to 50% margin
        if demand_level > 0.7:
            new_price = base_cost * 1.5

        # Rule 3: Rush hours → surge pricing
        if hour in (8, 9, 18, 19):
            new_price = max(new_price, base_cost * 1.6)

        # Rule 4: Dead hours → lower price to attract volume
        if hour in (0, 1, 2, 3):
            new_price = base_cost * 1.15

        # Rule 5: React to competitor (if active)
        if competitor_price > 0 and current_price > competitor_price:
            new_price = competitor_price * 0.95

        # Rule 6: Ensure minimum 20% profit margin
        minimum_price = base_cost * 1.2
        new_price = max(new_price, minimum_price)

        # Rule 7: Don't go above 2.5x base cost (avoid gouging)
        max_price = base_cost * 2.5
        new_price = min(new_price, max_price)

        # Rule 8: Offer discount when cart abandonment is high
        offer_discount = cart_abandonment > 0.6

        return {
            "new_price": round(new_price, 2),
            "offer_discount": offer_discount,
        }

    def act_multi(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """Decide actions for a multi-product observation.

        Applies the rule-based logic independently to each product,
        with flash sale compliance and budget awareness.

        Args:
            observation: Dictionary representation of MultiProductObservationModel.

        Returns:
            Action dictionary with 'new_prices' and 'offer_discounts'.
        """
        base_costs = observation.get("base_costs", [100.0])
        demand_levels = observation.get("demand_levels", [0.5])
        competitor_prices = observation.get("competitor_prices", [0.0])
        current_prices = observation.get("current_prices", base_costs)
        cart_abandonments = observation.get("cart_abandonment_rates", [0.0])
        hour = observation.get("hour_of_day", 12)
        is_flash = observation.get("is_flash_sale_window", False)
        budget_remaining = observation.get("discount_budget_remaining", 0.0)

        n = len(base_costs)
        new_prices = []
        offer_discounts = []

        for i in range(n):
            base_cost = base_costs[i]
            demand = demand_levels[i] if i < len(demand_levels) else 0.5
            comp_price = competitor_prices[i] if i < len(competitor_prices) else 0.0
            curr_price = current_prices[i] if i < len(current_prices) else base_cost
            cart_ab = cart_abandonments[i] if i < len(cart_abandonments) else 0.0

            if is_flash:
                # Flash sale: drop price to 85% of base cost
                price = base_cost * 0.85
                discount = True
            else:
                # Apply single-product rules per product
                obs_single = {
                    "base_cost": base_cost,
                    "demand_level": demand,
                    "competitor_price": comp_price,
                    "current_price": curr_price,
                    "cart_abandonment_rate": cart_ab,
                    "hour_of_day": hour,
                }
                action = self.act_single(obs_single)
                price = action["new_price"]
                discount = action["offer_discount"] and budget_remaining > base_cost * 0.1

            new_prices.append(round(price, 2))
            offer_discounts.append(discount)

        return {
            "new_prices": new_prices,
            "offer_discounts": offer_discounts,
        }


def run_single_task(
    agent: RuleBasedAgent,
    config: TaskConfig,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run a single task episode with the given agent.

    Args:
        agent: The agent to evaluate.
        config: Task configuration.
        seed: Random seed for reproducibility.

    Returns:
        Dictionary with episode results including revenue and step info.
    """
    env = DynamicPricingEnv(config, seed=seed)
    obs = env.reset()

    episode_info: List[Dict[str, Any]] = []
    total_reward = 0.0

    for step in range(config.max_steps):
        if config.multi_product:
            action = agent.act_multi(obs)
        else:
            action = agent.act_single(obs)

        obs, reward, done, info = env.step(action)
        episode_info.append(info)
        total_reward += reward

        if done:
            break

    return {
        "total_revenue": env.total_revenue,
        "total_units_sold": env.total_units_sold,
        "total_reward": total_reward,
        "avg_customer_rating": env.avg_customer_rating,
        "flash_sale_compliance": env.flash_sale_compliance,
        "price_history": env.price_history,
        "episode_info": episode_info,
        "env": env,
    }


def run_baseline(seed: int = 42, save_path: str = "baseline_results.json") -> Dict[str, Any]:
    """Run the baseline agent on all 3 tasks and compute scores.

    Executes the rule-based agent against each task, grades the
    performance, and saves results to a JSON file.

    Args:
        seed: Random seed for reproducibility.
        save_path: File path to save the JSON results.

    Returns:
        Dictionary with scores for each task and average.
    """
    agent = RuleBasedAgent()

    print("=" * 60)
    print("Dynamic Pricing RL Environment — Baseline Agent")
    print("=" * 60)

    # Task 1: Easy
    print("\n📊 Task 1 — EASY: Stable Market Pricing")
    print("-" * 40)
    easy_config = EasyTaskConfig()
    easy_results = run_single_task(agent, easy_config, seed)
    easy_grader = EasyTaskGrader(seed)
    easy_score = easy_grader.grade(easy_results["env"])
    print(f"  Revenue:  ₹{easy_results['total_revenue']:,.2f}")
    print(f"  Optimal:  ₹{easy_grader.optimal_revenue:,.2f}")
    print(f"  Score:    {easy_score:.4f}")

    # Task 2: Medium
    print("\n📊 Task 2 — MEDIUM: Surge Pricing Challenge")
    print("-" * 40)
    med_config = MediumTaskConfig()
    med_results = run_single_task(agent, med_config, seed)
    med_grader = MediumTaskGrader(seed)
    med_score = med_grader.grade(med_results["env"], med_results["episode_info"])
    print(f"  Revenue:  ₹{med_results['total_revenue']:,.2f}")
    print(f"  Optimal:  ₹{med_grader.optimal_revenue:,.2f}")
    print(f"  Score:    {med_score:.4f}")

    # Task 3: Hard
    print("\n📊 Task 3 — HARD: Festive Season Multi-Product")
    print("-" * 40)
    hard_config = HardTaskConfig()
    hard_results = run_single_task(agent, hard_config, seed)
    hard_grader = HardTaskGrader(seed)
    hard_score = hard_grader.grade(hard_results["env"])
    breakdown = hard_grader.get_detailed_breakdown(hard_results["env"])
    print(f"  Revenue:  ₹{hard_results['total_revenue']:,.2f}")
    print(f"  Optimal:  ₹{hard_grader.optimal_revenue:,.2f}")
    print(f"  Rating:   {hard_results['avg_customer_rating']:.2f}")
    print(f"  Flash OK: {breakdown['flash_sale_score']:.1f}")
    print(f"  Score:    {hard_score:.4f}")

    # Summary
    avg_score = (easy_score + med_score + hard_score) / 3.0

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Easy:     {easy_score:.4f}")
    print(f"  Medium:   {med_score:.4f}")
    print(f"  Hard:     {hard_score:.4f}")
    print(f"  Average:  {avg_score:.4f}")
    print("=" * 60)

    # Build results for JSON output
    results = {
        "task_easy": round(easy_score, 4),
        "task_medium": round(med_score, 4),
        "task_hard": round(hard_score, 4),
        "average": round(avg_score, 4),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "details": {
            "easy": {
                "revenue": round(easy_results["total_revenue"], 2),
                "optimal_revenue": round(easy_grader.optimal_revenue, 2),
                "units_sold": easy_results["total_units_sold"],
            },
            "medium": {
                "revenue": round(med_results["total_revenue"], 2),
                "optimal_revenue": round(med_grader.optimal_revenue, 2),
                "units_sold": med_results["total_units_sold"],
            },
            "hard": {
                "revenue": round(hard_results["total_revenue"], 2),
                "optimal_revenue": round(hard_grader.optimal_revenue, 2),
                "units_sold": hard_results["total_units_sold"],
                "avg_rating": round(hard_results["avg_customer_rating"], 2),
                "breakdown": {
                    k: v for k, v in breakdown.items() if k != "flash_sale_compliance"
                },
            },
        },
    }

    # Save to file
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n💾 Results saved to {save_path}")

    return results


if __name__ == "__main__":
    run_baseline()
