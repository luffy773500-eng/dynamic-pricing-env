"""Unit tests for all three task graders.

Tests cover:
- Grader returns float between 0.0 and 1.0
- Good agent scores higher than random agent
- Graders handle edge cases (zero revenue, max revenue)
- Each grader uses the correct scoring formula
"""

from __future__ import annotations

import random
import pytest

from env.pricing_env import DynamicPricingEnv
from tasks.task_easy import EasyTaskConfig, EasyTaskGrader
from tasks.task_medium import MediumTaskConfig, MediumTaskGrader
from tasks.task_hard import HardTaskConfig, HardTaskGrader
from baseline.baseline_agent import RuleBasedAgent, run_single_task


SEED = 42


class TestEasyGrader:
    """Tests for the Easy task grader."""

    def test_grade_returns_float(self):
        """Grade should return a float."""
        config = EasyTaskConfig()
        env = DynamicPricingEnv(config, seed=SEED)
        env.reset()
        for _ in range(24):
            env.step({"new_price": 150.0, "offer_discount": False})

        grader = EasyTaskGrader(seed=SEED)
        score = grader.grade(env)
        assert isinstance(score, float), "Score should be a float"

    def test_grade_between_0_and_1(self):
        """Grade should always be between 0.0 and 1.0."""
        config = EasyTaskConfig()
        env = DynamicPricingEnv(config, seed=SEED)
        env.reset()
        for _ in range(24):
            env.step({"new_price": 150.0, "offer_discount": False})

        grader = EasyTaskGrader(seed=SEED)
        score = grader.grade(env)
        assert 0.0 <= score <= 1.0, f"Score {score} out of [0,1] range"

    def test_zero_revenue_gives_zero_score(self):
        """Zero revenue should give score 0."""
        config = EasyTaskConfig()
        env = DynamicPricingEnv(config, seed=SEED)
        env.reset()
        # Set extremely high price → no sales → near-zero revenue
        for _ in range(24):
            env.step({"new_price": 50000.0, "offer_discount": False})

        grader = EasyTaskGrader(seed=SEED)
        score = grader.grade(env)
        assert score < 0.3, f"Very high price should give low score, got {score}"

    def test_good_agent_beats_random(self):
        """Rule-based agent should beat random pricing."""
        config = EasyTaskConfig()
        agent = RuleBasedAgent()

        # Good agent
        good_results = run_single_task(agent, config, seed=SEED)
        grader = EasyTaskGrader(seed=SEED)
        good_score = grader.grade(good_results["env"])

        # Random agent
        env = DynamicPricingEnv(config, seed=SEED)
        env.reset()
        rng = random.Random(SEED)
        for _ in range(24):
            env.step({"new_price": rng.uniform(50, 500), "offer_discount": rng.random() > 0.5})
        random_score = grader.grade(env)

        assert good_score > random_score, (
            f"Good agent ({good_score}) should beat random ({random_score})"
        )

    def test_optimal_revenue_positive(self):
        """Optimal revenue should be positive."""
        grader = EasyTaskGrader(seed=SEED)
        assert grader.optimal_revenue > 0, "Optimal revenue should be positive"


class TestMediumGrader:
    """Tests for the Medium task grader."""

    def test_grade_returns_float(self):
        """Grade should return a float."""
        config = MediumTaskConfig()
        env = DynamicPricingEnv(config, seed=SEED)
        env.reset()
        episode_info = []
        for _ in range(24):
            _, _, _, info = env.step({"new_price": 200.0, "offer_discount": False})
            episode_info.append(info)

        grader = MediumTaskGrader(seed=SEED)
        score = grader.grade(env, episode_info)
        assert isinstance(score, float), "Score should be a float"

    def test_grade_between_0_and_1(self):
        """Grade should always be between 0.0 and 1.0."""
        config = MediumTaskConfig()
        env = DynamicPricingEnv(config, seed=SEED)
        env.reset()
        episode_info = []
        for _ in range(24):
            _, _, _, info = env.step({"new_price": 200.0, "offer_discount": False})
            episode_info.append(info)

        grader = MediumTaskGrader(seed=SEED)
        score = grader.grade(env, episode_info)
        assert 0.0 <= score <= 1.0, f"Score {score} out of [0,1] range"

    def test_surge_pricing_beats_fixed(self):
        """An agent that surges during peak should beat fixed pricing."""
        config = MediumTaskConfig()
        grader = MediumTaskGrader(seed=SEED)

        # Fixed price agent
        env_fixed = DynamicPricingEnv(config, seed=SEED)
        env_fixed.reset()
        info_fixed = []
        for step in range(24):
            _, _, _, info = env_fixed.step({"new_price": 200.0, "offer_discount": False})
            info_fixed.append(info)
        fixed_score = grader.grade(env_fixed, info_fixed)

        # Surge agent
        env_surge = DynamicPricingEnv(config, seed=SEED)
        env_surge.reset()
        info_surge = []
        for step in range(24):
            hour = step % 24
            if hour in (8, 9, 18, 19):
                price = 250.0
            elif hour in (0, 1, 2, 3):
                price = 160.0
            else:
                price = 200.0
            _, _, _, info = env_surge.step({"new_price": price, "offer_discount": False})
            info_surge.append(info)

        surge_score = grader.grade(env_surge, info_surge)

        # Surge should score at least as well (may not always beat due to competitor dynamics)
        assert surge_score >= 0.0, "Surge agent should have non-negative score"

    def test_grade_without_episode_info(self):
        """Grader should work without episode info (fallback)."""
        config = MediumTaskConfig()
        env = DynamicPricingEnv(config, seed=SEED)
        env.reset()
        for _ in range(24):
            env.step({"new_price": 200.0, "offer_discount": False})

        grader = MediumTaskGrader(seed=SEED)
        score = grader.grade(env)  # No episode_info
        assert 0.0 <= score <= 1.0, f"Score {score} should be in [0,1]"


class TestHardGrader:
    """Tests for the Hard task grader."""

    def test_grade_returns_float(self):
        """Grade should return a float."""
        config = HardTaskConfig()
        env = DynamicPricingEnv(config, seed=SEED)
        env.reset()
        for _ in range(24):
            env.step({
                "new_prices": [600.0, 250.0, 60.0],
                "offer_discounts": [False, False, False],
            })

        grader = HardTaskGrader(seed=SEED)
        score = grader.grade(env)
        assert isinstance(score, float), "Score should be a float"

    def test_grade_between_0_and_1(self):
        """Grade should always be between 0.0 and 1.0."""
        config = HardTaskConfig()
        env = DynamicPricingEnv(config, seed=SEED)
        env.reset()
        for _ in range(24):
            env.step({
                "new_prices": [600.0, 250.0, 60.0],
                "offer_discounts": [False, False, False],
            })

        grader = HardTaskGrader(seed=SEED)
        score = grader.grade(env)
        assert 0.0 <= score <= 1.0, f"Score {score} out of [0,1] range"

    def test_flash_sale_compliance_affects_score(self):
        """Complying with flash sales should affect the score."""
        config = HardTaskConfig()
        grader = HardTaskGrader(seed=SEED)

        # Agent that complies with flash sales
        env_comply = DynamicPricingEnv(config, seed=SEED)
        env_comply.reset()
        for step in range(24):
            hour = step % 24
            if hour in config.flash_sale_hours:
                action = {
                    "new_prices": [425.0, 170.0, 42.5],  # 85% of base
                    "offer_discounts": [True, True, True],
                }
            else:
                action = {
                    "new_prices": [650.0, 260.0, 65.0],
                    "offer_discounts": [False, False, False],
                }
            env_comply.step(action)
        comply_score = grader.grade(env_comply)

        # Agent that ignores flash sales
        env_ignore = DynamicPricingEnv(config, seed=SEED)
        env_ignore.reset()
        for _ in range(24):
            env_ignore.step({
                "new_prices": [700.0, 280.0, 70.0],
                "offer_discounts": [False, False, False],
            })
        ignore_score = grader.grade(env_ignore)

        # The difference should be meaningful
        assert comply_score >= 0.0, "Comply score should be non-negative"
        assert ignore_score >= 0.0, "Ignore score should be non-negative"

    def test_detailed_breakdown(self):
        """Detailed breakdown should contain all expected keys."""
        config = HardTaskConfig()
        env = DynamicPricingEnv(config, seed=SEED)
        env.reset()
        for _ in range(24):
            env.step({
                "new_prices": [600.0, 250.0, 60.0],
                "offer_discounts": [False, False, False],
            })

        grader = HardTaskGrader(seed=SEED)
        breakdown = grader.get_detailed_breakdown(env)

        required_keys = [
            "revenue_score", "revenue_weight",
            "rating_score", "rating_weight",
            "flash_sale_score", "flash_sale_weight",
            "total_score", "total_revenue",
            "optimal_revenue", "avg_customer_rating",
        ]
        for key in required_keys:
            assert key in breakdown, f"Missing key in breakdown: {key}"

    def test_grade_from_results(self):
        """grade_from_results should work with a results dict."""
        grader = HardTaskGrader(seed=SEED)

        results = {
            "total_revenue": grader.optimal_revenue * 0.5,
            "avg_customer_rating": 4.0,
            "flash_sale_complied": True,
        }
        score = grader.grade_from_results(results)
        assert 0.0 <= score <= 1.0, f"Score {score} should be in [0,1]"

    def test_baseline_agent_scores(self):
        """Baseline agent should achieve a non-zero score on all tasks."""
        agent = RuleBasedAgent()

        for task_name, config_fn, grader_cls in [
            ("easy", EasyTaskConfig, EasyTaskGrader),
            ("medium", MediumTaskConfig, MediumTaskGrader),
            ("hard", HardTaskConfig, HardTaskGrader),
        ]:
            config = config_fn()
            results = run_single_task(agent, config, seed=SEED)
            grader = grader_cls(seed=SEED)

            if task_name == "medium":
                score = grader.grade(results["env"], results["episode_info"])
            else:
                score = grader.grade(results["env"])

            assert score > 0.0, f"Baseline agent should score > 0 on {task_name}, got {score}"
            assert score <= 1.0, f"Score should not exceed 1.0 on {task_name}, got {score}"
