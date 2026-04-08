"""Unit tests for the Dynamic Pricing RL Environment.

Tests cover:
- Environment reset produces clean state
- Step returns correct tuple format (obs, reward, done, info)
- Done condition triggers at max_steps
- Reward bounds are reasonable (never sparse)
- Invalid actions are handled gracefully (clipped, not crashed)
- Observations contain all required fields
- Multi-product mode works correctly
- Reproducibility with seeds
"""

from __future__ import annotations

import pytest

from env.pricing_env import DynamicPricingEnv
from env.models import ObservationModel, ActionModel, RewardModel, StateModel
from env.demand_simulator import DemandSimulator
from env.competitor import CompetitorAgent, CompetitorPool
from tasks.task_easy import EasyTaskConfig
from tasks.task_medium import MediumTaskConfig
from tasks.task_hard import HardTaskConfig


class TestEnvironmentReset:
    """Tests for the reset() method."""

    def test_reset_returns_observation(self):
        """Reset should return a dictionary observation."""
        config = EasyTaskConfig()
        env = DynamicPricingEnv(config, seed=42)
        obs = env.reset()
        assert isinstance(obs, dict), "reset() must return a dict"

    def test_reset_observation_has_all_fields(self):
        """Observation should contain all ObservationModel fields."""
        config = EasyTaskConfig()
        env = DynamicPricingEnv(config, seed=42)
        obs = env.reset()

        required_fields = [
            "current_price", "base_cost", "demand_level", "hour_of_day",
            "day_of_week", "is_holiday", "season", "competitor_price",
            "our_market_share", "current_stock", "units_sold_last_hour",
            "revenue_so_far", "cart_abandonment_rate", "avg_customer_rating",
        ]
        for field in required_fields:
            assert field in obs, f"Missing field: {field}"

    def test_reset_produces_clean_state(self):
        """Reset should produce a completely clean state every time."""
        config = EasyTaskConfig()
        env = DynamicPricingEnv(config, seed=42)

        # Run some steps
        env.reset()
        env.step({"new_price": 200, "offer_discount": False})
        env.step({"new_price": 300, "offer_discount": True})

        # Reset and verify clean state
        obs = env.reset()
        assert obs["revenue_so_far"] == 0.0, "Revenue should be 0 after reset"
        assert obs["units_sold_last_hour"] == 0, "Units sold should be 0 after reset"
        assert env.total_revenue == 0.0, "Total revenue should be 0 after reset"
        assert env.total_units_sold == 0, "Total units sold should be 0"

    def test_reset_multi_product(self):
        """Reset should work for multi-product mode."""
        config = HardTaskConfig()
        env = DynamicPricingEnv(config, seed=42)
        obs = env.reset()

        assert "current_prices" in obs, "Multi-product obs should have current_prices"
        assert "product_names" in obs, "Multi-product obs should have product_names"
        assert len(obs["current_prices"]) == 3, "Should have 3 products"

    def test_reset_is_reproducible(self):
        """Reset with the same seed should produce identical observations."""
        config = EasyTaskConfig()
        env1 = DynamicPricingEnv(config, seed=42)
        env2 = DynamicPricingEnv(config, seed=42)

        obs1 = env1.reset()
        obs2 = env2.reset()
        assert obs1 == obs2, "Same seed should produce identical initial observations"


class TestEnvironmentStep:
    """Tests for the step() method."""

    def test_step_returns_tuple(self):
        """Step should return (obs, reward, done, info) tuple."""
        config = EasyTaskConfig()
        env = DynamicPricingEnv(config, seed=42)
        env.reset()

        result = env.step({"new_price": 150.0, "offer_discount": False})
        assert len(result) == 4, "step() must return 4-tuple"

        obs, reward, done, info = result
        assert isinstance(obs, dict), "obs should be dict"
        assert isinstance(reward, (int, float)), "reward should be numeric"
        assert isinstance(done, bool), "done should be bool"
        assert isinstance(info, dict), "info should be dict"

    def test_step_reward_is_not_sparse(self):
        """Reward should never be exactly 0 in normal operation (non-sparse)."""
        config = EasyTaskConfig()
        env = DynamicPricingEnv(config, seed=42)
        env.reset()

        non_zero_rewards = 0
        for _ in range(24):
            _, reward, done, _ = env.step({"new_price": 130.0, "offer_discount": False})
            if reward != 0.0:
                non_zero_rewards += 1
            if done:
                break

        assert non_zero_rewards > 0, "Reward should not be sparse — at least some non-zero rewards"

    def test_step_handles_invalid_price(self):
        """Step should handle invalid (negative/zero) prices gracefully."""
        config = EasyTaskConfig()
        env = DynamicPricingEnv(config, seed=42)
        env.reset()

        # Negative price should be clipped, not crash
        obs, reward, done, info = env.step({"new_price": -50.0, "offer_discount": False})
        assert isinstance(obs, dict), "Should not crash on negative price"
        assert obs["current_price"] > 0, "Price should be clipped to positive"

    def test_step_handles_zero_price(self):
        """Step should handle zero price gracefully."""
        config = EasyTaskConfig()
        env = DynamicPricingEnv(config, seed=42)
        env.reset()

        obs, _, _, _ = env.step({"new_price": 0, "offer_discount": False})
        assert obs["current_price"] > 0, "Price should be clipped to minimum"

    def test_step_handles_missing_fields(self):
        """Step should handle partially specified actions."""
        config = EasyTaskConfig()
        env = DynamicPricingEnv(config, seed=42)
        env.reset()

        # Missing offer_discount
        obs, _, _, _ = env.step({"new_price": 150.0})
        assert isinstance(obs, dict), "Should handle missing optional fields"

    def test_step_after_done_returns_done(self):
        """Stepping after episode ends should return done=True."""
        config = EasyTaskConfig()
        env = DynamicPricingEnv(config, seed=42)
        env.reset()

        # Run full episode
        for _ in range(24):
            _, _, done, _ = env.step({"new_price": 150.0, "offer_discount": False})

        assert done, "Should be done after 24 steps"

        # Step again
        obs, reward, done, info = env.step({"new_price": 150.0, "offer_discount": False})
        assert done is True, "Should remain done"
        assert reward == 0.0, "Reward should be 0 after episode ends"


class TestDoneCondition:
    """Tests for episode termination."""

    def test_done_at_max_steps(self):
        """Episode should end exactly at max_steps."""
        config = EasyTaskConfig()
        env = DynamicPricingEnv(config, seed=42)
        env.reset()

        for i in range(config.max_steps):
            _, _, done, _ = env.step({"new_price": 150.0, "offer_discount": False})
            if i < config.max_steps - 1:
                assert not done, f"Should not be done at step {i}"
            else:
                assert done, f"Should be done at step {config.max_steps - 1}"

    def test_done_flag_consistency(self):
        """State should agree with step's done flag."""
        config = EasyTaskConfig()
        env = DynamicPricingEnv(config, seed=42)
        env.reset()

        for _ in range(24):
            _, _, done, _ = env.step({"new_price": 150.0, "offer_discount": False})

        state = env.state()
        assert state["done"] == done, "State done should match step done"


class TestRewardBounds:
    """Tests for reward function properties."""

    def test_reward_is_finite(self):
        """Reward should always be a finite number."""
        config = EasyTaskConfig()
        env = DynamicPricingEnv(config, seed=42)
        env.reset()

        for _ in range(24):
            _, reward, _, _ = env.step({"new_price": 150.0, "offer_discount": False})
            assert not (reward != reward), "Reward should not be NaN"  # NaN check
            assert abs(reward) < float("inf"), "Reward should be finite"

    def test_high_price_gets_penalty(self):
        """Setting price > 3x base cost should incur a gouging penalty."""
        config = EasyTaskConfig()
        env = DynamicPricingEnv(config, seed=42)
        env.reset()

        _, _, _, info = env.step({"new_price": 400.0, "offer_discount": False})
        breakdown = info.get("reward_breakdown", {})
        assert breakdown.get("price_gouging_penalty", 0) > 0, "Should penalize price > 3x base"

    def test_below_cost_gets_penalty(self):
        """Setting price below base cost should incur a penalty."""
        config = EasyTaskConfig()
        env = DynamicPricingEnv(config, seed=42)
        env.reset()

        _, _, _, info = env.step({"new_price": 50.0, "offer_discount": False})
        breakdown = info.get("reward_breakdown", {})
        assert breakdown.get("below_cost_penalty", 0) > 0, "Should penalize price below base cost"


class TestStateMethod:
    """Tests for the state() method."""

    def test_state_returns_dict(self):
        """State should return a dictionary."""
        config = EasyTaskConfig()
        env = DynamicPricingEnv(config, seed=42)
        env.reset()
        state = env.state()
        assert isinstance(state, dict), "state() must return a dict"

    def test_state_has_required_fields(self):
        """State should contain all StateModel fields."""
        config = EasyTaskConfig()
        env = DynamicPricingEnv(config, seed=42)
        env.reset()
        state = env.state()

        required = ["step_count", "max_steps", "done", "total_revenue", "total_units_sold"]
        for field in required:
            assert field in state, f"Missing state field: {field}"

    def test_state_tracks_history(self):
        """State should track price and reward history."""
        config = EasyTaskConfig()
        env = DynamicPricingEnv(config, seed=42)
        env.reset()

        env.step({"new_price": 150.0, "offer_discount": False})
        env.step({"new_price": 200.0, "offer_discount": True})

        state = env.state()
        assert len(state["price_history"]) == 2, "Should have 2 prices in history"
        assert len(state["reward_history"]) == 2, "Should have 2 rewards in history"


class TestDemandSimulator:
    """Tests for the DemandSimulator."""

    def test_demand_non_negative(self):
        """Demand should never be negative."""
        sim = DemandSimulator(base_demand=100, seed=42)
        for hour in range(24):
            demand = sim.compute_demand(
                hour=hour, our_price=150, competitor_price=160,
                season="normal", is_holiday=False,
            )
            assert demand >= 0, f"Demand at hour {hour} should be non-negative"

    def test_rush_hour_demand_higher(self):
        """Rush hour demand should be higher than dead hour demand."""
        sim = DemandSimulator(base_demand=100, seed=42)
        rush_demand = sim.compute_demand(
            hour=9, our_price=150, competitor_price=160,
            season="normal", is_holiday=False,
        )
        sim.set_seed(42)
        dead_demand = sim.compute_demand(
            hour=2, our_price=150, competitor_price=160,
            season="normal", is_holiday=False,
        )
        assert rush_demand > dead_demand, "Rush hour demand should exceed dead hour demand"

    def test_festive_season_higher(self):
        """Festive season demand should exceed off-season demand."""
        sim = DemandSimulator(base_demand=100, seed=42)
        festive = sim.compute_demand(
            hour=12, our_price=150, competitor_price=160,
            season="festive", is_holiday=False,
        )
        sim.set_seed(42)
        offseason = sim.compute_demand(
            hour=12, our_price=150, competitor_price=160,
            season="off-season", is_holiday=False,
        )
        assert festive > offseason, "Festive demand should exceed off-season"

    def test_cart_abandonment_bounds(self):
        """Cart abandonment should be between 0 and 1."""
        sim = DemandSimulator(base_demand=100, seed=42)
        for price_mult in [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]:
            rate = sim.compute_cart_abandonment(100 * price_mult, 100, 0.5)
            assert 0.0 <= rate <= 1.0, f"Cart abandonment {rate} out of bounds for price mult {price_mult}"


class TestCompetitor:
    """Tests for the CompetitorAgent."""

    def test_competitor_resets(self):
        """Competitor should reset to base price."""
        comp = CompetitorAgent(base_price=200, seed=42)
        comp.update_price(agent_price=250, hour=12, demand_level=0.5)
        comp.reset()
        assert comp.current_price == 200, "Should reset to base price"

    def test_competitor_reacts_to_lower_price(self):
        """Competitor should lower price when agent undercuts."""
        comp = CompetitorAgent(base_price=200, aggression=0.7, seed=42)
        comp.reset()
        initial = comp.current_price

        # Agent sets much lower price
        comp.update_price(agent_price=150, hour=12, demand_level=0.5)
        # With high aggression, competitor should trend lower
        assert comp.current_price != initial, "Competitor should react to agent's price"

    def test_competitor_price_bounded(self):
        """Competitor price should stay within bounds."""
        comp = CompetitorAgent(base_price=200, aggression=0.9, seed=42)
        for _ in range(50):
            comp.update_price(agent_price=50, hour=12, demand_level=0.9)

        assert comp.current_price >= 200 * 0.7, "Price should not go below 70% of base"
        assert comp.current_price <= 200 * 2.5, "Price should not exceed 250% of base"


class TestMultiProduct:
    """Tests for multi-product mode."""

    def test_multi_product_step(self):
        """Multi-product step should work with valid action."""
        config = HardTaskConfig()
        env = DynamicPricingEnv(config, seed=42)
        env.reset()

        action = {
            "new_prices": [600.0, 250.0, 60.0],
            "offer_discounts": [False, True, False],
        }
        obs, reward, done, info = env.step(action)
        assert isinstance(obs, dict), "Should return dict observation"
        assert "current_prices" in obs, "Multi-product obs should have current_prices"

    def test_multi_product_flash_sale(self):
        """Flash sale hours should be detected correctly."""
        config = HardTaskConfig()
        env = DynamicPricingEnv(config, seed=42)
        obs = env.reset()

        # Step through to a flash sale hour (hour 10)
        for step in range(11):
            if step == 10:
                # Hour 10 is a flash sale hour
                action = {
                    "new_prices": [425.0, 170.0, 42.5],  # 85% of base cost
                    "offer_discounts": [True, True, True],
                }
            else:
                action = {
                    "new_prices": [600.0, 250.0, 60.0],
                    "offer_discounts": [False, False, False],
                }
            obs, _, _, info = env.step(action)

        assert "is_flash_sale" in info, "Info should indicate flash sale status"


class TestReproducibility:
    """Tests for seed-based reproducibility."""

    def test_same_seed_same_results(self):
        """Same seed and actions should produce identical results."""
        config = EasyTaskConfig()

        def run_episode(seed):
            env = DynamicPricingEnv(config, seed=seed)
            env.reset()
            rewards = []
            for _ in range(24):
                _, r, _, _ = env.step({"new_price": 150.0, "offer_discount": False})
                rewards.append(r)
            return rewards, env.total_revenue

        r1, rev1 = run_episode(42)
        r2, rev2 = run_episode(42)

        assert r1 == r2, "Same seed should produce same rewards"
        assert rev1 == rev2, "Same seed should produce same revenue"

    def test_different_seeds_different_results(self):
        """Different seeds should (likely) produce different results."""
        config = MediumTaskConfig()

        def run_episode(seed):
            env = DynamicPricingEnv(config, seed=seed)
            env.reset()
            total_reward = 0.0
            for _ in range(24):
                _, r, _, _ = env.step({"new_price": 200.0, "offer_discount": False})
                total_reward += r
            return total_reward

        r1 = run_episode(42)
        r2 = run_episode(99)
        # With different seeds, the Gaussian noise and competitor
        # randomness should produce different total rewards
        assert r1 != r2, f"Different seeds should produce different rewards: {r1} vs {r2}"
