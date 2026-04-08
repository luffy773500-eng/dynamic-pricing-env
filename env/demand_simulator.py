"""Demand simulation engine for the Dynamic Pricing RL Environment.

Implements realistic demand curves that respond to time-of-day,
day-of-week, season, competition, and random noise. All random
operations use a settable seed for full reproducibility.
"""

from __future__ import annotations

import random
from typing import Optional


class DemandSimulator:
    """Simulates market demand based on multiple environmental factors.

    Demand is computed as:
        demand = base_demand × time_factor × competition_factor
                 × season_factor × holiday_factor × noise

    Each factor captures a different real-world market dynamic,
    producing realistic demand curves suitable for RL training.

    Args:
        base_demand: Baseline demand level before any modifiers.
        seed: Random seed for reproducibility. If None, uses system randomness.
    """

    def __init__(self, base_demand: float = 100.0, seed: Optional[int] = None) -> None:
        """Initialize the demand simulator.

        Args:
            base_demand: The baseline demand before modifiers are applied.
            seed: Random seed for reproducibility.
        """
        self.base_demand = base_demand
        self._rng = random.Random(seed)

    def set_seed(self, seed: int) -> None:
        """Reset the random seed for reproducibility.

        Args:
            seed: New random seed value.
        """
        self._rng = random.Random(seed)

    def get_time_factor(self, hour: int, enable_time_effects: bool = True) -> float:
        """Compute the time-of-day demand multiplier.

        Rush hours (8-10am, 6-8pm) see 2× demand, while dead hours
        (midnight–4am) see only 0.2× demand. All other hours are 1.0×.

        Args:
            hour: Hour of the day (0-23).
            enable_time_effects: Whether time effects are active.

        Returns:
            Time-of-day demand multiplier.
        """
        if not enable_time_effects:
            return 1.0

        # Rush hours: 8-10am and 6-8pm
        if hour in (8, 9, 18, 19):
            return 2.0
        # Dead hours: midnight to 4am
        elif hour in (0, 1, 2, 3):
            return 0.2
        # Moderate morning/evening
        elif hour in (7, 10, 17, 20):
            return 1.5
        # Normal hours
        else:
            return 1.0

    def get_competition_factor(
        self,
        our_price: float,
        competitor_price: float,
        enable_competitor: bool = True,
    ) -> float:
        """Compute the competition demand multiplier.

        If our price is below the competitor's, we attract more customers
        (1.3× demand). If above, we lose customers (0.8× demand).

        Args:
            our_price: Our currently set price.
            competitor_price: Competitor's current price.
            enable_competitor: Whether competition effects are active.

        Returns:
            Competition demand multiplier.
        """
        if not enable_competitor or competitor_price <= 0:
            return 1.0

        if our_price < competitor_price:
            return 1.3
        elif our_price > competitor_price:
            return 0.8
        else:
            return 1.0

    def get_season_factor(self, season: str, enable_seasons: bool = True) -> float:
        """Compute the seasonal demand multiplier.

        Festive seasons see 1.8× demand, off-seasons see 0.6×,
        and normal seasons have no effect (1.0×).

        Args:
            season: Current season ('festive', 'normal', or 'off-season').
            enable_seasons: Whether seasonal effects are active.

        Returns:
            Seasonal demand multiplier.
        """
        if not enable_seasons:
            return 1.0

        season_map = {
            "festive": 1.8,
            "normal": 1.0,
            "off-season": 0.6,
        }
        return season_map.get(season, 1.0)

    def get_holiday_factor(self, is_holiday: bool, enable_holidays: bool = True) -> float:
        """Compute the holiday demand multiplier.

        Holidays see a 1.5× demand boost.

        Args:
            is_holiday: Whether today is a holiday.
            enable_holidays: Whether holiday effects are active.

        Returns:
            Holiday demand multiplier.
        """
        if not enable_holidays:
            return 1.0

        return 1.5 if is_holiday else 1.0

    def get_day_of_week_factor(self, day_of_week: int) -> float:
        """Compute the day-of-week demand multiplier.

        Weekends (Saturday=5, Sunday=6) see 1.5× demand.

        Args:
            day_of_week: Day of week (0=Monday, 6=Sunday).

        Returns:
            Day-of-week demand multiplier.
        """
        if day_of_week in (5, 6):
            return 1.5
        return 1.0

    def get_gaussian_noise(self, mean: float = 0.0, std: float = 0.1) -> float:
        """Generate Gaussian noise for demand randomness.

        Args:
            mean: Mean of the Gaussian distribution.
            std: Standard deviation of the Gaussian distribution.

        Returns:
            A noise value sampled from N(mean, std).
        """
        return self._rng.gauss(mean, std)

    def get_price_elasticity(
        self, price: float, base_cost: float, elasticity: float = 1.0
    ) -> float:
        """Compute price elasticity effect on demand.

        Higher prices relative to base cost reduce demand. The
        elasticity parameter controls how sensitive demand is to
        price changes — higher elasticity means more price-sensitive
        customers.

        Args:
            price: Current price being charged.
            base_cost: Base production/acquisition cost.
            elasticity: Demand elasticity coefficient (higher = more sensitive).

        Returns:
            Price elasticity demand multiplier (0.0–1.5 range).
        """
        if base_cost <= 0:
            return 1.0

        price_ratio = price / base_cost
        # Use exponential decay for more realistic price sensitivity:
        # At 1.0x base cost, factor is ~1.5 (very attractive price)
        # At 1.5x base cost, factor is ~1.14
        # At 2.0x base cost, factor is ~0.87
        # At 3.0x base cost, factor is ~0.5
        # At 5.0x base cost, factor is ~0.17
        # At 10x+ base cost, factor is ~0.0 (virtually no demand)
        import math
        decay = math.exp(-0.5 * elasticity * (price_ratio - 1.0))
        factor = 1.5 * decay
        return max(0.001, min(factor, 1.5))

    def compute_demand(
        self,
        hour: int,
        our_price: float,
        competitor_price: float,
        season: str,
        is_holiday: bool,
        day_of_week: int = 0,
        enable_time_effects: bool = True,
        enable_competitor: bool = True,
        enable_seasons: bool = True,
        enable_holidays: bool = True,
        elasticity: float = 1.0,
        base_cost: float = 100.0,
    ) -> float:
        """Compute total demand for the current conditions.

        Combines all demand factors multiplicatively, then adds
        Gaussian noise and clips to ensure demand is non-negative.

        demand = base_demand × time_factor × competition_factor
                 × season_factor × holiday_factor × day_factor
                 × price_elasticity × (1 + noise)

        Args:
            hour: Hour of the day (0-23).
            our_price: Our current price.
            competitor_price: Competitor's current price.
            season: Current season string.
            is_holiday: Whether today is a holiday.
            day_of_week: Day of week (0=Monday, 6=Sunday).
            enable_time_effects: Enable time-of-day effects.
            enable_competitor: Enable competitor effects.
            enable_seasons: Enable seasonal effects.
            enable_holidays: Enable holiday effects.
            elasticity: Demand elasticity coefficient.
            base_cost: Base cost for price elasticity calculation.

        Returns:
            Computed demand as a non-negative float representing
            expected units demanded.
        """
        time_f = self.get_time_factor(hour, enable_time_effects)
        comp_f = self.get_competition_factor(our_price, competitor_price, enable_competitor)
        season_f = self.get_season_factor(season, enable_seasons)
        holiday_f = self.get_holiday_factor(is_holiday, enable_holidays)
        day_f = self.get_day_of_week_factor(day_of_week) if enable_time_effects else 1.0
        price_f = self.get_price_elasticity(our_price, base_cost, elasticity)
        noise = self.get_gaussian_noise(0.0, 0.1)

        demand = (
            self.base_demand
            * time_f
            * comp_f
            * season_f
            * holiday_f
            * day_f
            * price_f
            * (1.0 + noise)
        )

        # Demand cannot be negative
        return max(0.0, demand)

    def compute_cart_abandonment(self, price: float, base_cost: float, demand_level: float) -> float:
        """Compute cart abandonment rate based on pricing.

        Higher prices relative to base cost lead to higher abandonment.
        Low demand also increases abandonment (fewer motivated buyers).

        Args:
            price: Current price being charged.
            base_cost: Base production/acquisition cost.
            demand_level: Current normalized demand level (0.0–1.0).

        Returns:
            Cart abandonment rate between 0.0 and 1.0.
        """
        if base_cost <= 0:
            return 0.5

        price_ratio = price / base_cost
        # Base abandonment increases with price ratio
        base_abandonment = min(1.0, max(0.0, (price_ratio - 1.0) * 0.2))
        # Lower demand → higher abandonment
        demand_effect = max(0.0, (1.0 - demand_level) * 0.15)
        # Add small random variation
        noise = self._rng.uniform(-0.05, 0.05)

        abandonment = base_abandonment + demand_effect + noise
        return max(0.0, min(1.0, abandonment))
