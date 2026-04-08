"""Competitor agent simulation for the Dynamic Pricing RL Environment.

Implements reactive competitor agents that adjust their pricing based
on market conditions and the player agent's pricing decisions. Each
competitor has configurable aggression and randomness parameters to
create diverse competitive landscapes.
"""

from __future__ import annotations

import random
from typing import Optional


class CompetitorAgent:
    """Simulates a market competitor with reactive pricing behavior.

    The competitor starts at a base price and adjusts based on the
    player agent's price and market conditions. Randomness ensures
    the competitor is not perfectly predictable, creating a realistic
    competitive environment.

    Args:
        base_price: Starting price for the competitor.
        aggression: How aggressively the competitor reacts to price changes (0.0–1.0).
        name: Human-readable name for the competitor.
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        base_price: float = 150.0,
        aggression: float = 0.5,
        name: str = "Competitor",
        seed: Optional[int] = None,
    ) -> None:
        """Initialize the competitor agent.

        Args:
            base_price: Starting base price for the competitor.
            aggression: How aggressively the competitor reacts (0.0–1.0).
            name: Name identifier for the competitor.
            seed: Random seed for reproducibility.
        """
        self.base_price = base_price
        self.current_price = base_price
        self.aggression = max(0.0, min(1.0, aggression))
        self.name = name
        self._rng = random.Random(seed)
        self._price_history: list[float] = [base_price]

    def set_seed(self, seed: int) -> None:
        """Reset the random seed for reproducibility.

        Args:
            seed: New random seed value.
        """
        self._rng = random.Random(seed)

    def reset(self) -> float:
        """Reset the competitor to its initial state.

        Returns:
            The competitor's initial base price.
        """
        self.current_price = self.base_price
        self._price_history = [self.base_price]
        return self.current_price

    def update_price(
        self,
        agent_price: float,
        hour: int,
        demand_level: float,
        season: str = "normal",
    ) -> float:
        """Update the competitor's price in response to market conditions.

        The competitor uses a reactive strategy:
        1. If the agent's price is lower, the competitor may lower their price.
        2. If the agent's price is higher, the competitor may raise theirs to capture margin.
        3. Time-of-day and demand affect the competitor's pricing.
        4. Random noise prevents perfect predictability.

        Args:
            agent_price: The player agent's current price.
            hour: Current hour of the day (0-23).
            demand_level: Current normalized demand (0.0–1.0).
            season: Current season ('festive', 'normal', 'off-season').

        Returns:
            Updated competitor price.
        """
        # Step 1: React to agent's price
        price_diff = agent_price - self.current_price
        reaction = price_diff * self.aggression * 0.3

        # Step 2: Time-of-day adjustment (competitors also surge price)
        time_adjustment = 0.0
        if hour in (8, 9, 18, 19):
            time_adjustment = self.base_price * 0.1 * self.aggression
        elif hour in (0, 1, 2, 3):
            time_adjustment = -self.base_price * 0.05

        # Step 3: Season adjustment
        season_adjustment = 0.0
        if season == "festive":
            season_adjustment = self.base_price * 0.15
        elif season == "off-season":
            season_adjustment = -self.base_price * 0.1

        # Step 4: Demand-responsive adjustment
        demand_adjustment = (demand_level - 0.5) * self.base_price * 0.1

        # Step 5: Random noise for unpredictability
        noise = self._rng.gauss(0, self.base_price * 0.03)

        # Combine all adjustments
        new_price = self.current_price + reaction + time_adjustment + season_adjustment + demand_adjustment + noise

        # Ensure price stays within reasonable bounds (0.7x to 2.5x base price)
        new_price = max(self.base_price * 0.7, min(self.base_price * 2.5, new_price))

        self.current_price = round(new_price, 2)
        self._price_history.append(self.current_price)

        return self.current_price

    @property
    def price_history(self) -> list[float]:
        """Return the full price history of this competitor.

        Returns:
            List of all historical prices.
        """
        return list(self._price_history)

    @property
    def average_price(self) -> float:
        """Compute the average price across the episode.

        Returns:
            Mean price over all time steps.
        """
        if not self._price_history:
            return self.base_price
        return sum(self._price_history) / len(self._price_history)


class CompetitorPool:
    """Manages multiple competitor agents for multi-competitor scenarios.

    Creates and manages a pool of competitors with different strategies,
    each with their own aggression levels and base prices.

    Args:
        configs: List of dicts with keys 'base_price', 'aggression', 'name'.
        seed: Base random seed (each competitor gets seed + index).
    """

    def __init__(
        self,
        configs: list[dict],
        seed: Optional[int] = None,
    ) -> None:
        """Initialize the competitor pool.

        Args:
            configs: List of competitor configuration dictionaries.
            seed: Base random seed for reproducibility.
        """
        self.competitors: list[CompetitorAgent] = []
        for i, cfg in enumerate(configs):
            comp_seed = (seed + i) if seed is not None else None
            self.competitors.append(
                CompetitorAgent(
                    base_price=cfg.get("base_price", 150.0),
                    aggression=cfg.get("aggression", 0.5),
                    name=cfg.get("name", f"Competitor_{i+1}"),
                    seed=comp_seed,
                )
            )

    def reset(self) -> list[float]:
        """Reset all competitors to initial state.

        Returns:
            List of initial prices for all competitors.
        """
        return [comp.reset() for comp in self.competitors]

    def update_prices(
        self,
        agent_price: float,
        hour: int,
        demand_level: float,
        season: str = "normal",
    ) -> list[float]:
        """Update all competitors' prices.

        Args:
            agent_price: The player agent's current price.
            hour: Current hour of the day (0-23).
            demand_level: Current normalized demand (0.0–1.0).
            season: Current season.

        Returns:
            List of updated prices for all competitors.
        """
        return [
            comp.update_price(agent_price, hour, demand_level, season)
            for comp in self.competitors
        ]

    def get_average_price(self) -> float:
        """Get the average current price across all competitors.

        Returns:
            Mean current price of all competitors.
        """
        if not self.competitors:
            return 0.0
        return sum(c.current_price for c in self.competitors) / len(self.competitors)

    def get_min_price(self) -> float:
        """Get the minimum current price among all competitors.

        Returns:
            Lowest current price of any competitor.
        """
        if not self.competitors:
            return 0.0
        return min(c.current_price for c in self.competitors)
