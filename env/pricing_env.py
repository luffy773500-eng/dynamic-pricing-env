"""Main Dynamic Pricing RL Environment.

Implements the OpenEnv-compliant reinforcement learning environment
for dynamic pricing simulation. The agent observes market conditions
and sets prices to maximize revenue over a 24-hour episode.

Supports both single-product and multi-product scenarios.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union

from env.competitor import CompetitorAgent, CompetitorPool
from env.demand_simulator import DemandSimulator
from env.models import (
    ActionModel,
    MultiProductActionModel,
    MultiProductObservationModel,
    ObservationModel,
    RewardModel,
    StateModel,
    TaskConfig,
)


class DynamicPricingEnv:
    """OpenEnv-compliant Dynamic Pricing RL Environment.

    Simulates a 24-hour e-commerce/ride-share pricing platform where
    the agent sets prices every hour (24 steps per episode). The agent
    must balance revenue maximization against penalties for bad pricing
    decisions (gouging, below-cost, stockouts, cart abandonment).

    Supports single-product mode (Tasks 1 & 2) and multi-product mode
    (Task 3) with configurable competitors, seasons, and demand dynamics.

    Args:
        config: TaskConfig defining the scenario parameters.
        seed: Random seed for reproducibility.
    """

    def __init__(self, config: TaskConfig, seed: Optional[int] = None) -> None:
        """Initialize the environment with the given configuration.

        Args:
            config: Task configuration specifying all scenario parameters.
            seed: Random seed for reproducibility across episodes.
        """
        self.config = config
        self.seed = seed
        self._base_seed = seed

        # Core state — initialized in reset()
        self._step_count: int = 0
        self._done: bool = False
        self._total_revenue: float = 0.0
        self._total_units_sold: int = 0
        self._price_history: List[float] = []
        self._reward_history: List[float] = []
        self._demand_history: List[float] = []

        # Single-product state
        self._current_price: float = config.base_cost * 1.2
        self._current_stock: int = config.initial_stock
        self._units_sold_last: int = 0
        self._cart_abandonment: float = 0.0
        self._avg_rating: float = 4.0

        # Multi-product state
        self._current_prices: List[float] = []
        self._current_stocks: List[int] = []
        self._units_sold_last_multi: List[int] = []
        self._cart_abandonments: List[float] = []
        self._discount_budget_remaining: float = config.discount_budget
        self._discount_spend_total: float = 0.0
        self._flash_sale_compliance: List[bool] = []

        # Demand simulator
        self._demand_sim = DemandSimulator(
            base_demand=config.base_demand,
            seed=seed,
        )

        # Competitor setup
        self._competitor: Optional[CompetitorAgent] = None
        self._competitor_pool: Optional[CompetitorPool] = None

        if config.enable_competitor and not config.multi_product:
            self._competitor = CompetitorAgent(
                base_price=config.base_cost * 1.3,
                aggression=0.5,
                name="MainCompetitor",
                seed=(seed + 100) if seed is not None else None,
            )

        if config.multi_product and config.num_competitors > 0:
            comp_configs = self._create_competitor_configs(config)
            self._competitor_pool = CompetitorPool(
                configs=comp_configs,
                seed=(seed + 200) if seed is not None else None,
            )

        # Market share tracking
        self._our_market_share: float = 0.5
        self._our_market_shares: List[float] = [0.5] * max(len(config.product_names), 1)

    def _create_competitor_configs(self, config: TaskConfig) -> List[Dict[str, Any]]:
        """Create competitor configurations for multi-product scenarios.

        Args:
            config: Task configuration.

        Returns:
            List of competitor configuration dictionaries.
        """
        strategies = [
            {"base_price": config.base_cost * 1.2, "aggression": 0.7, "name": "AggressiveCompetitor"},
            {"base_price": config.base_cost * 1.4, "aggression": 0.3, "name": "PassiveCompetitor"},
            {"base_price": config.base_cost * 1.3, "aggression": 0.5, "name": "BalancedCompetitor"},
        ]
        return strategies[: config.num_competitors]

    def reset(self) -> Union[Dict[str, Any], Dict[str, Any]]:
        """Reset the environment to a clean initial state.

        Reinitializes all internal state variables, resets the demand
        simulator and competitors, and returns the initial observation.
        Every call to reset() produces a completely clean state as
        required by the OpenEnv specification.

        Returns:
            Dictionary representation of the initial observation
            (ObservationModel or MultiProductObservationModel).
        """
        self._step_count = 0
        self._done = False
        self._total_revenue = 0.0
        self._total_units_sold = 0
        self._price_history = []
        self._reward_history = []
        self._demand_history = []
        self._avg_rating = 4.0

        # Reset demand simulator
        if self._base_seed is not None:
            self._demand_sim.set_seed(self._base_seed)

        if self.config.multi_product:
            return self._reset_multi_product()
        else:
            return self._reset_single_product()

    def _reset_single_product(self) -> Dict[str, Any]:
        """Reset state for single-product scenarios.

        Returns:
            Initial observation dictionary.
        """
        self._current_price = self.config.base_cost * 1.2
        self._current_stock = self.config.initial_stock
        self._units_sold_last = 0
        self._cart_abandonment = 0.0
        self._our_market_share = 0.5

        if self._competitor:
            self._competitor.reset()

        obs = self._build_observation()
        return obs.model_dump()

    def _reset_multi_product(self) -> Dict[str, Any]:
        """Reset state for multi-product scenarios.

        Returns:
            Initial observation dictionary.
        """
        n = len(self.config.product_names)
        self._current_prices = [cost * 1.2 for cost in self.config.product_base_costs]
        self._current_stocks = list(self.config.product_initial_stocks)
        self._units_sold_last_multi = [0] * n
        self._cart_abandonments = [0.0] * n
        self._our_market_shares = [0.5] * n
        self._discount_budget_remaining = self.config.discount_budget
        self._discount_spend_total = 0.0
        self._flash_sale_compliance = []

        if self._competitor_pool:
            self._competitor_pool.reset()

        obs = self._build_multi_observation()
        return obs.model_dump()

    def step(
        self, action: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """Execute one time step with the given action.

        Processes the agent's pricing decision, simulates market response
        (demand, sales, competitor reaction), computes the reward, and
        returns the new observation.

        Invalid actions are handled gracefully: prices are clipped to be
        positive (minimum 1.0) rather than raising errors.

        Args:
            action: Dictionary representation of ActionModel or
                    MultiProductActionModel.

        Returns:
            Tuple of (observation_dict, reward, done, info_dict).
            - observation_dict: Next state observation
            - reward: Scalar reward for this step
            - done: Whether the episode has ended
            - info_dict: Additional information including reward breakdown
        """
        if self._done:
            obs = self._get_current_obs_dict()
            return obs, 0.0, True, {"error": "Episode already done. Call reset()."}

        if self.config.multi_product:
            return self._step_multi_product(action)
        else:
            return self._step_single_product(action)

    def _step_single_product(
        self, action: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """Execute a step in single-product mode.

        Args:
            action: Action dictionary with 'new_price' and 'offer_discount'.

        Returns:
            Step result tuple (obs, reward, done, info).
        """
        # Parse and validate action
        new_price = max(1.0, float(action.get("new_price", self._current_price)))
        offer_discount = bool(action.get("offer_discount", False))

        self._current_price = new_price
        self._price_history.append(new_price)

        hour = self._step_count % 24
        day = self.config.day_of_week

        # Get competitor price
        comp_price = 0.0
        if self._competitor:
            demand_norm = min(1.0, max(0.0, self._units_sold_last / max(1, self.config.base_demand)))
            comp_price = self._competitor.update_price(
                agent_price=new_price,
                hour=hour,
                demand_level=demand_norm,
                season=self.config.season,
            )

        # Compute demand
        raw_demand = self._demand_sim.compute_demand(
            hour=hour,
            our_price=new_price,
            competitor_price=comp_price,
            season=self.config.season,
            is_holiday=self.config.enable_holidays and self._is_holiday(hour),
            day_of_week=day,
            enable_time_effects=self.config.enable_time_effects,
            enable_competitor=self.config.enable_competitor,
            enable_seasons=self.config.enable_seasons,
            enable_holidays=self.config.enable_holidays,
            base_cost=self.config.base_cost,
        )

        # Discount effect
        if offer_discount:
            raw_demand *= 1.15  # 15% demand boost from coupon

        demand_level = min(1.0, raw_demand / (self.config.base_demand * 2.5))
        self._demand_history.append(demand_level)

        # Units sold = min(demand, stock)
        units_demanded = max(0, int(round(raw_demand)))
        units_sold = min(units_demanded, self._current_stock)
        self._units_sold_last = units_sold
        self._current_stock -= units_sold
        self._total_units_sold += units_sold

        # Cart abandonment
        self._cart_abandonment = self._demand_sim.compute_cart_abandonment(
            new_price, self.config.base_cost, demand_level
        )
        if offer_discount:
            self._cart_abandonment = max(0.0, self._cart_abandonment - 0.15)

        # Revenue
        profit_per_unit = new_price - self.config.base_cost
        step_revenue = units_sold * new_price
        self._total_revenue += step_revenue

        # Market share update
        if self._competitor and comp_price > 0:
            if new_price < comp_price:
                self._our_market_share = min(1.0, self._our_market_share + 0.05)
            elif new_price > comp_price:
                self._our_market_share = max(0.0, self._our_market_share - 0.05)

        # Customer rating update
        self._update_rating(new_price, self.config.base_cost, units_sold, units_demanded)

        # Compute reward
        reward_model = self._compute_reward(
            units_sold=units_sold,
            profit_per_unit=profit_per_unit,
            price=new_price,
            base_cost=self.config.base_cost,
            demand=units_demanded,
            stock_before=self._current_stock + units_sold,
            comp_price=comp_price,
        )

        self._reward_history.append(reward_model.total_reward)

        # Advance step
        self._step_count += 1
        if self._step_count >= self.config.max_steps:
            self._done = True

        # Restock (simulate supply chain restocking some fraction)
        self._current_stock += max(0, int(self.config.initial_stock * 0.3))

        # Build observation
        obs = self._build_observation()

        info = {
            "step": self._step_count,
            "reward_breakdown": reward_model.model_dump(),
            "units_sold": units_sold,
            "units_demanded": units_demanded,
            "competitor_price": comp_price,
            "revenue_this_step": step_revenue,
        }

        return obs.model_dump(), reward_model.total_reward, self._done, info

    def _step_multi_product(
        self, action: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """Execute a step in multi-product mode.

        Args:
            action: Action dictionary with 'new_prices' and 'offer_discounts'.

        Returns:
            Step result tuple (obs, reward, done, info).
        """
        n = len(self.config.product_names)

        # Parse and validate actions
        new_prices_raw = action.get("new_prices", self._current_prices)
        offer_discounts_raw = action.get("offer_discounts", [False] * n)

        new_prices = [max(1.0, float(p)) for p in new_prices_raw[:n]]
        offer_discounts = [bool(d) for d in offer_discounts_raw[:n]]

        # Pad if needed
        while len(new_prices) < n:
            new_prices.append(self._current_prices[len(new_prices)] if len(new_prices) < len(self._current_prices) else 100.0)
        while len(offer_discounts) < n:
            offer_discounts.append(False)

        self._current_prices = new_prices

        hour = self._step_count % 24
        day = self.config.day_of_week
        is_flash = hour in self.config.flash_sale_hours

        # Track flash sale compliance
        if is_flash and self.config.enable_flash_sales:
            # Agent must drop price below base cost during flash sales
            complied = all(
                p <= cost * 0.9
                for p, cost in zip(new_prices, self.config.product_base_costs)
            )
            self._flash_sale_compliance.append(complied)

        # Update competitors
        comp_prices = [0.0] * n
        if self._competitor_pool:
            avg_price = sum(new_prices) / n
            demand_norm = 0.5
            pool_prices = self._competitor_pool.update_prices(
                agent_price=avg_price,
                hour=hour,
                demand_level=demand_norm,
                season=self.config.season,
            )
            # Use average competitor price for each product
            avg_comp = sum(pool_prices) / len(pool_prices) if pool_prices else 0.0
            comp_prices = [avg_comp * (cost / self.config.base_cost) for cost in self.config.product_base_costs]

        total_reward = 0.0
        total_step_revenue = 0.0
        per_product_info: List[Dict[str, Any]] = []

        for i in range(n):
            elasticity = self.config.product_demand_elasticities[i] if i < len(self.config.product_demand_elasticities) else 1.0
            base_cost = self.config.product_base_costs[i]

            raw_demand = self._demand_sim.compute_demand(
                hour=hour,
                our_price=new_prices[i],
                competitor_price=comp_prices[i],
                season=self.config.season,
                is_holiday=self.config.enable_holidays and self._is_holiday(hour),
                day_of_week=day,
                enable_time_effects=self.config.enable_time_effects,
                enable_competitor=self.config.enable_competitor,
                enable_seasons=self.config.enable_seasons,
                enable_holidays=self.config.enable_holidays,
                elasticity=elasticity,
                base_cost=base_cost,
            )

            # Discount logic with budget management
            discount_cost = 0.0
            if offer_discounts[i] and self._discount_budget_remaining > 0:
                discount_cost = base_cost * 0.1  # 10% of base cost per discount
                if discount_cost <= self._discount_budget_remaining:
                    raw_demand *= 1.15
                    self._discount_budget_remaining -= discount_cost
                    self._discount_spend_total += discount_cost

            # Flash sale demand boost
            if is_flash and new_prices[i] <= base_cost * 0.9:
                raw_demand *= 2.0

            units_demanded = max(0, int(round(raw_demand)))
            units_sold = min(units_demanded, self._current_stocks[i])
            self._units_sold_last_multi[i] = units_sold
            self._current_stocks[i] -= units_sold
            self._total_units_sold += units_sold

            # Cart abandonment per product
            demand_level = min(1.0, raw_demand / (self.config.base_demand * 2.5))
            self._cart_abandonments[i] = self._demand_sim.compute_cart_abandonment(
                new_prices[i], base_cost, demand_level
            )
            if offer_discounts[i]:
                self._cart_abandonments[i] = max(0.0, self._cart_abandonments[i] - 0.15)

            # Revenue
            profit_per_unit = new_prices[i] - base_cost
            step_rev = units_sold * new_prices[i]
            total_step_revenue += step_rev

            # Reward per product
            reward = self._compute_reward(
                units_sold=units_sold,
                profit_per_unit=profit_per_unit,
                price=new_prices[i],
                base_cost=base_cost,
                demand=units_demanded,
                stock_before=self._current_stocks[i] + units_sold,
                comp_price=comp_prices[i],
            )
            total_reward += reward.total_reward

            # Market share
            if comp_prices[i] > 0:
                if new_prices[i] < comp_prices[i]:
                    self._our_market_shares[i] = min(1.0, self._our_market_shares[i] + 0.03)
                elif new_prices[i] > comp_prices[i]:
                    self._our_market_shares[i] = max(0.0, self._our_market_shares[i] - 0.03)

            # Restock
            self._current_stocks[i] += max(0, int(self.config.product_initial_stocks[i] * 0.3))

            per_product_info.append({
                "product": self.config.product_names[i],
                "units_sold": units_sold,
                "units_demanded": units_demanded,
                "revenue": step_rev,
                "reward": reward.total_reward,
            })

        self._total_revenue += total_step_revenue
        self._reward_history.append(total_reward)

        # Update rating
        avg_cart_ab = sum(self._cart_abandonments) / n
        self._update_rating_multi(avg_cart_ab)

        # Advance step
        self._step_count += 1
        if self._step_count >= self.config.max_steps:
            self._done = True

        obs = self._build_multi_observation()
        info = {
            "step": self._step_count,
            "total_reward": total_reward,
            "revenue_this_step": total_step_revenue,
            "per_product": per_product_info,
            "is_flash_sale": is_flash,
            "discount_budget_remaining": self._discount_budget_remaining,
        }

        return obs.model_dump(), total_reward, self._done, info

    def state(self) -> Dict[str, Any]:
        """Return the full current environment state.

        Exposes all internal state for debugging, visualization,
        and grading purposes. Required by the OpenEnv specification.

        Returns:
            Dictionary representation of the StateModel.
        """
        current_obs = None
        multi_obs = None

        if self.config.multi_product:
            multi_obs = self._build_multi_observation()
        else:
            current_obs = self._build_observation()

        state = StateModel(
            step_count=self._step_count,
            max_steps=self.config.max_steps,
            done=self._done,
            current_observation=current_obs,
            multi_product_observation=multi_obs,
            total_revenue=round(self._total_revenue, 2),
            total_units_sold=self._total_units_sold,
            price_history=self._price_history.copy(),
            reward_history=self._reward_history.copy(),
            demand_history=self._demand_history.copy(),
        )
        return state.model_dump()

    def _build_observation(self) -> ObservationModel:
        """Build the current single-product observation.

        Returns:
            ObservationModel with current market state.
        """
        hour = self._step_count % 24
        comp_price = self._competitor.current_price if self._competitor else 0.0

        return ObservationModel(
            current_price=round(self._current_price, 2),
            base_cost=self.config.base_cost,
            demand_level=round(self._demand_history[-1], 4) if self._demand_history else 0.5,
            hour_of_day=hour,
            day_of_week=self.config.day_of_week,
            is_holiday=self.config.enable_holidays and self._is_holiday(hour),
            season=self.config.season,
            competitor_price=round(comp_price, 2),
            our_market_share=round(self._our_market_share, 4),
            current_stock=self._current_stock,
            units_sold_last_hour=self._units_sold_last,
            revenue_so_far=round(self._total_revenue, 2),
            cart_abandonment_rate=round(self._cart_abandonment, 4),
            avg_customer_rating=round(self._avg_rating, 2),
        )

    def _build_multi_observation(self) -> MultiProductObservationModel:
        """Build the current multi-product observation.

        Returns:
            MultiProductObservationModel with current market state for all products.
        """
        hour = self._step_count % 24
        n = len(self.config.product_names)

        comp_prices = [0.0] * n
        if self._competitor_pool:
            avg_comp = self._competitor_pool.get_average_price()
            comp_prices = [
                round(avg_comp * (cost / self.config.base_cost), 2)
                for cost in self.config.product_base_costs
            ]

        demand_levels = []
        for i in range(n):
            if self._demand_history:
                dl = min(1.0, max(0.0, self._units_sold_last_multi[i] / max(1, self.config.base_demand)))
            else:
                dl = 0.5
            demand_levels.append(round(dl, 4))

        return MultiProductObservationModel(
            current_prices=[round(p, 2) for p in self._current_prices],
            base_costs=list(self.config.product_base_costs),
            demand_levels=demand_levels,
            hour_of_day=hour,
            day_of_week=self.config.day_of_week,
            is_holiday=self.config.enable_holidays and self._is_holiday(hour),
            season=self.config.season,
            competitor_prices=comp_prices,
            our_market_shares=[round(s, 4) for s in self._our_market_shares],
            current_stocks=list(self._current_stocks),
            units_sold_last_hour=list(self._units_sold_last_multi),
            revenue_so_far=round(self._total_revenue, 2),
            cart_abandonment_rates=[round(c, 4) for c in self._cart_abandonments],
            avg_customer_rating=round(self._avg_rating, 2),
            is_flash_sale_window=(hour in self.config.flash_sale_hours) if self.config.enable_flash_sales else False,
            discount_budget_remaining=round(self._discount_budget_remaining, 2),
            product_names=list(self.config.product_names),
        )

    def _compute_reward(
        self,
        units_sold: int,
        profit_per_unit: float,
        price: float,
        base_cost: float,
        demand: int,
        stock_before: int,
        comp_price: float,
    ) -> RewardModel:
        """Compute the detailed reward for a single product step.

        reward = (units_sold × profit_per_unit)
               - (stockout_penalty if demand > stock)
               - (price_gouging_penalty if price > 3×base_cost)
               - (below_cost_penalty if price < base_cost)
               - (cart_abandonment_rate × 30)
               + (competitor_undercut_bonus if price < competitor AND units_sold > threshold)

        Args:
            units_sold: Number of units actually sold.
            profit_per_unit: Revenue minus cost per unit.
            price: Price at which units were sold.
            base_cost: Base cost of the product.
            demand: Total units demanded.
            stock_before: Stock level before sales.
            comp_price: Competitor's price.

        Returns:
            RewardModel with complete reward breakdown.
        """
        # Revenue component
        revenue_comp = units_sold * profit_per_unit

        # Stockout penalty: lost sales due to insufficient inventory
        stockout_pen = 0.0
        if demand > stock_before:
            missed_sales = demand - stock_before
            stockout_pen = missed_sales * base_cost * 0.3  # penalty per missed unit

        # Price gouging penalty: punish extremely high prices
        gouging_pen = 0.0
        if price > 3.0 * base_cost:
            gouging_pen = (price - 3.0 * base_cost) * 5.0

        # Below cost penalty: selling at a loss
        below_cost_pen = 0.0
        if price < base_cost:
            below_cost_pen = (base_cost - price) * units_sold * 2.0

        # Cart abandonment penalty
        cart_pen = self._cart_abandonment * 30.0 if not self.config.multi_product else 0.0

        # Competitor undercut bonus
        undercut_bonus = 0.0
        if comp_price > 0 and price < comp_price:
            threshold = max(1, int(self.config.base_demand * 0.2))
            if units_sold > threshold:
                undercut_bonus = (comp_price - price) * units_sold * 0.1

        total = revenue_comp - stockout_pen - gouging_pen - below_cost_pen - cart_pen + undercut_bonus

        return RewardModel(
            total_reward=round(total, 2),
            revenue_component=round(revenue_comp, 2),
            stockout_penalty=round(stockout_pen, 2),
            price_gouging_penalty=round(gouging_pen, 2),
            below_cost_penalty=round(below_cost_pen, 2),
            cart_abandonment_penalty=round(cart_pen, 2),
            competitor_undercut_bonus=round(undercut_bonus, 2),
        )

    def _update_rating(
        self, price: float, base_cost: float, units_sold: int, units_demanded: int
    ) -> None:
        """Update the average customer rating based on pricing and service.

        Ratings improve with fair pricing and good availability.
        Ratings decline with price gouging and stockouts.

        Args:
            price: Current price.
            base_cost: Base cost.
            units_sold: Units sold this step.
            units_demanded: Units demanded this step.
        """
        # Price fairness effect
        price_ratio = price / base_cost if base_cost > 0 else 2.0
        if price_ratio <= 1.3:
            rating_delta = 0.1  # Fair price → happy customers
        elif price_ratio <= 2.0:
            rating_delta = 0.0  # Acceptable
        elif price_ratio <= 3.0:
            rating_delta = -0.1  # Getting expensive
        else:
            rating_delta = -0.3  # Price gouging → angry customers

        # Availability effect
        if units_demanded > 0 and units_sold < units_demanded:
            fill_rate = units_sold / units_demanded
            if fill_rate < 0.5:
                rating_delta -= 0.2

        self._avg_rating = max(1.0, min(5.0, self._avg_rating + rating_delta))

    def _update_rating_multi(self, avg_cart_abandonment: float) -> None:
        """Update rating in multi-product mode.

        Args:
            avg_cart_abandonment: Average cart abandonment across products.
        """
        if avg_cart_abandonment > 0.6:
            self._avg_rating = max(1.0, self._avg_rating - 0.15)
        elif avg_cart_abandonment > 0.3:
            self._avg_rating = max(1.0, self._avg_rating - 0.05)
        elif avg_cart_abandonment < 0.2:
            self._avg_rating = min(5.0, self._avg_rating + 0.05)

    def _is_holiday(self, hour: int) -> bool:
        """Check if the current time represents a holiday period.

        In the simulation, holidays occur randomly based on the
        day_of_week setting and config.

        Args:
            hour: Current hour.

        Returns:
            True if this is a holiday period.
        """
        if not self.config.enable_holidays:
            return False
        # Simulate holidays on specific days
        return self.config.day_of_week in (5, 6)  # Weekends as holidays

    def _get_current_obs_dict(self) -> Dict[str, Any]:
        """Get current observation as a dictionary.

        Returns:
            Current observation dictionary.
        """
        if self.config.multi_product:
            return self._build_multi_observation().model_dump()
        return self._build_observation().model_dump()

    # ----- Grading helper properties -----

    @property
    def total_revenue(self) -> float:
        """Total revenue accumulated in the episode.

        Returns:
            Cumulative revenue.
        """
        return self._total_revenue

    @property
    def total_units_sold(self) -> int:
        """Total units sold in the episode.

        Returns:
            Cumulative units sold.
        """
        return self._total_units_sold

    @property
    def price_history(self) -> List[float]:
        """Full price history for the episode.

        Returns:
            List of prices set at each step.
        """
        return self._price_history.copy()

    @property
    def avg_customer_rating(self) -> float:
        """Current average customer rating.

        Returns:
            Rating between 1.0 and 5.0.
        """
        return self._avg_rating

    @property
    def flash_sale_compliance(self) -> List[bool]:
        """Flash sale compliance records.

        Returns:
            List of booleans indicating whether the agent complied
            with flash sale requirements at each flash sale hour.
        """
        return list(self._flash_sale_compliance)

    @property
    def discount_spend(self) -> float:
        """Total discount budget spent.

        Returns:
            Total discount expenditure.
        """
        return self._discount_spend_total
