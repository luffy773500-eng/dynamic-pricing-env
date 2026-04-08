"""Pydantic models for the Dynamic Pricing RL Environment.

Defines all data models used throughout the environment including
observations, actions, rewards, and internal state representations.
All models use full type hints and field descriptions as required
by the OpenEnv specification.
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class ObservationModel(BaseModel):
    """Observation returned to the agent at each time step.

    Contains all market signals the agent can observe to make
    pricing decisions, including demand indicators, competitor
    information, and internal sales metrics.
    """

    current_price: float = Field(
        ...,
        description="Agent's currently set price for the product (must be > 0).",
        gt=0,
    )
    base_cost: float = Field(
        ...,
        description="Cost to acquire or produce the item. The agent should price above this.",
        gt=0,
    )
    demand_level: float = Field(
        ...,
        description="Normalized demand level between 0.0 (no demand) and 1.0 (peak demand).",
        ge=0.0,
        le=1.0,
    )
    hour_of_day: int = Field(
        ...,
        description="Current hour of the simulated day (0-23).",
        ge=0,
        le=23,
    )
    day_of_week: int = Field(
        ...,
        description="Day of the week: 0=Monday through 6=Sunday.",
        ge=0,
        le=6,
    )
    is_holiday: bool = Field(
        ...,
        description="Whether the current day is a holiday (demand spikes on holidays).",
    )
    season: str = Field(
        ...,
        description="Current season affecting demand: 'festive', 'normal', or 'off-season'.",
    )
    competitor_price: float = Field(
        ...,
        description="Price currently being charged by the rival competitor.",
        ge=0,
    )
    our_market_share: float = Field(
        ...,
        description="Our current market share as a fraction between 0.0 and 1.0.",
        ge=0.0,
        le=1.0,
    )
    current_stock: int = Field(
        ...,
        description="Number of units currently available in inventory.",
        ge=0,
    )
    units_sold_last_hour: int = Field(
        ...,
        description="Number of units sold in the previous hour (recent sales velocity).",
        ge=0,
    )
    revenue_so_far: float = Field(
        ...,
        description="Total revenue accumulated so far in the current episode.",
        ge=0,
    )
    cart_abandonment_rate: float = Field(
        ...,
        description="Fraction of carts abandoned (0.0–1.0). High values indicate price is too high.",
        ge=0.0,
        le=1.0,
    )
    avg_customer_rating: float = Field(
        ...,
        description="Average customer satisfaction rating on a 1.0–5.0 scale.",
        ge=1.0,
        le=5.0,
    )


class MultiProductObservationModel(BaseModel):
    """Observation model for multi-product scenarios (Task 3 - Hard).

    Each field is a list with one entry per product. The agent
    must manage pricing across all products simultaneously.
    """

    current_prices: List[float] = Field(
        ...,
        description="Currently set prices for each product.",
    )
    base_costs: List[float] = Field(
        ...,
        description="Base costs for each product.",
    )
    demand_levels: List[float] = Field(
        ...,
        description="Normalized demand levels (0.0–1.0) for each product.",
    )
    hour_of_day: int = Field(
        ...,
        description="Current hour of the simulated day (0-23).",
        ge=0,
        le=23,
    )
    day_of_week: int = Field(
        ...,
        description="Day of the week: 0=Monday through 6=Sunday.",
        ge=0,
        le=6,
    )
    is_holiday: bool = Field(
        ...,
        description="Whether the current day is a holiday.",
    )
    season: str = Field(
        ...,
        description="Current season: 'festive', 'normal', or 'off-season'.",
    )
    competitor_prices: List[float] = Field(
        ...,
        description="Competitor prices for each product.",
    )
    our_market_shares: List[float] = Field(
        ...,
        description="Market shares (0.0–1.0) for each product.",
    )
    current_stocks: List[int] = Field(
        ...,
        description="Current inventory for each product.",
    )
    units_sold_last_hour: List[int] = Field(
        ...,
        description="Units sold last hour for each product.",
    )
    revenue_so_far: float = Field(
        ...,
        description="Total revenue accumulated across all products.",
        ge=0,
    )
    cart_abandonment_rates: List[float] = Field(
        ...,
        description="Cart abandonment rates (0.0–1.0) for each product.",
    )
    avg_customer_rating: float = Field(
        ...,
        description="Overall average customer rating (1.0–5.0).",
        ge=1.0,
        le=5.0,
    )
    is_flash_sale_window: bool = Field(
        ...,
        description="Whether the current hour is a flash sale window (agent MUST drop prices).",
    )
    discount_budget_remaining: float = Field(
        ...,
        description="Remaining discount budget for the episode (starts at 5000).",
        ge=0,
    )
    product_names: List[str] = Field(
        ...,
        description="Names of the products being sold.",
    )


class ActionModel(BaseModel):
    """Action the agent takes at each time step.

    The agent sets a new price and optionally offers a discount
    coupon to reduce cart abandonment.
    """

    new_price: float = Field(
        ...,
        description="New price to set for the product. Must be greater than 0.",
        gt=0,
    )
    offer_discount: bool = Field(
        ...,
        description="Whether to offer a discount coupon to customers (reduces cart abandonment).",
    )


class MultiProductActionModel(BaseModel):
    """Action model for multi-product scenarios (Task 3 - Hard).

    The agent sets prices and discount flags for each product.
    """

    new_prices: List[float] = Field(
        ...,
        description="New prices to set for each product. All must be > 0.",
    )
    offer_discounts: List[bool] = Field(
        ...,
        description="Whether to offer discount coupons for each product.",
    )


class RewardModel(BaseModel):
    """Detailed reward breakdown returned at each time step.

    Provides transparency into how the reward was computed,
    enabling the agent to understand which components contributed
    positively or negatively.
    """

    total_reward: float = Field(
        ...,
        description="Net reward for the current step (sum of all components).",
    )
    revenue_component: float = Field(
        ...,
        description="Revenue earned: units_sold × profit_per_unit.",
    )
    stockout_penalty: float = Field(
        ...,
        description="Penalty incurred when demand exceeds available stock.",
    )
    price_gouging_penalty: float = Field(
        ...,
        description="Penalty for setting price above 3× base cost.",
    )
    below_cost_penalty: float = Field(
        ...,
        description="Penalty for setting price below base cost.",
    )
    cart_abandonment_penalty: float = Field(
        ...,
        description="Penalty proportional to cart abandonment rate.",
    )
    competitor_undercut_bonus: float = Field(
        ...,
        description="Bonus for undercutting competitor while maintaining good sales.",
    )


class StateModel(BaseModel):
    """Full internal state of the environment.

    Used by the state() method to expose the complete environment
    state for debugging, visualization, and grading purposes.
    """

    step_count: int = Field(
        ...,
        description="Current step number within the episode.",
        ge=0,
    )
    max_steps: int = Field(
        ...,
        description="Maximum steps per episode.",
        gt=0,
    )
    done: bool = Field(
        ...,
        description="Whether the episode has ended.",
    )
    current_observation: Optional[ObservationModel] = Field(
        None,
        description="Current observation (single-product mode).",
    )
    multi_product_observation: Optional[MultiProductObservationModel] = Field(
        None,
        description="Current observation (multi-product mode).",
    )
    total_revenue: float = Field(
        ...,
        description="Total revenue accumulated in the episode.",
    )
    total_units_sold: int = Field(
        ...,
        description="Total units sold in the episode.",
    )
    price_history: List[float] = Field(
        default_factory=list,
        description="History of prices set by the agent.",
    )
    reward_history: List[float] = Field(
        default_factory=list,
        description="History of rewards received.",
    )
    demand_history: List[float] = Field(
        default_factory=list,
        description="History of demand levels observed.",
    )


class TaskConfig(BaseModel):
    """Configuration for a pricing task.

    Defines all parameters needed to set up a specific
    pricing scenario (easy, medium, or hard).
    """

    task_id: str = Field(
        ...,
        description="Unique identifier for the task (e.g., 'easy', 'medium', 'hard').",
    )
    task_name: str = Field(
        ...,
        description="Human-readable name for the task.",
    )
    difficulty: str = Field(
        ...,
        description="Difficulty level: 'easy', 'medium', or 'hard'.",
    )
    base_cost: float = Field(
        ...,
        description="Base cost of the product.",
        gt=0,
    )
    initial_stock: int = Field(
        ...,
        description="Initial inventory stock.",
        gt=0,
    )
    max_steps: int = Field(
        ...,
        description="Maximum number of steps per episode.",
        gt=0,
    )
    enable_time_effects: bool = Field(
        ...,
        description="Whether time-of-day affects demand.",
    )
    enable_competitor: bool = Field(
        ...,
        description="Whether a competitor is active.",
    )
    enable_seasons: bool = Field(
        ...,
        description="Whether seasonal effects are enabled.",
    )
    enable_holidays: bool = Field(
        ...,
        description="Whether holiday demand spikes are enabled.",
    )
    season: str = Field(
        default="normal",
        description="Season setting: 'festive', 'normal', or 'off-season'.",
    )
    day_of_week: int = Field(
        default=0,
        description="Starting day of week (0=Monday, 6=Sunday).",
        ge=0,
        le=6,
    )
    base_demand: float = Field(
        default=100.0,
        description="Base demand level before modifiers.",
        gt=0,
    )
    # Multi-product fields
    multi_product: bool = Field(
        default=False,
        description="Whether this task involves multiple products.",
    )
    product_names: List[str] = Field(
        default_factory=list,
        description="Names of products in multi-product mode.",
    )
    product_base_costs: List[float] = Field(
        default_factory=list,
        description="Base costs per product in multi-product mode.",
    )
    product_initial_stocks: List[int] = Field(
        default_factory=list,
        description="Initial stocks per product in multi-product mode.",
    )
    product_demand_elasticities: List[float] = Field(
        default_factory=list,
        description="Demand elasticity per product in multi-product mode.",
    )
    num_competitors: int = Field(
        default=0,
        description="Number of competing agents.",
    )
    enable_flash_sales: bool = Field(
        default=False,
        description="Whether flash sale windows occur.",
    )
    discount_budget: float = Field(
        default=0.0,
        description="Total discount budget for the episode.",
    )
    flash_sale_hours: List[int] = Field(
        default_factory=list,
        description="Hours during which flash sales are active.",
    )
