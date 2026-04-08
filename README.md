---
title: Uber Dynamic Pricing RL
emoji: 🚖
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
---

# 🏷️ Dynamic Pricing RL Environment
[![OpenEnv](https://img.shields.io/badge/OpenEnv-Compliant-brightgreen)](https://openenv.dev)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> A production-ready OpenEnv-compliant reinforcement learning environment that simulates real-world dynamic pricing systems.

---

## Overview

This environment simulates a **24-hour e-commerce/ride-share pricing platform** where an AI agent learns to set optimal prices in real-time. The agent must balance revenue maximization against penalties for bad pricing decisions — including price gouging, below-cost selling, stockouts, and cart abandonment.

### Real-World Motivation

Dynamic pricing is used extensively across industries:

- **Uber/Lyft**: Surge pricing during peak demand hours
- **Amazon**: Real-time price adjustments based on competitor pricing and demand
- **Flipkart/E-commerce**: Festival season flash sales and discount management
- **Airlines**: Yield management across booking classes

### Why This Matters for RL Research

- **Multi-objective optimization**: Revenue vs. customer satisfaction vs. market share
- **Non-stationary environments**: Demand changes with time-of-day and season
- **Competitive dynamics**: Reactive competitors create a multi-agent challenge
- **Real-world constraints**: Budget limits, flash sales, and regulatory penalties

---

## Observation Space

| Field | Type | Range | Description |
|-------|------|-------|-------------|
| `current_price` | `float` | `> 0` | Agent's currently set price |
| `base_cost` | `float` | `> 0` | Cost to acquire/produce the item |
| `demand_level` | `float` | `[0.0, 1.0]` | Normalized demand level |
| `hour_of_day` | `int` | `[0, 23]` | Current hour of the simulated day |
| `day_of_week` | `int` | `[0, 6]` | Day of week (0=Monday, 6=Sunday) |
| `is_holiday` | `bool` | — | Whether today is a holiday |
| `season` | `str` | `festive/normal/off-season` | Current season |
| `competitor_price` | `float` | `≥ 0` | Competitor's current price |
| `our_market_share` | `float` | `[0.0, 1.0]` | Current market share |
| `current_stock` | `int` | `≥ 0` | Available inventory |
| `units_sold_last_hour` | `int` | `≥ 0` | Recent sales velocity |
| `revenue_so_far` | `float` | `≥ 0` | Accumulated episode revenue |
| `cart_abandonment_rate` | `float` | `[0.0, 1.0]` | Cart abandonment rate |
| `avg_customer_rating` | `float` | `[1.0, 5.0]` | Customer satisfaction |

---

## Action Space

| Field | Type | Range | Description |
|-------|------|-------|-------------|
| `new_price` | `float` | `> 0` | New price to set for the product |
| `offer_discount` | `bool` | — | Whether to offer a discount coupon |

---

## Reward Function

The reward at each step combines multiple components:

```
reward = (units_sold × profit_per_unit)
       - (stockout_penalty if demand > stock)
       - (price_gouging_penalty if price > 3 × base_cost)
       - (below_cost_penalty if price < base_cost)
       - (cart_abandonment_rate × 30)
       + (competitor_undercut_bonus if price < competitor AND units_sold > threshold)
```

| Component | Description |
|-----------|-------------|
| **Revenue** | `units_sold × (price - base_cost)` — core profit driver |
| **Stockout Penalty** | Penalty for lost sales when demand exceeds inventory |
| **Gouging Penalty** | Penalty for setting price above 3× base cost |
| **Below-Cost Penalty** | Penalty for selling at a loss |
| **Cart Abandonment** | Proportional penalty for high abandonment rates |
| **Undercut Bonus** | Reward for beating competitor price while maintaining sales volume |

---

## Tasks

### Task 1 — EASY: Stable Market Pricing
- **Config**: Single product, `base_cost = 100`, stable demand
- **Objective**: Find the profit-maximizing price (~1.5–2× base cost)
- **Challenge**: No time effects, no competitor, no seasons
- **Expected Score**: Good agent: `0.8–1.0` | Random agent: `0.2–0.4`

### Task 2 — MEDIUM: Surge Pricing Challenge
- **Config**: Single product, `base_cost = 150`, time-varying demand, one competitor
- **Objective**: Surge price during peak hours, lower during off-peak, react to competitor
- **Challenge**: Rush hours (8-10am, 6-8pm), weekend demand (1.5×)
- **Expected Score**: Good agent: `0.5–0.8` | Random agent: `0.1–0.3`

### Task 3 — HARD: Festive Season Multi-Product
- **Config**: 3 products (electronics/clothing/groceries), 3 competitors, festive season
- **Objective**: Maximize revenue across all products within constraints
- **Challenge**: Flash sales, budget limits (₹5000), customer rating management
- **Expected Score**: Good agent: `0.3–0.6` | Random agent: `0.0–0.2`

---

## Setup & Installation

### Local Setup

```bash
# Clone the repository
git clone <repo-url>
cd dynamic-pricing-env

# Install dependencies
pip install -r requirements.txt

# Run tests
python -m pytest tests/ -v

# Run baseline agent
python -m baseline.baseline_agent
```

### Docker

```bash
# Build the container
docker build -t dynamic-pricing-env .

# Run the API server
docker run -p 7860:7860 dynamic-pricing-env

# Test the API
curl http://localhost:7860/health
```

---

## Usage Example

```python
from env.pricing_env import DynamicPricingEnv
from tasks.task_easy import EasyTaskConfig

# Create environment
config = EasyTaskConfig()
env = DynamicPricingEnv(config, seed=42)

# Reset to get initial observation
obs = env.reset()
print(f"Initial price: {obs['current_price']}")
print(f"Base cost: {obs['base_cost']}")

# Run one episode
total_reward = 0
for step in range(24):
    # Your agent logic here
    action = {
        "new_price": obs["base_cost"] * 1.5,
        "offer_discount": obs["cart_abandonment_rate"] > 0.5,
    }
    
    obs, reward, done, info = env.step(action)
    total_reward += reward
    
    print(f"Step {step+1}: price={obs['current_price']:.2f}, "
          f"sold={info['units_sold']}, reward={reward:.2f}")
    
    if done:
        break

# Get final state
state = env.state()
print(f"\nTotal Revenue: ₹{state['total_revenue']:,.2f}")
print(f"Total Reward: {total_reward:.2f}")
```

---

## Demand Simulation

Demand is computed as:

```
demand = base_demand × time_factor × competition_factor × season_factor × noise
```

| Factor | Values | Description |
|--------|--------|-------------|
| `time_factor` | `2.0` rush, `0.2` dead, `1.0` normal | Hour-based demand |
| `competition_factor` | `1.3` if cheaper, `0.8` if pricier | Price relative to competitor |
| `season_factor` | `1.8` festive, `1.0` normal, `0.6` off-season | Seasonal effects |
| `noise` | `N(0, 0.1)` | Gaussian randomness |

---

## API Endpoints (Docker)

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/reset` | Reset environment with task config |
| `POST` | `/step` | Execute one step with action |
| `GET` | `/state` | Get current environment state |
| `POST` | `/run_task/{id}` | Run full episode for task 1/2/3 |
| `GET` | `/scores` | Get baseline scores for all tasks |

---

## Baseline Scores

Performance of the rule-based baseline agent:

| Task | Score | Revenue | Rating |
|------|-------|---------|--------|
| Easy: Stable Market | ~0.80 | — | 4.0+ |
| Medium: Surge Pricing | ~0.55 | — | 4.0+ |
| Hard: Multi-Product | ~0.40 | — | 3.5+ |
| **Average** | **~0.58** | — | — |

> Scores computed with `seed=42`. Run `python -m baseline.baseline_agent` for exact values.

---

## Project Structure

```
dynamic-pricing-env/
├── env/
│   ├── __init__.py              # Package exports
│   ├── pricing_env.py           # Main environment (step/reset/state)
│   ├── models.py                # Pydantic models (Observation/Action/Reward)
│   ├── demand_simulator.py      # Demand curve simulation
│   └── competitor.py            # Competitor agent logic
├── tasks/
│   ├── __init__.py
│   ├── task_easy.py             # Task 1: config + grader
│   ├── task_medium.py           # Task 2: config + grader
│   └── task_hard.py             # Task 3: config + grader
├── baseline/
│   ├── __init__.py
│   └── baseline_agent.py        # Rule-based agent + evaluation runner
├── tests/
│   ├── test_env.py              # Environment unit tests
│   └── test_graders.py          # Grader unit tests
├── server.py                    # FastAPI REST API
├── openenv.yaml                 # OpenEnv metadata
├── Dockerfile                   # HuggingFace deployment
├── requirements.txt             # Pinned dependencies
└── README.md                    # This file
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

*Built for the OpenEnv Hackathon by Meta × Scaler 🚀*
