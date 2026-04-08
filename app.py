"""Gradio UI for the Dynamic Pricing RL Environment.

Provides an interactive web interface for Hugging Face Spaces deployment.
Users can run baseline agents, step through episodes manually, and
visualize pricing performance across all three difficulty levels.
"""

from __future__ import annotations

import json
import random
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr

from env.pricing_env import DynamicPricingEnv
from env.models import TaskConfig
from tasks.task_easy import EasyTaskConfig, EasyTaskGrader
from tasks.task_medium import MediumTaskConfig, MediumTaskGrader
from tasks.task_hard import HardTaskConfig, HardTaskGrader
from baseline.baseline_agent import RuleBasedAgent, run_single_task

# ── Globals ──────────────────────────────────────────────────────────
_env: Optional[DynamicPricingEnv] = None
_config: Optional[TaskConfig] = None
_step_log: List[Dict[str, Any]] = []
_obs: Optional[Dict[str, Any]] = None


# ── Helper Functions ─────────────────────────────────────────────────

def _get_config(task: str) -> TaskConfig:
    """Get task configuration by name."""
    return {"Easy": EasyTaskConfig, "Medium": MediumTaskConfig, "Hard": HardTaskConfig}[task]()


def _get_grader(task: str, seed: int = 42):
    """Get grader by task name."""
    return {"Easy": EasyTaskGrader, "Medium": MediumTaskGrader, "Hard": HardTaskGrader}[task](seed)


def _fmt_obs(obs: Dict[str, Any], multi: bool = False) -> str:
    """Format observation dict as readable markdown table."""
    if multi:
        lines = ["| Field | Values |", "|-------|--------|"]
        skip = {"product_names"}
        for k, v in obs.items():
            if k in skip:
                continue
            if isinstance(v, list):
                v_str = ", ".join(f"{x:.2f}" if isinstance(x, float) else str(x) for x in v)
            elif isinstance(v, float):
                v_str = f"{v:,.2f}"
            else:
                v_str = str(v)
            lines.append(f"| `{k}` | {v_str} |")
        products = obs.get("product_names", [])
        if products:
            lines.insert(2, f"| `products` | {', '.join(products)} |")
        return "\n".join(lines)
    else:
        lines = ["| Field | Value |", "|-------|-------|"]
        for k, v in obs.items():
            v_str = f"{v:,.2f}" if isinstance(v, float) else str(v)
            lines.append(f"| `{k}` | {v_str} |")
        return "\n".join(lines)


def _build_charts(log: List[Dict[str, Any]]) -> Dict:
    """Build chart data from step log."""
    if not log:
        return None

    steps = list(range(1, len(log) + 1))
    prices = [s.get("price", 0) for s in log]
    rewards = [s.get("reward", 0) for s in log]
    sold = [s.get("units_sold", 0) for s in log]
    revenue = []
    cumulative = 0
    for s in log:
        cumulative += s.get("revenue", 0)
        revenue.append(cumulative)

    return {
        "steps": steps,
        "prices": prices,
        "rewards": rewards,
        "sold": sold,
        "revenue": revenue,
    }


# ── Tab 1: Run Baseline ─────────────────────────────────────────────

def run_baseline_tab(seed: int) -> Tuple[str, str]:
    """Run the baseline agent on all 3 tasks and return formatted results."""
    seed = int(seed)
    agent = RuleBasedAgent()
    results = []

    for task_name, config_fn, grader_cls in [
        ("Easy", EasyTaskConfig, EasyTaskGrader),
        ("Medium", MediumTaskConfig, MediumTaskGrader),
        ("Hard", HardTaskConfig, HardTaskGrader),
    ]:
        config = config_fn()
        res = run_single_task(agent, config, seed)
        grader = grader_cls(seed)
        if task_name == "Medium":
            score = grader.grade(res["env"], res["episode_info"])
        else:
            score = grader.grade(res["env"])

        results.append({
            "task": task_name,
            "score": score,
            "revenue": res["total_revenue"],
            "optimal": grader.optimal_revenue,
            "units_sold": res["total_units_sold"],
            "rating": res["avg_customer_rating"],
        })

    avg = sum(r["score"] for r in results) / 3

    # Build markdown table
    md = "## 📊 Baseline Agent Results\n\n"
    md += "| Task | Score | Revenue | Optimal Revenue | Units Sold | Rating |\n"
    md += "|------|-------|---------|-----------------|------------|--------|\n"
    for r in results:
        emoji = "🟢" if r["score"] >= 0.7 else "🟡" if r["score"] >= 0.4 else "🔴"
        md += f"| {emoji} {r['task']} | **{r['score']:.4f}** | ₹{r['revenue']:,.2f} | ₹{r['optimal']:,.2f} | {r['units_sold']} | {r['rating']:.1f} |\n"
    md += f"\n### Average Score: **{avg:.4f}**\n"

    # Bar chart data
    bar_data = {r["task"]: r["score"] for r in results}

    return md, bar_data


# ── Tab 2: Interactive Environment ───────────────────────────────────

def reset_env(task: str, seed: int) -> Tuple[str, str, str]:
    """Reset the environment for interactive play."""
    global _env, _config, _step_log, _obs

    seed = int(seed)
    _config = _get_config(task)
    _env = DynamicPricingEnv(_config, seed=seed)
    _obs = _env.reset()
    _step_log = []

    multi = _config.multi_product
    obs_md = f"## Environment Reset — {task} Task\n\n"
    obs_md += f"**Base Cost:** ₹{_config.base_cost:,.0f} | "
    obs_md += f"**Max Steps:** {_config.max_steps} | "
    obs_md += f"**Season:** {_config.season}\n\n"
    obs_md += _fmt_obs(_obs, multi)

    status = f"✅ Ready — Step 0/{_config.max_steps}"

    return obs_md, status, ""


def step_env(price: float, discount: bool) -> Tuple[str, str, str, str]:
    """Take one step in the environment."""
    global _env, _obs, _step_log

    if _env is None:
        return "⚠️ Please reset the environment first.", "", "", ""

    state = _env.state()
    if state["done"]:
        grader = _get_grader("Easy" if _config.task_id == "easy" else "Medium" if _config.task_id == "medium" else "Hard")
        score = grader.grade(_env, [s.get("info", {}) for s in _step_log]) if _config.task_id == "medium" else grader.grade(_env)
        return f"🏁 Episode finished! **Final Score: {score:.4f}**", "", "", f"Score: {score:.4f}"

    if _config.multi_product:
        # For multi-product, replicate the price across products with cost-based scaling
        prices = [price * (cost / _config.base_cost) for cost in _config.product_base_costs]
        action = {"new_prices": prices, "offer_discounts": [discount] * len(prices)}
    else:
        action = {"new_price": float(price), "offer_discount": bool(discount)}

    _obs, reward, done, info = _env.step(action)

    _step_log.append({
        "step": len(_step_log) + 1,
        "price": float(price),
        "reward": reward,
        "units_sold": info.get("units_sold", sum(p.get("units_sold", 0) for p in info.get("per_product", [{}]))),
        "revenue": info.get("revenue_this_step", 0),
        "info": info,
    })

    # Observation display
    obs_md = f"## Step {len(_step_log)}/{_config.max_steps}\n\n"
    obs_md += _fmt_obs(_obs, _config.multi_product)

    # Reward info
    reward_md = f"**Reward:** {reward:,.2f}\n\n"
    if "reward_breakdown" in info:
        rb = info["reward_breakdown"]
        reward_md += "| Component | Value |\n|-----------|-------|\n"
        for k, v in rb.items():
            emoji = "💰" if v > 0 else "🔻" if v < 0 else "➖"
            reward_md += f"| {emoji} `{k}` | {v:,.2f} |\n"

    # Status
    status = f"{'🏁 Done!' if done else '🔄 Running'} — Step {len(_step_log)}/{_config.max_steps} | Total Revenue: ₹{_env.total_revenue:,.2f}"

    # Chart
    chart_data = ""
    if _step_log:
        chart_lines = ["## 📈 Performance\n"]
        chart_lines.append("| Step | Price | Reward | Sold | Cumulative Revenue |")
        chart_lines.append("|------|-------|--------|------|--------------------|")
        cum = 0
        for s in _step_log[-10:]:  # Last 10 steps
            cum += s["revenue"]
            chart_lines.append(f"| {s['step']} | ₹{s['price']:,.0f} | {s['reward']:,.2f} | {s['units_sold']} | ₹{cum:,.0f} |")
        chart_data = "\n".join(chart_lines)

    return obs_md, reward_md, status, chart_data


def run_auto_baseline(task: str, seed: int) -> Tuple[str, str, str, str]:
    """Run the baseline agent automatically on selected task."""
    global _env, _config, _step_log, _obs

    seed = int(seed)
    _config = _get_config(task)
    _env = DynamicPricingEnv(_config, seed=seed)
    _obs = _env.reset()
    _step_log = []

    agent = RuleBasedAgent()
    episode_info = []

    for step in range(_config.max_steps):
        if _config.multi_product:
            action = agent.act_multi(_obs)
        else:
            action = agent.act_single(_obs)

        _obs, reward, done, info = _env.step(action)
        episode_info.append(info)

        price = action.get("new_price", sum(action.get("new_prices", [0])) / max(1, len(action.get("new_prices", [1]))))
        _step_log.append({
            "step": step + 1,
            "price": float(price),
            "reward": reward,
            "units_sold": info.get("units_sold", sum(p.get("units_sold", 0) for p in info.get("per_product", [{}]))),
            "revenue": info.get("revenue_this_step", 0),
            "info": info,
        })

        if done:
            break

    grader = _get_grader(task, seed)
    if task == "Medium":
        score = grader.grade(_env, episode_info)
    else:
        score = grader.grade(_env)

    # Summary
    summary = f"## 🤖 Baseline Agent — {task} Task\n\n"
    summary += f"**Score: {score:.4f}** | Revenue: ₹{_env.total_revenue:,.2f} | Units Sold: {_env.total_units_sold}\n\n"

    # Step-by-step table
    table = "| Step | Hour | Price | Reward | Sold | Revenue |\n"
    table += "|------|------|-------|--------|------|---------|\n"
    cum_rev = 0
    for s in _step_log:
        hour = (s["step"] - 1) % 24
        cum_rev += s["revenue"]
        table += f"| {s['step']} | {hour}:00 | ₹{s['price']:,.0f} | {s['reward']:,.2f} | {s['units_sold']} | ₹{cum_rev:,.0f} |\n"

    status = f"🏁 Score: **{score:.4f}** | Revenue: ₹{_env.total_revenue:,.2f} | Rating: {_env.avg_customer_rating:.1f}"

    return summary, table, status, f"Final Score: {score:.4f}"


# ── Tab 3: Environment Info ─────────────────────────────────────────

def get_env_info() -> str:
    """Return environment documentation."""
    return """
## 🏷️ Dynamic Pricing RL Environment

### Overview
This environment simulates a **24-hour e-commerce/ride-share pricing platform** where an AI agent sets prices every hour to maximize revenue while avoiding penalties.

---

### 📥 Observation Space

| Field | Type | Range | Description |
|-------|------|-------|-------------|
| `current_price` | float | > 0 | Agent's currently set price |
| `base_cost` | float | > 0 | Cost to produce the item |
| `demand_level` | float | [0, 1] | Normalized demand |
| `hour_of_day` | int | [0, 23] | Current simulation hour |
| `day_of_week` | int | [0, 6] | 0=Mon, 6=Sun |
| `is_holiday` | bool | — | Holiday demand spike |
| `season` | str | festive/normal/off-season | Season |
| `competitor_price` | float | ≥ 0 | Rival's price |
| `our_market_share` | float | [0, 1] | Market share |
| `current_stock` | int | ≥ 0 | Available inventory |
| `units_sold_last_hour` | int | ≥ 0 | Recent sales |
| `revenue_so_far` | float | ≥ 0 | Cumulative revenue |
| `cart_abandonment_rate` | float | [0, 1] | Abandonment rate |
| `avg_customer_rating` | float | [1, 5] | Satisfaction |

---

### 🎯 Action Space

| Field | Type | Description |
|-------|------|-------------|
| `new_price` | float (> 0) | Price to set |
| `offer_discount` | bool | Offer a coupon |

---

### 💰 Reward Function

```
reward = (units_sold × profit_per_unit)
       - stockout_penalty
       - price_gouging_penalty (if price > 3× cost)
       - below_cost_penalty (if price < cost)
       - cart_abandonment × 30
       + competitor_undercut_bonus
```

---

### 📋 Tasks

| Task | Difficulty | Products | Competitor | Score Range |
|------|-----------|----------|------------|-------------|
| Stable Market | Easy | 1 | No | 0.8 – 1.0 |
| Surge Pricing | Medium | 1 | Yes (reactive) | 0.5 – 0.8 |
| Festive Multi-Product | Hard | 3 | 3 competitors | 0.3 – 0.6 |

---

### 📦 Demand Formula

```
demand = base_demand × time_factor × competition_factor × season_factor × noise
```

- **Time factor**: 2.0× during rush (8-10am, 6-8pm), 0.2× dead hours (0-4am)
- **Competition**: 1.3× if cheaper, 0.8× if pricier
- **Season**: 1.8× festive, 0.6× off-season
- **Noise**: Gaussian N(0, 0.1)
"""


# ── Build Gradio App ─────────────────────────────────────────────────

THEME = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="cyan",
    neutral_hue="slate",
    font=gr.themes.GoogleFont("Inter"),
)

CSS = """
.gradio-container { max-width: 1200px !important; }
.score-display { font-size: 2em; font-weight: bold; text-align: center; padding: 20px; }
footer { display: none !important; }
"""

with gr.Blocks(theme=THEME, css=CSS, title="Dynamic Pricing RL Environment") as demo:

    gr.Markdown("""
    # 🏷️ Dynamic Pricing RL Environment
    ### OpenEnv Hackathon by Meta × Scaler

    An AI agent learns to set optimal prices by observing market conditions, competitor pricing, and consumer demand.
    """)

    with gr.Tabs():

        # ── Tab 1: Baseline Scores ──
        with gr.Tab("📊 Baseline Scores"):
            gr.Markdown("Run the rule-based baseline agent on all 3 tasks to see performance scores.")
            with gr.Row():
                seed_input = gr.Number(value=42, label="Random Seed", precision=0)
                run_btn = gr.Button("🚀 Run Baseline Agent", variant="primary", size="lg")

            results_md = gr.Markdown(label="Results")
            score_chart = gr.Label(label="Scores by Task")

            run_btn.click(
                fn=run_baseline_tab,
                inputs=[seed_input],
                outputs=[results_md, score_chart],
            )

        # ── Tab 2: Interactive Play ──
        with gr.Tab("🎮 Interactive Play"):
            gr.Markdown("Step through the environment manually or let the baseline agent play.")

            with gr.Row():
                task_select = gr.Dropdown(
                    choices=["Easy", "Medium", "Hard"],
                    value="Easy",
                    label="Task",
                )
                play_seed = gr.Number(value=42, label="Seed", precision=0)
                reset_btn = gr.Button("🔄 Reset", variant="secondary")
                auto_btn = gr.Button("🤖 Auto-Play (Baseline)", variant="primary")

            status_box = gr.Markdown("*Click Reset to start*")

            with gr.Row():
                with gr.Column(scale=2):
                    obs_display = gr.Markdown(label="Observation")
                with gr.Column(scale=1):
                    reward_display = gr.Markdown(label="Reward Breakdown")

            with gr.Row():
                price_slider = gr.Slider(
                    minimum=1, maximum=2000, value=150, step=1,
                    label="💲 Set Price",
                )
                discount_check = gr.Checkbox(label="🏷️ Offer Discount", value=False)
                step_btn = gr.Button("▶️ Step", variant="primary")

            chart_display = gr.Markdown(label="Performance History")

            reset_btn.click(
                fn=reset_env,
                inputs=[task_select, play_seed],
                outputs=[obs_display, status_box, chart_display],
            )

            step_btn.click(
                fn=step_env,
                inputs=[price_slider, discount_check],
                outputs=[obs_display, reward_display, status_box, chart_display],
            )

            auto_btn.click(
                fn=run_auto_baseline,
                inputs=[task_select, play_seed],
                outputs=[obs_display, reward_display, status_box, chart_display],
            )

        # ── Tab 3: Environment Info ──
        with gr.Tab("📖 Documentation"):
            info_display = gr.Markdown(value=get_env_info())

        # ── Tab 4: API ──
        with gr.Tab("🔌 API Endpoints"):
            gr.Markdown("""
## REST API Endpoints

When deployed, the following API endpoints are available:

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check → `{"status": "ok"}` |
| `POST` | `/reset` | Reset environment with task config |
| `POST` | `/step` | Execute one step with action |
| `GET` | `/state` | Get current environment state |
| `GET` | `/run_task/{id}` | Run full episode (easy/medium/hard) |
| `GET` | `/scores` | Get baseline scores for all tasks |

### Example Usage

```python
import requests

# Reset with easy task
resp = requests.post("http://localhost:7860/reset",
                     json={"task_id": "easy", "seed": 42})
obs = resp.json()["observation"]

# Take a step
resp = requests.post("http://localhost:7860/step",
                     json={"new_price": 150.0, "offer_discount": False})
result = resp.json()
print(f"Reward: {result['reward']}, Done: {result['done']}")
```

### Interactive API Docs
Visit `/docs` for Swagger UI when running the FastAPI server.
            """)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
