"""FastAPI server for the Dynamic Pricing RL Environment.

Exposes the OpenEnv environment as a REST API for remote interaction,
grading, and deployment on HuggingFace Spaces.

Implements the full OpenEnv runtime API contract:
  GET  /health    → {"status": "healthy"}
  GET  /metadata  → {"name": ..., "description": ...}
  GET  /schema    → {"action": ..., "observation": ..., "state": ...}
  POST /mcp       → JSON-RPC 2.0 payload
  GET  /tasks     → list of tasks with grader info
  POST /reset     → reset environment, return initial observation
  POST /step      → step environment
  GET  /state     → current environment state
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from env.pricing_env import DynamicPricingEnv
from env.models import ActionModel, MultiProductActionModel
from tasks.task_easy import EasyTaskConfig, EasyTaskGrader
from tasks.task_medium import MediumTaskConfig, MediumTaskGrader
from tasks.task_hard import HardTaskConfig, HardTaskGrader
from baseline.baseline_agent import RuleBasedAgent, run_single_task

app = FastAPI(
    title="Dynamic Pricing RL Environment",
    description=(
        "OpenEnv-compliant dynamic pricing simulation API. "
        "An AI agent learns to set optimal prices by observing market conditions, "
        "competitor pricing, and consumer demand — maximizing revenue while avoiding "
        "penalties for bad pricing decisions."
    ),
    version="1.0.0",
)

# Global environment instance (default to easy task)
_current_env: Optional[DynamicPricingEnv] = None
_current_task_id: str = "easy"


# ── Request Models ────────────────────────────────────────────────────

class ActionRequest(BaseModel):
    """Request body for the /step endpoint."""
    new_price: float = 150.0
    offer_discount: bool = False


class MultiActionRequest(BaseModel):
    """Request body for multi-product /step endpoint."""
    new_prices: list[float] = [150.0]
    offer_discounts: list[bool] = [False]


class TaskRequest(BaseModel):
    """Request body for selecting a task."""
    task_id: str = "easy"
    seed: int = 42


# ── Helpers ───────────────────────────────────────────────────────────

def _get_config(task_id: str):
    """Get task config by ID."""
    configs = {
        "easy": EasyTaskConfig,
        "medium": MediumTaskConfig,
        "hard": HardTaskConfig,
    }
    if task_id not in configs:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid task_id: {task_id}. Choose from: easy, medium, hard",
        )
    return configs[task_id]()


# ── OpenEnv Required Endpoints ────────────────────────────────────────

@app.get("/health")
async def health() -> Dict[str, str]:
    """Health check endpoint — returns 'healthy' as required by OpenEnv spec."""
    return {"status": "healthy"}


@app.get("/metadata")
async def metadata() -> Dict[str, Any]:
    """Return environment metadata including name and description."""
    return {
        "name": "DynamicPricingEnv",
        "description": (
            "A production-ready OpenEnv-compliant RL environment that simulates "
            "real-world dynamic pricing systems (like Uber surge pricing or Amazon "
            "e-commerce pricing). An AI agent learns to set optimal prices in real-time "
            "by observing market conditions, competitor pricing, and consumer demand — "
            "maximizing revenue while avoiding penalties for bad pricing decisions."
        ),
        "version": "1.0.0",
        "author": "Dynamic Pricing Team",
        "license": "MIT",
        "tags": [
            "dynamic-pricing",
            "e-commerce",
            "real-world",
            "surge-pricing",
            "reinforcement-learning",
        ],
    }


@app.get("/schema")
async def schema() -> Dict[str, Any]:
    """Return action, observation, and state schemas as required by OpenEnv spec."""
    action_schema = {
        "type": "object",
        "description": "Action taken by the agent at each time step.",
        "oneOf": [
            {
                "title": "SingleProductAction",
                "description": "Action for single-product tasks (easy, medium).",
                "properties": {
                    "new_price": {
                        "type": "number",
                        "description": "New price to set for the product. Must be > 0.",
                        "minimum": 0.01,
                        "maximum": 10000.0,
                    },
                    "offer_discount": {
                        "type": "boolean",
                        "description": "Whether to offer a discount coupon to customers.",
                    },
                },
                "required": ["new_price", "offer_discount"],
            },
            {
                "title": "MultiProductAction",
                "description": "Action for multi-product tasks (hard).",
                "properties": {
                    "new_prices": {
                        "type": "array",
                        "items": {"type": "number", "minimum": 0.01},
                        "description": "Prices for each product.",
                    },
                    "offer_discounts": {
                        "type": "array",
                        "items": {"type": "boolean"},
                        "description": "Discount flags for each product.",
                    },
                },
                "required": ["new_prices", "offer_discounts"],
            },
        ],
    }

    observation_schema = {
        "type": "object",
        "description": "Market observation returned to the agent each step.",
        "properties": {
            "current_price": {
                "type": "number",
                "description": "Agent's currently set price.",
            },
            "base_cost": {
                "type": "number",
                "description": "Cost to acquire/produce the item.",
            },
            "demand_level": {
                "type": "number",
                "description": "Normalized demand level [0.0, 1.0].",
                "minimum": 0.0,
                "maximum": 1.0,
            },
            "hour_of_day": {
                "type": "integer",
                "description": "Current hour of the simulated day.",
                "minimum": 0,
                "maximum": 23,
            },
            "day_of_week": {
                "type": "integer",
                "description": "Day of the week (0=Monday, 6=Sunday).",
                "minimum": 0,
                "maximum": 6,
            },
            "is_holiday": {
                "type": "boolean",
                "description": "Whether the current day is a holiday.",
            },
            "season": {
                "type": "string",
                "enum": ["festive", "normal", "off-season"],
                "description": "Current season affecting demand.",
            },
            "competitor_price": {
                "type": "number",
                "description": "Competitor's current price.",
            },
            "our_market_share": {
                "type": "number",
                "description": "Our current market share [0.0, 1.0].",
            },
            "current_stock": {
                "type": "integer",
                "description": "Units available in inventory.",
            },
            "units_sold_last_hour": {
                "type": "integer",
                "description": "Units sold in the previous hour.",
            },
            "revenue_so_far": {
                "type": "number",
                "description": "Accumulated episode revenue.",
            },
            "cart_abandonment_rate": {
                "type": "number",
                "description": "Fraction of carts abandoned [0.0, 1.0].",
            },
            "avg_customer_rating": {
                "type": "number",
                "description": "Average customer satisfaction rating [1.0, 5.0].",
            },
        },
    }

    state_schema = {
        "type": "object",
        "description": "Full internal environment state.",
        "properties": {
            "step_count": {
                "type": "integer",
                "description": "Current step number within the episode.",
            },
            "max_steps": {
                "type": "integer",
                "description": "Maximum steps per episode.",
            },
            "done": {
                "type": "boolean",
                "description": "Whether the episode has ended.",
            },
            "total_revenue": {
                "type": "number",
                "description": "Total revenue accumulated in the episode.",
            },
            "total_units_sold": {
                "type": "integer",
                "description": "Total units sold in the episode.",
            },
            "price_history": {
                "type": "array",
                "items": {"type": "number"},
                "description": "History of prices set by the agent.",
            },
            "reward_history": {
                "type": "array",
                "items": {"type": "number"},
                "description": "History of rewards received.",
            },
            "demand_history": {
                "type": "array",
                "items": {"type": "number"},
                "description": "History of demand levels observed.",
            },
        },
    }

    return {
        "action": action_schema,
        "observation": observation_schema,
        "state": state_schema,
    }


@app.post("/mcp")
async def mcp(body: Dict[str, Any] = None) -> Dict[str, Any]:
    """MCP (Model Context Protocol) endpoint — returns JSON-RPC 2.0 payload."""
    if body is None:
        body = {}

    method = body.get("method", "tools/list")
    request_id = body.get("id", 1)

    if method == "tools/list":
        result = {
            "tools": [
                {
                    "name": "reset",
                    "description": "Reset environment to start a new episode.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "task_id": {
                                "type": "string",
                                "enum": ["easy", "medium", "hard"],
                                "description": "Task difficulty level.",
                            },
                            "seed": {
                                "type": "integer",
                                "description": "Random seed for reproducibility.",
                            },
                        },
                    },
                },
                {
                    "name": "step",
                    "description": "Execute one pricing action in the environment.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "new_price": {
                                "type": "number",
                                "description": "Price to set (single-product).",
                            },
                            "offer_discount": {
                                "type": "boolean",
                                "description": "Whether to offer a discount coupon.",
                            },
                        },
                    },
                },
                {
                    "name": "state",
                    "description": "Get the current environment state.",
                    "inputSchema": {"type": "object", "properties": {}},
                },
            ]
        }
    elif method == "tools/call":
        tool_name = body.get("params", {}).get("name", "")
        result = {"content": [{"type": "text", "text": f"Tool '{tool_name}' called via MCP."}]}
    else:
        result = {"message": "OpenEnv Dynamic Pricing MCP endpoint ready."}

    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "result": result,
    }


@app.get("/tasks")
async def list_tasks() -> Dict[str, Any]:
    """List all available tasks with grader information.

    This endpoint is used by the OpenEnv hackathon validator to enumerate
    tasks and verify that graders exist and produce scores in [0.0, 1.0].
    """
    tasks = [
        {
            "id": "easy",
            "name": "Stable Market Pricing",
            "difficulty": "easy",
            "description": (
                "Single-product scenario with stable demand, no competitor, "
                "no time effects. The agent must discover the profit-maximizing "
                "price point (typically 1.5–2x base cost)."
            ),
            "max_steps": 24,
            "reward_range": [0.0, 1.0],
            "expected_score_range": [0.8, 1.0],
            "grader": {
                "type": "programmatic",
                "module": "tasks.task_easy",
                "class": "EasyTaskGrader",
                "metric": "revenue_ratio",
                "description": "score = agent_revenue / optimal_revenue, clamped to [0, 1]",
            },
        },
        {
            "id": "medium",
            "name": "Surge Pricing Challenge",
            "difficulty": "medium",
            "description": (
                "Single-product with time-varying demand (rush hours vs off-peak), "
                "a reactive competitor, and weekend effects. Agent must learn to surge "
                "price during peak hours and lower prices during off-peak."
            ),
            "max_steps": 24,
            "reward_range": [0.0, 1.0],
            "expected_score_range": [0.5, 0.8],
            "grader": {
                "type": "programmatic",
                "module": "tasks.task_medium",
                "class": "MediumTaskGrader",
                "metric": "composite",
                "description": (
                    "score = 0.6×(revenue/optimal) + 0.2×peak_perf + 0.2×offpeak_eff"
                ),
            },
        },
        {
            "id": "hard",
            "name": "Festive Season Multi-Product",
            "difficulty": "hard",
            "description": (
                "Three-product scenario (electronics, clothing, groceries) with "
                "3 competitors, festive season demand spikes, flash sale windows, "
                "and a limited discount budget. Agent manages pricing across all "
                "products simultaneously."
            ),
            "max_steps": 24,
            "reward_range": [0.0, 1.0],
            "expected_score_range": [0.3, 0.6],
            "grader": {
                "type": "programmatic",
                "module": "tasks.task_hard",
                "class": "HardTaskGrader",
                "metric": "composite",
                "description": (
                    "score = 0.5×revenue_score + 0.3×rating_score + 0.2×flash_sale_score"
                ),
            },
        },
    ]
    return {"tasks": tasks, "count": len(tasks)}


@app.post("/grade/{task_id}")
async def grade_task(task_id: str, seed: int = 42) -> Dict[str, Any]:
    """Run the baseline agent on a task and return its graded score.

    Used by the hackathon validator to programmatically test graders.
    """
    config = _get_config(task_id)
    agent = RuleBasedAgent()
    results = run_single_task(agent, config, seed)

    graders = {
        "easy": lambda: EasyTaskGrader(seed).grade(results["env"]),
        "medium": lambda: MediumTaskGrader(seed).grade(results["env"], results["episode_info"]),
        "hard": lambda: HardTaskGrader(seed).grade(results["env"]),
    }

    score = graders[task_id]()
    score = float(max(0.0, min(1.0, score)))

    return {
        "task_id": task_id,
        "score": score,
        "score_range": [0.0, 1.0],
        "total_revenue": round(results["total_revenue"], 2),
        "total_units_sold": results["total_units_sold"],
        "avg_customer_rating": round(results["avg_customer_rating"], 2),
    }


# ── Core Environment Endpoints ────────────────────────────────────────

@app.post("/reset")
async def reset(request: TaskRequest = None) -> Dict[str, Any]:
    """Reset the environment with the specified task."""
    global _current_env, _current_task_id

    if request is None:
        request = TaskRequest()

    config = _get_config(request.task_id)
    _current_env = DynamicPricingEnv(config, seed=request.seed)
    _current_task_id = request.task_id
    obs = _current_env.reset()
    return {"observation": obs, "task_id": request.task_id}


@app.post("/step")
async def step(action: Dict[str, Any]) -> Dict[str, Any]:
    """Execute one step in the environment."""
    global _current_env
    if _current_env is None:
        raise HTTPException(
            status_code=400,
            detail="Environment not initialized. Call /reset first.",
        )

    obs, reward, done, info = _current_env.step(action)

    # Make info JSON-serializable
    serializable_info = {}
    for k, v in info.items():
        if isinstance(v, (str, int, float, bool, list, dict, type(None))):
            serializable_info[k] = v

    return {
        "observation": obs,
        "reward": reward,
        "done": done,
        "info": serializable_info,
    }


@app.get("/state")
async def state() -> Dict[str, Any]:
    """Get the current environment state."""
    global _current_env
    if _current_env is None:
        raise HTTPException(
            status_code=400,
            detail="Environment not initialized. Call /reset first.",
        )
    return _current_env.state()


@app.get("/run_task/{task_id}")
async def run_task(task_id: str, seed: int = 42) -> Dict[str, Any]:
    """Run a full episode with the baseline agent on the specified task."""
    config = _get_config(task_id)
    agent = RuleBasedAgent()
    results = run_single_task(agent, config, seed)

    graders = {
        "easy": lambda: EasyTaskGrader(seed).grade(results["env"]),
        "medium": lambda: MediumTaskGrader(seed).grade(results["env"], results["episode_info"]),
        "hard": lambda: HardTaskGrader(seed).grade(results["env"]),
    }

    score = graders[task_id]()

    return {
        "task_id": task_id,
        "score": score,
        "total_revenue": round(results["total_revenue"], 2),
        "total_units_sold": results["total_units_sold"],
        "avg_customer_rating": round(results["avg_customer_rating"], 2),
        "total_reward": round(results["total_reward"], 2),
    }


@app.get("/scores")
async def scores(seed: int = 42) -> Dict[str, Any]:
    """Run baseline agent on all tasks and return scores."""
    agent = RuleBasedAgent()
    task_scores = {}

    for task_id, config_fn, grader_cls in [
        ("easy", EasyTaskConfig, EasyTaskGrader),
        ("medium", MediumTaskConfig, MediumTaskGrader),
        ("hard", HardTaskConfig, HardTaskGrader),
    ]:
        config = config_fn()
        results = run_single_task(agent, config, seed)
        grader = grader_cls(seed)

        if task_id == "medium":
            score = grader.grade(results["env"], results["episode_info"])
        else:
            score = grader.grade(results["env"])

        task_scores[f"task_{task_id}"] = round(score, 4)

    scores_list = list(task_scores.values())
    task_scores["average"] = round(sum(scores_list) / len(scores_list), 4)

    return task_scores


# ── Gradio UI Mount ───────────────────────────────────────────────────

import gradio as gr
from app import demo

app = gr.mount_gradio_app(app, demo, path="/")


def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)


if __name__ == "__main__":
    main()
