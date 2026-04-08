"""FastAPI server for the Dynamic Pricing RL Environment.

Exposes the OpenEnv environment as a REST API for remote interaction,
grading, and deployment on HuggingFace Spaces.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from env.pricing_env import DynamicPricingEnv
from tasks.task_easy import EasyTaskConfig, EasyTaskGrader
from tasks.task_medium import MediumTaskConfig, MediumTaskGrader
from tasks.task_hard import HardTaskConfig, HardTaskGrader
from baseline.baseline_agent import RuleBasedAgent, run_single_task

app = FastAPI(
    title="Dynamic Pricing RL Environment",
    description="OpenEnv-compliant dynamic pricing simulation API",
    version="1.0.0",
)

# Global environment instance (default to easy task)
_current_env: Optional[DynamicPricingEnv] = None
_current_task_id: str = "easy"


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


def _get_config(task_id: str):
    """Get task config by ID.

    Args:
        task_id: One of 'easy', 'medium', 'hard'.

    Returns:
        Task configuration.

    Raises:
        HTTPException: If task_id is invalid.
    """
    configs = {
        "easy": EasyTaskConfig,
        "medium": MediumTaskConfig,
        "hard": HardTaskConfig,
    }
    if task_id not in configs:
        raise HTTPException(status_code=400, detail=f"Invalid task_id: {task_id}. Choose from: easy, medium, hard")
    return configs[task_id]()


@app.get("/health")
async def health() -> Dict[str, str]:
    """Health check endpoint.

    Returns:
        Status OK response.
    """
    return {"status": "ok"}


@app.post("/reset")
async def reset(request: TaskRequest = TaskRequest()) -> Dict[str, Any]:
    """Reset the environment with the specified task.

    Args:
        request: Task selection and seed.

    Returns:
        Initial observation.
    """
    global _current_env, _current_task_id
    config = _get_config(request.task_id)
    _current_env = DynamicPricingEnv(config, seed=request.seed)
    _current_task_id = request.task_id
    obs = _current_env.reset()
    return {"observation": obs, "task_id": request.task_id}


@app.post("/step")
async def step(action: Dict[str, Any]) -> Dict[str, Any]:
    """Execute one step in the environment.

    Args:
        action: Action dictionary (new_price + offer_discount, or new_prices + offer_discounts).

    Returns:
        Step result with observation, reward, done, and info.
    """
    global _current_env
    if _current_env is None:
        raise HTTPException(status_code=400, detail="Environment not initialized. Call /reset first.")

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
    """Get the current environment state.

    Returns:
        Full environment state.
    """
    global _current_env
    if _current_env is None:
        raise HTTPException(status_code=400, detail="Environment not initialized. Call /reset first.")
    return _current_env.state()


@app.get("/run_task/{task_id}")
async def run_task(task_id: str, seed: int = 42) -> Dict[str, Any]:
    """Run a full episode with the baseline agent on the specified task.

    Args:
        task_id: One of 'easy', 'medium', 'hard'.
        seed: Random seed for reproducibility.

    Returns:
        Episode results with score and performance metrics.
    """
    config = _get_config(task_id)
    agent = RuleBasedAgent()
    results = run_single_task(agent, config, seed)

    # Grade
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
    """Run baseline agent on all tasks and return scores.

    Args:
        seed: Random seed for reproducibility.

    Returns:
        Scores for all tasks and average.
    """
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


import gradio as gr
from app import demo

app = gr.mount_gradio_app(app, demo, path="/")

def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)

if __name__ == "__main__":
    main()
