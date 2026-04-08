"""Inference script for Dynamic Pricing RL Environment.

Runs an LLM-based agent against all 3 tasks (easy, medium, hard) and
emits structured stdout logs in the required [START]/[STEP]/[END] format.

Environment Variables:
    API_BASE_URL   - The API endpoint for the LLM (default: HuggingFace router)
    MODEL_NAME     - The model identifier to use for inference
    HF_TOKEN       - Your HuggingFace / API key
    LOCAL_IMAGE_NAME - Docker image name (if using from_docker_image)
"""

import os
import json
from typing import List, Optional

from openai import OpenAI

from env.pricing_env import DynamicPricingEnv
from tasks.task_easy import EasyTaskConfig, EasyTaskGrader
from tasks.task_medium import MediumTaskConfig, MediumTaskGrader
from tasks.task_hard import HardTaskConfig, HardTaskGrader

# ── Configuration ─────────────────────────────────────────────────────
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
HF_TOKEN = os.getenv("HF_TOKEN")
API_KEY = HF_TOKEN or os.getenv("OPENAI_API_KEY") or "dummy-key"

LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME")

BENCHMARK = os.getenv("DYNAMIC_PRICING_BENCHMARK", "dynamic-pricing")
MAX_STEPS = 24
TEMPERATURE = 0.7
MAX_TOKENS = 200
SUCCESS_SCORE_THRESHOLD = 0.4

SYSTEM_PROMPT = """You are an AI pricing agent for an e-commerce platform.
At each step you observe market conditions, your current price, competitor prices, and demand signals.
Your goal is to maximize total revenue by setting optimal prices.

For single-product tasks, respond with ONLY valid JSON:
{"new_price": 150.0, "offer_discount": false}

For multi-product tasks (when you see product_names in the observation), respond with ONLY valid JSON:
{"new_prices": [750.0, 300.0, 75.0], "offer_discounts": [false, false, false]}

Key rules:
- Price above base_cost to earn profit
- During flash sale windows (is_flash_sale_window=true), lower prices significantly
- High demand_level → increase price; low demand → decrease price
- Watch competitor_price and try to stay competitive
- Reply ONLY with valid JSON. No explanation, no markdown.
""".strip()


# ── Logging ───────────────────────────────────────────────────────────

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    action_clean = str(action).replace("\n", " ").replace("\r", "")
    print(
        f"[STEP] step={step} action={action_clean} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


# ── Agent ─────────────────────────────────────────────────────────────

def build_user_prompt(step: int, obs: dict, last_reward: float, history: List[str]) -> str:
    history_block = "\n".join(history[-4:]) if history else "None"
    obs_str = json.dumps(obs, indent=2)
    return f"""Step: {step}
Observation:
{obs_str}
Last reward: {last_reward:.2f}
Recent history:
{history_block}
Output your JSON action now.""".strip()


def get_model_action(
    client: OpenAI,
    step: int,
    obs: dict,
    last_reward: float,
    history: List[str],
    is_multi_product: bool,
) -> str:
    user_prompt = build_user_prompt(step, obs, last_reward, history)
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=False,
        )
        text = (completion.choices[0].message.content or "").strip()
        # Strip markdown if present
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        return text.strip()
    except Exception as exc:
        print(f"[DEBUG] Model request failed: {exc}", flush=True)
        # Fallback default actions
        if is_multi_product:
            return '{"new_prices": [750.0, 300.0, 75.0], "offer_discounts": [false, false, false]}'
        return '{"new_price": 150.0, "offer_discount": false}'


def run_task_episode(
    client: OpenAI,
    task_name: str,
    config,
    grader,
    is_multi_product: bool,
    default_action_multi,
    default_action_single,
    seed: int = 42,
) -> float:
    """Run one full episode for a task and emit structured logs. Returns score."""
    env = DynamicPricingEnv(config, seed=seed)

    history: List[str] = []
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    try:
        obs = env.reset()
        last_reward = 0.0
        episode_info = []

        for step in range(1, MAX_STEPS + 1):
            message = get_model_action(client, step, obs, last_reward, history, is_multi_product)

            action_dict = None
            error = None
            try:
                action_dict = json.loads(message)
            except json.JSONDecodeError as e:
                error = f"JSON parse error: {e}"
                action_dict = default_action_multi if is_multi_product else default_action_single

            obs, reward, done, info = env.step(action_dict)
            episode_info.append(info)
            rewards.append(float(reward))
            steps_taken = step
            last_reward = float(reward)

            log_step(step=step, action=message, reward=float(reward), done=done, error=error)
            history.append(f"Step {step}: {message} -> reward {float(reward):+.2f}")

            if done:
                break

        # Grade the episode
        if task_name == "medium":
            raw_score = grader.grade(env, episode_info)
        else:
            raw_score = grader.grade(env)

        score = float(max(0.0, min(1.0, raw_score)))
        success = score >= SUCCESS_SCORE_THRESHOLD

    except Exception as e:
        print(f"[DEBUG] Episode error: {e}", flush=True)
        import traceback
        traceback.print_exc()

    log_end(success=success, steps=steps_taken, score=score, rewards=rewards)
    return score


def main() -> None:
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    tasks = [
        {
            "name": "easy",
            "config": EasyTaskConfig(),
            "grader": EasyTaskGrader(seed=42),
            "is_multi": False,
            "default_single": {"new_price": 150.0, "offer_discount": False},
        },
        {
            "name": "medium",
            "config": MediumTaskConfig(),
            "grader": MediumTaskGrader(seed=42),
            "is_multi": False,
            "default_single": {"new_price": 225.0, "offer_discount": False},
        },
        {
            "name": "hard",
            "config": HardTaskConfig(),
            "grader": HardTaskGrader(seed=42),
            "is_multi": True,
            "default_multi": {
                "new_prices": [750.0, 300.0, 75.0],
                "offer_discounts": [False, False, False],
            },
        },
    ]

    all_scores = {}

    for task in tasks:
        score = run_task_episode(
            client=client,
            task_name=task["name"],
            config=task["config"],
            grader=task["grader"],
            is_multi_product=task["is_multi"],
            default_action_multi=task.get("default_multi", {}),
            default_action_single=task.get("default_single", {}),
            seed=42,
        )
        all_scores[task["name"]] = score

    avg = sum(all_scores.values()) / len(all_scores)
    print(
        f"[SUMMARY] easy={all_scores['easy']:.3f} medium={all_scores['medium']:.3f} "
        f"hard={all_scores['hard']:.3f} average={avg:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
