import os
import json
import asyncio
from typing import List, Optional
from openai import OpenAI

from env.pricing_env import DynamicPricingEnv
from tasks.task_hard import HardTaskConfig, HardTaskGrader

API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
HF_TOKEN = os.getenv("HF_TOKEN")
API_KEY = HF_TOKEN or os.getenv("OPENAI_API_KEY") or "dummy-key"

# Optional
LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME")

TASK_NAME = os.getenv("DYNAMIC_PRICING_TASK", "hard")
BENCHMARK = os.getenv("DYNAMIC_PRICING_BENCHMARK", "dynamic-pricing")

MAX_STEPS = 24
TEMPERATURE = 0.7
MAX_TOKENS = 150
SUCCESS_SCORE_THRESHOLD = 0.4 # Based on expected score ranges

SYSTEM_PROMPT = """
You are an AI pricing agent responsible for setting prices for an e-commerce platform.
At each step, you receive an observation containing market conditions, your current price, costs, demand level, and competitor details.
Your goal is to maximize total revenue by responding with a valid JSON action.

If dealing with a single product:
{"new_price": 150.0, "offer_discount": false}

If dealing with multiple products:
{"new_prices": [150.0, 200.0, 100.0], "offer_discounts": [false, true, false]}

Reply ONLY with valid JSON. No other text.
""".strip()

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    action_clean = action.replace('\n', ' ').replace('\r', '')
    print(
        f"[STEP] step={step} action={action_clean} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )

def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)

def build_user_prompt(step: int, obs: dict, last_reward: float, history: List[str]) -> str:
    history_block = "\n".join(history[-4:]) if history else "None"
    obs_str = json.dumps(obs, indent=2)
    return f"""
Step: {step}
Observation: {obs_str}
Last reward: {last_reward:.2f}
Previous steps:
{history_block}
Based on the observation, output your JSON action for the next step.
""".strip()

def get_model_message(client: OpenAI, step: int, obs: dict, last_reward: float, history: List[str]) -> str:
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
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        return text.strip()
    except Exception as exc:
        print(f"[DEBUG] Model request failed: {exc}", flush=True)
        # Dummy fallback
        if obs.get("product_names"):
            return '{"new_prices": [150.0, 150.0, 150.0], "offer_discounts": [false, false, false]}'
        else:
            return '{"new_price": 150.0, "offer_discount": false}'

def main() -> None:
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    # Use HardTask as primary for inference
    config = HardTaskConfig()
    grader = HardTaskGrader(seed=42)
    env = DynamicPricingEnv(config, seed=42)

    history: List[str] = []
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=TASK_NAME, env=BENCHMARK, model=MODEL_NAME)

    try:
        obs = env.reset()
        last_reward = 0.0

        for step in range(1, MAX_STEPS + 1):
            message = get_model_message(client, step, obs, last_reward, history)
            
            action_dict = None
            error = None
            try:
                action_dict = json.loads(message)
            except json.JSONDecodeError as e:
                error = f"JSON parse error: {e}"
                if config.multi_product:
                    action_dict = {"new_prices": [150.0] * len(config.product_base_costs), "offer_discounts": [False] * len(config.product_base_costs)}
                else:
                    action_dict = {"new_price": 150.0, "offer_discount": False}

            obs, reward, done, info = env.step(action_dict)
            rewards.append(reward)
            steps_taken = step
            last_reward = reward

            log_step(step=step, action=message, reward=reward, done=done, error=error)
            history.append(f"Step {step}: Action {message} -> reward {reward:+.2f}")

            if done:
                break

        score = grader.grade(env)
        score = min(max(score, 0.0), 1.0)
        success = score >= SUCCESS_SCORE_THRESHOLD

    except Exception as e:
        print(f"[DEBUG] env error: {e}", flush=True)
    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


if __name__ == "__main__":
    main()
