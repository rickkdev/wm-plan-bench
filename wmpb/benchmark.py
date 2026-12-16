"""MPC executes actions in the real environment, not in the model."""

import csv
import json
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from .envs import Env, make_env
from .models import DifferentiableModel, Oracle, WorldModel
from .planners import Budget, Planner, Problem, make_planner


@dataclass(frozen=True)
class Settings:
    horizon: int = 20
    execute: int = 3
    max_steps: int = 60

    def __post_init__(self) -> None:
        if not 1 <= self.execute <= self.horizon or self.max_steps < 1:
            raise ValueError("require 1 <= execute <= horizon and max_steps >= 1")


def episode(
    env: Env, model: WorldModel, planner: Planner, budget: Budget, settings: Settings, seed: int
) -> dict:
    obs = env.reset(seed)
    goal = model.encode(env.goal)
    rng = np.random.default_rng([seed, 1])
    trajectory = [obs.state.tolist()]
    seconds = []
    model_calls = candidate_rollouts = 0
    while len(trajectory) - 1 < settings.max_steps and not env.success(obs):
        begin = perf_counter()
        problem = Problem(model, model.encode(obs), goal, settings.horizon, env.action_dim)
        plan = planner.plan(problem, budget, rng)
        seconds.append(perf_counter() - begin)
        model_calls += plan.model_calls
        candidate_rollouts += plan.candidate_rollouts
        for action in plan.actions[: settings.execute]:
            obs = env.step(action)
            trajectory.append(obs.state.tolist())
            if env.success(obs) or len(trajectory) - 1 == settings.max_steps:
                break

    return {
        "seed": seed,
        "success": env.success(obs),
        "final_distance": env.distance(obs),
        "steps": len(trajectory) - 1,
        "plans": len(seconds),
        "model_calls": model_calls,
        "candidate_rollouts": candidate_rollouts,
        "plan_ms": [1000 * elapsed for elapsed in seconds],
        "goal": env.goal.state.tolist(),
        "trajectory": trajectory,
    }


def sweep(
    env_names: list[str],
    model_names: list[str],
    planner_names: list[str],
    samples: list[int],
    iterations: int,
    settings: Settings,
    seeds: range,
    checkpoint_dir: Path,
) -> dict:
    results, skipped = [], []
    budgets = [Budget(count, iterations) for count in samples]
    planners = {name: make_planner(name) for name in planner_names}
    for env_name, model_name in product(env_names, model_names):
        env = make_env(env_name)
        if model_name == "jepa":
            checkpoint = checkpoint_dir / f"{env_name}.pt"
            if not checkpoint.is_file():
                raise ValueError(f"Missing {checkpoint}. Run wmpb train --env {env_name} first.")
            from .jepa import load

            model = load(env_name, checkpoint)
        else:
            model = Oracle(env.transition, biased=model_name == "biased")
        for (planner_name, planner), budget in product(planners.items(), budgets):
            key = {
                "env": env_name,
                "model": model_name,
                "planner": planner_name,
                "samples": budget.samples,
                "iterations": budget.iterations,
            }
            if planner_name == "gradient":
                if not isinstance(model, DifferentiableModel):
                    skipped.append({**key, "reason": "model is not differentiable"})
                    continue
                if min(budget.samples, budget.iterations) < 2:
                    skipped.append({**key, "reason": "needs at least 2 samples and iterations"})
                    continue
            for seed in seeds:
                results.append({**key, **episode(env, model, planner, budget, settings, seed)})
    return {"settings": asdict(settings), "episodes": results, "skipped": skipped}


def write_results(results: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    with (output / "episodes.csv").open("w", encoding="utf-8", newline="") as file:
        fields = [
            "env",
            "model",
            "planner",
            "samples",
            "iterations",
            "seed",
            "success",
            "final_distance",
            "steps",
            "plans",
            "model_calls",
            "candidate_rollouts",
            "mean_plan_ms",
        ]
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in results["episodes"]:
            ms = row["plan_ms"]
            writer.writerow({**row, "mean_plan_ms": sum(ms) / len(ms) if ms else None})
