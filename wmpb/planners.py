"""Optimize the same objective under a common candidate-trajectory budget."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .envs import Array
from .models import DifferentiableModel, WorldModel


@dataclass(frozen=True)
class Budget:
    samples: int = 256
    iterations: int = 4

    def __post_init__(self) -> None:
        if self.samples < 1 or self.iterations < 1:
            raise ValueError("samples and iterations must be positive")


@dataclass(frozen=True)
class Plan:
    actions: Array
    model_calls: int
    candidate_rollouts: int


class Planner(Protocol):
    def plan(self, problem: Problem, budget: Budget, rng: np.random.Generator) -> Plan: ...


@dataclass(frozen=True)
class Problem:
    model: WorldModel
    start: Array
    goal: Array
    horizon: int
    action_dim: int

    def sample(self, count: int, rng: np.random.Generator) -> Array:
        return rng.uniform(-1, 1, (count, self.horizon, self.action_dim)).astype(np.float32)

    def score(self, actions: Array) -> Array:
        return objective(self.model.distance(self.model.predict(self.start, actions), self.goal))


def objective(distances):
    """Favor reaching the goal at the horizon, with a small pressure to get there sooner."""
    return distances[:, -1] + 0.1 * distances.mean(1)


class SamplingPlanner:
    """Random shooting samples once; CEM fits elites; MPPI weights by softmin cost."""

    def __init__(self, method: str):
        self.method = method

    def plan(self, problem: Problem, budget: Budget, rng: np.random.Generator) -> Plan:
        if self.method == "random":
            actions = problem.sample(budget.samples, rng)
            return Plan(actions[problem.score(actions).argmin()], 1, budget.samples)

        rounds = min(budget.iterations, budget.samples)
        batch, extra = divmod(budget.samples, rounds)
        mean = np.zeros((problem.horizon, problem.action_dim), dtype=np.float32)
        std = np.ones_like(mean)
        best, best_score = mean, np.inf
        for i in range(rounds):
            count = batch + (i < extra)
            noise = rng.standard_normal((count, *mean.shape), dtype=np.float32)
            actions = np.clip(mean + std * noise, -1, 1)
            scores = problem.score(actions)
            winner = scores.argmin()
            if scores[winner] < best_score:
                best, best_score = actions[winner], scores[winner]
            if self.method == "cem":
                elite_count = max(1, int(count * 0.15))
                elites = actions[np.argsort(scores)[:elite_count]]
                mean = elites.mean(axis=0)
                std = np.maximum(elites.std(axis=0), 0.15)
            else:
                weights = np.exp(-(scores - scores[winner]) / 0.15)
                mean = np.average(actions, axis=0, weights=weights)
        return Plan(best, rounds, budget.samples)


class GradientPlanner:
    """Use Adam on batched action restarts, differentiating through the model only."""

    def plan(self, problem: Problem, budget: Budget, rng: np.random.Generator) -> Plan:
        if not isinstance(problem.model, DifferentiableModel):
            raise ValueError("gradient planning requires a differentiable world model")
        if budget.samples < 2 or budget.iterations < 2:
            raise ValueError("gradient planning needs at least two samples and two iterations")

        import torch

        rounds = min(budget.iterations, budget.samples)
        restarts = budget.samples // rounds
        actions = torch.tensor(problem.sample(restarts, rng), requires_grad=True)
        optimizer = torch.optim.Adam([actions], lr=0.3)
        best, best_score = actions[0].detach().clone(), float("inf")
        for i in range(rounds):
            with torch.set_grad_enabled(i < rounds - 1):
                costs = objective(
                    problem.model.differentiable_distances(problem.start, actions, problem.goal)
                )
                winner = costs.argmin()
                score = float(costs[winner].detach())
                if score < best_score:
                    best, best_score = actions[winner].detach().clone(), score
            if i < rounds - 1:
                optimizer.zero_grad(set_to_none=True)
                costs.sum().backward()
                optimizer.step()
                with torch.no_grad():
                    actions.clamp_(-1, 1)
        return Plan(best.numpy(), rounds, rounds * restarts)


PLANNER_NAMES = ("random", "cem", "mppi", "gradient")


def make_planner(name: str) -> Planner:
    if name not in PLANNER_NAMES:
        raise ValueError(f"Unknown planner: {name}")
    return GradientPlanner() if name == "gradient" else SamplingPlanner(name)
