"""Two point-mass tasks with the same actions and different geometry."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float32]
DOOR = (0.35, 0.72)
STEP_SIZE = 0.16
GOAL_RADIUS = 0.10


@dataclass(frozen=True)
class Observation:
    state: Array
    image: NDArray[np.uint8] | None = None


class Env(Protocol):
    action_dim: int
    goal: Observation

    def reset(self, seed: int) -> Observation: ...
    def step(self, action: Array) -> Observation: ...
    def distance(self, obs: Observation) -> float: ...
    def success(self, obs: Observation) -> bool: ...


class PointMass:
    """Actions are bounded x/y displacements, not target positions."""

    action_dim = 2

    def __init__(self, wall: bool = False, images: bool = False):
        self.wall = wall
        self.images = images

    def reset(self, seed: int) -> Observation:
        rng = np.random.default_rng(seed)
        self.state = np.array(
            [-rng.uniform(0.60, 0.85), rng.uniform(-0.63, -0.37)], dtype=np.float32
        )
        target = np.array([rng.uniform(0.60, 0.85), rng.uniform(-0.63, -0.37)], dtype=np.float32)
        self.goal = self._observe(target)
        return self._observe(self.state)

    def transition(self, state: Array, action: Array) -> Array:
        """Vectorized true dynamics for both environment steps and oracle batches."""
        end = np.clip(state + STEP_SIZE * np.clip(action, -1, 1), -1, 1)
        if not self.wall:
            return end

        x0, x1 = state[..., 0], end[..., 0]
        dx = x1 - x0
        t = np.divide(-x0, dx, out=np.zeros_like(dx), where=dx != 0)
        y_at_wall = state[..., 1] + t * (end[..., 1] - state[..., 1])
        crosses = (x0 < 0) != (x1 < 0)
        blocked = crosses & ((y_at_wall < DOOR[0]) | (y_at_wall > DOOR[1]))
        # Reject the normal component, but still let the point slide along the wall.
        end[..., 0] = np.where(blocked, x0, x1)
        return end

    def step(self, action: Array) -> Observation:
        self.state = self.transition(self.state, action)
        return self._observe(self.state)

    def distance(self, obs: Observation) -> float:
        return float(np.linalg.norm(obs.state - self.goal.state))

    def success(self, obs: Observation) -> bool:
        return self.distance(obs) <= GOAL_RADIUS

    def _observe(self, state: Array) -> Observation:
        return Observation(state.copy(), self.render(state) if self.images else None)

    def render(self, state: Array, size: int = 64) -> NDArray[np.uint8]:
        """Render a state as RGB pixels, without a GUI or extra dependencies."""
        image = np.full((size, size, 3), 255, dtype=np.uint8)
        if self.wall:
            ys = np.linspace(1, -1, size)
            image[(ys < DOOR[0]) | (ys > DOOR[1]), size // 2] = (35, 35, 35)
        x, y = np.rint((state * [1, -1] + 1) * (size - 1) / 2).astype(int)
        image[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2] = (31, 111, 197)
        return image


ENV_NAMES = ("reach", "door")


def make_env(name: str) -> PointMass:
    if name not in ENV_NAMES:
        raise ValueError(f"Unknown environment: {name}")
    return PointMass(wall=name == "door")
