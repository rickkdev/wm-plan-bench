"""Interfaces and reference models; no PyTorch import is needed for the oracles."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

from .envs import Array, Observation

if TYPE_CHECKING:
    from torch import Tensor


class WorldModel(Protocol):
    def encode(self, obs: Observation) -> Array: ...
    def predict(self, latent: Array, actions: Array) -> Array: ...
    def distance(self, latents: Array, goal: Array) -> Array: ...


@runtime_checkable
class DifferentiableModel(WorldModel, Protocol):
    def differentiable_distances(self, latent: Array, actions: Tensor, goal: Array) -> Tensor: ...


class Oracle:
    """The biased variant applies an incorrect gain and drift before true dynamics."""

    def __init__(self, transition: Callable[[Array, Array], Array], biased: bool = False):
        self.transition = transition
        self.biased = biased

    def encode(self, obs: Observation) -> Array:
        return obs.state.copy()

    def predict(self, latent: Array, actions: Array) -> Array:
        state = np.broadcast_to(latent, (len(actions), len(latent)))
        states = []
        for action in actions.transpose(1, 0, 2):
            if self.biased:
                action = action * np.float32(0.75) + np.array([0.22, -0.16], dtype=np.float32)
            state = self.transition(state, action)
            states.append(state)
        return np.stack(states, axis=1)

    def distance(self, latents: Array, goal: Array) -> Array:
        return np.linalg.norm(latents - goal, axis=-1)


MODEL_NAMES = ("oracle", "biased", "jepa")
