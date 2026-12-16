"""A small vector-observation JEPA trained without a decoder or task rewards."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from .envs import Array, Observation, make_env


class LatentDynamics(nn.Module):
    """Encode observations, then predict future embeddings conditioned on actions."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 4))
        self.predictor = nn.Sequential(
            nn.Linear(6, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 4)
        )

    def rollout(self, latent: Tensor, actions: Tensor) -> Tensor:
        z = latent.expand(len(actions), -1)
        states = []
        for action in actions.unbind(dim=1):
            z = z + self.predictor(torch.cat((z, action), dim=-1))
            states.append(z)
        return torch.stack(states, dim=1)


class LearnedModel:
    def __init__(self, network: LatentDynamics):
        self.network = network.eval().requires_grad_(False)

    @torch.no_grad()
    def encode(self, obs: Observation) -> Array:
        return self.network.encoder(torch.as_tensor(obs.state)).numpy()

    @torch.no_grad()
    def predict(self, latent: Array, actions: Array) -> Array:
        return self.network.rollout(torch.as_tensor(latent), torch.as_tensor(actions)).numpy()

    def distance(self, latents: Array, goal: Array) -> Array:
        return np.linalg.norm(latents - goal, axis=-1)

    def differentiable_distances(self, latent: Array, actions: Tensor, goal: Array) -> Tensor:
        predictions = self.network.rollout(torch.as_tensor(latent), actions)
        return torch.linalg.vector_norm(predictions - torch.as_tensor(goal), dim=-1)


def collect(env_name: str, seed: int, count: int, horizon: int) -> tuple[Tensor, Tensor]:
    """Collect random short rollouts over the workspace, not just benchmark starts."""
    env = make_env(env_name)
    rng = np.random.default_rng(seed)
    state = rng.uniform(-1, 1, size=(count, 2)).astype(np.float32)
    if env.wall:
        # Oversample both sides of the wall so the model sees collisions and door crossings.
        state[: count // 2, 0] *= 0.24
    actions = rng.uniform(-1, 1, (count, horizon, 2)).astype(np.float32)
    # Include sustained motion as well as jitter so multi-step prediction sees both.
    actions[::2] = np.clip(actions[::2, :1] + 0.25 * actions[::2], -1, 1)
    states = [state]
    for action in actions.transpose(1, 0, 2):
        states.append(env.transition(states[-1], action))
    return torch.from_numpy(np.stack(states, axis=1)), torch.from_numpy(actions)


def loss_terms(network: LatentDynamics, states: Tensor, actions: Tensor) -> tuple[Tensor, ...]:
    latents = network.encoder(states)
    predicted = network.rollout(latents[:, 0], actions)
    prediction = (predicted - latents[:, 1:].detach()).square().mean()
    # Stop-gradient gives the predictor a fixed target on each update; variance keeps
    # that target from becoming constant. Weak decorrelation discourages copies.
    flat = latents.flatten(0, 1)
    centered = flat - flat.mean(dim=0)
    cov = centered.T @ centered / (len(flat) - 1)
    variance = torch.relu(0.75 - (cov.diag() + 1e-4).sqrt()).square().mean()
    decorrelation = (cov - cov.diag().diag()).square().mean()
    return prediction, variance, decorrelation


def train(
    env_name: str,
    output: Path,
    seed: int,
    steps: int,
    log: Callable[[str], None] = print,
) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    network = LatentDynamics()
    states, actions = collect(env_name, seed, 20_000, 4)
    valid_states, valid_actions = collect(env_name, seed + 1, 2048, 4)
    optimizer = torch.optim.Adam(network.parameters(), lr=0.002)
    best_loss = float("inf")
    output.parent.mkdir(parents=True, exist_ok=True)
    for step in range(1, steps + 1):
        batch = torch.randint(len(states), (256,))
        pred, var, cov = loss_terms(network, states[batch], actions[batch])
        (pred + 2 * var + 0.01 * cov).backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step in (1, steps) or step % 500 == 0:
            with torch.no_grad():
                pred, var, cov = loss_terms(network, valid_states, valid_actions)
            score = float(pred + 2 * var + 0.01 * cov)
            if score < best_loss:
                best_loss = score
                torch.save({"env": env_name, "state_dict": network.state_dict()}, output)
            log(f"step {step:4d}  validation prediction={pred:.5f} variance penalty={var:.5f}")


def load(env_name: str, checkpoint: Path) -> LearnedModel:
    torch.set_num_threads(1)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["env"] != env_name:
        raise ValueError(f"{checkpoint} was trained for {saved['env']}, not {env_name}")
    network = LatentDynamics()
    network.load_state_dict(saved["state_dict"])
    return LearnedModel(network)
