import csv
import json

import numpy as np
import pytest

from wmpb.benchmark import Settings, episode
from wmpb.cli import main
from wmpb.envs import PointMass, make_env
from wmpb.models import Oracle
from wmpb.planners import Budget, Problem, make_planner
from wmpb.report import summarize


def test_door_blocks_crossing_and_oracle_matches_real_transition():
    env = PointMass(wall=True, images=True)
    obs = env.reset(0)
    assert obs.image.shape == (64, 64, 3)
    states = np.array([[-0.05, 0.0], [-0.05, 0.5], [0.0, 0.0]], dtype=np.float32)
    actions = np.array([[1, 1], [1, 0], [-1, 0]], dtype=np.float32)
    np.testing.assert_allclose(
        env.transition(states, actions), [[-0.05, 0.16], [0.11, 0.5], [0, 0]]
    )
    plan = np.array([[1, 1]] * 7, dtype=np.float32)
    true_states = [env.step(action).state for action in plan]
    oracle = Oracle(env.transition)
    np.testing.assert_array_equal(oracle.predict(obs.state, plan[None])[0], true_states)
    assert not np.allclose(
        Oracle(env.transition, biased=True).predict(obs.state, plan[None]), true_states
    )


@pytest.mark.parametrize("planner", ["random", "cem", "mppi"])
def test_sampling_scores_bounded_actions_under_a_shared_budget(planner):
    env = make_env("reach")
    obs = env.reset(0)
    problem = Problem(Oracle(env.transition), obs.state, env.goal.state, 9, 2)
    plan = make_planner(planner).plan(problem, Budget(53, 4), np.random.default_rng(7))
    assert plan.actions.shape == (9, 2)
    assert np.max(np.abs(plan.actions)) <= 1
    assert plan.candidate_rollouts == 53
    assert plan.model_calls == (1 if planner == "random" else 4)


def test_mpc_is_seeded_and_stops_at_a_partial_execution_window():
    env = make_env("reach")
    model = Oracle(env.transition)
    args = (env, model, make_planner("cem"), Budget(128), Settings(12, 3, 4), 4)
    one, two = episode(*args), episode(*args)
    del one["plan_ms"], two["plan_ms"]
    assert one == two
    assert one["steps"] == 4
    assert one["plans"] == 2
    assert one["model_calls"] == 8
    assert one["candidate_rollouts"] == 256


def test_cli_sweep_skips_unsupported_pairs_and_reports(tmp_path):
    main(
        [
            "sweep",
            "--env",
            "reach",
            "door",
            "--planner",
            "cem",
            "gradient",
            "--model",
            "oracle",
            "biased",
            "--episodes",
            "2",
            "--samples",
            "8",
            "16",
            "--max-steps",
            "2",
            "--output",
            str(tmp_path),
        ]
    )
    path = tmp_path / "results.json"
    results = json.loads(path.read_text())
    assert len(results["episodes"]) == 16
    assert len(results["skipped"]) == 8
    assert {row["reason"] for row in results["skipped"]} == {"model is not differentiable"}
    assert all(row["episodes"] == 2 for row in summarize(results))
    with (tmp_path / "episodes.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 16
    main(["report", str(path)])
    assert "| Env | Model | Planner |" in (tmp_path / "leaderboard.md").read_text()
    for filename in ("success.png", "trajectories.png"):
        assert (tmp_path / filename).read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize("command", ["run", "sweep"])
@pytest.mark.parametrize("existing", [False, True])
def test_cli_all_skipped_fails_without_writing_results(command, existing, tmp_path, capsys):
    output = tmp_path / "output"
    filenames = ("results.json", "episodes.csv")
    if existing:
        output.mkdir()
        for name in filenames:
            (output / name).write_text(f"previous {name}", encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        main([command, "--planner", "gradient", "--output", str(output)])

    assert error.value.code != 0
    captured = capsys.readouterr()
    assert "Skipped reach/oracle/gradient" in captured.err
    assert "model is not differentiable" in captured.err
    assert "Wrote" not in captured.out
    if existing:
        for name in filenames:
            assert (output / name).read_text(encoding="utf-8") == f"previous {name}"
    else:
        assert not output.exists()


def test_cpu_jepa_checkpoint_and_differentiable_planner(tmp_path):
    torch = pytest.importorskip("torch")
    from wmpb.jepa import load, train

    checkpoint = tmp_path / "reach.pt"
    train("reach", checkpoint, seed=0, steps=3)
    model = load("reach", checkpoint)
    with pytest.raises(ValueError, match="trained for reach"):
        load("door", checkpoint)
    env = make_env("reach")
    start = model.encode(env.reset(4))
    goal = model.encode(env.goal)
    candidate = torch.zeros(2, 5, 2, requires_grad=True)
    costs = model.differentiable_distances(start, candidate, goal)
    np.testing.assert_allclose(
        costs.detach().numpy(),
        model.distance(model.predict(start, candidate.detach().numpy()), goal),
    )
    costs.sum().backward()
    assert candidate.grad.abs().sum() > 0
    assert all(param.grad is None for param in model.network.parameters())
    plan = make_planner("gradient").plan(
        Problem(model, start, goal, 5, 2), Budget(17), np.random.default_rng(0)
    )
    assert plan.actions.shape == (5, 2)
    assert np.max(np.abs(plan.actions)) <= 1
    assert plan.candidate_rollouts == 16
    assert plan.model_calls == 4
