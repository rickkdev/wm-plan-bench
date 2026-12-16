"""Summarize paired episodes and render plots without an interactive backend."""

from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from .envs import DOOR, GOAL_RADIUS


def summarize(results: dict) -> list[dict]:
    groups = defaultdict(list)
    for row in results["episodes"]:
        key = (row["env"], row["model"], row["planner"], row["samples"], row["iterations"])
        groups[key].append(row)
    summary = []
    for (env, model, planner, samples, iterations), episodes in groups.items():
        latencies = [ms for ep in episodes for ms in ep["plan_ms"]]
        summary.append(
            {
                "env": env,
                "model": model,
                "planner": planner,
                "samples": samples,
                "iterations": iterations,
                "episodes": len(episodes),
                "success": mean(ep["success"] for ep in episodes),
                "distance": mean(ep["final_distance"] for ep in episodes),
                "steps": mean(ep["steps"] for ep in episodes),
                "ms": median(latencies) if latencies else None,
                "calls": mean(ep["model_calls"] for ep in episodes),
            }
        )
    return sorted(summary, key=lambda r: (r["env"], r["samples"], -r["success"], r["distance"]))


def leaderboard(rows: list[dict]) -> str:
    lines = [
        "| Env | Model | Planner | Budget | Iters | N | Success | Final dist. | Steps "
        "| Median ms/plan | Calls/episode |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        ms = "—" if row["ms"] is None else f"{row['ms']:.2f}"
        lines.append(
            f"| {row['env']} | {row['model']} | {row['planner']} | {row['samples']} "
            f"| {row['iterations']} | {row['episodes']} | {row['success']:.0%} "
            f"| {row['distance']:.3f} | {row['steps']:.1f} | {ms} | {row['calls']:.1f} |"
        )
    return "\n".join(lines) + "\n"


def _figure(panels: int) -> Figure:
    fig = Figure(figsize=(6 * panels, 5), layout="constrained")
    FigureCanvasAgg(fig)
    return fig


def plot_success(rows: list[dict], output: Path) -> None:
    envs = sorted({row["env"] for row in rows})
    fig = _figure(len(envs))
    for env, ax in zip(envs, fig.subplots(1, len(envs), squeeze=False)[0]):
        groups = defaultdict(list)
        for row in rows:
            if row["env"] == env:
                groups[row["model"], row["planner"], row["iterations"]].append(row)
        styles = {"random": ":", "cem": "-", "mppi": "--", "gradient": "-."}
        colors = {"oracle": "#1667a7", "biased": "#b05019", "jepa": "#33785a"}
        for (model, planner, iterations), series in sorted(groups.items()):
            xs = [row["samples"] for row in series]
            ys = [100 * row["success"] for row in series]
            ax.plot(
                xs,
                ys,
                linestyle=styles.get(planner, "-"),
                color=colors.get(model),
                marker="o",
                markersize=3,
                label=f"{model} / {planner} ({iterations} it.)",
            )
        ax.set(
            xscale="log",
            title=env,
            xlabel="Candidate budget per plan",
            ylabel="Success (%)",
            ylim=(-5, 105),
        )
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=2)
    fig.savefig(output, dpi=130)


def plot_trajectories(results: dict, rows: list[dict], output: Path) -> None:
    envs = sorted({row["env"] for row in rows})
    fig = _figure(len(envs))
    for env, ax in zip(envs, fig.subplots(1, len(envs), squeeze=False)[0]):
        budget = max(row["samples"] for row in rows if row["env"] == env)
        contenders = [row for row in rows if row["env"] == env and row["samples"] == budget]
        episodes = [
            ep for ep in results["episodes"] if ep["env"] == env and ep["samples"] == budget
        ]
        best = contenders[0]
        best_episodes = sorted(
            (
                ep
                for ep in episodes
                if ep["model"] == best["model"]
                and ep["planner"] == best["planner"]
                and ep["iterations"] == best["iterations"]
            ),
            key=lambda ep: (not ep["success"], ep["seed"]),
        )
        example = best_episodes[0]
        if env == "door":
            ax.plot([0, 0], [-1, DOOR[0]], color="0.25", linewidth=3)
            ax.plot([0, 0], [DOOR[1], 1], color="0.25", linewidth=3)
        ax.add_patch(Circle(example["goal"], GOAL_RADIUS, color="tab:green", alpha=0.2))
        ax.scatter(*example["trajectory"][0], c="black", marker="x", label="start", zorder=4)
        drawn = set()
        for row in contenders:
            if row["model"] in drawn:
                continue
            ep = next(
                (
                    ep
                    for ep in episodes
                    if ep["seed"] == example["seed"]
                    and all(ep[key] == row[key] for key in ("model", "planner", "iterations"))
                ),
                None,
            )
            if ep is None:
                continue
            drawn.add(row["model"])
            label = f"{ep['model']} / {ep['planner']} ({'hit' if ep['success'] else 'miss'})"
            ax.plot(*zip(*ep["trajectory"]), "-o", markersize=2, alpha=0.8, label=label)
        ax.set(
            xlim=(-1.04, 1.04),
            ylim=(-1.04, 1.04),
            aspect="equal",
            title=f"{env} • seed {example['seed']} • budget {budget}",
            xlabel="x",
            ylabel="y",
        )
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=2)
    fig.savefig(output, dpi=130)


def write_report(results: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    rows = summarize(results)
    if not rows:
        raise ValueError("No completed episodes to report")
    (output / "leaderboard.md").write_text(leaderboard(rows), encoding="utf-8")
    plot_success(rows, output / "success.png")
    plot_trajectories(results, rows, output / "trajectories.png")
