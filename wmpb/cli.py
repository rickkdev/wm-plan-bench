"""Command-line entry point. The oracle-only path never imports PyTorch."""

import argparse
import json
import sys
from pathlib import Path

from .benchmark import Settings, sweep, write_results
from .envs import ENV_NAMES
from .models import MODEL_NAMES
from .planners import PLANNER_NAMES


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def nonnegative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return number


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="train a CPU JEPA checkpoint")
    train.add_argument("--env", choices=ENV_NAMES, default="reach")
    train.add_argument("--seed", type=nonnegative, default=0)
    train.add_argument("--steps", type=positive, default=2000)
    train.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    report = commands.add_parser("report", help="turn results.json into a table and plots")
    report.add_argument("results", type=Path)
    report.add_argument("--output", type=Path, help="default: directory containing results.json")

    for name in ("run", "sweep"):
        multiple = name == "sweep"
        cmd = commands.add_parser(name, help="run a grid" if multiple else "run one configuration")
        for flag, choices, one, many in (
            ("--env", ENV_NAMES, "reach", list(ENV_NAMES)),
            ("--model", MODEL_NAMES, "oracle", ["oracle", "biased"]),
            ("--planner", PLANNER_NAMES, "cem", ["random", "cem", "mppi"]),
            ("--samples", None, 256, [64, 256, 1024]),
        ):
            kw = {"choices": choices} if choices else {"type": positive}
            if multiple:
                cmd.add_argument(flag, nargs="+", default=many, **kw)
            else:
                cmd.add_argument(flag, default=one, **kw)
        cmd.add_argument("--iterations", type=positive, default=4)
        cmd.add_argument("--horizon", type=positive, default=20)
        cmd.add_argument("--execute", type=positive, default=3)
        cmd.add_argument("--max-steps", type=positive, default=60)
        cmd.add_argument("--episodes", type=positive, default=4)
        cmd.add_argument("--seed", type=nonnegative, default=0, help="first episode seed")
        cmd.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
        cmd.add_argument("--output", type=Path, default=Path(f"runs/{name}"))
    return root


def main(argv: list[str] | None = None) -> None:
    root = parser()
    args = root.parse_args(argv)
    try:
        if args.command == "train":
            from .jepa import train

            checkpoint = args.checkpoint_dir / f"{args.env}.pt"
            train(args.env, checkpoint, args.seed, args.steps)
            print(f"Wrote {checkpoint}")
        elif args.command == "report":
            from .report import write_report

            output = args.output or args.results.parent
            write_report(json.loads(args.results.read_text(encoding="utf-8")), output)
            print(f"Wrote leaderboard.md, success.png and trajectories.png to {output}")
        else:
            grid = (args.env, args.model, args.planner, args.samples)
            dimensions = (
                [list(dict.fromkeys(x)) for x in grid]
                if args.command == "sweep"
                else [[x] for x in grid]
            )
            results = sweep(
                *dimensions,
                args.iterations,
                Settings(args.horizon, args.execute, args.max_steps),
                range(args.seed, args.seed + args.episodes),
                args.checkpoint_dir,
            )
            skip_stream = sys.stdout if results["episodes"] else sys.stderr
            for skip in results["skipped"]:
                print(
                    f"Skipped {skip['env']}/{skip['model']}/{skip['planner']} "
                    f"({skip['samples']} samples): {skip['reason']}",
                    file=skip_stream,
                )
            if not results["episodes"]:
                root.error("No combinations could be run; results were not written.")
            write_results(results, args.output)
            print(f"Wrote {len(results['episodes'])} episodes to {args.output}")
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        root.error("PyTorch is required here. Install with pip install -e '.[learned]'.")
    except (ValueError, OSError) as exc:
        root.error(str(exc))


if __name__ == "__main__":
    main()
