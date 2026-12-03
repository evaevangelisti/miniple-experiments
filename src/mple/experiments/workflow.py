"""
Coordinate plan editing, operator confirmation and matched training.
"""

import copy
import json
import logging
import shutil
import tomllib
from pathlib import Path
from statistics import mean, pstdev
from typing import cast

import typer

from ..configuration import EXPERIMENT, Scale, relative_path, write_json
from ..runner import create_timestamped_directory, launch
from ..terminal.menu import select
from ..terminal.setup import workspace
from .baseline import find_or_measure
from .plan import create_experiment, resolve

logger = logging.getLogger(__name__)
"""Report arm ordering and the destination for each attempt."""


def execute(
    machine: dict[str, str],
    path: Path,
    *,
    scale: Scale | None,
) -> Path:
    """
    Snapshot the saved plan, attach its control and train the two variants.

    Args:
        machine: Confirmed workspace configuration.
        path: Experiment TOML saved by the operator.
        scale: Training budget selected for this run.

    Returns:
        Directory containing the three matched artifacts.
    """
    document = path.read_bytes()
    experiment = tomllib.loads(document.decode("utf-8"))
    plans = resolve(machine, experiment, path.parent, scale=scale)

    count = Scale(plans[0]["scale"]).attempts

    attempt = create_timestamped_directory(path.parent)

    saved = attempt / EXPERIMENT
    saved.write_bytes(document)

    base_seed = plans[0]["training"]["seed"]
    results: list[dict[str, object]] = []

    for index in range(count):
        seed = base_seed + index
        seed_plans = copy.deepcopy(plans)

        for plan in seed_plans:
            plan["training"]["seed"] = seed

        destination = attempt if count == 1 else attempt / str(seed)
        control = find_or_measure(seed_plans[0], saved)
        shutil.copytree(
            control,
            destination / "baseline",
            ignore=shutil.ignore_patterns("status.json"),
        )

        arm_results: dict[str, float] = {}
        arm_results["baseline"] = float(
            json.loads((control / "result.json").read_text())["final_ce"]
        )

        for plan in seed_plans[1:]:
            logger.info(
                "Starting seed %d %s in %s.",
                seed,
                plan["arm"],
                relative_path(destination),
            )
            arm = launch(plan, destination / plan["arm"], saved)
            arm_results[plan["arm"]] = float(
                json.loads((arm / "result.json").read_text())["final_ce"]
            )

        results.append(
            {
                "seed": seed,
                "final_ce": arm_results,
                "improvement_vs_baseline": (
                    arm_results["baseline"] - arm_results["feature"]
                ),
                "improvement_vs_ablation": (
                    arm_results["ablation"] - arm_results["feature"]
                ),
            },
        )

    if count > 1:
        baseline_gains = [
            cast(float, result["improvement_vs_baseline"]) for result in results
        ]
        ablation_gains = [
            cast(float, result["improvement_vs_ablation"]) for result in results
        ]
        write_json(
            attempt / "attempts.json",
            {
                "attempts": results,
                "summary": {
                    "mean_improvement_vs_baseline": mean(baseline_gains),
                    "baseline_improvement_variation": pstdev(baseline_gains),
                    "mean_improvement_vs_ablation": mean(ablation_gains),
                    "ablation_improvement_variation": pstdev(ablation_gains),
                },
            },
        )

    return attempt


def edit_experiment(
    experiment: Path,
    *,
    scale: Scale | None,
) -> None:
    """
    Create or reopen a plan and wait while the operator edits it.

    Args:
        experiment: Experiment directory to create or reopen.
        scale: Training budget selected for this run.

    Raises:
        ValueError: An existing directory has no experiment plan.
    """
    machine = workspace()

    directory = experiment.expanduser()
    path = directory / EXPERIMENT

    if not directory.exists():
        create_experiment(directory, scale or Scale.PILOT, Path(machine["source"]))
    elif not path.is_file():
        raise ValueError(f"Missing {EXPERIMENT} in {relative_path(directory)}.")

    typer.echo(f"Edit and save {relative_path(path)} in your editor.")
    typer.echo()

    decision = select(
        "Experiment",
        ("Run", "Cancel"),
    )

    typer.echo()

    if decision == "Cancel":
        typer.echo(f"Plan saved at {relative_path(path)}.")
        return

    typer.echo(
        relative_path(
            execute(machine, path, scale=scale),
        ),
    )
