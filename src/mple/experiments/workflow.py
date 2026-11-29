"""
Coordinate plan editing, operator confirmation and matched training.
"""

import logging
import shutil
import tomllib
from pathlib import Path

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
    baseline: Path | None,
) -> Path:
    """
    Snapshot the saved plan, attach its control and train the two variants.

    Args:
        machine: Confirmed workspace configuration.
        path: Experiment TOML saved by the operator.
        baseline: Existing baseline directory selected by the operator.

    Returns:
        Directory containing the three matched artifacts.
    """
    document = path.read_bytes()
    plans = resolve(machine, tomllib.loads(document.decode("utf-8")), path.parent)

    attempt = create_timestamped_directory(path.parent)

    saved = attempt / EXPERIMENT
    saved.write_bytes(document)

    control = find_or_measure(plans[0], saved, selected=baseline)
    shutil.copytree(control, attempt / "baseline")

    write_json(attempt / "baseline-origin.json", {"directory": str(control.resolve())})

    for plan in plans[1:]:
        logger.info("Starting %s in %s.", plan["arm"], relative_path(attempt))
        launch(plan, attempt / plan["arm"], saved)

    return attempt


def edit_experiment(
    experiment: Path,
    *,
    baseline: Path | None,
) -> None:
    """
    Create or reopen a plan and wait while the operator edits it.

    Args:
        experiment: Experiment directory to create or reopen.
        baseline: Existing baseline directory selected by the operator.

    Raises:
        ValueError: An existing directory has no experiment plan.
    """
    machine = workspace()

    directory = experiment.expanduser()
    path = directory / EXPERIMENT

    if not directory.exists():
        create_experiment(directory, Scale.PILOT, Path(machine["source"]))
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

    typer.echo(relative_path(execute(machine, path, baseline=baseline)))
