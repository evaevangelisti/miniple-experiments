"""
Snapshot inputs and launch one isolated training process.
"""

import logging
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

from .configuration import PRESETS, relative_path, write_json

logger = logging.getLogger(__name__)
"""Report the location of each isolated training process."""


def create_timestamped_directory(
    parent: Path,
) -> Path:
    """
    Reserve a directory identified by its UTC timestamp to the second.

    Args:
        parent: Existing directory that will contain the new directory.

    Returns:
        Directory with a numeric suffix if the timestamp is already taken.
    """
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    directory = parent / timestamp

    sequence = 2
    while True:
        try:
            directory.mkdir()
        except FileExistsError:
            directory = parent / f"{timestamp}-{sequence}"
            sequence += 1
        else:
            return directory


def snapshot(
    source: Path,
    target: Path,
) -> None:
    """
    Copy checkout modules and local packages into a fresh directory.

    Args:
        source: Directory containing the implementation.
        target: Destination for the source snapshot.

    Raises:
        FileExistsError: The target directory already exists.
    """
    target.mkdir()

    for module in source.glob("*.py"):
        shutil.copy2(module, target)

    for package in source.iterdir():
        if (package / "__init__.py").is_file():
            shutil.copytree(
                package,
                target / package.name,
                ignore=shutil.ignore_patterns("__pycache__"),
            )


def launch(
    plan: dict[str, Any],
    directory: Path,
    experiment: Path | None,
    *,
    timestamped: bool = False,
) -> Path:
    """
    Execute one arm from its source snapshot and record its outcome.

    Args:
        plan: Resolved hardware, model and training settings.
        directory: Fresh destination for this arm or parent for a timestamped arm.
        experiment: Saved experiment file to include with the artifacts.
        timestamped: Allocate a timestamped directory below the destination.

    Returns:
        Directory containing the log, checkpoint and measurements.

    Raises:
        FileNotFoundError: The selected checkout has no model module.
        FileExistsError: The destination directory already exists.
        subprocess.CalledProcessError: The training worker exited unsuccessfully.
    """
    source = Path(plan["source"])
    if not (source / "model.py").is_file():
        raise FileNotFoundError(f"Missing MiniPLE model in {relative_path(source)}.")

    directory = directory.resolve()

    if timestamped:
        directory = create_timestamped_directory(directory)
    else:
        directory.mkdir(parents=True)

    logger.info("Saving %s artifacts in %s.", plan["arm"], relative_path(directory))

    snapshot(source, directory / "source")
    snapshot(Path(__file__).parent, directory / "mple")

    shutil.copy2(PRESETS, directory / "mple")

    if experiment is not None:
        shutil.copy2(experiment, directory / "experiment.toml")

    write_json(directory / "plan.json", plan)
    write_json(directory / "status.json", {"state": "running"})

    started = perf_counter()
    completed = False

    try:
        with (
            (directory / "train.log").open("w", encoding="utf-8") as log,
            subprocess.Popen(
                [sys.executable, "-u", "-m", "mple.worker"],
                cwd=directory,
                env=os.environ | {"PYTHONDONTWRITEBYTECODE": "1"},
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            ) as process,
        ):
            assert process.stdout is not None

            for line in process.stdout:
                sys.stderr.write(line)

                log.write(line)
                log.flush()

            if code := process.wait():
                raise subprocess.CalledProcessError(code, process.args)

        completed = True

    finally:
        write_json(
            directory / "status.json",
            {
                "state": "completed" if completed else "failed",
                "process_seconds": perf_counter() - started,
            },
        )

    return directory
