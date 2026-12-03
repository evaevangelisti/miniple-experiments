"""
Configure hardware, course sources and corpus paths interactively.
"""

import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import typer

from ..configuration import (
    BASELINES,
    DATA,
    PRESETS,
    read_toml,
    relative_path,
    settings_path,
)
from ..hardware import Hardware, accelerator_name, detect
from .menu import accent, enter_path, select

logger = logging.getLogger(__name__)
"""Report corpus preparation and the final workspace location."""


def prepare_corpus(
    source: Path,
    data: Path,
) -> None:
    """
    Reconstruct the shared course streams for both scales.

    Args:
        source: Checkout containing the course preparer.
        data: New directory for the packed streams.

    Raises:
        subprocess.CalledProcessError: The course preparer failed.
    """
    tokens = read_toml(PRESETS)["large"]["training"]["tokens"]
    data.parent.mkdir(parents=True, exist_ok=True)

    typer.echo(err=True)
    logger.info("Preparing the course corpus in %s.", relative_path(data))
    typer.echo(err=True)

    with TemporaryDirectory(dir=data.parent) as staging:
        prepared = Path(staging) / "corpus"

        subprocess.run(
            [
                sys.executable,
                "-u",
                str(source / "prepare_data.py"),
                "--out-dir",
                str(prepared),
                "--mix-start-tokens",
                str(tokens // 2),
                "--stage1-tokens",
                str(tokens * 3 // 4),
                "--decay-tokens",
                str(tokens // 4),
            ],
            env=os.environ | {"PYTHONDONTWRITEBYTECODE": "1"},
            check=True,
        )

        prepared.rename(data)


def prompt_directory(
    label: str,
    default: Path,
    required: str | None,
    *,
    allow_new: bool = False,
) -> Path:
    """
    Prompt for a directory with the expected contents.

    Args:
        label: Description of the requested directory.
        default: Suggested path accepted with Enter.
        required: Filename identifying a prepared directory, if needed.
        allow_new: Accept a path that will be created on demand.

    Returns:
        Absolute path chosen by the operator.
    """
    typer.echo()
    typer.echo(accent(label))

    while True:
        value = typer.prompt("Path", default=str(relative_path(default)))
        path = Path(value).expanduser().resolve()

        if path.is_dir() and (required is None or (path / required).is_file()):
            return path

        if allow_new and not path.exists():
            return path

        if required is None:
            typer.echo(f"Expected a directory at {relative_path(path)}.")
        else:
            typer.echo(f"Missing {required} in {relative_path(path)}.")


def checkout_error(
    path: Path,
) -> str | None:
    """
    Verify a candidate checkout in an isolated process.

    Args:
        path: Candidate MiniPLE checkout.

    Returns:
        Error message for an incompatible checkout, if any.
    """
    probe = subprocess.run(
        [sys.executable, "-m", "mple.terminal.checkout", str(path)],
        env=os.environ | {"PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        check=False,
    )

    if probe.returncode == 0:
        return None

    reason = probe.stderr.strip()

    return f"Invalid MiniPLE checkout at {relative_path(path)}: {reason}"


def prompt_checkout() -> Path:
    """
    Ask for an explicit source path and verify it before proceeding.

    Returns:
        Checkout that provides the required MiniPLE interfaces.
    """
    typer.echo()
    typer.echo(accent("MiniPLE Challenge Checkout"))

    return enter_path(checkout_error)


def configure_workspace() -> dict[str, str]:
    """
    Collect and atomically save all machine settings.

    Returns:
        Hardware, checkout, corpus and baseline store used by subsequent commands.
    """
    path = settings_path()
    previous = read_toml(path) if path.exists() else {}

    detected = detect(accelerator_name())

    profiles = sorted(Hardware, key=lambda profile: profile != detected)
    try:
        hardware = select("Hardware Profile", tuple(profiles))

        source = prompt_checkout()

        corpus = prompt_directory(
            "Course Corpus",
            Path(previous.get("data", path.parent / DATA / "corpus")),
            "metadata.json",
            allow_new=True,
        )

        baselines = prompt_directory(
            "Baseline Cache",
            path.parent / Path(previous.get("baselines", BASELINES)).expanduser(),
            None,
            allow_new=True,
        )

        if not corpus.exists():
            prepare_corpus(source, corpus)
    except (EOFError, KeyboardInterrupt, typer.Abort):
        typer.echo()
        raise typer.Exit(130) from None

    machine = {
        "hardware": hardware,
        "source": str(source),
        "data": str(corpus),
        "baselines": str(baselines),
    }

    with NamedTemporaryFile(
        mode="w",
        dir=path.parent,
        encoding="utf-8",
        delete=False,
    ) as stream:
        for key, value in machine.items():
            stream.write(f"{key} = {json.dumps(value, ensure_ascii=False)}\n")

    Path(stream.name).replace(path)

    typer.echo(err=True)
    logger.info("Saved workspace settings to %s.", relative_path(path))

    return machine


def workspace() -> dict[str, str]:
    """
    Open the workspace or complete setup before the requested command.

    Returns:
        Settings for the enclosing workspace.
    """
    path = settings_path()

    if path.is_file():
        return read_toml(path)

    return configure_workspace()
