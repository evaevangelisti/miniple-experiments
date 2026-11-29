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

from ..configuration import DATA, PRESETS, read_toml, relative_path, settings_path
from ..hardware import Hardware, accelerator_name, detect
from .menu import accent, select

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

    logger.info("Preparing the course corpus in %s.", relative_path(data))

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
    required: str,
    *,
    allow_new: bool = False,
) -> Path:
    """
    Prompt for one path until it contains the expected course file.

    Args:
        label: Description of the requested directory.
        default: Suggested path accepted with Enter.
        required: Filename identifying a prepared directory.
        allow_new: Accept a new directory for corpus preparation.

    Returns:
        Absolute path chosen by the operator.
    """
    typer.echo()
    typer.echo(accent(label))

    while True:
        value = typer.prompt("Path", default=str(relative_path(default)))
        path = Path(value).expanduser().resolve()

        if (path / required).is_file() or (allow_new and not path.exists()):
            return path

        typer.echo(f"Missing {required} in {relative_path(path)}.")


def configure_workspace() -> dict[str, str]:
    """
    Collect and atomically save all machine settings.

    Returns:
        Hardware, checkout and corpus used by subsequent commands.
    """
    path = settings_path()
    previous = read_toml(path) if path.exists() else {}

    detected = detect(accelerator_name())

    profiles = sorted(Hardware, key=lambda profile: profile != detected)
    hardware = select("Hardware Profile", tuple(profiles))

    source = prompt_directory(
        "MiniPLE Challenge Checkout",
        Path(previous.get("source", path.parent / "../miniple-challenge")),
        "train.py",
    )

    corpus = prompt_directory(
        "Course Corpus",
        Path(previous.get("data", path.parent / DATA / "matched")),
        "metadata.json",
        allow_new=True,
    )

    if not corpus.exists():
        prepare_corpus(source, corpus)

    machine = {"hardware": hardware, "source": str(source), "data": str(corpus)}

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
