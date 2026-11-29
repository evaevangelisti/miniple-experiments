"""
Describe the arguments accepted by the experiment commands.
"""

from pathlib import Path
from typing import Annotated

import typer

ExperimentPath = Annotated[
    Path,
    typer.Argument(metavar="<experiment>", help="Path to an experiment directory."),
]
"""Experiment directory to create or reopen."""

BaselinePath = Annotated[
    Path | None,
    typer.Option(
        "--baseline",
        "-b",
        metavar="<path>",
        file_okay=False,
        help="Use an existing baseline from this directory.",
    ),
]
"""Optional directory containing the completed baseline artifacts."""
