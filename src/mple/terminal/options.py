"""
Describe the arguments accepted by the experiment commands.
"""

from pathlib import Path
from typing import Annotated

import typer

from ..configuration import Scale

ExperimentPath = Annotated[
    Path,
    typer.Argument(metavar="<experiment>", help="Path to an experiment directory."),
]
"""Experiment directory to create or reopen."""

ExperimentScale = Annotated[
    Scale | None,
    typer.Option(
        "--scale",
        help="Select the training budget. New experiments default to pilot.",
    ),
]
"""Optional training scale for the current run."""
