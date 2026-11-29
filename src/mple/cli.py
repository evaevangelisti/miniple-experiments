"""
Expose commands for experiments and workspace setup.
"""

import typer

from .experiments.workflow import edit_experiment
from .terminal.commands import HELP_CONTEXT, OPTIONS_METAVAR, PlainCommand
from .terminal.options import BaselinePath, ExperimentPath
from .terminal.setup import configure_workspace

app = typer.Typer(
    add_completion=False,
    pretty_exceptions_enable=False,
    rich_markup_mode=None,
    context_settings=HELP_CONTEXT,
    options_metavar=OPTIONS_METAVAR,
)
"""Experiment command installed as mple."""

configure_app = typer.Typer(
    add_completion=False,
    pretty_exceptions_enable=False,
    rich_markup_mode=None,
    context_settings=HELP_CONTEXT,
    options_metavar=OPTIONS_METAVAR,
)
"""Workspace setup command invoked as mple configure."""


@app.command(
    cls=PlainCommand,
    help="Run MiniPLE experiments.",
    epilog="Use 'mple configure' to set up the current workspace.",
)
def experiment(
    experiment: ExperimentPath,
    *,
    baseline: BaselinePath = None,
) -> None:
    """
    Open a MiniPLE experiment.

    Args:
        experiment: Directory to create or reopen.
        baseline: Existing baseline artifacts directory.
    """
    edit_experiment(experiment, baseline=baseline)


@configure_app.command(cls=PlainCommand)
def configure() -> None:
    """Set up the current workspace."""
    configure_workspace()
