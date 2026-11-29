"""
Format the plain command help.
"""

from collections.abc import Callable
from functools import wraps
from textwrap import dedent

from typer.core import TyperCommand

HELP_CONTEXT = {"help_option_names": ["-h", "--help"]}
"""Option names shared by both entry points."""

OPTIONS_METAVAR = "[options]"
"""Usage label for the options accepted by every command."""


def format_usage(
    usage: str,
) -> str:
    """
    Show the experiment path and maintenance command forms.

    Args:
        usage: Usage line rendered by Typer.

    Returns:
        Usage line with the command form alongside the experiment path.
    """
    usage = usage.replace("{<experiment>}", "<experiment>")

    if "<experiment>" in usage:
        return f"{usage} | command [options] <args>"

    return usage


def format_help(
    help_text: str,
) -> str:
    """
    Move the description above the usage line in Typer's plain help.

    Args:
        help_text: Complete help rendered by Typer.

    Returns:
        Description followed by usage and the remaining sections.
    """
    usage, _, sections = help_text.partition("\n\n")
    description, _, rest = sections.partition("\n\n")

    return "\n\n".join((dedent(description), format_usage(usage), rest))


def format_output[**Parameters](
    render: Callable[Parameters, str],
    style: Callable[[str], str],
) -> Callable[Parameters, str]:
    """
    Apply a text style while preserving the original method signature.

    Args:
        render: Typer method that renders the original text.
        style: Transformation for the rendered text.

    Returns:
        Renderer with the same signature and styled output.
    """

    @wraps(render)
    def styled(
        *args: Parameters.args,
        **kwargs: Parameters.kwargs,
    ) -> str:
        """
        Render the command text in the specified style.

        Args:
            *args: Positional inputs to the renderer.
            **kwargs: Keyword inputs to the renderer.

        Returns:
            Styled command text.
        """
        return style(render(*args, **kwargs))

    return styled


class PlainCommand(TyperCommand):
    """Format plain help and usage for individual commands."""

    get_help = format_output(TyperCommand.get_help, format_help)
    """Render the description before the usage line."""

    get_usage = format_output(TyperCommand.get_usage, format_usage)
    """Render usage with the experiment and maintenance command forms."""
