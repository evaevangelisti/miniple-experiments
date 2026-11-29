"""
Present keyboard choices in place and retain the final menu.
"""

import sys
from collections.abc import Callable, Generator
from contextlib import contextmanager
from functools import partial
from shutil import get_terminal_size
from textwrap import wrap

import typer

ARROW_OFFSETS = {
    "\x1b[A": -1,
    "\x1bOA": -1,
    "\xe0H": -1,
    "\x1b[B": 1,
    "\x1bOB": 1,
    "\xe0P": 1,
}
"""Selection offsets for arrow keys in ANSI and Windows terminals."""


def accent(
    label: str,
) -> str:
    """
    Highlight a title or selected value.

    Args:
        label: Text displayed in the terminal.

    Returns:
        Text styled in bright white and bold.
    """
    return typer.style(label, fg="bright_white", bold=True)


@contextmanager
def read_keys() -> Generator[Callable[[], str]]:
    """
    Read keystrokes throughout a menu and restore the terminal on exit.

    Yields:
        A reader for the next character or Windows key sequence.
    """
    if sys.platform == "win32":
        yield typer.getchar
        return

    import termios
    import tty

    descriptor = sys.stdin.fileno()
    previous = tty.setcbreak(descriptor, termios.TCSANOW)

    try:
        yield partial(sys.stdin.read, 1)
    finally:
        termios.tcsetattr(descriptor, termios.TCSADRAIN, previous)


def read_key(
    read: Callable[[], str],
) -> str:
    """
    Assemble one arrow sequence or ordinary key from the terminal.

    Args:
        read: Reader for a character or native key sequence.

    Returns:
        Complete key sequence.

    Raises:
        EOFError: The terminal input stream closed.
    """
    key = ""

    while True:
        character = read()

        if character in ("", "\x04"):
            raise EOFError

        key += character

        if key in ARROW_OFFSETS or not any(
            arrow.startswith(key) for arrow in ARROW_OFFSETS
        ):
            return key


def select(
    title: str,
    choices: tuple[str, ...],
) -> str:
    """
    Select a highlighted option with the arrow keys and Enter.

    Args:
        title: Heading retained above the final menu.
        choices: Ordered labels with the initial selection first.

    Returns:
        Confirmed label.

    Raises:
        typer.BadParameter: The command requires an interactive terminal.
    """
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise typer.BadParameter("Open an interactive terminal to select an option.")

    selected = 0

    typer.echo(accent(title))
    width = max(1, get_terminal_size().columns - 1)

    typer.echo("\033[?25l", nl=False, color=True)

    try:
        with read_keys() as read:
            while True:
                rows = 0

                for index, label in enumerate(choices):
                    prefix = "  > " if index == selected else "    "
                    lines = wrap(prefix + label, width=width)

                    for line in lines:
                        typer.echo(accent(line) if index == selected else line)

                    rows += len(lines)

                key = read_key(read)

                while key not in ("\r", "\n") and key not in ARROW_OFFSETS:
                    key = read_key(read)

                if key in ("\r", "\n"):
                    return choices[selected]

                typer.echo(f"\033[{rows}F\033[J", nl=False, color=True)
                selected = (selected + ARROW_OFFSETS[key]) % len(choices)
    finally:
        typer.echo("\033[?25h", nl=False, color=True)
