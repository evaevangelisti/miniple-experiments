"""
Read and render interactive terminal controls.
"""

import sys
from collections.abc import Callable, Collection, Generator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from shutil import get_terminal_size
from textwrap import wrap
from unicodedata import combining, east_asian_width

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

CURSOR_OFFSETS = {
    "\x1b[D": -1,
    "\x1bOD": -1,
    "\xe0K": -1,
    "\x1b[C": 1,
    "\x1bOC": 1,
    "\xe0M": 1,
}
"""Cursor offsets for editing a path in ANSI and Windows terminals."""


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
    sequences: Collection[str] = ARROW_OFFSETS,
) -> str:
    """
    Assemble one arrow sequence or ordinary key from the terminal.

    Args:
        read: Reader for a character or native key sequence.
        sequences: Escape sequences understood by the active control.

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

        if key in sequences or not any(
            sequence.startswith(key) for sequence in sequences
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


def render_path(
    prompt: str,
    value: str,
    cursor: int,
) -> None:
    """
    Render the visible part of a path on one terminal line.

    Args:
        prompt: Text preceding the path.
        value: Full contents of the field.
        cursor: Character offset of the insertion point.
    """
    available = max(1, get_terminal_size().columns - len(prompt) - 1)
    widths = [
        0 if combining(character) else 2 if east_asian_width(character) in "WF" else 1
        for character in value
    ]

    first = cursor
    left = 0

    while first and left + widths[first - 1] < available:
        first -= 1
        left += widths[first]

    last = cursor
    visible = left

    while last < len(value) and visible + widths[last] <= available:
        visible += widths[last]
        last += 1

    typer.echo(
        f"\r\033[2K{prompt}{value[first:last]}\r\033[{len(prompt) + left}C",
        nl=False,
        color=True,
    )


def render_path_error(
    message: str,
) -> None:
    """
    Display a red error below the field and return to the field.

    Args:
        message: Validation error to display.
    """
    width = max(1, get_terminal_size().columns - 1)
    lines = [
        line for paragraph in message.splitlines() for line in wrap(paragraph, width)
    ]

    typer.echo("\n\033[J", nl=False, color=True)
    typer.secho("\n".join(lines), fg="red", nl=False)

    typer.echo(f"\033[{len(lines)}F", nl=False, color=True)


def enter_path(
    validate: Callable[[Path], str | None],
) -> Path:
    """
    Read a required path and keep it editable until validation succeeds.

    Args:
        validate: Check the path and return a message if the path is invalid.

    Returns:
        Validated path typed by the operator.

    Raises:
        EOFError: The terminal input stream closed.
    """
    prompt = "Path: "
    value = ""
    cursor = 0
    error_visible = False

    with read_keys() as read:
        typer.echo(prompt, nl=False)

        while True:
            key = read_key(read, CURSOR_OFFSETS)

            if key in ("\r", "\n"):
                if not value:
                    continue

                path = Path(value).expanduser().resolve()
                error = validate(path)

                if error is None:
                    typer.echo(
                        "\n\033[J" if error_visible else "\n", nl=False, color=True
                    )
                    return path

                render_path_error(error)
                render_path(prompt, value, cursor)

                error_visible = True
                continue

            if key in CURSOR_OFFSETS:
                cursor = max(0, min(len(value), cursor + CURSOR_OFFSETS[key]))
            elif key in ("\b", "\x7f") and cursor:
                value = value[: cursor - 1] + value[cursor:]

                cursor -= 1
            elif len(key) == 1 and key.isprintable():
                value = value[:cursor] + key + value[cursor:]

                cursor += 1
            else:
                continue

            render_path(prompt, value, cursor)
