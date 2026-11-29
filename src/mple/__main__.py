"""
Start the installed CLI and present failures as terminal messages.
"""

import logging
import subprocess
import sys

from .cli import app, configure_app

logger = logging.getLogger("mple")
"""Report operator-facing command failures."""


def main() -> None:
    """Run the command group with progress logs on standard error."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    arguments = sys.argv[1:]
    try:
        if arguments[:1] == ["configure"]:
            configure_app(args=arguments[1:], prog_name="mple configure")
        else:
            app(args=arguments)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        logger.error("%s", error)
        raise SystemExit(2) from error
    except subprocess.CalledProcessError as error:
        logger.error("Process exited with status %d.", error.returncode)
        raise SystemExit(error.returncode) from error


if __name__ == "__main__":
    main()
