"""
Check that a MiniPLE checkout provides the training interfaces used by mple.
"""

import sys
from pathlib import Path

from ..course import defaults, load_course

CHECKOUT_FILES = ("train.py", "model.py", "prepare_data.py")
"""Files needed to train MiniPLE or prepare its course corpus."""

TRAINER_API = (
    "MiniPLE",
    "MiniPLEConfig",
    "parse_args",
    "load_metadata",
    "validate_prepared_data",
    "MemmapTokenLoader",
    "DecayMixtureLoader",
    "make_optimizer",
    "wsd_lr",
)
"""Callables used by experiment planning and training."""


def verify_checkout(
    source: Path,
) -> None:
    """
    Check the checkout files, trainer interface and configuration defaults.

    Args:
        source: Candidate MiniPLE checkout.

    Raises:
        ValueError: A required file or trainer callable is missing.
        ImportError: The trainer or a dependency could not be imported.
        TypeError: The trainer configuration cannot be read.
    """
    for filename in CHECKOUT_FILES:
        if not (source / filename).is_file():
            raise ValueError(f"missing {filename}.")

    course = load_course(source)

    for name in TRAINER_API:
        if not callable(getattr(course, name, None)):
            raise ValueError(f"trainer is missing {name}.")

    defaults(course)


def main() -> None:
    """Verify the checkout in a process with a fresh module cache."""
    try:
        verify_checkout(Path(sys.argv[1]))
    except (ImportError, TypeError, ValueError) as error:
        sys.stderr.write(f"{error}\n")
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
