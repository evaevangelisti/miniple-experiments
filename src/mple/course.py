"""
Load the selected MiniPLE implementation and its declared defaults.
"""

import sys
from argparse import Namespace
from dataclasses import asdict, fields
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any, cast

from .configuration import Training


def load_course(
    source: Path,
) -> ModuleType:
    """
    Import the trainer from the selected checkout.

    Args:
        source: Directory containing the MiniPLE trainer.

    Returns:
        Course module used by the current process.
    """
    sys.path.insert(0, str(source.resolve()))

    return import_module("train")


def defaults(
    course: ModuleType,
) -> dict[str, Any]:
    """
    Read the model dataclass and trainer parser defaults.

    Args:
        course: Imported course trainer.

    Returns:
        Original model fields, supported training options and parser defaults.
    """
    arguments = sys.argv
    try:
        sys.argv = ["train.py", "--data-dir", "."]
        upstream = vars(cast(Namespace, course.parse_args()))
    finally:
        sys.argv = arguments

    return {
        "model": asdict(course.MiniPLEConfig()),
        "training": {
            field.name: upstream[field.name]
            for field in fields(Training)
            if field.name in upstream
        },
        "upstream_trainer": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in upstream.items()
        },
    }
