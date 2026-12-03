"""
Resolve experiment settings and enforce equal training budgets across the three arms.
"""

import json
import tomllib
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

SETTINGS = Path(".mple.toml")
"""Name of the machine settings file in the workspace."""

PRESETS = Path(__file__).with_name("presets.toml")
"""Packaged scale definitions and descriptions of experiment options."""

DATA = Path("data")
"""Location of the prepared course corpus and earlier experiment outputs."""

BASELINES = Path("baselines")
"""Default directory for compatible baseline artifacts."""

EXPERIMENT = "experiment.toml"
"""Name of the editable plan in an experiment directory."""

MATCHED = frozenset(
    {"tokens", "seed", "batch_size", "sequence_length", "eval_every_tokens"},
)
"""Training fields shared by every arm of an experiment."""


class Scale(StrEnum):
    """
    Select the parameter and token budgets used for a comparison.
    """

    PILOT = "pilot"
    """Use the short screening budget."""

    LARGE = "large"
    """Use the budget calibrated for the M1 Air."""

    @property
    def attempts(self) -> int:
        """
        Get the number of matched seeds for this budget.

        Returns:
            Number of comparisons to run.
        """
        return 3 if self == Scale.PILOT else 1


class Arm(StrEnum):
    """
    Identify the three stages in execution order.
    """

    BASELINE = "baseline"
    """Train the shared control."""

    FEATURE = "feature"
    """Train the proposed modification."""

    ABLATION = "ablation"
    """Train the feature with its proposed mechanism removed."""


def settings_path() -> Path:
    """
    Locate the enclosing workspace settings.

    Returns:
        Existing settings path or the destination for a new configuration.
    """
    current = Path.cwd()

    for directory in (current, *current.parents):
        path = directory / SETTINGS
        if path.is_file():
            return path

    return current / SETTINGS


def relative_path(
    path: Path,
) -> Path:
    """
    Present a filesystem path from the current working directory.

    Args:
        path: File or directory to display.

    Returns:
        Relative path or an absolute path on a different drive.
    """
    current = Path.cwd()
    absolute = path.resolve()

    if absolute.anchor != current.anchor:
        return absolute

    return absolute.relative_to(current, walk_up=True)


def read_toml(
    path: Path,
) -> dict[str, Any]:
    """
    Read a configuration document.

    Args:
        path: TOML file to read.

    Returns:
        Parsed tables and scalar settings.
    """
    with path.open("rb") as stream:
        return tomllib.load(stream)


def write_json(
    path: Path,
    value: object,
) -> None:
    """
    Save a JSON artifact with finite numeric values.

    Args:
        path: Destination file.
        value: Serializable run evidence.
    """
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


@dataclass(frozen=True)
class Training:
    """
    Describe the data budget and optimizer for one arm.

    Attributes:
        tokens: Total number of next-token targets.
        sequence_length: Training positions per sequence.
        batch_size: Sequences per optimizer update.
        eval_every_tokens: Target interval between frozen evaluations.
        seed: Random initialization and data seed.
        lr: Peak AdamW learning rate.
        muon_lr: Peak Muon learning rate.
        muon_momentum: Muon momentum coefficient.
        muon_ns_steps: Newton-Schulz iterations per update.
        weight_decay: Muon weight decay.
        beta1: AdamW first-moment coefficient.
        beta2: AdamW second-moment coefficient.
        grad_clip: Maximum gradient norm.
    """

    tokens: int
    sequence_length: int
    batch_size: int
    eval_every_tokens: int
    seed: int
    lr: float
    muon_lr: float
    muon_momentum: float
    muon_ns_steps: int
    weight_decay: float
    beta1: float
    beta2: float
    grad_clip: float

    @property
    def batch_tokens(
        self,
    ) -> int:
        """
        Count targets consumed by one optimizer update.

        Returns:
            Number of non-padding positions in a complete batch.
        """
        return self.sequence_length * self.batch_size

    def check_budget(
        self,
    ) -> None:
        """
        Check the update boundaries required by the course mixture.

        Raises:
            ValueError: The budget, context or evaluation grid is incompatible.
        """
        if (
            min(
                self.tokens,
                self.batch_size,
                self.sequence_length,
                self.eval_every_tokens,
            )
            < 1
        ):
            raise ValueError("Budgets and batch dimensions must be positive.")

        if self.tokens % (32 * self.batch_tokens):
            raise ValueError("The token budget must cover a multiple of 32 updates.")

        if self.eval_every_tokens % self.batch_tokens:
            raise ValueError("Evaluation must fall on complete updates.")

        if self.sequence_length > 2048:
            raise ValueError("Training context exceeds 2,048 positions.")
