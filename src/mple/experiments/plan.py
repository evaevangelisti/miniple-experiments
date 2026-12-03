"""
Write an editable experiment plan from the selected checkout and scale.
"""

import json
from pathlib import Path
from typing import Any

from ..configuration import EXPERIMENT, MATCHED, PRESETS, Arm, Scale, read_toml
from ..course import defaults, load_course

FROZEN = frozenset({"architecture_version", "vocab_size", "max_seq_len"})
"""Model fields fixed by the course checkpoint and validation contracts."""


def create_experiment(
    directory: Path,
    scale: Scale,
    source: Path,
) -> Path:
    """
    Create a documented plan with a reversible global RoPE experiment.

    Args:
        directory: Destination directory for the experiment.
        scale: Shared baseline dimensions and schedule.
        source: Configured MiniPLE checkout.

    Returns:
        Path to the new experiment file.

    Raises:
        FileExistsError: The experiment file already exists.
    """
    original = defaults(load_course(source))
    presets = read_toml(PRESETS)

    shared = {
        "model": original["model"] | presets["model"] | presets[scale]["model"],
        "training": original["training"] | presets[scale]["training"],
    }

    lines = [
        "# Remove the leading # from a setting to override its displayed default.",
        "",
        "# [model] and [training] apply to all arms, including the baseline.",
        "# [feature] overrides the control. [ablation] inherits the feature.",
        "",
        "# Set source under either variant to select a modified MiniPLE checkout.",
        "",
        f"# Default values shown for the {scale.value} scale.",
    ]

    for arm in ("", "feature", "ablation"):
        if arm:
            lines.extend(
                [
                    "",
                    f"[{arm}]",
                    "# Variant checkout path, relative to this file or absolute.",
                    f"# source = {json.dumps(str(source), ensure_ascii=False)}",
                ],
            )

        for section, settings in shared.items():
            prefix = f"{arm}." if arm else ""
            lines.extend(["", f"[{prefix}{section}]"])

            for key, value in settings.items():
                if arm and (key in MATCHED or key in FROZEN):
                    continue

                description = presets["description"][section].get(
                    key,
                    f"Checkout option {key}.",
                )

                upstream = original[section].get(key)

                if not arm and upstream is not None and upstream != value:
                    description += f" MiniPLE default: {json.dumps(upstream)}."

                if key in FROZEN:
                    description += " Fixed by the course protocol."

                lines.extend(
                    ["", f"# {description}", f"# {key} = {json.dumps(value)}"],
                )

    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / EXPERIMENT

    with destination.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")

    return destination


def resolve(
    machine: dict[str, Any],
    experiment: dict[str, Any],
    directory: Path,
    *,
    scale: Scale | None = None,
) -> list[dict[str, Any]]:
    """
    Apply the shared preset, feature overrides and ablation overrides in order.

    Args:
        machine: Configured hardware, checkout and corpus.
        experiment: Parsed experiment document.
        directory: Base directory for relative variant checkout paths.
        scale: CLI scale to apply before defaults or settings from earlier plans.

    Returns:
        Independent plans for the baseline, feature and ablation.

    Raises:
        ValueError: A section, scale or arm override is invalid.
    """
    if unknown := experiment.keys() - {
        "scale",  # Earlier plans stored the training scale.
        "attempts",  # Earlier plans included an explicit attempt count.
        "model",
        "training",
        "feature",
        "ablation",
    }:
        raise ValueError(f"Unknown experiment sections: {sorted(unknown)}.")

    scale = scale or Scale(experiment.get("scale", Scale.PILOT))
    presets = read_toml(PRESETS)

    original = defaults(load_course(Path(machine["source"])))

    model = (
        original["model"]
        | presets["model"]
        | presets[scale]["model"]
        | experiment.get("model", {})
    )

    training = (
        original["training"]
        | presets[scale]["training"]
        | experiment.get("training", {})
    )

    source = Path(machine["source"])
    plans: list[dict[str, Any]] = []

    for arm in Arm:
        changes = experiment.get(arm, {})

        if unknown := changes.keys() - {"model", "training", "source"}:
            raise ValueError(f"Unknown {arm} options: {sorted(unknown)}.")

        if fixed := changes.get("training", {}).keys() & MATCHED:
            raise ValueError(
                f"Set shared training options under [training]: {sorted(fixed)}.",
            )

        model = model | changes.get("model", {})
        training = training | changes.get("training", {})

        if "source" in changes:
            source = (directory / changes["source"]).resolve()

        plans.append(
            {
                **machine,
                "source": str(source),
                "scale": scale.value,
                "arm": arm.value,
                "model": model,
                "training": training,
            },
        )

    return plans
