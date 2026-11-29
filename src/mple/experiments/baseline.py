"""
Match completed controls against the inputs of a proposed experiment.
"""

import ast
import json
import logging
import sys
from pathlib import Path
from typing import Any, BinaryIO

import torch

from ..configuration import DATA, relative_path, settings_path
from ..hardware import Hardware, accelerator_name, describe_environment, detect
from ..runner import launch
from ..worker import digest

logger = logging.getLogger(__name__)
"""Report the provenance of each matched control."""


def source_hashes(
    source: Path,
) -> dict[str, str]:
    """
    Fingerprint the modules and package resources copied by the runner.

    Args:
        source: Checkout or archived source snapshot.

    Returns:
        Relative filenames and content digests.
    """
    files = list(source.glob("*.py"))

    for package in source.iterdir():
        if (package / "__init__.py").is_file():
            files.extend(
                path
                for path in package.rglob("*")
                if path.is_file() and "__pycache__" not in path.parts
            )

    return {path.relative_to(source).as_posix(): digest(path) for path in files}


def training_recipe(
    package: Path,
) -> tuple[str, ...]:
    """
    Identify executable training and batch geometry independently of log formatting.

    Args:
        package: Installed manager or manager snapshot saved with a control.

    Returns:
        Syntax trees governing training, target counts and device measurements.
    """
    worker = ast.parse((package / "worker.py").read_text(encoding="utf-8"))

    worker.body = [
        node
        for node in worker.body
        if not (isinstance(node, ast.FunctionDef) and node.name == "record")
    ]

    configuration = ast.parse(
        (package / "configuration.py").read_text(encoding="utf-8"),
    )

    training = next(
        node
        for node in configuration.body
        if isinstance(node, ast.ClassDef) and node.name == "Training"
    )

    geometry = next(
        node
        for node in training.body
        if isinstance(node, ast.FunctionDef) and node.name == "batch_tokens"
    )

    helpers = (
        ast.parse((package / filename).read_text(encoding="utf-8"))
        for filename in ("course.py", "hardware.py")
    )

    return (
        ast.dump(worker),
        ast.dump(ast.Module(body=geometry.body[1:], type_ignores=[])),
        *(ast.dump(module) for module in helpers),
    )


def lock_controls(
    stream: BinaryIO,
) -> None:
    """
    Claim the workspace control store until its file descriptor closes.

    Args:
        stream: Open workspace lock file.

    Raises:
        ValueError: Another process is selecting or training a control.
    """
    try:
        if sys.platform == "win32":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, PermissionError) as error:
        raise ValueError(
            "Another process is measuring a workspace baseline."
        ) from error


def compatible(
    directory: Path,
    settings: dict[str, Any],
    sources: dict[str, str],
    metadata: str,
    recipe: tuple[str, ...],
) -> bool:
    """
    Verify a completed control and its checkpoint against the proposed inputs.

    Args:
        directory: Previously measured training arm.
        settings: Expected resolved configuration and corpus hashes.
        sources: Expected checkout file hashes.
        metadata: Expected digest of the corpus metadata.
        recipe: Executable training recipe for this installation.

    Returns:
        Whether the control can be reused.
    """
    status = directory / "status.json"
    assessment = directory / "assessment.json"

    if not status.is_file() or json.loads(status.read_bytes())["state"] != "completed":
        return False

    if (
        assessment.is_file()
        and not json.loads(assessment.read_bytes())["usable_as_control"]
    ):
        return False

    config = json.loads((directory / "config.json").read_bytes())

    if any(config.get(key) != value for key, value in settings.items()):
        return False

    if digest(directory / "data-metadata.json") != metadata:
        return False

    if (
        source_hashes(directory / "source") != sources
        or training_recipe(directory / "mple") != recipe
    ):
        return False

    result = json.loads((directory / "result.json").read_bytes())
    checkpoint = directory / "model.pt"

    return (
        result["training_tokens"] == settings["training"]["tokens"]
        and checkpoint.is_file()
        and digest(checkpoint) == result["checkpoint_sha256"]
    )


def find_or_measure(
    plan: dict[str, Any],
    experiment: Path,
    *,
    selected: Path | None,
) -> Path:
    """
    Reuse a compatible control or measure it once in the workspace baseline store.

    Args:
        plan: Resolved baseline settings for the requested comparison.
        experiment: Saved experiment plan to archive with a new baseline.
        selected: Existing baseline directory supplied by the operator.

    Returns:
        Directory containing the original completed control and checkpoint.

    Raises:
        ValueError: Hardware differs, the baseline mismatches or the store is busy.
    """
    profile = Hardware(plan["hardware"])
    name = accelerator_name()

    if detect(name) != profile:
        raise ValueError(f"Selected {profile} but detected {name}.")

    environment = describe_environment(profile, torch.device(profile.backend))

    data = Path(plan["data"])
    metadata = data / "metadata.json"

    files = json.loads(metadata.read_bytes())["files"]
    hashes = {name: digest(data / name) for name in (*files, "tokenizer.json")}

    settings = {
        "arm": "baseline",
        "hardware": profile.value,
        "model": plan["model"],
        "training": plan["training"],
        "environment": environment,
        "data_sha256": hashes,
    }

    sources = source_hashes(Path(plan["source"]))
    recipe = training_recipe(Path(__file__).resolve().parents[1])

    metadata_hash = digest(metadata)

    if selected is not None:
        directory = selected.expanduser()
        display_path = relative_path(directory)

        if not compatible(directory, settings, sources, metadata_hash, recipe):
            raise ValueError(
                f"Baseline at {display_path} does not match this experiment.",
            )

        logger.info("Using baseline %s.", display_path)

        return directory

    root = settings_path().parent
    store = root / "baselines"

    store.mkdir(exist_ok=True)

    with (store / ".lock").open("a+b") as stream:
        lock_controls(stream)

        legacy = root / DATA

        candidates = [
            *sorted(store.glob("*/status.json"), reverse=True),
            *legacy.glob("baselines/*/status.json"),
            *legacy.glob("*/*/baseline/status.json"),
            *legacy.glob("history/*/status.json"),
            *legacy.glob("history/verified/*/status.json"),
        ]

        for status in candidates:
            if compatible(status.parent, settings, sources, metadata_hash, recipe):
                logger.info("Using baseline %s.", relative_path(status.parent))
                return status.parent

        logger.info("Measuring a baseline.")

        return launch(plan, store, experiment, timestamped=True)
