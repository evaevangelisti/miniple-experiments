"""
Execute a scaled scratch run from its immutable source snapshot.
"""

import hashlib
import json
import logging
import math
import random
import shutil
from collections.abc import Sized
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from types import ModuleType, SimpleNamespace
from typing import Protocol, cast

import numpy as np
import torch
import torch.nn.functional as functional
from torch import default_generator, nn

from .configuration import Training, write_json
from .course import defaults, load_course
from .hardware import (
    Hardware,
    Memory,
    accelerator_name,
    describe_environment,
    detect,
    synchronize,
)

logger = logging.getLogger("mple.worker")
"""Report optimizer progress and frozen evaluation results."""

VALIDATION_LENGTH = 2048
"""Number of positions in one frozen evaluation sequence."""

VALIDATION_ROWS = 128
"""Number of sequences in the course evaluation."""


class BatchStream(Protocol):
    """
    Supply batches of tokens and their next-token targets.
    """

    def next_batch(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Read one aligned batch from the current cursor.

        Returns:
            Input tokens and their next-token targets.
        """
        ...


class PackedStream(BatchStream, Protocol):
    """
    Expose the cursor and length of a packed token stream.

    Attributes:
        tokens: Sized backing storage for the packed tokens.
    """

    tokens: Sized

    def reset(
        self,
        pos: int = 0,
    ) -> None:
        """
        Move the cursor to a token position.

        Args:
            pos: Zero-based token offset.
        """
        ...


class Mixture(BatchStream, Protocol):
    """
    Select the source pattern for a mixed training stream.

    Attributes:
        cooldown_pattern: Source order used during the cooldown phase.
    """

    cooldown_pattern: tuple[str, ...]

    def set_pattern(
        self,
        pattern: tuple[str, ...],
    ) -> None:
        """
        Select the source order for subsequent batches.

        Args:
            pattern: Ordered stream names for one mixture cycle.
        """
        ...


def next_batch(
    stream: BatchStream,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Transfer one packed batch before releasing its host buffer.

    Args:
        stream: Packed corpus or mixture cursor.
        device: Destination accelerator.

    Returns:
        Input tokens and aligned targets on the selected device.
    """
    inputs, targets = stream.next_batch()

    return inputs.to(device), targets.to(device)


def digest(
    path: Path,
) -> str:
    """
    Hash an artifact for comparison across machines.

    Args:
        path: File to fingerprint.

    Returns:
        Hexadecimal SHA256 digest.
    """
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def record(
    *,
    event: str,
    tokens: int,
    seconds: float,
    **metrics: float,
) -> None:
    """
    Append the numeric observation and log its progress for the operator.

    Args:
        event: Training or frozen validation event.
        tokens: Number of training targets consumed so far.
        seconds: Wall time since the worker started.
        **metrics: Named loss or cross-entropy measurements.
    """
    observation = {"event": event, "tokens": tokens, "seconds": seconds, **metrics}
    with Path("metrics.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(observation, allow_nan=False) + "\n")

    logger.info(
        "%s at %d tokens in %.1f s (%s).",
        event.capitalize(),
        tokens,
        seconds,
        ", ".join(f"{key}={value:.5f}" for key, value in metrics.items()),
    )


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: PackedStream,
    memory: Memory,
) -> float:
    """
    Score ordinary next-token logits on the frozen course holdout.

    Args:
        model: Model exposing full-vocabulary next-token logits.
        loader: Cursor over the frozen validation stream.
        memory: Allocation tracker for the active device.

    Returns:
        Mean cross-entropy in nats over every frozen target.
    """
    model.eval()
    loader.reset(0)

    losses: list[float] = []

    for _ in range(VALIDATION_ROWS):
        inputs, targets = next_batch(loader, memory.device)
        logits = model(inputs, return_logits=True)["logits"]

        loss = functional.cross_entropy(logits.flatten(0, 1).float(), targets.flatten())
        losses.append(loss.item())

        memory.sample()
        del logits

    model.train()

    return math.fsum(losses) / VALIDATION_ROWS


def make_loaders(
    course: ModuleType,
    data: Path,
    training: Training,
) -> tuple[PackedStream, Mixture, PackedStream]:
    """
    Open the packed streams needed for the full training budget.

    Args:
        course: Imported course data-loader implementation.
        data: Directory containing the prepared streams.
        training: Shared batch geometry and target budget.

    Returns:
        Initial, mixture and validation cursors.

    Raises:
        ValueError: A stream is too short to complete its assigned budget.
    """

    def loader(
        filename: str,
        size: int,
        length: int,
    ) -> PackedStream:
        """
        Open a host-side cursor over one packed course stream.

        Args:
            filename: Packed stream file within the corpus.
            size: Sequences per batch.
            length: Positions per sequence.

        Returns:
            Cursor over the selected file.
        """
        return cast(
            PackedStream,
            course.MemmapTokenLoader(
                data / filename,
                size,
                length,
                torch.device("cpu"),
                training.seed,
            ),
        )

    half = training.tokens // 2
    quarter = training.tokens // 4

    requirements = {
        "stage1_l2.bin": half,
        "decay_l2.bin": quarter * 5 // 4,
        "decay_l3_qa.bin": quarter * 3 // 8,
        "decay_l3_style.bin": quarter * 3 // 8,
    }

    sources: list[PackedStream] = []

    for name, targets in requirements.items():
        stream = loader(name, training.batch_size, training.sequence_length)

        if len(stream.tokens) < targets + 1:
            raise ValueError(f"{name} requires {targets + 1} tokens to avoid replay.")

        sources.append(stream)

    return (
        sources[0],
        course.DecayMixtureLoader(*sources[1:]),
        loader("val_l2.bin", 1, VALIDATION_LENGTH),
    )


def run() -> None:
    """
    Train one scratch model from the plan in the current directory.

    Raises:
        ValueError: The selected device, budget or model geometry is incompatible.
    """
    started = perf_counter()
    plan = json.loads(Path("plan.json").read_text())

    course = load_course(Path("source"))

    original = defaults(course)
    write_json(Path("upstream-defaults.json"), original)

    training = Training(**(original["training"] | plan["training"]))
    training.check_budget()

    profile = Hardware(plan["hardware"])
    name = accelerator_name()

    device = torch.device(profile.backend)

    if detect(name) != profile:
        raise ValueError(f"Selected {profile} but detected {name}.")

    synchronize(device)
    memory = Memory(device)

    data = Path(plan["data"])
    metadata = course.load_metadata(data)

    course.validate_prepared_data(data, metadata)
    shutil.copy2(data / "metadata.json", "data-metadata.json")

    hashes = {
        name: digest(data / name) for name in (*metadata["files"], "tokenizer.json")
    }

    initial, mixture, validation = make_loaders(course, data, training)

    random.seed(training.seed)
    np.random.seed(training.seed)

    default_generator.manual_seed(training.seed)

    if device.type == "cuda":
        torch.cuda.manual_seed_all(training.seed)
    else:
        torch.mps.manual_seed(training.seed)

    config = course.MiniPLEConfig(**plan["model"])

    if config.vocab_size != 32768 or config.max_seq_len != VALIDATION_LENGTH:
        raise ValueError(
            "All arms must retain the frozen vocabulary and evaluation context.",
        )

    model = course.MiniPLE(config).to(device)

    optimizer = course.make_optimizer(
        model,
        SimpleNamespace(**asdict(training), compile=False),
        device,
    )

    write_json(
        Path("config.json"),
        {
            **plan,
            "model": asdict(config),
            "training": asdict(training),
            "precision": "fp32",
            "training_objective": "model loss (baseline: full-vocabulary CE)",
            "schedule": {
                "warmup_steps": max(1, training.tokens // training.batch_tokens // 100),
                "mix_start_tokens": training.tokens // 2,
                "cooldown_start_tokens": training.tokens * 3 // 4,
            },
            "optimizer": type(optimizer).__name__,
            "environment": describe_environment(profile, device),
            "data_sha256": hashes,
            "source_sha256": {
                str(path): digest(path) for path in sorted(Path("source").rglob("*.py"))
            },
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "trainable_parameters": sum(
                parameter.numel()
                for parameter in model.parameters()
                if parameter.requires_grad
            ),
            "validation": {
                "rows": VALIDATION_ROWS,
                "length": VALIDATION_LENGTH,
                "batch_size": 1,
            },
        },
    )

    total_steps = training.tokens // training.batch_tokens
    cooldown = total_steps * 3 // 4

    training_seconds = 0.0
    interval_start = perf_counter()

    exposures = 0
    validation_curve: list[tuple[int, float]] = []

    for step in range(total_steps):
        if step == cooldown:
            mixture.set_pattern(mixture.cooldown_pattern)

        loader = initial if step < total_steps // 2 else mixture
        inputs, targets = next_batch(loader, memory.device)

        factor = course.wsd_lr(
            step,
            total_steps,
            cooldown,
            1.0,
            max(1, total_steps // 100),
        )

        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * factor

        optimizer.zero_grad(set_to_none=True)
        loss = model(inputs, targets)

        memory.sample()
        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(),
            training.grad_clip,
            error_if_nonfinite=True,
        )

        optimizer.step()

        memory.sample()

        exposures += targets.numel()

        if (step + 1) % 32 == 0 or step == 0:
            record(
                event="train",
                tokens=exposures,
                loss=loss.item(),
                seconds=perf_counter() - started,
            )

        if exposures % training.eval_every_tokens == 0 or exposures == training.tokens:
            synchronize(device)
            training_seconds += perf_counter() - interval_start

            ce = evaluate(model, validation, memory)
            validation_curve.append((exposures, ce))

            record(
                event="validation",
                tokens=exposures,
                ce=ce,
                seconds=perf_counter() - started,
            )

            interval_start = perf_counter()

    checkpoint = Path("model.pt")

    torch.save(
        {
            "model_config": asdict(config),
            "model": model.state_dict(),
            "tokens": exposures,
            "step": total_steps - 1,
            "schedule": {"tokens_per_step": training.batch_tokens},
        },
        checkpoint,
    )

    synchronize(device)

    result = {
        "track": "A",
        "scale": plan["scale"],
        "arm": plan["arm"],
        "final_ce": validation_curve[-1][1],
        "validation_curve": validation_curve,
        "training_tokens": exposures,
        "training_seconds": training_seconds,
        "training_tokens_per_second": exposures / training_seconds,
        "seconds_through_checkpoint": perf_counter() - started,
        "memory": memory.report(),
        "checkpoint_sha256": digest(checkpoint),
    }

    write_json(Path(".result.json"), result)

    logger.info(
        "Completed %s. CE %.5f over %d training targets.",
        plan["arm"],
        result["final_ce"],
        exposures,
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    run()
