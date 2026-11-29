"""
Identify supported accelerators and measure device memory.
"""

import os
import platform
import subprocess
from enum import StrEnum
from importlib.metadata import version

import numpy as np
import torch
from torch.version import cuda as cuda_version


class Hardware(StrEnum):
    """
    Identify an accelerator supported by the portable course configuration.
    """

    RTX_2060_SUPER = "rtx-2060-super"
    """NVIDIA desktop profile with eight GiB of VRAM."""

    GTX_1660_TI = "gtx-1660-ti"
    """NVIDIA Turing profile with six GiB of VRAM."""

    M1_AIR = "m1-air"
    """Apple M1 Air profile using Metal."""

    M4 = "m4-10-core"
    """Ten-core Apple M4 profile using Metal."""

    @property
    def backend(
        self,
    ) -> str:
        """
        Select the PyTorch backend for this hardware profile.

        Returns:
            Backend name accepted by PyTorch.
        """
        return "mps" if self in (Hardware.M1_AIR, Hardware.M4) else "cuda"


def accelerator_name() -> str:
    """
    Read the accelerator name exposed by CUDA or macOS.

    Returns:
        Device name used for profile detection, or unavailable.
    """
    if torch.cuda.is_available():
        return torch.cuda.get_device_name()
    if platform.system() == "Darwin":
        return subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            text=True,
        ).strip()

    return "unavailable"


def detect(
    name: str,
) -> Hardware | None:
    """
    Match an accelerator name to its hardware profile.

    Args:
        name: Device name reported by the host.

    Returns:
        Matching profile, or None for an unknown accelerator.
    """
    fragments = {
        "RTX 2060 SUPER": Hardware.RTX_2060_SUPER,
        "GTX 1660 TI": Hardware.GTX_1660_TI,
        "APPLE M1": Hardware.M1_AIR,
        "APPLE M4": Hardware.M4,
    }

    return next(
        (profile for text, profile in fragments.items() if name.upper().endswith(text)),
        None,
    )


def synchronize(
    device: torch.device,
) -> None:
    """
    Wait for queued operations on the selected accelerator.

    Args:
        device: CUDA or Metal device to synchronize.
    """
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    else:
        torch.mps.synchronize()


class Memory:
    """
    Track peak accelerator allocation during training and evaluation.

    Attributes:
        device: Accelerator being measured.
        sampled_driver_bytes: Highest observed Metal driver allocation.
    """

    def __init__(
        self,
        device: torch.device,
    ) -> None:
        """
        Start measuring accelerator memory for one arm.

        Args:
            device: Accelerator used for this measurement.
        """
        self.device = device
        self.sampled_driver_bytes = 0

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

    def sample(
        self,
    ) -> None:
        """
        Sample the current Metal driver allocation.
        """
        if self.device.type == "mps":
            self.sampled_driver_bytes = max(
                self.sampled_driver_bytes,
                torch.mps.driver_allocated_memory(),
            )

    def report(
        self,
    ) -> dict[str, int]:
        """
        Read the memory counters available on the selected backend.

        Returns:
            Backend-specific memory measurements in bytes.
        """
        if self.device.type == "cuda":
            return {
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device),
            }

        return {"maximum_sampled_mps_driver_bytes": self.sampled_driver_bytes}


def describe_environment(
    profile: Hardware,
    device: torch.device,
) -> dict[str, object]:
    """
    Collect hardware and software metadata for a training arm.

    Args:
        profile: Configured hardware profile.
        device: Active PyTorch device.

    Returns:
        Platform, runtime, memory and driver metadata.
    """
    environment: dict[str, object] = {
        "hardware": accelerator_name(),
        "profile": profile.value,
        "backend": device.type,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": cuda_version,
        "numpy": np.__version__,
        "typer": version("typer"),
        "cpu_threads": torch.get_num_threads(),
        "logical_cpus": os.cpu_count(),
        "machine": platform.machine(),
    }

    if platform.system() in {"Darwin", "Linux"}:
        environment["host_ram_bytes"] = os.sysconf("SC_PHYS_PAGES") * os.sysconf(
            "SC_PAGE_SIZE",
        )

    if device.type == "cuda":
        environment["nvidia_smi"] = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()

    return environment
