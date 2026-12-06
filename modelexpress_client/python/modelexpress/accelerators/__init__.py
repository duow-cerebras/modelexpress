# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Accelerator backend abstraction for device-specific operations."""

from __future__ import annotations

import torch

from .base import NIXL_ACCELERATOR_MEM_TYPE, AcceleratorBackend
from .cuda import CudaAcceleratorBackend
from .rocm import RocmAcceleratorBackend
from .xpu import XpuAcceleratorBackend

__all__ = [
    "NIXL_ACCELERATOR_MEM_TYPE",
    "AcceleratorBackend",
    "CudaAcceleratorBackend",
    "RocmAcceleratorBackend",
    "XpuAcceleratorBackend",
    "accelerator_backend_for",
    "default_accelerator_backend",
]


def _is_torch_rocm_build() -> bool:
    """Whether PyTorch was built for ROCm, where HIP devices use the ``cuda`` type."""
    return bool(getattr(torch.version, "hip", None))


def _is_torch_xpu_available() -> bool:
    xpu = getattr(torch, "xpu", None)
    is_available = getattr(xpu, "is_available", None)
    if is_available is None:
        return False
    try:
        return bool(is_available())
    except Exception:
        return False


def _supported_device_types() -> str:
    supported = ["cuda"]
    if _is_torch_xpu_available():
        supported.append("xpu")
    return ", ".join(supported)


def accelerator_backend_for(device: torch.device | str) -> AcceleratorBackend:
    """Return the backend implementation for ``device``.

    The ``cuda`` device type is always selectable: it maps to ROCm on a ROCm
    build of PyTorch and to CUDA otherwise. XPU is selectable when torch
    exposes an available ``torch.xpu`` runtime.
    """
    torch_device = torch.device(device)
    if torch_device.type == "cuda":
        if _is_torch_rocm_build():
            return RocmAcceleratorBackend()
        return CudaAcceleratorBackend()
    if torch_device.type == "xpu":
        if _is_torch_xpu_available():
            return XpuAcceleratorBackend()
        raise ValueError(
            "Unsupported accelerator backend for torch device "
            f"{torch_device!s}: torch.xpu is not available; "
            f"supported device types: {_supported_device_types()}"
        )
    raise ValueError(
        "Unsupported accelerator backend for torch device "
        f"{torch_device!s}; supported device types: {_supported_device_types()}"
    )


def default_accelerator_backend() -> AcceleratorBackend:
    """Return the backend for torch's ``cuda`` device type: ROCm on a ROCm
    build of PyTorch, CUDA otherwise. For callers that are not given a device."""
    return accelerator_backend_for("cuda")
