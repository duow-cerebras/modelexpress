# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ROCm implementation of the accelerator backend boundary.

PyTorch's ROCm build exposes HIP devices through the ``cuda`` device type and
the ``torch.cuda`` API, so device control delegates to ``torch.cuda``. The
CUDA-specific fast paths (memory pool registration, the VMM arena and
GPUDirect Storage) use the CUDA driver or cuFile and are disabled.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .. import p2p_pb2
from .base import NIXL_ACCELERATOR_MEM_TYPE


@dataclass(frozen=True)
class RocmAcceleratorBackend:
    """ROCm implementation of the accelerator backend boundary."""

    @property
    def name(self) -> str:
        return "rocm"

    @property
    def torch_device_type(self) -> str:
        return "cuda"

    @property
    def nixl_mem_type(self) -> str:
        return NIXL_ACCELERATOR_MEM_TYPE

    def set_device(self, device_id: int) -> None:
        torch.cuda.set_device(device_id)

    def current_device(self) -> int:
        return int(torch.cuda.current_device())

    def synchronize(self, device_id: int | None = None) -> None:
        if device_id is None:
            torch.cuda.synchronize()
        else:
            torch.cuda.synchronize(device_id)

    def empty_cache(self) -> None:
        torch.cuda.empty_cache()

    def torch_device(self, device_id: int) -> torch.device:
        return torch.device(self.torch_device_type, device_id)

    def is_accel_tensor(self, tensor: torch.Tensor) -> bool:
        return tensor.device.type == self.torch_device_type

    def tensor_mem_type(self, tensor: torch.Tensor) -> int:
        if self.is_accel_tensor(tensor):
            return p2p_pb2.TENSOR_MEMORY_TYPE_VRAM
        if tensor.device.type == "cpu":
            return p2p_pb2.TENSOR_MEMORY_TYPE_DRAM
        raise ValueError(f"Cannot register a tensor on {tensor.device} for transfer")

    def supports_rdma_p2p(self) -> bool:
        return True

    def supports_pool_reg(self) -> bool:
        return False

    def supports_vmm(self) -> bool:
        return False

    def supports_gds(self) -> bool:
        return False

    def requires_classic_alloc_pool(self) -> bool:
        # The classic pool works around a CUDA-specific interaction between
        # expandable-segment allocations and nvidia_peermem pinning. ROCm
        # registers device memory through amdgpu, and no equivalent hazard is
        # known or has been observed. Not a proof of absence -
        # modelexpress_rl/refit/reshard/cuda_pool.py has the failure signature.
        return False
