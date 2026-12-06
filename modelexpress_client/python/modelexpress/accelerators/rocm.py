# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ROCm implementation of the accelerator backend boundary.

PyTorch's ROCm build exposes HIP devices through the ``cuda`` device type and
the ``torch.cuda`` API, so device control looks like CUDA. The runtime
underneath is HIP: allocation lookup for pool registration goes through
``hipMemGetAddressRange``, and the paths built on the CUDA driver (the VMM
arena and GPUDirect Storage) are not available.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import functools
import logging
import os
from dataclasses import dataclass

import torch

from .. import p2p_pb2
from .base import NIXL_ACCELERATOR_MEM_TYPE

logger = logging.getLogger("modelexpress.accelerators.rocm")

_HIP_LIBRARY = "libamdhip64.so"
_HIP_SUCCESS = 0


def _mapped_hip_libraries(maps_path: str = "/proc/self/maps") -> list[str]:
    """Paths of HIP runtimes already mapped into this process, in map order.

    PyTorch loads the HIP runtime it was built against, from its own wheel or
    from a ROCm install. Resolving symbols from that copy keeps allocation
    queries on the runtime that made the allocations.
    """
    try:
        with open(maps_path) as maps:
            lines = maps.readlines()
    except OSError:
        return []
    paths: list[str] = []
    for line in lines:
        fields = line.split(maxsplit=5)
        if len(fields) < 6:
            continue
        path = fields[5].strip()
        if os.path.basename(path).startswith(_HIP_LIBRARY) and path not in paths:
            paths.append(path)
    return paths


def _hip_library_candidates() -> list[str]:
    """Where to load the HIP runtime from, most specific first."""
    candidates = _mapped_hip_libraries()
    found = ctypes.util.find_library("amdhip64")
    if found:
        candidates.append(found)
    rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")
    candidates.append(os.path.join(rocm_path, "lib", _HIP_LIBRARY))
    return list(dict.fromkeys(candidates))


@functools.lru_cache(maxsize=1)
def _hip_runtime() -> ctypes.CDLL | None:
    """The HIP runtime library with the symbols this backend calls, or None."""
    for name in _hip_library_candidates():
        try:
            library = ctypes.CDLL(name)
        except OSError:
            continue
        if not hasattr(library, "hipMemGetAddressRange"):
            continue
        library.hipMemGetAddressRange.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
        ]
        library.hipMemGetAddressRange.restype = ctypes.c_int
        if hasattr(library, "hipGetErrorName"):
            library.hipGetErrorName.argtypes = [ctypes.c_int]
            library.hipGetErrorName.restype = ctypes.c_char_p
        logger.debug("HIP runtime for allocation queries: %s", name)
        return library
    return None


def _hip_error_name(library: ctypes.CDLL, code: int) -> str:
    get_name = getattr(library, "hipGetErrorName", None)
    if get_name is None:
        return f"hipError {code}"
    name = get_name(code)
    return name.decode() if name else f"hipError {code}"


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
        return bool(tensor.is_cuda)

    def tensor_mem_type(self, tensor: torch.Tensor) -> int:
        if self.is_accel_tensor(tensor):
            return p2p_pb2.TENSOR_MEMORY_TYPE_VRAM
        if tensor.device.type == "cpu":
            return p2p_pb2.TENSOR_MEMORY_TYPE_DRAM
        raise ValueError(f"Cannot register a tensor on {tensor.device} for transfer")

    def allocation_range(self, addr: int) -> tuple[int, int]:
        library = _hip_runtime()
        if library is None:
            raise RuntimeError(
                "hipMemGetAddressRange is unavailable: no HIP runtime found"
            )
        base = ctypes.c_void_p()
        size = ctypes.c_size_t()
        code = library.hipMemGetAddressRange(
            ctypes.byref(base), ctypes.byref(size), ctypes.c_void_p(addr)
        )
        if code != _HIP_SUCCESS:
            raise RuntimeError(
                f"hipMemGetAddressRange failed ({_hip_error_name(library, code)}) "
                f"at 0x{addr:x}"
            )
        return int(base.value or 0), int(size.value)

    def supports_rdma_p2p(self) -> bool:
        return True

    def supports_pool_reg(self) -> bool:
        return _hip_runtime() is not None

    def supports_vmm(self) -> bool:
        return False

    def supports_gds(self) -> bool:
        return False

    def requires_classic_alloc_pool(self) -> bool:
        # The classic pool works around expandable-segment allocations that
        # nvidia_peermem cannot pin (see modelexpress_rl/refit/reshard/cuda_pool.py).
        # ROCm registers device memory through amdgpu, and no equivalent hazard
        # is known; this is not a proof of absence.
        return False
