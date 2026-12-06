# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NIXL Python package compatibility."""

from __future__ import annotations

import importlib
import re
from types import ModuleType

# NIXL names a ROCm build nixl_rocm<X>_<Y> after the ROCm release; PyTorch
# carries that release in its local version, as in 2.13.0+rocm10.0.0.
_ROCM_RELEASE = re.compile(r"\+rocm(\d+)\.(\d+)")


def _nixl_packages() -> tuple[str, ...]:
    """NIXL packages to try, in order, for the installed PyTorch build."""
    import torch

    cuda = torch.version.cuda
    if cuda:
        return (f"nixl_cu{cuda.split('.', 1)[0]}", "nixl")
    if getattr(torch.version, "hip", None):
        release = _ROCM_RELEASE.search(torch.__version__)
        matching = (f"nixl_rocm{release[1]}_{release[2]}",) if release else ()
        # The nixl meta package selects a backend for the installed ROCm;
        # nixl_rocm is the name NIXL used before it carried the release.
        return (*matching, "nixl", "nixl_rocm")
    return ("nixl", "nixl_cu13", "nixl_cu12")


def load_nixl_api() -> ModuleType | None:
    """Prefer the NIXL wheel matching PyTorch's GPU build.

    Several NIXL wheels can be installed side by side, and importing one
    built for another CUDA major or for another vendor can load incompatible
    UCX libraries before NIXL initializes. A CUDA build tries
    ``nixl_cu<major>``, then the ``nixl`` meta package. A ROCm build tries
    ``nixl_rocm<X>_<Y>`` for PyTorch's ROCm release, then the ``nixl`` meta
    package, then the legacy unversioned ``nixl_rocm``, and never a CUDA
    wheel.
    """
    for package in _nixl_packages():
        module_name = f"{package}._api"
        try:
            return importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name not in {package, module_name}:
                raise
            continue
    return None
