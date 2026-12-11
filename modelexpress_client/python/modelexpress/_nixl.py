# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NIXL Python package compatibility."""

from __future__ import annotations

import functools
import importlib
import logging
import pkgutil
import re
from types import ModuleType

logger = logging.getLogger("modelexpress.nixl")

# NIXL names a ROCm build nixl_rocm<X>_<Y> after the ROCm release; PyTorch
# carries that release in its local version, as in 2.13.0+rocm10.0.0.
_ROCM_RELEASE = re.compile(r"\+rocm(\d+)\.(\d+)")
_ROCM_PACKAGE = re.compile(r"nixl_rocm(\d+)_(\d+)")
# The name NIXL used for its ROCm build before the name carried the release.
_LEGACY_ROCM_PACKAGE = "nixl_rocm"


def _installed_rocm_packages() -> tuple[str, ...]:
    """Installed ``nixl_rocm<X>_<Y>`` packages, newest ROCm release first."""
    releases: dict[str, tuple[int, int]] = {}
    for module in pkgutil.iter_modules():
        match = _ROCM_PACKAGE.fullmatch(module.name)
        if match:
            releases[module.name] = (int(match[1]), int(match[2]))
    return tuple(sorted(releases, key=releases.__getitem__, reverse=True))


@functools.lru_cache(maxsize=None)
def _warn_other_rocm_releases(package: str, others: tuple[str, ...]) -> None:
    """Warn once; two modules call ``load_nixl_api`` at import."""
    logger.warning(
        "NIXL package %s for PyTorch's ROCm release is not installed; not "
        "trying the NIXL packages for other ROCm releases (%s)",
        package,
        ", ".join(others),
    )


def _rocm_nixl_packages(torch_version: str) -> tuple[str, ...]:
    installed = _installed_rocm_packages()
    release = _ROCM_RELEASE.search(torch_version)
    if release is None:
        return (*installed, _LEGACY_ROCM_PACKAGE)
    package = f"nixl_rocm{release[1]}_{release[2]}"
    if installed and package not in installed:
        _warn_other_rocm_releases(package, installed)
    return (package, _LEGACY_ROCM_PACKAGE)


def _nixl_packages() -> tuple[str, ...]:
    """NIXL packages to try, in order, for the installed PyTorch build."""
    import torch

    cuda = torch.version.cuda
    if cuda:
        return (f"nixl_cu{cuda.split('.', 1)[0]}", "nixl")
    if getattr(torch.version, "hip", None):
        return _rocm_nixl_packages(torch.__version__)
    return ("nixl", "nixl_cu13", "nixl_cu12")


def load_nixl_api() -> ModuleType | None:
    """Prefer the NIXL wheel matching PyTorch's GPU build.

    Several NIXL wheels can be installed side by side, and importing one
    built for another CUDA major or for another vendor can load incompatible
    UCX libraries before NIXL initializes. A CUDA build tries
    ``nixl_cu<major>``, then the ``nixl`` meta package.

    A ROCm build tries ``nixl_rocm<X>_<Y>`` for PyTorch's ROCm release, then
    the legacy unversioned ``nixl_rocm``; a package built for another ROCm
    release is not a substitute. When PyTorch's version carries no ROCm
    release, it tries every installed ``nixl_rocm<X>_<Y>``, newest first,
    then ``nixl_rocm``. A ROCm build never imports the ``nixl`` meta package,
    which can select a CUDA wheel, or fail, when cuda-python is loaded
    (PyTorch's ROCm build loads it when installed) or a CUDA wheel is
    installed.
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
