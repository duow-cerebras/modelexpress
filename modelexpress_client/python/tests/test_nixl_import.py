# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib
from types import ModuleType

import pytest
import torch

from modelexpress._nixl import load_nixl_api


@pytest.mark.parametrize("cuda", ["12.9", "13.0"])
def test_load_nixl_api_prefers_matching_cuda_package(monkeypatch, cuda) -> None:
    monkeypatch.setattr(torch.version, "cuda", cuda)
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    expected = f"nixl_cu{cuda.split('.')[0]}._api"
    apis = {name: ModuleType(name) for name in ("nixl_cu12._api", "nixl_cu13._api")}
    attempted = []

    def import_module(name: str) -> ModuleType:
        attempted.append(name)
        if name in apis:
            return apis[name]
        raise ImportError(name)

    monkeypatch.setattr(importlib, "import_module", import_module)

    assert load_nixl_api() is apis[expected]
    assert attempted == [expected]


def test_load_nixl_api_does_not_try_other_cuda_major(monkeypatch) -> None:
    monkeypatch.setattr(torch.version, "cuda", "12.9")
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    attempted = []

    def import_module(name):
        attempted.append(name)
        raise ModuleNotFoundError(name, name=name)

    monkeypatch.setattr(importlib, "import_module", import_module)
    assert load_nixl_api() is None
    assert attempted == ["nixl_cu12._api", "nixl._api"]


def test_load_nixl_api_falls_back_to_meta_package(monkeypatch) -> None:
    api = ModuleType("nixl._api")

    def import_module(name: str) -> ModuleType:
        if name == "nixl._api":
            return api
        raise ModuleNotFoundError(f"No module named {name}", name=name)

    monkeypatch.setattr(importlib, "import_module", import_module)

    assert load_nixl_api() is api


def test_load_nixl_api_reraises_internal_import_error(monkeypatch) -> None:
    def import_module(name: str) -> ModuleType:
        raise ImportError(f"{name} has a broken native dependency")

    monkeypatch.setattr(importlib, "import_module", import_module)

    try:
        load_nixl_api()
    except ImportError as exc:
        assert "broken native dependency" in str(exc)
    else:
        raise AssertionError("internal ImportError was swallowed")


def test_load_nixl_api_reraises_missing_dependency(monkeypatch) -> None:
    def import_module(name: str) -> ModuleType:
        raise ModuleNotFoundError("No module named libfoo", name="libfoo")

    monkeypatch.setattr(importlib, "import_module", import_module)

    try:
        load_nixl_api()
    except ModuleNotFoundError as exc:
        assert exc.name == "libfoo"
    else:
        raise AssertionError("missing dependency was swallowed")


def _rocm_torch(monkeypatch, version: str) -> None:
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.version, "hip", "7.15.26333", raising=False)
    monkeypatch.setattr(torch, "__version__", version)


def _record_imports(monkeypatch, available: dict[str, ModuleType]) -> list[str]:
    attempted: list[str] = []

    def import_module(name: str) -> ModuleType:
        attempted.append(name)
        if name in available:
            return available[name]
        package = name.split(".", 1)[0]
        raise ModuleNotFoundError(f"No module named {package!r}", name=package)

    monkeypatch.setattr(importlib, "import_module", import_module)
    return attempted


@pytest.mark.parametrize(
    ("version", "package"),
    [
        # The ROCm release, not torch.version.hip, names the package.
        ("2.13.0+rocm10.0.0", "nixl_rocm10_0"),
        ("2.6.0+rocm6.4.1.git1ded221d", "nixl_rocm6_4"),
    ],
)
def test_load_nixl_api_prefers_package_for_rocm_release(
    monkeypatch, version, package
) -> None:
    _rocm_torch(monkeypatch, version)
    api = ModuleType(f"{package}._api")
    attempted = _record_imports(monkeypatch, {f"{package}._api": api})

    assert load_nixl_api() is api
    assert attempted == [f"{package}._api"]


def test_load_nixl_api_rocm_falls_back_to_meta_then_legacy_package(monkeypatch) -> None:
    _rocm_torch(monkeypatch, "2.13.0+rocm10.0.0")
    legacy = ModuleType("nixl_rocm._api")
    attempted = _record_imports(monkeypatch, {"nixl_rocm._api": legacy})

    assert load_nixl_api() is legacy
    assert attempted == ["nixl_rocm10_0._api", "nixl._api", "nixl_rocm._api"]


def test_load_nixl_api_rocm_prefers_meta_package_over_legacy(monkeypatch) -> None:
    _rocm_torch(monkeypatch, "2.13.0+rocm10.0.0")
    meta = ModuleType("nixl._api")
    attempted = _record_imports(
        monkeypatch, {"nixl._api": meta, "nixl_rocm._api": ModuleType("nixl_rocm._api")}
    )

    assert load_nixl_api() is meta
    assert attempted == ["nixl_rocm10_0._api", "nixl._api"]


def test_load_nixl_api_rocm_without_release_tag(monkeypatch) -> None:
    _rocm_torch(monkeypatch, "2.9.0")
    attempted = _record_imports(monkeypatch, {})

    assert load_nixl_api() is None
    assert attempted == ["nixl._api", "nixl_rocm._api"]


def test_load_nixl_api_rocm_never_imports_cuda_wheels(monkeypatch) -> None:
    _rocm_torch(monkeypatch, "2.13.0+rocm10.0.0")
    cuda_apis = {name: ModuleType(name) for name in ("nixl_cu12._api", "nixl_cu13._api")}
    attempted = _record_imports(monkeypatch, cuda_apis)

    assert load_nixl_api() is None
    assert all(not name.startswith("nixl_cu") for name in attempted)
