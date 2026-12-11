# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for accelerator backend abstractions and capability gates."""

from __future__ import annotations

import os
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from modelexpress import p2p_pb2
from modelexpress.accelerators import (
    CudaAcceleratorBackend,
    RocmAcceleratorBackend,
    XpuAcceleratorBackend,
    accelerator_backend_for,
    default_accelerator_backend,
    rocm,
)
from modelexpress.adapter import EngineAdapter
from modelexpress.load_strategy.context import LoadResult
from modelexpress.metadata.payload import accelerators_compatible
from modelexpress.nixl_transfer import NixlTransferManager
from modelexpress.types import TensorDescriptor


class TestCudaAcceleratorBackend:
    def test_cuda_backend_uses_nixl_vram_segment(self):
        backend = CudaAcceleratorBackend()

        assert backend.name == "cuda"
        assert backend.torch_device_type == "cuda"
        assert backend.nixl_mem_type == "VRAM"
        assert backend.supports_rdma_p2p() is True
        assert backend.supports_pool_reg() is True
        assert backend.supports_vmm() is True
        assert backend.supports_gds() is True
        assert backend.requires_classic_alloc_pool() is True

    def test_cuda_backend_delegates_torch_calls(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            torch.cuda,
            "set_device",
            lambda device_id: calls.append(("set", device_id)),
        )
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
        monkeypatch.setattr(
            torch.cuda,
            "synchronize",
            lambda device_id=None: calls.append(("sync", device_id)),
        )
        monkeypatch.setattr(
            torch.cuda,
            "empty_cache",
            lambda: calls.append(("empty", None)),
        )

        backend = CudaAcceleratorBackend()
        backend.set_device(2)
        assert backend.current_device() == 3
        backend.synchronize(2)
        backend.synchronize()
        backend.empty_cache()

        assert calls == [
            ("set", 2),
            ("sync", 2),
            ("sync", None),
            ("empty", None),
        ]

    def test_cuda_backend_is_accel_tensor_uses_tensor_cuda_flag(self):
        backend = CudaAcceleratorBackend()

        assert backend.is_accel_tensor(torch.zeros(1)) is False

        class FakeCudaTensor:
            is_cuda = True

        assert backend.is_accel_tensor(FakeCudaTensor()) is True

    def test_cuda_backend_tensor_mem_type(self):
        backend = CudaAcceleratorBackend()

        class FakeCudaTensor:
            is_cuda = True

        assert backend.tensor_mem_type(FakeCudaTensor()) == p2p_pb2.TENSOR_MEMORY_TYPE_VRAM
        assert backend.tensor_mem_type(torch.zeros(1)) == p2p_pb2.TENSOR_MEMORY_TYPE_DRAM
        with pytest.raises(ValueError, match="meta"):
            backend.tensor_mem_type(torch.empty(1, device="meta"))

    def test_accelerator_backend_for_cuda(self, monkeypatch):
        monkeypatch.setattr(torch.version, "hip", None, raising=False)
        assert isinstance(
            accelerator_backend_for(torch.device("cuda:0")),
            CudaAcceleratorBackend,
        )

    def test_accelerator_backend_for_rejects_unsupported_device(self):
        with pytest.raises(ValueError, match="supported device types"):
            accelerator_backend_for(torch.device("cpu"))


class _FakeHipRuntime:
    """Stand-in for the HIP runtime library.

    ``hipMemGetAddressRange`` resolves an address against a list of
    allocations and writes through its two pointer arguments the way the
    runtime does, so the backend's ctypes marshalling runs for real.
    """

    _ERROR_NAMES = {1: b"hipErrorInvalidValue", 101: b"hipErrorInvalidDevice"}

    def __init__(self, allocations, error=0, untracked=None):
        self.allocations = list(allocations)
        self.error = error
        # What the runtime answers, with hipSuccess, for an address it does
        # not track; None answers hipErrorInvalidValue instead.
        self.untracked = untracked
        self.queries = []

    def hipMemGetAddressRange(self, base_ptr, size_ptr, addr):
        self.queries.append(addr.value)
        if self.error:
            return self.error
        for base, size in self.allocations:
            if base <= addr.value < base + size:
                base_ptr._obj.value = base
                size_ptr._obj.value = size
                return 0
        if self.untracked is not None:
            base_ptr._obj.value, size_ptr._obj.value = self.untracked
            return 0
        return 1

    def hipGetErrorName(self, code):
        return self._ERROR_NAMES.get(code)


# The range a HIP runtime reports, with hipSuccess, for an address it does not track.
_HIP_UNTRACKED = (0x100, 2**64 - 1)


@pytest.fixture
def fake_hip(monkeypatch):
    def install(allocations=(), error=0, untracked=None):
        runtime = _FakeHipRuntime(allocations, error, untracked)
        monkeypatch.setattr(rocm, "_hip_runtimes", lambda: (runtime,))
        return runtime

    return install


class TestRocmAcceleratorBackend:
    def test_rocm_backend_uses_cuda_device_type_and_hip_capabilities(self, fake_hip):
        fake_hip()
        backend = RocmAcceleratorBackend()

        assert backend.name == "rocm"
        assert backend.torch_device_type == "cuda"
        assert backend.nixl_mem_type == "VRAM"
        assert backend.supports_rdma_p2p() is True
        assert backend.supports_pool_reg() is True
        assert backend.supports_vmm() is False
        assert backend.supports_gds() is False
        assert backend.requires_classic_alloc_pool() is False

    def test_rocm_backend_delegates_torch_calls(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            torch.cuda, "set_device", lambda device_id: calls.append(("set", device_id))
        )
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 5)
        monkeypatch.setattr(
            torch.cuda,
            "synchronize",
            lambda device_id=None: calls.append(("sync", device_id)),
        )
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(("empty", None)))

        backend = RocmAcceleratorBackend()
        backend.set_device(4)
        assert backend.current_device() == 5
        backend.synchronize(4)
        backend.synchronize()
        backend.empty_cache()

        assert calls == [("set", 4), ("sync", 4), ("sync", None), ("empty", None)]

    def test_rocm_backend_classifies_tensors_by_the_cuda_device_type(self):
        backend = RocmAcceleratorBackend()
        hip_tensor = SimpleNamespace(device=torch.device("cuda", 0))

        assert backend.is_accel_tensor(torch.zeros(1)) is False
        assert backend.is_accel_tensor(hip_tensor) is True
        assert backend.tensor_mem_type(hip_tensor) == p2p_pb2.TENSOR_MEMORY_TYPE_VRAM
        assert backend.tensor_mem_type(torch.zeros(1)) == p2p_pb2.TENSOR_MEMORY_TYPE_DRAM
        with pytest.raises(ValueError, match="Cannot register"):
            backend.tensor_mem_type(torch.empty(1, device="meta"))
        assert backend.torch_device(1) == torch.device("cuda", 1)

    def test_rocm_backend_without_hip_runtime_disables_pool_registration(
        self, monkeypatch
    ):
        monkeypatch.setattr(rocm, "_hip_runtimes", lambda: ())
        backend = RocmAcceleratorBackend()

        assert backend.supports_pool_reg() is False
        with pytest.raises(RuntimeError, match="no HIP runtime found"):
            backend.allocation_range(0x1000)

    def test_allocation_range_returns_the_containing_allocation(self, fake_hip):
        runtime = fake_hip([(0x1000, 0x1000), (0x4000, 0x2000)])
        backend = RocmAcceleratorBackend()

        assert backend.allocation_range(0x1100) == (0x1000, 0x1000)
        assert backend.allocation_range(0x5fff) == (0x4000, 0x2000)
        assert runtime.queries == [0x1100, 0x5FFF]

    def test_allocation_range_reports_the_hip_error_name(self, fake_hip):
        fake_hip([])

        with pytest.raises(
            RuntimeError,
            match=r"hipMemGetAddressRange failed \(hipErrorInvalidValue\) at 0x1100",
        ):
            RocmAcceleratorBackend().allocation_range(0x1100)

    def test_allocation_range_reports_an_unnamed_hip_error_by_code(self, fake_hip):
        fake_hip([], error=999)

        with pytest.raises(RuntimeError, match=r"\(hipError 999\)"):
            RocmAcceleratorBackend().allocation_range(0x1100)

    @pytest.mark.parametrize(
        "untracked",
        [_HIP_UNTRACKED, (0x2000, 0x1000), (0x1000, 0)],
        ids=["placeholder", "elsewhere", "empty"],
    )

    def test_allocation_range_rejects_a_range_without_the_address(
        self, fake_hip, untracked
    ):
        fake_hip([], untracked=untracked)

        with pytest.raises(RuntimeError, match="does not hold the address"):
            RocmAcceleratorBackend().allocation_range(0x1100)

    def test_allocation_range_asks_each_runtime_until_one_knows_the_address(
        self, monkeypatch
    ):
        other = _FakeHipRuntime([], untracked=_HIP_UNTRACKED)
        owner = _FakeHipRuntime([(0x1000, 0x1000)])
        monkeypatch.setattr(rocm, "_hip_runtimes", lambda: (other, owner))

        assert RocmAcceleratorBackend().allocation_range(0x1100) == (0x1000, 0x1000)
        assert other.queries == owner.queries == [0x1100]

    def test_allocation_range_reports_every_runtime_failure(self, monkeypatch):
        runtimes = (
            _FakeHipRuntime([]),
            _FakeHipRuntime([], untracked=_HIP_UNTRACKED),
        )
        monkeypatch.setattr(rocm, "_hip_runtimes", lambda: runtimes)

        with pytest.raises(RuntimeError) as excinfo:
            RocmAcceleratorBackend().allocation_range(0x1100)
        assert "hipErrorInvalidValue; range 0x100+0xffffffffffffffff" in str(excinfo.value)


class TestHipRuntimeDiscovery:
    def test_mapped_hip_libraries_reads_the_process_map(self, tmp_path):
        maps = tmp_path / "maps"
        maps.write_text(
            "7f00-7f10 r--p 00000000 103:02 11 /opt/rocm-7.0.0/lib/libamdhip64.so.7.0.0\n"
            "7f10-7f20 r-xp 00010000 103:02 11 /opt/rocm-7.0.0/lib/libamdhip64.so.7.0.0\n"
            "7f20-7f30 r-xp 00000000 103:02 12 /usr/lib/python3/torch/lib/libtorch_hip.so\n"
            "7f30-7f40 rw-p 00000000 00:00 0\n"
        )

        assert rocm._mapped_hip_libraries(str(maps)) == [
            "/opt/rocm-7.0.0/lib/libamdhip64.so.7.0.0"
        ]

    def test_mapped_hip_libraries_is_empty_without_a_process_map(self, tmp_path):
        assert rocm._mapped_hip_libraries(str(tmp_path / "missing")) == []

    def test_mapped_hip_libraries_reads_paths_that_are_not_utf8(self, tmp_path):
        hip = b"/opt/rocm-caf\xe9/lib/libamdhip64.so.7"
        maps = tmp_path / "maps"
        maps.write_bytes(
            b"7f00-7f10 r--p 00000000 103:02 13 /data/caf\xe9/model.safetensors\n"
            b"7f10-7f20 r-xp 00000000 103:02 14 " + hip + b"\n"
        )

        (path,) = rocm._mapped_hip_libraries(str(maps))
        assert os.fsencode(path) == hip

    def test_pool_registration_is_off_when_no_mapped_runtime_loads(
        self, monkeypatch, tmp_path
    ):
        maps = tmp_path / "maps"
        maps.write_bytes(b"7f00-7f10 r--p 00000000 103:02 13 /data/caf\xe9/x.bin\n")
        mapped = rocm._mapped_hip_libraries
        monkeypatch.setattr(rocm, "_mapped_hip_libraries", lambda: mapped(str(maps)))
        monkeypatch.setattr(rocm, "_found_hip_library", lambda: None)

        def load(name):
            raise OSError(f"cannot open {name}")

        monkeypatch.setattr(rocm.ctypes, "CDLL", load)
        rocm._hip_runtimes.cache_clear()
        try:
            assert RocmAcceleratorBackend().supports_pool_reg() is False
        finally:
            rocm._hip_runtimes.cache_clear()

    def test_candidates_prefer_the_runtime_pytorch_loaded(self, monkeypatch):
        loaded = "/opt/rocm-7.0.0/lib/libamdhip64.so.7.0.0"
        monkeypatch.setattr(rocm, "_mapped_hip_libraries", lambda: [loaded])
        monkeypatch.setattr(rocm.ctypes.util, "find_library", lambda name: "libamdhip64.so.7")
        monkeypatch.setenv("ROCM_PATH", "/opt/rocm-7.1.0")

        assert rocm._hip_library_candidates() == [
            loaded,
            "libamdhip64.so.7",
            "/opt/rocm-7.1.0/lib/libamdhip64.so",
        ]

    def test_candidates_survive_a_failing_library_search(self, monkeypatch):
        def find_library(name):
            raise FileNotFoundError("no usable temporary directory")

        monkeypatch.setattr(rocm, "_mapped_hip_libraries", lambda: [])
        monkeypatch.setattr(rocm.ctypes.util, "find_library", find_library)
        monkeypatch.delenv("ROCM_PATH", raising=False)

        assert rocm._hip_library_candidates() == ["/opt/rocm/lib/libamdhip64.so"]

    @pytest.mark.parametrize("rocm_path", ["", "rocm", "./opt/rocm"])
    def test_candidates_use_opt_rocm_unless_rocm_path_is_absolute(
        self, monkeypatch, rocm_path
    ):
        monkeypatch.setattr(rocm, "_mapped_hip_libraries", lambda: [])
        monkeypatch.setattr(rocm, "_found_hip_library", lambda: None)
        monkeypatch.setenv("ROCM_PATH", rocm_path)

        assert rocm._hip_library_candidates() == ["/opt/rocm/lib/libamdhip64.so"]

    def test_hip_runtimes_skip_libraries_without_the_symbol(self, monkeypatch):
        def address_range(*args):
            return 0

        def other_address_range(*args):
            return 0

        libraries = {
            "no-symbol": SimpleNamespace(),
            "hip": SimpleNamespace(hipMemGetAddressRange=address_range),
            "other-hip": SimpleNamespace(hipMemGetAddressRange=other_address_range),
        }

        def load(name):
            if name not in libraries:
                raise OSError(f"cannot open {name}")
            return libraries[name]

        monkeypatch.setattr(
            rocm,
            "_hip_library_candidates",
            lambda: ["missing", "no-symbol", "hip", "other-hip"],
        )
        monkeypatch.setattr(rocm.ctypes, "CDLL", load)
        rocm._hip_runtimes.cache_clear()
        try:
            assert rocm._hip_runtimes() == (libraries["hip"], libraries["other-hip"])
            assert address_range.restype is rocm.ctypes.c_int
        finally:
            rocm._hip_runtimes.cache_clear()

    def test_hip_runtimes_are_empty_when_nothing_loads(self, monkeypatch):
        monkeypatch.setattr(rocm, "_hip_library_candidates", lambda: ["missing"])

        def load(name):
            raise OSError(f"cannot open {name}")

        monkeypatch.setattr(rocm.ctypes, "CDLL", load)
        rocm._hip_runtimes.cache_clear()
        try:
            assert rocm._hip_runtimes() == ()
        finally:
            rocm._hip_runtimes.cache_clear()

class TestAcceleratorSelection:
    def test_cuda_device_type_selects_rocm_on_a_rocm_build(self, monkeypatch):
        monkeypatch.setattr(torch.version, "hip", "7.15.26333", raising=False)

        assert isinstance(accelerator_backend_for("cuda:0"), RocmAcceleratorBackend)
        assert isinstance(default_accelerator_backend(), RocmAcceleratorBackend)

    def test_cuda_device_type_selects_cuda_otherwise(self, monkeypatch):
        monkeypatch.setattr(torch.version, "hip", None, raising=False)

        assert isinstance(accelerator_backend_for("cuda:0"), CudaAcceleratorBackend)
        assert isinstance(default_accelerator_backend(), CudaAcceleratorBackend)

    def test_load_context_defaults_to_the_backend_for_the_torch_build(
        self, monkeypatch
    ):
        from modelexpress.load_strategy import LoadContext

        def context() -> LoadContext:
            return LoadContext(
                model_config=MagicMock(),
                load_config=MagicMock(),
                target_device=torch.device("cpu"),
                global_rank=0,
                worker_rank=0,
                local_rank=0,
                device_id=0,
                identity=p2p_pb2.SourceIdentity(model_name="m"),
                mx_client=MagicMock(),
                worker_id="w",
            )

        monkeypatch.setattr(torch.version, "hip", "7.15.26333", raising=False)
        assert isinstance(context().accelerator_backend, RocmAcceleratorBackend)

        monkeypatch.setattr(torch.version, "hip", None, raising=False)
        assert isinstance(context().accelerator_backend, CudaAcceleratorBackend)

    def test_nixl_manager_defaults_to_the_backend_for_the_torch_build(self, monkeypatch):
        monkeypatch.setattr(torch.version, "hip", "7.15.26333", raising=False)
        assert isinstance(
            NixlTransferManager("rocm-agent", 0).accelerator_backend,
            RocmAcceleratorBackend,
        )

        monkeypatch.setattr(torch.version, "hip", None, raising=False)
        assert isinstance(
            NixlTransferManager("cuda-agent", 0).accelerator_backend,
            CudaAcceleratorBackend,
        )

    def test_rocm_workers_transfer_only_with_rocm_workers(self):
        weights = p2p_pb2.MX_SOURCE_TYPE_WEIGHTS

        assert accelerators_compatible(
            "rocm", "rocm", mx_source_type=weights, quantization="mxfp4", dtype="bfloat16",
            defer_unknown=False,
        )
        for target, source in (("rocm", "cuda"), ("cuda", "rocm"), ("rocm", "xpu")):
            assert not accelerators_compatible(
                target, source, mx_source_type=weights, quantization="", dtype="bfloat16",
                defer_unknown=False,
            )

    def test_rocm_registered_buffers_need_no_classic_pool(self, fake_hip):
        from modelexpress_rl.refit.reshard import cuda_pool
        from modelexpress_rl.refit.reshard.alloc_scope import (
            registered_buffer_alloc_scope,
        )

        fake_hip()
        with patch.object(
            cuda_pool,
            "_get_pool",
            side_effect=AssertionError("classic pool should not be built"),
        ):
            with registered_buffer_alloc_scope(RocmAcceleratorBackend()):
                pass


class TestXpuAcceleratorBackend:
    def test_xpu_backend_uses_nixl_vram_segment_and_disables_cuda_fast_paths(self):
        backend = XpuAcceleratorBackend()

        assert backend.name == "xpu"
        assert backend.torch_device_type == "xpu"
        assert backend.nixl_mem_type == "VRAM"
        assert backend.supports_rdma_p2p() is True
        assert backend.supports_pool_reg() is False
        assert backend.supports_vmm() is False
        assert backend.supports_gds() is False
        assert backend.requires_classic_alloc_pool() is False

    def test_xpu_backend_delegates_torch_calls(self, monkeypatch):
        calls = []

        class FakeXpu:
            def set_device(self, device_id):
                calls.append(("set", device_id))

            def current_device(self):
                return 3

            def synchronize(self, device_id=None):
                calls.append(("sync", device_id))

            def empty_cache(self):
                calls.append(("empty", None))

        monkeypatch.setattr(torch, "xpu", FakeXpu(), raising=False)

        backend = XpuAcceleratorBackend()
        backend.set_device(2)
        assert backend.current_device() == 3
        backend.synchronize(2)
        backend.synchronize()
        backend.empty_cache()

        assert calls == [
            ("set", 2),
            ("sync", 2),
            ("sync", None),
            ("empty", None),
        ]

    def test_xpu_backend_synchronize_falls_back_when_device_arg_unsupported(
        self,
        monkeypatch,
    ):
        calls = []

        class FakeXpu:
            def set_device(self, device_id):
                calls.append(("set", device_id))

            def current_device(self):
                return 7

            def synchronize(self):
                calls.append(("sync", None))

        monkeypatch.setattr(torch, "xpu", FakeXpu(), raising=False)

        XpuAcceleratorBackend().synchronize(2)

        assert calls == [
            ("set", 2),
            ("sync", None),
            ("set", 7),
        ]

    def test_xpu_backend_empty_cache_noops_when_optional_api_absent(self, monkeypatch):
        class FakeXpu:
            pass

        monkeypatch.setattr(torch, "xpu", FakeXpu(), raising=False)

        XpuAcceleratorBackend().empty_cache()

    def test_xpu_backend_is_accel_tensor_uses_device_type(self):
        backend = XpuAcceleratorBackend()

        class FakeTensor:
            def __init__(self, device_type):
                self.device = SimpleNamespace(type=device_type)

        assert backend.is_accel_tensor(FakeTensor("xpu")) is True
        assert backend.is_accel_tensor(FakeTensor("cuda")) is False
        assert backend.is_accel_tensor(FakeTensor("cpu")) is False

    def test_xpu_backend_tensor_mem_type(self):
        backend = XpuAcceleratorBackend()

        class FakeTensor:
            def __init__(self, device_type):
                self.device = SimpleNamespace(type=device_type)

        assert backend.tensor_mem_type(FakeTensor("xpu")) == p2p_pb2.TENSOR_MEMORY_TYPE_VRAM
        assert backend.tensor_mem_type(FakeTensor("cpu")) == p2p_pb2.TENSOR_MEMORY_TYPE_DRAM
        with pytest.raises(ValueError, match="cuda"):
            backend.tensor_mem_type(FakeTensor("cuda"))

    def test_xpu_backend_torch_device(self):
        assert XpuAcceleratorBackend().torch_device(1) == torch.device("xpu", 1)

    def test_accelerator_backend_for_xpu_when_available(self, monkeypatch):
        fake_xpu = SimpleNamespace(is_available=lambda: True)
        monkeypatch.setattr(torch, "xpu", fake_xpu, raising=False)

        assert isinstance(
            accelerator_backend_for(torch.device("xpu:0")),
            XpuAcceleratorBackend,
        )

    def test_accelerator_backend_for_xpu_rejects_unavailable_runtime(
        self,
        monkeypatch,
    ):
        fake_xpu = SimpleNamespace(is_available=lambda: False)
        monkeypatch.setattr(torch, "xpu", fake_xpu, raising=False)

        with pytest.raises(ValueError, match="torch.xpu is not available"):
            accelerator_backend_for(torch.device("xpu:0"))


class TestAcceleratorCapabilityGates:
    def _make_manager(self, backend) -> NixlTransferManager:
        mgr = NixlTransferManager(
            agent_name="test",
            device_id=0,
            accelerator_backend=backend,
        )
        mgr._agent = MagicMock()
        mgr._agent.get_agent_metadata.return_value = b"metadata"
        return mgr

    def test_pool_reg_unsupported_falls_back_to_tensor_registration(
        self,
        monkeypatch,
        mock_accelerator_backend_cls,
    ):
        backend = mock_accelerator_backend_cls(torch_device_type="cpu", pool_reg=False)
        mgr = self._make_manager(backend)
        tensor = torch.zeros(4, dtype=torch.float32)
        monkeypatch.setenv("MX_POOL_REG", "1")

        with patch.object(
            NixlTransferManager,
            "_find_device_allocations",
            side_effect=AssertionError("pool discovery should not run"),
        ):
            assert mgr.register_tensors({"w": tensor}) == b"metadata"

        mgr._agent.register_memory.assert_called_once_with(
            [tensor],
            backends=["UCX"],
        )

    def test_tensor_registration_skips_zero_sized_regions(
        self,
        monkeypatch,
        mock_accelerator_backend_cls,
    ):
        monkeypatch.delenv("MX_POOL_REG", raising=False)
        mgr = self._make_manager(mock_accelerator_backend_cls(torch_device_type="cpu"))
        tensor = torch.zeros(4, dtype=torch.float32)
        empty = torch.empty(0, dtype=torch.float32)

        assert mgr.register_tensors({"w": tensor, "empty": empty}) == b"metadata"

        mgr._agent.register_memory.assert_called_once_with(
            [tensor],
            backends=["UCX"],
        )
        assert [descriptor.name for descriptor in mgr.tensor_descriptors] == [
            "w",
            "empty",
        ]

    def test_vmm_arena_unsupported_falls_back_to_tensor_registration(
        self,
        mock_accelerator_backend_cls,
    ):
        class FakeArena:
            def registered_range(self):
                return 0x1000, 0x2000

        backend = mock_accelerator_backend_cls(torch_device_type="cpu", vmm=False)
        mgr = self._make_manager(backend)
        tensor = torch.zeros(1)

        assert mgr.register_arena(FakeArena(), {"w": tensor}) == b"metadata"

        mgr._agent.register_memory.assert_called_once_with(
            [tensor],
            backends=["UCX"],
        )

    def test_receive_uses_backend_device_ops_and_mem_type(
        self,
        mock_accelerator_backend_cls,
    ):
        backend = mock_accelerator_backend_cls(nixl_mem_type="VRAM")
        mgr = self._make_manager(backend)
        local = torch.zeros(4, dtype=torch.float32)
        mgr._tensors = {"w": local}
        mgr._agent.prep_xfer_dlist.side_effect = ["src", "dst"]
        mgr._agent.make_prepped_xfer.return_value = "handle"
        mgr._agent.check_xfer_state.return_value = "DONE"

        bytes_transferred, tensor_count, _ = mgr.receive_from_source(
            source_metadata=b"",
            source_tensors=[
                TensorDescriptor(
                    name="w",
                    addr=0x1000,
                    size=local.numel() * local.element_size(),
                    device_id=0,
                    dtype=str(local.dtype),
                )
            ],
            remote_agent_name="source",
        )

        assert bytes_transferred == local.numel() * local.element_size()
        assert tensor_count == 1
        assert backend.set_device_calls == [0]
        assert backend.synchronize_calls == [0]

    def test_gds_strategy_unavailable_when_backend_does_not_support_gds(
        self,
        mock_accelerator_backend_cls,
    ):
        """GDS is unavailable when the selected backend lacks GDS support."""
        from modelexpress.load_strategy.context import LoadContext
        from modelexpress.load_strategy.gds_strategy import GdsStrategy

        class Adapter(EngineAdapter):
            def apply_weight_iter(self, result: LoadResult, weights_iter):
                return result

        ctx = LoadContext(
            model_config=MagicMock(),
            load_config=MagicMock(),
            target_device=torch.device("cpu"),
            global_rank=0,
            worker_rank=0,
            local_rank=0,
            device_id=0,
            identity=MagicMock(),
            mx_client=MagicMock(),
            worker_id="test-worker",
            adapter=Adapter(),
            accelerator_backend=mock_accelerator_backend_cls(gds=False),
        )

        with patch(
            "modelexpress.gds_transfer.is_gds_available",
            side_effect=AssertionError("system GDS probe should not run"),
        ):
            assert GdsStrategy().is_available(ctx) is False

    def test_registered_buffer_scope_is_a_noop_without_a_pool_requirement(
        self,
        mock_accelerator_backend_cls,
    ):
        from modelexpress_rl.refit.reshard import cuda_pool
        from modelexpress_rl.refit.reshard.alloc_scope import (
            registered_buffer_alloc_scope,
        )

        backend = mock_accelerator_backend_cls(classic_alloc_pool=False)

        with patch.object(
            cuda_pool,
            "_get_pool",
            side_effect=AssertionError("classic pool should not be built"),
        ):
            scope = registered_buffer_alloc_scope(backend)
            assert isinstance(scope, type(nullcontext()))
            with scope:
                pass

    def test_registered_buffer_scope_uses_the_classic_pool_when_required(
        self,
        mock_accelerator_backend_cls,
    ):
        from modelexpress_rl.refit.reshard import cuda_pool
        from modelexpress_rl.refit.reshard.alloc_scope import (
            registered_buffer_alloc_scope,
        )

        backend = mock_accelerator_backend_cls(
            name="cuda",
            classic_alloc_pool=True,
        )
        entered = []

        @contextmanager
        def fake_use_mem_pool(pool, device=None):
            entered.append(pool)
            yield

        with patch.object(cuda_pool, "_get_pool", return_value="pool"):
            with patch.object(torch.cuda, "use_mem_pool", fake_use_mem_pool):
                with registered_buffer_alloc_scope(backend):
                    pass

        assert entered == ["pool"]

    def test_registered_buffer_scope_rejects_an_unimplemented_backend_pool(
        self,
        mock_accelerator_backend_cls,
    ):
        from modelexpress_rl.refit.reshard import cuda_pool
        from modelexpress_rl.refit.reshard.alloc_scope import (
            registered_buffer_alloc_scope,
        )

        backend = mock_accelerator_backend_cls(
            name="rocm",
            classic_alloc_pool=True,
        )

        with patch.object(
            cuda_pool,
            "_get_pool",
            side_effect=AssertionError("CUDA pool should not be built"),
        ):
            with pytest.raises(NotImplementedError, match="rocm"):
                registered_buffer_alloc_scope(backend)

    def test_vmm_runtime_noops_when_backend_does_not_support_arena(
        self,
        monkeypatch,
        mock_accelerator_backend_cls,
    ):
        from modelexpress.vmm import runtime as vmm_runtime

        monkeypatch.setenv("MX_VMM_ARENA", "1")

        class Ctx:
            global_rank = 0
            device_id = 0
            target_device = nullcontext()
            p2p_enabled = True
            is_reload = False

        ctx = Ctx()
        ctx.accelerator_backend = mock_accelerator_backend_cls(vmm=False)

        entered = False
        with vmm_runtime.maybe_enter_vmm_arena(ctx):
            entered = True

        assert entered is True
