"""CPU unit tests for CuTe PDL sentinel caching, PTX JIT handling, error routing, and capture graph cleanup.

Covers:
* Context cache key ``(int(ctx), int(ctx_id))`` via ``cuCtxGetId`` so context recreation at the same pointer address never reuses a stale handle.
* Lock-held sentinel loading eliminating concurrent duplicate ``cuModuleLoadData`` and racing ``cuModuleUnload`` calls.
* Clean handling when PTX JIT is unavailable (``_zero.PTX_JIT_FALLBACK_CODES``): ``probe_pdl=False`` (and ``<sm_90`` builds) skip sentinel loading
  entirely, while ``probe_pdl=True`` raises an actionable ``TilefishBuildError``.
* Error routing: only ``run()`` exceptions are wrapped as host-function call failures; sentinel, capture, and graph query driver errors raise
  ``TilefishBuildError`` directly.
* Single-point ``cuGraphDestroy`` cleanup when ``run()`` (or sentinel launch) raises, both when ``cuStreamEndCapture`` returns a valid graph and
  when capture was invalidated (no double-destroy, no masking of the original exception).
"""

import ctypes
import threading
import types

import pytest

from tilefish import TilefishBuildError, _cuda, _cute, _zero


class _CUresult:
    CUDA_SUCCESS = 0
    CUDA_ERROR_INVALID_VALUE = 1
    CUDA_ERROR_OUT_OF_MEMORY = 2
    CUDA_ERROR_NO_BINARY_FOR_GPU = 209
    CUDA_ERROR_INVALID_PTX = 218
    CUDA_ERROR_JIT_COMPILER_NOT_FOUND = 221
    CUDA_ERROR_UNSUPPORTED_PTX_VERSION = 222
    CUDA_ERROR_JIT_COMPILATION_DISABLED = 223
    CUDA_ERROR_STREAM_CAPTURE_INVALIDATED = 901


class _CUstreamCaptureMode:
    CU_STREAM_CAPTURE_MODE_RELAXED = 2


class _CUgraphNodeType:
    CU_GRAPH_NODE_TYPE_KERNEL = 0
    CU_GRAPH_NODE_TYPE_MEMCPY = 1


class _CUgraphDependencyType:
    CU_GRAPH_DEPENDENCY_TYPE_DEFAULT = 0
    CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC = 1


class _CUlaunchAttributeID:
    CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 4
    CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE = 5
    CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 6
    CU_LAUNCH_ATTRIBUTE_COOPERATIVE = 7


def _make_driver(monkeypatch, **overrides):
    param0 = ctypes.c_uint64(0x1122_3344_5566_7788)
    slots = (ctypes.c_void_p * 1)(ctypes.addressof(param0))
    sentinel_func = 0x1111
    user_func = 0x2222
    sentinel_node = 0xA001
    user_node = 0xA002
    graph_handle = 0x9001

    state = {
        "ctx": 0xC001,
        "ctx_id": 100,
        "loads": [],
        "unloads": [],
        "launched": [],
        "begin_calls": 0,
        "end_calls": 0,
        "destroyed": [],
        "next_mod": 0x5000,
        "next_func": 0x1100,
        "keepalive": (param0, slots),
    }

    def cuModuleLoadData(ptx):
        state["next_mod"] += 1
        mod = state["next_mod"]
        state["loads"].append((mod, ptx))
        return (_CUresult.CUDA_SUCCESS, mod)

    def cuModuleGetFunction(mod, name):
        state["next_func"] += 1
        return (_CUresult.CUDA_SUCCESS, state["next_func"])

    def cuModuleUnload(mod):
        state["unloads"].append(mod)
        return (_CUresult.CUDA_SUCCESS,)

    def cuStreamBeginCapture(s, m):
        state["begin_calls"] += 1
        return (_CUresult.CUDA_SUCCESS,)

    def cuLaunchKernel(func, *rest):
        state["launched"].append(func)
        return (_CUresult.CUDA_SUCCESS,)

    def cuStreamEndCapture(s):
        state["end_calls"] += 1
        return (_CUresult.CUDA_SUCCESS, graph_handle)

    def cuGraphKernelNodeGetParams(node):
        if node == sentinel_node:
            return (
                0,
                types.SimpleNamespace(
                    func=state["next_func"],
                    gridDimX=1,
                    gridDimY=1,
                    gridDimZ=1,
                    blockDimX=1,
                    blockDimY=1,
                    blockDimZ=1,
                    sharedMemBytes=0,
                    kernelParams=0,
                ),
            )
        return (
            0,
            types.SimpleNamespace(
                func=user_func,
                gridDimX=4,
                gridDimY=1,
                gridDimZ=1,
                blockDimX=128,
                blockDimY=1,
                blockDimZ=1,
                sharedMemBytes=32,
                kernelParams=ctypes.addressof(slots),
            ),
        )

    def cuGraphGetEdges_v2(graph, count):
        if count == 0:
            return (0, [], [], [], 1)
        return (0, [sentinel_node], [user_node], [types.SimpleNamespace(type=1, from_port=1, to_port=0)], 1)

    def cuGraphDestroy(g):
        state["destroyed"].append(g)
        return (_CUresult.CUDA_SUCCESS,)

    attrs = dict(
        CUresult=_CUresult,
        CUstreamCaptureMode=_CUstreamCaptureMode,
        CUgraphNodeType=_CUgraphNodeType,
        CUgraphDependencyType=_CUgraphDependencyType,
        CUlaunchAttributeID=_CUlaunchAttributeID,
        CUstream=lambda s: s,
        cuGetErrorString=lambda err: (0, f"err_{int(err)}".encode("utf-8")),
        cuCtxGetCurrent=lambda: (0, state["ctx"]),
        cuCtxGetId=lambda ctx: (0, state["ctx_id"]),
        cuModuleLoadData=cuModuleLoadData,
        cuModuleGetFunction=cuModuleGetFunction,
        cuModuleUnload=cuModuleUnload,
        cuStreamBeginCapture=cuStreamBeginCapture,
        cuLaunchKernel=cuLaunchKernel,
        cuStreamEndCapture=cuStreamEndCapture,
        cuGraphGetNodes=lambda g, c: (0, [sentinel_node, user_node], 2) if c else (0, [], 2),
        cuGraphNodeGetType=lambda n: (0, _CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL),
        cuGraphKernelNodeGetParams=cuGraphKernelNodeGetParams,
        cuFuncGetName=lambda f: (0, b"cute_kern"),
        cuFuncGetParamInfo=lambda f, idx: (0, 0, 8) if idx == 0 else (1, 0, 0),
        cuGraphKernelNodeGetAttribute=lambda n, a: (_CUresult.CUDA_ERROR_INVALID_VALUE, None),
        cuGraphGetEdges_v2=cuGraphGetEdges_v2,
        cuGraphDestroy=cuGraphDestroy,
    )
    attrs.update(overrides)
    drv = types.SimpleNamespace(**attrs)
    monkeypatch.setattr(_cute, "_driver", lambda: drv)
    monkeypatch.setattr(_cuda, "_driver", lambda: drv)
    monkeypatch.setattr(_cute, "_sentinels", {})
    return drv, state


# -- L-2a: context id cache key & in-lock loading ----------------------------------------------------------------------------------------


def test_sentinel_cache_key_separates_recreated_context_at_same_pointer(monkeypatch):
    drv, state = _make_driver(monkeypatch)

    # First context at 0xC001 with ctx_id=100
    f1 = _cute._sentinel_function(drv, "op")
    f1_again = _cute._sentinel_function(drv, "op")
    assert f1 == f1_again
    assert len(state["loads"]) == 1
    assert (0xC001, 100) in _cute._sentinels

    # Simulate context destruction and recreation at the exact same pointer 0xC001 with new ctx_id=101
    state["ctx_id"] = 101
    f2 = _cute._sentinel_function(drv, "op")
    assert f2 != f1
    assert len(state["loads"]) == 2
    assert (0xC001, 101) in _cute._sentinels

    # Subsequent calls in the recreated context hit cache
    assert _cute._sentinel_function(drv, "op") == f2
    assert len(state["loads"]) == 2
    assert state["unloads"] == []


def test_sentinel_in_lock_loading_eliminates_concurrent_duplicate_load_and_unload(monkeypatch):
    started = threading.Event()
    release = threading.Event()

    drv, state = _make_driver(monkeypatch)
    orig_load = drv.cuModuleLoadData

    def slow_load(ptx):
        started.set()
        release.wait(timeout=5.0)
        return orig_load(ptx)

    drv.cuModuleLoadData = slow_load

    results = []
    errors = []

    def worker():
        try:
            results.append(_cute._sentinel_function(drv, "op"))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    assert started.wait(timeout=5.0)
    t2.start()
    release.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert not errors
    assert len(results) == 2 and results[0] == results[1]
    assert len(state["loads"]) == 1
    assert state["unloads"] == []


def test_sentinel_unloads_module_and_raises_build_error_when_get_function_fails(monkeypatch):
    drv, state = _make_driver(
        monkeypatch,
        cuModuleGetFunction=lambda mod, name: (_CUresult.CUDA_ERROR_INVALID_VALUE, 0),
    )

    with pytest.raises(TilefishBuildError, match=r"'op':.*cuModuleGetFunction\(_tf_pdl_sentinel\)"):
        _cute._sentinel_function(drv, "op")

    assert len(state["loads"]) == 1
    assert state["unloads"] == [state["loads"][0][0]]
    assert _cute._sentinels == {}


# -- L-2b: PTX JIT disabled handling & probe_pdl=False skip ------------------------------------------------------------------------------


@pytest.mark.parametrize("code", sorted(_zero.PTX_JIT_FALLBACK_CODES))
def test_sentinel_ptx_jit_disabled_raises_clear_build_error(monkeypatch, code):
    drv, state = _make_driver(
        monkeypatch,
        cuModuleLoadData=lambda ptx: (code, 0),
    )

    with pytest.raises(TilefishBuildError, match=r"PTX JIT.*CUDA_DISABLE_PTX_JIT") as err:
        _cute.capture_launch(lambda: None, stream=0x1234, stem="cute_op", probe_pdl=True, host_ref="mod:host")

    assert str(code) in str(err.value)
    assert "could not be called" not in str(err.value)
    assert state["begin_calls"] == 0
    assert state["destroyed"] == []


def test_capture_launch_probe_pdl_false_skips_sentinel_even_without_ptx_jit(monkeypatch):
    user_node = 0xA002
    drv, state = _make_driver(
        monkeypatch,
        cuModuleLoadData=lambda ptx: (_CUresult.CUDA_ERROR_JIT_COMPILATION_DISABLED, 0),
        cuGraphGetNodes=lambda g, c: (0, [user_node], 1) if c else (0, [], 1),
    )

    cap = _cute.capture_launch(lambda: None, stream=0x1234, stem="cute_op", probe_pdl=False)
    assert cap.name == "cute_kern"
    assert cap.grid == (4, 1, 1) and cap.block == (128, 1, 1) and cap.shared == 32
    assert cap.pdl is False
    assert state["loads"] == []
    assert state["launched"] == []
    assert state["destroyed"] == [0x9001]


@pytest.mark.parametrize(
    "nodes, node_types, match",
    [
        ([], {}, r"enqueues 0 operations \(0 kernel launches\)"),
        ([0xA002, 0xA003], {0xA002: 0, 0xA003: 0}, r"enqueues 2 operations \(2 kernel launches\)"),
        ([0xA004], {0xA004: 1}, r"enqueues 1 operations \(0 kernel launches\)"),
    ],
)
def test_capture_launch_probe_pdl_false_refuses_bad_node_counts_and_destroys_graph(monkeypatch, nodes, node_types, match):
    drv, state = _make_driver(
        monkeypatch,
        cuModuleLoadData=lambda ptx: (_CUresult.CUDA_ERROR_JIT_COMPILATION_DISABLED, 0),
        cuGraphGetNodes=lambda g, c: (0, list(nodes), len(nodes)) if c else (0, [], len(nodes)),
        cuGraphNodeGetType=lambda n: (0, node_types[n]),
    )

    with pytest.raises(TilefishBuildError, match=match):
        _cute.capture_launch(lambda: None, stream=0x1234, stem="cute_op", probe_pdl=False)
    assert state["loads"] == []
    assert state["destroyed"] == [0x9001]


@pytest.mark.parametrize("cap_arch, want_probe", [(80, False), (89, False), (90, True), (103, True), (120, True)])
def test_build_cute_sets_probe_pdl_from_arch(monkeypatch, cap_arch, want_probe):
    """Verify ``build_cute`` skips the PTX sentinel on ``<sm_90`` and probes PDL on ``sm_90+``."""
    import sys

    import tilefish
    from tilefish import Out, Tensor, f32
    from tilefish.aot import compile_specs
    from elf_builder import arch_header, cubin_like

    monkeypatch.setattr(_cute, "dsl_version", lambda: "4.8.1")

    def fake_host(): ...

    @tilefish.extern(cute=fake_host)
    def op(x: Tensor[16, f32], y: Out[Tensor[16, f32]]): ...

    (spec,) = compile_specs(op)
    ptx = (
        f".version 8.0\n.target sm_{cap_arch}\n.address_size 64\n"
        ".visible .entry k(.param .u64 k_param_0, .param .u64 k_param_1) {\n"
        "  ld.param.u64 %rd0, [k_param_0];\n"
        "  ld.param.u64 %rd1, [k_param_1];\n"
        "  ret;\n}\n"
    )
    cubin = cubin_like(shared=None, symbol="k", **arch_header(f"sm_{cap_arch}"))
    compiled = types.SimpleNamespace(kernel_info={"k": {}}, __cubin__=cubin, __ptx__=ptx)

    class _FakeTensor:
        def __init__(self, ptr):
            self._ptr = ptr
            self.device = "cuda:0"

        def data_ptr(self):
            return self._ptr

    class _FakeStream:
        cuda_stream = 0x1234

    class _CtxMgr:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            current_device=lambda: 0,
            get_device_capability=lambda idx: (cap_arch // 10, cap_arch % 10),
            device=lambda idx: _CtxMgr(),
        ),
        device=lambda *a: "cuda:0",
    )
    fake_cuda_driver = types.SimpleNamespace(CUstream=lambda s: s)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "cuda", types.SimpleNamespace(bindings=types.SimpleNamespace(driver=fake_cuda_driver)))
    monkeypatch.setitem(sys.modules, "cuda.bindings", types.SimpleNamespace(driver=fake_cuda_driver))
    monkeypatch.setitem(sys.modules, "cuda.bindings.driver", fake_cuda_driver)

    ptr_gen = iter(range(0x10000, 0x20000, 0x1000))
    monkeypatch.setattr(_cute, "compile_kernel", lambda s, t, i: (compiled, [_FakeTensor(next(ptr_gen)), _FakeTensor(next(ptr_gen))], _FakeStream()))
    monkeypatch.setattr(_cute, "_tensors_of", lambda s, d: [_FakeTensor(next(ptr_gen)), _FakeTensor(next(ptr_gen))])
    monkeypatch.setattr(_cute, "_host_args", lambda t, ts, st: ts)

    seen_probe = []
    seen_host_ref = []
    capture_idx = 0

    def fake_capture_launch(run, stream, stem, *, probe_pdl=True, host_ref=None):
        nonlocal capture_idx
        seen_probe.append(probe_pdl)
        seen_host_ref.append(host_ref)
        capture_idx += 1
        # Provide dummy distinct pointer bytes; stop cleanly via sentinel exception once recorded
        raise TilefishBuildError("stop_after_probe_check")

    monkeypatch.setattr(_cute, "capture_launch", fake_capture_launch)

    with pytest.raises(TilefishBuildError, match="stop_after_probe_check"):
        _cute.build_cute(spec, op.binary, arch=f"sm_{cap_arch}", device_index=0)

    assert seen_probe == [want_probe]
    assert seen_host_ref == [op.binary.ref]


# -- L-2a error routing & L-3 single-point CUgraph destroy -------------------------------------------------------------------------------


def test_error_routing_driver_errors_not_mislabeled_as_host_call_failure(monkeypatch):
    # 1. Non-JIT sentinel load error
    drv, state = _make_driver(monkeypatch, cuModuleLoadData=lambda ptx: (_CUresult.CUDA_ERROR_OUT_OF_MEMORY, 0))
    with pytest.raises(TilefishBuildError, match=r"cuModuleLoadData\(_tf_pdl_sentinel\)") as err:
        _cute.capture_launch(lambda: None, stream=0x1234, stem="cute_op", host_ref="mod:host")
    assert "could not be called" not in str(err.value)
    assert state["destroyed"] == []

    # 2. Stream begin capture failure
    drv, state = _make_driver(monkeypatch, cuStreamBeginCapture=lambda s, m: (_CUresult.CUDA_ERROR_INVALID_VALUE,))
    with pytest.raises(TilefishBuildError, match=r"cuStreamBeginCapture") as err:
        _cute.capture_launch(lambda: None, stream=0x1234, stem="cute_op", host_ref="mod:host")
    assert "could not be called" not in str(err.value)
    assert state["destroyed"] == []

    # 3. Sentinel launch failure ends capture and destroys returned graph once
    drv, state = _make_driver(monkeypatch, cuLaunchKernel=lambda *a: (_CUresult.CUDA_ERROR_INVALID_VALUE,))
    with pytest.raises(TilefishBuildError, match=r"cuLaunchKernel\(_tf_pdl_sentinel\)") as err:
        _cute.capture_launch(lambda: None, stream=0x1234, stem="cute_op", host_ref="mod:host")
    assert "could not be called" not in str(err.value)
    assert state["end_calls"] == 1
    assert state["destroyed"] == [0x9001]

    # 4. Graph query failure after capture destroys returned graph once
    drv, state = _make_driver(monkeypatch, cuGraphGetNodes=lambda g, c: (_CUresult.CUDA_ERROR_INVALID_VALUE, [], 0))
    with pytest.raises(TilefishBuildError, match=r"cuGraphGetNodes") as err:
        _cute.capture_launch(lambda: None, stream=0x1234, stem="cute_op", host_ref="mod:host")
    assert "could not be called" not in str(err.value)
    assert state["destroyed"] == [0x9001]


def test_capture_launch_run_exception_destroys_graph_once_when_capture_valid(monkeypatch):
    drv, state = _make_driver(monkeypatch)

    def failing_run():
        raise RuntimeError("host boom")

    with pytest.raises(TilefishBuildError, match=r"'cute_op': the compiled host function mod:host could not be called: RuntimeError: host boom") as err:
        _cute.capture_launch(failing_run, stream=0x1234, stem="cute_op", host_ref="mod:host")

    assert isinstance(err.value.__cause__, RuntimeError)
    assert state["end_calls"] == 1
    assert state["destroyed"] == [0x9001]


def test_capture_launch_run_exception_preserves_error_and_skips_destroy_when_capture_invalidated(monkeypatch):
    drv, state = _make_driver(
        monkeypatch,
        cuStreamEndCapture=lambda s: (_CUresult.CUDA_ERROR_STREAM_CAPTURE_INVALIDATED, 0),
    )

    def failing_run():
        raise RuntimeError("host boom after invalidate")

    with pytest.raises(TilefishBuildError, match=r"could not be called: RuntimeError: host boom after invalidate"):
        _cute.capture_launch(failing_run, stream=0x1234, stem="cute_op", host_ref="mod:host")

    assert state["destroyed"] == []


def test_capture_launch_base_exception_destroys_graph_once_without_wrapping(monkeypatch):
    drv, state = _make_driver(monkeypatch)

    def interrupt_run():
        raise KeyboardInterrupt("stop")

    with pytest.raises(KeyboardInterrupt, match="stop"):
        _cute.capture_launch(interrupt_run, stream=0x1234, stem="cute_op", host_ref="mod:host")

    assert state["end_calls"] == 1
    assert state["destroyed"] == [0x9001]
