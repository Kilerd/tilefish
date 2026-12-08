"""GPU regression tests for native zeroing kernel module lifetime across CUDA graph capture.

These scenarios intentionally live in a dedicated test module that never initializes a CUDA context
in the parent pytest process (exports and GPU work run inside each child subprocess). That serves two
purposes:
1. A premature ``cuLibraryUnload`` triggers a ``SIGSEGV`` inside ``g.replay()`` that would terminate
   the parent pytest process, so each scenario is isolated in its own subprocess.
2. Because the parent never claims a CUDA context, this module can run on GPUs in
   ``Exclusive_Process`` compute mode when executed in its own pytest invocation. If an earlier test
   in a combined pytest session has already initialized CUDA in the parent process on an
   ``Exclusive_Process`` GPU, the tests skip with an explicit message instead of failing on device
   contention.
"""

import subprocess
import sys

import pytest

pytestmark = pytest.mark.gpu


def _skip_if_parent_blocks_exclusive_subprocess() -> None:
    """Skip only when the parent pytest process already holds a CUDA context on an Exclusive_Process GPU."""
    import torch

    if not torch.cuda.is_initialized():
        return
    from tilefish import _cuda, _zero

    drv_mod = _cuda._driver()
    _ctx, _ctx_key, dev = _zero._current_context_and_key(drv_mod)
    (mode,) = _cuda._check(
        drv_mod.cuDeviceGetAttribute(drv_mod.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_MODE, dev),
        "cuDeviceGetAttribute(COMPUTE_MODE)",
    )
    if int(mode) == int(drv_mod.CUcomputemode.CU_COMPUTEMODE_EXCLUSIVE_PROCESS):
        pytest.skip(
            "GPU is in Exclusive_Process compute mode and the parent pytest process already holds a CUDA context; "
            "run tests/test_gpu_zero_kernel_graph_lifetime.py in its own pytest invocation"
        )


@pytest.mark.parametrize(
    "scenario",
    [
        "stream_runner_dropped",
        "stream_runner_dropped_with_library_churn",
        "shared_arena_event_dropped_with_library_churn",
        "shared_arena_stream_dropped_with_library_churn",
        "trust_directory_runner_replaced_with_library_churn",
        "sm_partition_runner_dropped_with_library_churn",
    ],
)
def test_captured_graph_survives_runner_drop_without_clear_caches(tmp_path, scenario):
    """Dropping or replacing a PlanRunner / SharedArena without calling clear_caches() must not unload
    the native zeroing kernel library referenced by an already-captured torch.cuda.CUDAGraph."""
    _skip_if_parent_blocks_exclusive_subprocess()

    is_plan_set = scenario in (
        "shared_arena_event_dropped_with_library_churn",
        "shared_arena_stream_dropped_with_library_churn",
    )
    export_dir = tmp_path / ("plan_set" if is_plan_set else "plan_single")

    common = f"""
import gc, os, pathlib, torch, tilefish
from cuda.bindings import driver as drv
from tilefish import Tensor, _cuda, _zero, f32, runtime

torch.zeros(1, device="cuda")

@tilefish.graph
def zero_small_graph(x: Tensor[8, 64, f32]):
    return tilefish.zeros_like(x)

def churn_libraries(count: int = 16) -> None:
    drv_mod = _cuda._driver()
    ptx_bytes = _zero.ZERO_PTX.encode("ascii") + b"\\x00"
    libs = [
        _cuda._check(drv_mod.cuLibraryLoadData(ptx_bytes, [], [], 0, [], [], 0), "cuLibraryLoadData")[0]
        for _ in range(count)
    ]
    for lib in libs:
        drv_mod.cuLibraryUnload(lib)

EXPORT_DIR = pathlib.Path({str(export_dir)!r})
exported_obj = runtime.export([zero_small_graph] if {is_plan_set!r} else zero_small_graph, EXPORT_DIR, overwrite=True)
DIGEST = exported_obj.digest
runtime.clear_caches()
s = torch.cuda.Stream()
x = torch.randn((8, 64), dtype=torch.float32, device="cuda")
y = torch.full((8, 64), 9.0, dtype=torch.float32, device="cuda")
"""

    if scenario == "stream_runner_dropped":
        body = """
r = runtime.prepare(zero_small_graph, mode="replay", plan=EXPORT_DIR, pin=DIGEST, ordering="stream")
assert r._can_run_native(), "expected NativePlanExecutor fast path"
g1 = torch.cuda.CUDAGraph(keep_graph=True)
with torch.cuda.graph(g1, stream=s):
    r(x, outputs=y)
s.synchronize()

cu_g1 = drv.CUgraph(g1.raw_cuda_graph())
_, n1 = _cuda._check(drv.cuGraphGetNodes(cu_g1, 0), "cuGraphGetNodes(count)")
nodes1, _ = _cuda._check(drv.cuGraphGetNodes(cu_g1, n1), "cuGraphGetNodes")
types1 = [_cuda._check(drv.cuGraphNodeGetType(nd), "cuGraphNodeGetType")[0].name for nd in nodes1]
assert types1 == ["CU_GRAPH_NODE_TYPE_KERNEL"], f"expected single KERNEL node, got {types1}"
fn1 = int(_cuda._check(drv.cuGraphKernelNodeGetParams(nodes1[0]), "cuGraphKernelNodeGetParams")[0].func)

del r
gc.collect()

r2 = runtime.prepare(zero_small_graph, mode="replay", plan=EXPORT_DIR, pin=DIGEST, ordering="stream")
g2 = torch.cuda.CUDAGraph(keep_graph=True)
with torch.cuda.graph(g2, stream=s):
    r2(x, outputs=y)
s.synchronize()
cu_g2 = drv.CUgraph(g2.raw_cuda_graph())
nodes2, _ = _cuda._check(drv.cuGraphGetNodes(cu_g2, 1), "cuGraphGetNodes")
fn2 = int(_cuda._check(drv.cuGraphKernelNodeGetParams(nodes2[0]), "cuGraphKernelNodeGetParams")[0].func)
del r2, g2
gc.collect()

y.fill_(9.0)
torch.cuda.synchronize()
with torch.cuda.stream(s):
    g1.replay()
s.synchronize()
assert bool((y == 0.0).all()), "expected g1.replay() to zero output tensor"
assert fn1 == fn2, f"zeroing kernel library was unloaded and reloaded across runner drop: {hex(fn1)} != {hex(fn2)}"
print("SCENARIO_OK")
"""
    elif scenario == "stream_runner_dropped_with_library_churn":
        body = """
r = runtime.prepare(zero_small_graph, mode="replay", plan=EXPORT_DIR, pin=DIGEST, ordering="stream")
assert r._can_run_native(), "expected NativePlanExecutor fast path"
g1 = torch.cuda.CUDAGraph()
with torch.cuda.graph(g1, stream=s):
    r(x, outputs=y)
s.synchronize()

del r
gc.collect()
churn_libraries(16)

y.fill_(9.0)
torch.cuda.synchronize()
with torch.cuda.stream(s):
    g1.replay()
s.synchronize()
assert bool((y == 0.0).all()), "expected g1.replay() to zero output tensor"
print("SCENARIO_OK")
"""
    elif scenario in (
        "shared_arena_event_dropped_with_library_churn",
        "shared_arena_stream_dropped_with_library_churn",
    ):
        ordering = "stream" if scenario == "shared_arena_stream_dropped_with_library_churn" else "event"
        body = f"""
sa = runtime.share_arena([zero_small_graph], mode="replay", plan=EXPORT_DIR, pin=DIGEST, ordering={ordering!r})
sa.prepare()
assert sa.runner(zero_small_graph)._can_run_native(), "expected NativePlanExecutor fast path"
g1 = torch.cuda.CUDAGraph()
with torch.cuda.graph(g1, stream=s):
    sa.run(zero_small_graph, x, outputs=y)
s.synchronize()

del sa
gc.collect()
churn_libraries(16)

y.fill_(9.0)
torch.cuda.synchronize()
with torch.cuda.stream(s):
    g1.replay()
s.synchronize()
assert bool((y == 0.0).all()), "expected g1.replay() to zero output tensor"
print("SCENARIO_OK")
"""
    elif scenario == "sm_partition_runner_dropped_with_library_churn":
        body = """
part = min(16, int(torch.cuda.get_device_properties(0).multi_processor_count))
with runtime.sm_partition(part):
    r = runtime.prepare(zero_small_graph, mode="replay", plan=EXPORT_DIR, pin=DIGEST, ordering="stream")
    assert r._can_run_native(), "expected NativePlanExecutor fast path"
    assert (0, part) in r._executors, f"expected executor keyed by (0, {part}), got {list(r._executors)}"
    g1 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1, stream=s):
        r(x, outputs=y)
    s.synchronize()

del r
gc.collect()
churn_libraries(16)

y.fill_(9.0)
torch.cuda.synchronize()
with torch.cuda.stream(s):
    g1.replay()
s.synchronize()
assert bool((y == 0.0).all()), "expected g1.replay() to zero output tensor"
print("SCENARIO_OK")
"""
    else:
        assert scenario == "trust_directory_runner_replaced_with_library_churn"
        body = """
r1 = runtime.prepare(zero_small_graph, mode="replay", plan=EXPORT_DIR, trust_directory=True)
assert r1._can_run_native(), "expected NativePlanExecutor fast path"
del r1
g1 = torch.cuda.CUDAGraph()
with torch.cuda.graph(g1, stream=s):
    tilefish.run(zero_small_graph, x, outputs=y, mode="replay", plan=EXPORT_DIR, trust_directory=True)
s.synchronize()

# Bump plan.json mtime so trust_directory=True detects a directory change and replaces the cached PlanRunner.
plan_json = EXPORT_DIR / "plan.json"
st = plan_json.stat()
os.utime(plan_json, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))
r2 = runtime.prepare(zero_small_graph, mode="replay", plan=EXPORT_DIR, trust_directory=True)
del r2
gc.collect()
churn_libraries(16)

y.fill_(9.0)
torch.cuda.synchronize()
with torch.cuda.stream(s):
    g1.replay()
s.synchronize()
assert bool((y == 0.0).all()), "expected g1.replay() to zero output tensor"
print("SCENARIO_OK")
"""

    proc = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-u", "-c", common + body],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 0, (
        f"scenario={scenario} exited with rc={proc.returncode}\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "SCENARIO_OK" in proc.stdout, (
        f"scenario={scenario} missing SCENARIO_OK\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
