"""Locked exports (``docs/en/guide/locked-export.md``) with no GPU: a lock made from an export directory (``tilefish.runtime.write_lock``), and an export
from it (``export(..., lock=...)``) that asks no heuristic, runs nothing on a device and writes the same bytes; and every refusal of either. The builds are
the fake compiler's (``fake_compile``) and the pins of the "GPU" export are made here; the real thing, a lock made on a GPU and the locked export on a
machine without one, is ``test_gpu_locked_export.py`` and ``rust_gate.py prepare --locked``.

No ``from __future__ import annotations`` here: tilefish evaluates annotations at declaration.
"""

import hashlib
import importlib
import json
import linecache
import pathlib
import shutil
import sys
import tempfile

import algo_fakes
import fake_compile
import pytest
from binary_fakes import fake_binary_build, make_ptx_op, write_ptx

import tilefish
from tilefish import AlgoTable, Dim, Out, Tensor, TilefishBuildError, TilefishLockError, bf16, const, f16, f32, runtime
from tilefish import _binary, _conv, _cublaslt, _cudnn, _fusion, _library, _lock, _planrun, _selection, _trace

ARCH = 103
SMS = 30  # a MIG slice of a B300
CUBLASLT = 120804
CUDNN = 91002
PTXAS = "Cuda compilation tools, release 12.9, V12.9.86"

M = Dim("M", buckets=[32, 64])
T = Dim("T", buckets=[64, 128])


@tilefish.kernel
def lt_norm(x: Tensor[M, 256, bf16], w: Tensor[256, bf16]) -> Tensor[M, 256, bf16]:
    xf = x.to(f32)
    return (xf * tilefish.rsqrt(tilefish.mean(xf * xf, axis=-1, keepdims=True) + 1e-6) * w.to(f32)).to(bf16)


@tilefish.library("lt_up", acc=f32, impl="cublaslt.gemm_bias")
def lt_up(a: Tensor[M, 256, bf16], b: Tensor[512, 256, bf16], bias: Tensor[512, bf16]) -> Tensor[M, 512, bf16]: ...


@tilefish.library("lt_down", acc=f32, impl="cublaslt.matmul", epilogue="relu_bias", beta=1)
def lt_down(a: Tensor[M, 512, bf16], b: Tensor[256, 512, bf16], bias: Tensor[256, bf16], c: Tensor[M, 256, bf16]) -> Tensor[M, 256, bf16]: ...


@tilefish.library("lt_conv1d", impl="cudnn.conv_fwd", layout="NHWC", padding=1)
def lt_conv1d(x: Tensor[1, T, 128, f16], w: Tensor[128, 3, 128, f16]) -> Tensor[1, T, 128, f16]: ...


lt_axpy = make_ptx_op(write_ptx(tempfile.mkdtemp(prefix="tilefish-lt-")), name="lt_axpy")


@tilefish.graph
def lt_mlp(x: Tensor[M, 256, bf16], w_n: Tensor[256, bf16], w_up: Tensor[512, 256, bf16], b_up: Tensor[512, bf16], w_down: Tensor[256, 512, bf16], b_down: Tensor[256, bf16]):
    u = lt_up(lt_norm(x, w_n), w_up, b_up)
    return lt_down(tilefish.silu(u.to(f32)).to(bf16), w_down, b_down, x)


@tilefish.graph
def lt_conv(x: Tensor[1, T, 128, f16], w: Tensor[128, 3, 128, f16]):
    z = lt_conv1d(x, w).reshape(T, 128).to(f32) * 0.5
    return lt_axpy(z.reshape(T * 128))


GRAPHS = [lt_mlp, lt_conv]


def fake_pin(spec, cap):
    """What an export on the device pins for ``spec`` (the heuristic's algorithm, or its table's, a verification and a canary), made up."""
    algo = hashlib.sha512(spec.stem.encode()).hexdigest()
    if not isinstance(spec, _conv.ConvSpec) and spec.algos:
        row = _library.table_for(spec.algos, f"sm_{cap}", SMS, CUBLASLT).algos[spec.key]
        algo = algo_fakes.encode(row) if isinstance(row, dict) else row
    if isinstance(spec, _conv.ConvSpec):
        pin = _cudnn.pin_of({"api": "backend", "engine": 7, "knobs": [[1, 2], [3, 0]]})
        return _conv.BuiltConv(spec, f"sm_{cap}", pin, CUDNN, SMS, {"seed": 1, "y_digest": algo[:32]})
    if not spec.matmul:
        return _library.BuiltLibrary(spec, f"sm_{cap}", algo, CUBLASLT, SMS)
    verification = {
        "formula": _library.formula(spec.epilogue, spec.beta), "accumulator": "f32-form", "operand_sets": 2, "elements": 2 * spec.m * spec.n, "differ": 0,
        "max_ulp": 0,
    }  # fmt: skip
    return _library.BuiltLibrary(spec, f"sm_{cap}", algo, CUBLASLT, SMS, "measured-exact", verification, {"seed": 1, "out_digest": algo[32:64]})


def fake_verify(graph, plan, cap, verify):
    """What an export on the device's verification of the fused regions finds: every region checked at every bucket, two seeds."""
    if not _fusion.has_arithmetic(graph) or verify is False:
        return None
    return {r.index: {"runs": 4, "buckets": 2, "seeds": 2} for r in _fusion.fused(graph).fused_regions}


def no_device(*a, **k):
    raise AssertionError("a locked export asked a heuristic, a library or a device")


@pytest.fixture
def fake(monkeypatch):
    compiler = fake_compile.install(monkeypatch)
    monkeypatch.setattr(runtime, "_modules", {})
    monkeypatch.setattr(runtime, "_gen_root", [])
    monkeypatch.setattr(runtime, "_warned_gen_roots", set())
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.delenv(_trace.TRACE_ENV, raising=False)
    monkeypatch.setattr(_binary, "build_binary", lambda spec, target, *, arch: fake_binary_build(spec, target, arch=f"sm_{arch}", ptxas_version=PTXAS))
    monkeypatch.setattr(_binary, "find_ptxas", lambda: "/fake/ptxas")
    return compiler


@pytest.fixture
def gpu(fake, monkeypatch):
    """An export "on the GPU": the pins and the verification of the fused regions made up as a device would make them."""
    monkeypatch.setattr(_planrun, "_pin_library", fake_pin)
    monkeypatch.setattr(_planrun, "_verify_fusion", fake_verify)
    return monkeypatch


def lock_on_gpu(monkeypatch, tmp_path, ops=None, **kw):
    """Export ``ops`` (default: the plan set of :data:`GRAPHS`) "on the GPU" into ``tmp_path/gpu``, write its lock, then take the device away: every
    heuristic, library, verification and device query raises from then on."""
    with monkeypatch.context() as m:
        m.setattr(_planrun, "_pin_library", fake_pin)
        m.setattr(_planrun, "_verify_fusion", fake_verify)
        m.setattr(_library, "build_library", lambda spec, *, arch, canary=False, device_index=None: fake_pin(spec, arch))  # (an export of library ops)
        m.setattr(_conv, "build_conv", lambda spec, *, arch, canary=False, device_index=None: fake_pin(spec, arch))
        m.setattr(_selection, "decode_algo", algo_fakes.decode)  # (what cuBLASLt reads back from a made-up pin)
        out = tmp_path / "gpu"
        runtime.export(GRAPHS if ops is None else ops, out, arch=ARCH, **kw)
        doc = runtime.write_lock(out, tmp_path / "sm_103.lock.json")
    for module, name in (
        (_planrun, "_pin_library"), (_planrun, "_verify_fusion"), (_library, "build_library"), (_conv, "build_conv"), (_cublaslt, "pin_algo"),
        (_cublaslt, "check_algo"), (_cudnn, "pin_conv"), (_cudnn, "check_pin"), (_fusion, "verify"), (_fusion, "verify_for_export"), (runtime, "_torch"),
        (_selection, "decode_algo"),
    ):  # fmt: skip
        monkeypatch.setattr(module, name, no_device)
    return out, tmp_path / "sm_103.lock.json", doc


def files_of(directory):
    return {p.relative_to(directory).as_posix(): p.read_bytes() for p in sorted(pathlib.Path(directory).rglob("*")) if p.is_file()}


def edited(lock_path, tmp_path, edit, name="edited.lock.json"):
    doc = json.loads(lock_path.read_text())
    edit(doc)
    out = tmp_path / name
    out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return out


# -- the lock and the locked export ---------------------------------------------------------------------------------------------------------


def test_a_locked_export_writes_the_bytes_of_the_export_on_the_gpu_and_asks_no_heuristic(fake, monkeypatch, tmp_path):
    gpu_dir, lock, doc = lock_on_gpu(monkeypatch, tmp_path)
    got = runtime.export(GRAPHS, tmp_path / "cpu", lock=lock)
    assert files_of(tmp_path / "cpu") == files_of(gpu_dir)  # every file, byte for byte
    assert got.digest == doc["digests"]["set"]
    # the lock: compact v3 with deduplicated content-addressed pins, op-grouped library entries, no duplicated selections/graphs
    assert doc["schema"] == "tilefish.lock.v3" and doc["tilefish"] == tilefish.__version__
    assert doc["compiler_recipe"] == _lock.COMPILER_RECIPE
    assert "selections" not in doc and "graphs" not in doc
    assert doc["device"] == {"arch": "sm_103", "sm_count": SMS}
    assert doc["toolchain"] == {"cublaslt": CUBLASLT, "cudnn": CUDNN, "ptxas": PTXAS, "triton": "3.5.1"}
    assert sorted(doc["library"]) == ["lt_conv1d", "lt_down", "lt_up"]
    # both buckets of lt_conv1d share the exact same cuDNN pin -> 1 deduplicated c:* pin in doc["pins"]
    c_pins = [k for k in doc["pins"] if k.startswith("c:")]
    g_pins = [k for k in doc["pins"] if k.startswith("g:")]
    assert len(c_pins) == 1 and len(g_pins) == 4
    assert isinstance(doc["library"]["lt_up"]["entries"]["lt_up.M32"], str)
    assert set(doc["library"]["lt_down"]["entries"]["lt_down.M32"]) == {"pin", "contract", "verification", "canary"}
    assert set(doc["library"]["lt_conv1d"]["entries"]["lt_conv1d.T64"]) == {"pin", "canary"}
    assert doc["library"]["lt_conv1d"]["entries"]["lt_conv1d.T64"]["pin"] == doc["library"]["lt_conv1d"]["entries"]["lt_conv1d.T128"]["pin"] == c_pins[0]
    assert sorted(doc["fusion"]) == ["lt_conv", "lt_mlp"] and all(r["verified"] == {"runs": 4, "buckets": 2, "seeds": 2} for rs in doc["fusion"].values() for r in rs)
    assert set(doc["digests"]["plans"]) == {"lt_mlp", "lt_conv"} and doc["digests"]["manifest"] == tilefish.Manifest.load(gpu_dir).digest
    assert doc["files"] == {name: hashlib.sha256(data).hexdigest() for name, data in files_of(gpu_dir).items()}
    assert {"manifest.json", "plans.json", "lt_mlp.plan.json", "lt_conv.plan.json", "lt_mlp.fusion.json", "lt_conv.fusion.json", "selection.json"} <= set(doc["files"])
    # canonical compact-leaf format: deterministic bytes, single-line leaf records, and a locked export gives the same lock
    first = lock.read_bytes()
    assert len(first.splitlines()) < 80 and len(first.splitlines()) < len(json.dumps(doc, indent=1, sort_keys=True).splitlines()) // 2
    runtime.write_lock(tmp_path / "cpu", tmp_path / "again.lock.json")
    assert (tmp_path / "again.lock.json").read_bytes() == first == _lock.canonical(doc)
    # a locked export into the directory it wrote writes the same files again (a merge of the same entries)
    runtime.export(GRAPHS, tmp_path / "cpu", lock=lock)
    assert files_of(tmp_path / "cpu") == files_of(gpu_dir)


def test_kernels_and_externs_and_one_graph_export_locked_too(fake, monkeypatch, tmp_path):
    gpu_dir, lock, doc = lock_on_gpu(monkeypatch, tmp_path, ops=[lt_norm, lt_axpy, lt_up, lt_conv1d])
    m = runtime.export([lt_norm, lt_axpy, lt_up, lt_conv1d], tmp_path / "cpu", lock=lock)
    assert files_of(tmp_path / "cpu") == files_of(gpu_dir) and m.digest == doc["digests"]["manifest"] and doc["digests"]["plans"] == {}
    gpu_dir, lock, doc = lock_on_gpu(monkeypatch, tmp_path / "one", ops=lt_mlp)
    p = runtime.export(lt_mlp, tmp_path / "one" / "cpu", lock=lock)
    assert files_of(tmp_path / "one" / "cpu") == files_of(gpu_dir) and p.digest == doc["digests"]["plans"]["lt_mlp"] and "set" not in doc["digests"]


def test_a_lock_of_an_export_without_verification_exports_without_it(fake, monkeypatch, tmp_path):
    gpu_dir, lock, doc = lock_on_gpu(monkeypatch, tmp_path, verify=False)
    assert doc["fusion"] == {}
    runtime.export(GRAPHS, tmp_path / "cpu", lock=lock, verify=False)
    assert files_of(tmp_path / "cpu") == files_of(gpu_dir)
    with pytest.raises(TilefishLockError, match=r"no verification of the fused region 0 .* re-lock on a GPU .*or export with verify=False"):
        runtime.export(GRAPHS, tmp_path / "verified", lock=lock)


# -- what a locked export refuses -------------------------------------------------------------------------------------------------------------


def test_a_tampered_hash_is_refused_naming_the_file(fake, monkeypatch, tmp_path):
    _, lock, doc = lock_on_gpu(monkeypatch, tmp_path)
    cubin = next(iter(doc["kernels"]))
    bad = edited(lock, tmp_path, lambda d: d["kernels"][cubin].update(sha256="0" * 64))
    with pytest.raises(TilefishLockError, match=rf"the cubin of '{cubin}' \(sm_103\) is not the lock's: .*its machine code \(sha256_code\) is the lock's"):
        runtime.export(GRAPHS, tmp_path / "a", lock=bad)
    assert not (tmp_path / "a").exists()  # refused before anything was written
    bad = edited(lock, tmp_path, lambda d: d["files"].update({"manifest.json": "0" * 64}))
    with pytest.raises(TilefishLockError, match=r"the manifest the export wrote, 'manifest.json', is not the lock's: sha256 [0-9a-f]{64} here, 0{64} in the lock"):
        runtime.export(GRAPHS, tmp_path / "b", lock=bad)
    bad = edited(lock, tmp_path, lambda d: d["files"].update({"lt_mlp.plan.json": "1" * 64}))
    with pytest.raises(TilefishLockError, match=r"a file the export wrote, 'lt_mlp.plan.json', is not the lock's"):
        runtime.export(GRAPHS, tmp_path / "c", lock=bad)
    bad = edited(lock, tmp_path, lambda d: d["files"].update({"extra.bin": "1" * 64}))
    with pytest.raises(TilefishLockError, match=r"the export did not write 'extra.bin', which the lock .* has"):
        runtime.export(GRAPHS, tmp_path / "d", lock=bad)
    (tmp_path / "e").mkdir()
    (tmp_path / "e" / "notes.txt").write_text("left over")
    with pytest.raises(TilefishLockError, match=r"has 'notes.txt', a file the lock .* does not have: export into an empty directory"):
        runtime.export(GRAPHS, tmp_path / "e", lock=lock)
    # the digests a host is told to pin, and every other record, are what the files say: a lock edited by hand where no file shows it is refused too
    for edit, where in (
        (lambda d: d["digests"].update(manifest="0" * 64), "digests.manifest"),
        (lambda d: d["digests"].update(set="1" * 64), "digests.set"),
        (lambda d: d["digests"]["plans"].update(lt_mlp="2" * 64), r"digests.plans.lt_mlp"),
        (lambda d: d["kernels"][cubin].update(sha256_code="3" * 64), rf"kernels.{cubin}.sha256_code"),
    ):
        with pytest.raises(TilefishLockError, match=rf"is not the lock of the files it holds: at {where} it has '[0-9]{{64}}', and the directory"):
            runtime.export(GRAPHS, tmp_path / where.replace("\\", ""), lock=edited(lock, tmp_path, edit))
    (tmp_path / "f").mkdir()
    (tmp_path / "f" / "trace").symlink_to(tmp_path)  # a link where the trace goes is not skipped, it is refused
    with pytest.raises(TilefishLockError, match=r"is a symbolic link; an export directory has none"):
        runtime.export(GRAPHS, tmp_path / "f", lock=lock)


def test_a_record_that_makes_no_valid_entry_is_refused_before_anything_is_written(fake, monkeypatch, tmp_path):
    _, lock, _ = lock_on_gpu(monkeypatch, tmp_path)
    bad = edited(lock, tmp_path, lambda d: d["library"]["lt_down"]["entries"]["lt_down.M32"]["verification"].update(formula="nonsense"))
    with pytest.raises(TilefishLockError, match=r"a record of 'lt_down.M32' that makes no valid manifest entry: .*verification.formula must be"):
        runtime.export(GRAPHS, tmp_path / "a", lock=bad)
    bad = edited(lock, tmp_path, lambda d: d["library"]["lt_down"]["entries"]["lt_down.M64"]["verification"].update(differ=3))  # measured-exact, but elements differ
    with pytest.raises(TilefishLockError, match=r'''['"]lt_down.M64['"] that makes no valid manifest entry: .*contract is ['"]measured-exact['"]'''):
        runtime.export(GRAPHS, tmp_path / "b", lock=bad)
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()


def test_a_missing_pin_or_verification_is_refused_with_a_re_lock(fake, monkeypatch, tmp_path):
    _, lock, doc = lock_on_gpu(monkeypatch, tmp_path)

    def drop_stem(d, op, stem):
        entry = d["library"][op]["entries"].pop(stem)
        pid = entry if isinstance(entry, str) else entry["pin"]
        still_used = any(
            (e if isinstance(e, str) else e["pin"]) == pid
            for g in d["library"].values()
            for e in g["entries"].values()
        )
        if not still_used:
            d["pins"].pop(pid, None)

    for op, stem in (("lt_up", "lt_up.M64"), ("lt_down", "lt_down.M32"), ("lt_conv1d", "lt_conv1d.T128")):
        bad = edited(lock, tmp_path, lambda d, op=op, stem=stem: drop_stem(d, op, stem))
        with pytest.raises(TilefishLockError, match=rf"has no pin for '{stem}' \(.*\) on sm_103: .*never asks a heuristic; re-lock on a GPU of the target device"):
            runtime.export(GRAPHS, tmp_path / stem, lock=bad)
    bad = edited(lock, tmp_path, lambda d: d["library"]["lt_down"]["entries"]["lt_down.M32"].pop("canary"))
    with pytest.raises(TilefishLockError, match=r"has no canary for 'lt_down.M32', and its declaration has one .*re-lock"):
        runtime.export(GRAPHS, tmp_path / "canary", lock=bad)
    bad = edited(lock, tmp_path, lambda d: d["fusion"].pop("lt_conv"))
    with pytest.raises(TilefishLockError, match=r"no verification of the fused region \d+ \('.*'\) of graph 'lt_conv'.*re-lock on a GPU"):
        runtime.export(GRAPHS, tmp_path / "fusion", lock=bad)
    bad = edited(lock, tmp_path, lambda d: d["kernels"].pop(next(iter(d["kernels"]))))
    with pytest.raises(TilefishLockError, match=r"the export builds '.*' \(sm_103\), and the lock .* has no binary of that name.*re-lock"):
        runtime.export(GRAPHS, tmp_path / "kernel", lock=bad)
    bad = edited(lock, tmp_path, lambda d: d["library"]["lt_up"].update(declaration_digest="a" * 64))
    with pytest.raises(TilefishLockError, match=r"pins 'lt_up.M32' \(cublaslt.gemm_bias\) for another declaration: .*changed since the lock was made\); re-lock"):
        runtime.export(GRAPHS, tmp_path / "declaration", lock=bad)


def test_a_toolchain_or_a_compiler_recipe_mismatch_is_refused(fake, monkeypatch, tmp_path):
    gpu_dir, lock, _ = lock_on_gpu(monkeypatch, tmp_path)
    bad = edited(lock, tmp_path, lambda d: d["toolchain"].update(ptxas="Cuda compilation tools, release 12.8, V12.8.93"))
    with pytest.raises(TilefishLockError, match=r"was made with the ptxas 'Cuda compilation tools, release 12.8, V12.8.93', and this process compiles with '.*V12.9.86'"):
        runtime.export(GRAPHS, tmp_path / "a", lock=bad)
    bad = edited(lock, tmp_path, lambda d: d["toolchain"].update(triton="3.6.0"))
    with pytest.raises(TilefishLockError, match=r"was made with Triton 3.6.0, and this process has Triton 3.5.1: .*install Triton 3.6.0, or re-lock"):
        runtime.export(GRAPHS, tmp_path / "b", lock=bad)
    # a lock with a different compiler_recipe is refused with a clear re-lock message
    bad = edited(lock, tmp_path, lambda d: d.update(compiler_recipe=_lock.COMPILER_RECIPE + 1))
    with pytest.raises(TilefishLockError, match=rf"was made with compiler recipe {_lock.COMPILER_RECIPE + 1}.*compiler recipe {_lock.COMPILER_RECIPE}.*re-lock"):
        runtime.export(GRAPHS, tmp_path / "c", lock=bad)
    # tampering with tilefish version in the lock still fails byte-for-byte manifest verification
    bad = edited(lock, tmp_path, lambda d: d.update(tilefish="0.0.1"))
    with pytest.raises(TilefishLockError, match=r"the manifest the export wrote, 'manifest.json', is not the lock's"):
        runtime.export(GRAPHS, tmp_path / "c2", lock=bad)
    # a binary built by another ptxas than the one the lock records (TILEFISH_PTXAS_PATH apart from Triton's)
    monkeypatch.setattr(_binary, "build_binary", lambda spec, target, *, arch: fake_binary_build(spec, target, arch=f"sm_{arch}", ptxas_version="ptxas 13.0"))
    with pytest.raises(TilefishLockError, match=r"'lt_axpy' \(sm_103\) was built with the ptxas 'ptxas 13.0', and the lock .* was made with '.*V12.9.86': install the lock's, or re-lock with this toolchain on a GPU"):
        runtime.export(GRAPHS, tmp_path / "d", lock=lock)


def test_a_lock_from_another_tilefish_version_with_same_recipe_rebuilds_byte_for_byte(fake, monkeypatch, tmp_path):
    # Simulate a GPU export and lock made under an earlier tilefish version (e.g. 0.0.17) with the same COMPILER_RECIPE.
    with monkeypatch.context() as m:
        m.setattr(tilefish, "__version__", "0.0.17")
        gpu_dir, lock, doc = lock_on_gpu(monkeypatch, tmp_path)
    assert doc["tilefish"] == "0.0.17"
    assert tilefish.__version__ != "0.0.17"
    # Rebuilding under the newer tilefish version succeeds and reproduces every file byte for byte.
    got = runtime.export(GRAPHS, tmp_path / "cpu_with_recipe", lock=lock)
    assert files_of(tmp_path / "cpu_with_recipe") == files_of(gpu_dir)
    assert got.digest == doc["digests"]["set"]
    # Legacy 0.0.17 / 0.0.18 tilefish.lock.v3 files that omit compiler_recipe default to recipe 1:
    # refused under recipe >= 2, and rebuilt byte for byte when COMPILER_RECIPE == 1.
    legacy = edited(lock, tmp_path, lambda d: d.pop("compiler_recipe"), name="legacy.lock.json")
    assert _lock.read_lock(legacy).compiler_recipe == 1
    if _lock.COMPILER_RECIPE == 1:
        got_legacy = runtime.export(GRAPHS, tmp_path / "cpu_legacy", lock=legacy)
        assert files_of(tmp_path / "cpu_legacy") == files_of(gpu_dir)
        assert got_legacy.digest == doc["digests"]["set"]
    else:
        with pytest.raises(TilefishLockError, match=rf"compiler recipe 1 \(tilefish 0\.0\.17\).*compiler recipe {_lock.COMPILER_RECIPE}"):
            runtime.export(GRAPHS, tmp_path / "cpu_legacy_refused", lock=legacy)
        with monkeypatch.context() as m:
            m.setattr(_lock, "COMPILER_RECIPE", 1)
            got_legacy = runtime.export(GRAPHS, tmp_path / "cpu_legacy", lock=legacy)
            assert files_of(tmp_path / "cpu_legacy") == files_of(gpu_dir)
            assert got_legacy.digest == doc["digests"]["set"]
    # Single-graph and kernel-only locked exports work across versions too.
    with monkeypatch.context() as m:
        m.setattr(tilefish, "__version__", "0.0.17")
        gpu_one, lock_one, _ = lock_on_gpu(monkeypatch, tmp_path / "one", ops=lt_mlp)
    runtime.export(lt_mlp, tmp_path / "one" / "cpu", lock=lock_one)
    assert files_of(tmp_path / "one" / "cpu") == files_of(gpu_one)
    # Bumping COMPILER_RECIPE refuses both explicit and legacy locks.
    with monkeypatch.context() as m:
        m.setattr(_lock, "COMPILER_RECIPE", _lock.COMPILER_RECIPE + 1)
        with pytest.raises(TilefishLockError, match=rf"compiler recipe {_lock.COMPILER_RECIPE - 1} \(tilefish 0\.0\.17\)"):
            runtime.export(GRAPHS, tmp_path / "cpu_bumped", lock=lock)
        with pytest.raises(TilefishLockError, match=r"compiler recipe 1 \(tilefish 0\.0\.17\)"):
            runtime.export(GRAPHS, tmp_path / "cpu_bumped_legacy", lock=legacy)


def test_a_lock_of_another_device_is_refused(fake, monkeypatch, tmp_path):
    _, lock, _ = lock_on_gpu(monkeypatch, tmp_path)
    with pytest.raises(TilefishLockError, match=r"is of a device of sm_103 with 30 SMs, and this export is for sm_120: a lock is of one device; use the lock of the sm_120 device"):
        runtime.export(GRAPHS, tmp_path / "a", lock=lock, arch="sm_120")
    runtime.export(GRAPHS, tmp_path / "b", lock=lock, arch=103)  # the lock's own architecture, said again


def test_a_malformed_lock_is_refused(fake, monkeypatch, tmp_path):
    _, lock, doc = lock_on_gpu(monkeypatch, tmp_path)
    text = lock.read_text()
    g_pid = doc["library"]["lt_up"]["entries"]["lt_up.M32"]
    c_pid = doc["library"]["lt_conv1d"]["entries"]["lt_conv1d.T64"]["pin"]
    for edit, message in (
        (lambda d: d.update(schema="tilefish.lock.v4"), "schema must be 'tilefish.lock.v3'"),
        (lambda d: d.update(compiler_recipe=0), "compiler_recipe must be a positive int"),
        (lambda d: d.pop("files"), r"must have the fields .*missing \['files'\]"),
        (lambda d: d["pins"][g_pid].update(algo="xyz"), rf"pins\.{g_pid}\.algo must be 128 lowercase hex digits"),
        (lambda d: d["pins"][g_pid]["config"].pop("id"), rf"pins\.{g_pid}\.config must be the nine attributes of a cuBLASLt algorithm"),
        (lambda d: d["pins"].update({c_pid: {"api": "backend", "engine": -1, "knobs": []}}), "engine index from 0"),
        (lambda d: d["pins"].update({"g:deadbeef": d["pins"][g_pid]}), r"pins has unreferenced entries"),
        (lambda d: d["library"]["lt_up"]["entries"].update({"lt_up.M32": "g:00000000"}), r"references unknown pin"),
        (lambda d: d["library"]["lt_up"]["entries"].update({"lt_up.M32": c_pid}), r"of the wrong library kind"),
        (lambda d: d["device"].update(sm_count=None), r"library.* pin, so toolchain.* and device.sm_count must be there"),
        (lambda d: d["files"].update({"../outside": "0" * 64}), "not a relative path inside the directory"),
        (lambda d: d["toolchain"].update(nvcc="12.9"), r"unknown \['nvcc'\]"),
    ):
        with pytest.raises(TilefishLockError, match=message):
            runtime.export(GRAPHS, tmp_path / "x", lock=edited(lock, tmp_path, edit))
    (tmp_path / "dup.lock.json").write_text(text.replace('"schema":', '"tilefish": "0", "schema":', 1))
    with pytest.raises(TilefishLockError, match="not valid JSON"):
        runtime.export(GRAPHS, tmp_path / "x", lock=tmp_path / "dup.lock.json")
    with pytest.raises(TilefishLockError, match="cannot read the lock"):
        runtime.export(GRAPHS, tmp_path / "x", lock=tmp_path / "missing.lock.json")
    with pytest.raises(TilefishLockError, match="lock= is the path of a lock file"):
        runtime.export(GRAPHS, tmp_path / "x", lock=doc)


# -- what a lock is not made of ---------------------------------------------------------------------------------------------------------------


def test_write_lock_takes_one_export_of_one_device_whose_regions_were_verified(fake, gpu, tmp_path):
    out = tmp_path / "out"
    runtime.export(GRAPHS, out, arch=ARCH)
    shutil.copytree(out, tmp_path / "junk")
    (tmp_path / "junk" / "notes.txt").write_text("not an export's")
    with pytest.raises(TilefishLockError, match=r"has files an export does not write \(notes.txt\)"):
        runtime.write_lock(tmp_path / "junk", tmp_path / "x.lock.json")
    runtime.export([lt_norm], out, arch=90)  # another architecture merged into the manifest
    with pytest.raises(TilefishLockError, match=r"has entries for \['sm_103', 'sm_90'\]: a lock is of one device"):
        runtime.write_lock(out, tmp_path / "x.lock.json")
    with pytest.raises(TilefishLockError, match="has no manifest.json"):
        runtime.write_lock(tmp_path / "nothing", tmp_path / "x.lock.json")
    # one graph exported over another's directory: the manifest keeps the other's entries, and its fusion report stays
    runtime.export(lt_conv, tmp_path / "over", arch=ARCH)
    runtime.export(lt_mlp, tmp_path / "over", arch=ARCH, overwrite=True)
    with pytest.raises(TilefishLockError, match=r"has entries no plan of the directory launches \(fused_[0-9a-f]+, lt_axpy, lt_conv1d.T128, lt_conv1d.T64\): they are left"):
        runtime.write_lock(tmp_path / "over", tmp_path / "x.lock.json")
    # an export whose regions were not verified (no device of the architecture: the export warns and records why)
    gpu.setattr(_planrun, "_verify_fusion", lambda g, p, cap, verify: {r.index: {"skipped": "no CUDA device"} for r in _fusion.fused(g).fused_regions} if _fusion.has_arithmetic(g) else None)
    runtime.export(GRAPHS, tmp_path / "skipped", arch=ARCH)
    with pytest.raises(TilefishLockError, match=r"the fused regions of 'lt_.*' were not verified by the export \(no CUDA device\)"):
        runtime.write_lock(tmp_path / "skipped", tmp_path / "x.lock.json")
    assert not (tmp_path / "x.lock.json").exists()



# -- what chose each implementation: the lock's selections ----------------------------------------------------------------------------------------

LTK = """from fake_jit import jit


@jit
def rows_a(x, y, n_rows, BLOCK_T):
    return (x, y, n_rows, BLOCK_T)


@jit
def rows_b(x, y, n_rows, BLOCK_T):
    return (x + 0, y, n_rows, BLOCK_T)
"""

TB = Dim("TB", buckets=[64, 4096])
SMALL = tilefish.config(num_warps=2, BLOCK_T=32)
BIG = tilefish.config(num_warps=8, num_stages=2, BLOCK_T=128)
CONFIG = {"id": 21, "tile_id": 15, "stages_id": 18, "splitk_num": 1, "reduction_scheme": 0, "cta_swizzling": 0, "custom_option": 0, "inner_shape_id": 0, "cluster_shape_id": 0}


@pytest.fixture
def ltk(fake, tmp_path, monkeypatch):
    """The fake Triton kernels of :func:`lt_rows` in a module ``ltk`` of their own."""
    d = tmp_path / "kernels"
    d.mkdir()
    (d / "ltk.py").write_text(LTK)
    monkeypatch.syspath_prepend(str(d))
    sys.modules.pop("ltk", None)
    importlib.invalidate_caches()
    linecache.clearcache()
    yield
    sys.modules.pop("ltk", None)


def lt_rows():
    """An implementation per architecture (a fallback for any other), each with a configuration per bucket (the sm_120 one and the fallback: their
    own for every bucket)."""

    @tilefish.extern(
        by_arch={
            "sm_103": tilefish.impl(triton="ltk:rows_a", num_warps=4, by_bucket=lambda TB: SMALL if TB == 64 else BIG),
            "sm_120": tilefish.impl(triton="ltk:rows_b", num_warps=2, by_bucket=lambda TB: None),
        },
        fallback=tilefish.impl(triton="ltk:rows_a", num_warps=4, by_bucket=lambda TB: None),
        grid=lambda TB, BLOCK_T: (tilefish.cdiv(TB, BLOCK_T),),
        name="lt_rows",
    )
    def lt_rows(x: Tensor[TB, 128, f32], y: Out[Tensor[TB, 128, f32]], n_rows: TB, BLOCK_T: const = 16): ...

    return lt_rows


def lt_up_table(config_64=CONFIG):
    """``lt_up`` with its algorithms imported: a table for the device of the lock, its rows the nine attributes."""
    table = AlgoTable("sm_103", SMS, CUBLASLT, {(32, 512, 256, True): CONFIG, (64, 512, 256, True): config_64})

    @tilefish.library("lt_up_t", acc=f32, impl="cublaslt.gemm_bias", algos=table)
    def lt_up_t(a: Tensor[M, 256, bf16], b: Tensor[512, 256, bf16], bias: Tensor[512, bf16]) -> Tensor[M, 512, bf16]: ...

    return lt_up_t


def test_selection_json_says_what_chose_each_implementation_and_is_held_by_the_lock(fake, monkeypatch, tmp_path):
    gpu_dir, lock, doc = lock_on_gpu(monkeypatch, tmp_path)
    sel_doc = json.loads((gpu_dir / "selection.json").read_text())
    assert sel_doc["schema"] == "tilefish.selection.v1"
    sel = sel_doc["selections"]["sm_103"]
    assert sorted(sel) == sorted(["lt_axpy", "lt_conv1d", "lt_down", "lt_norm", "lt_up", *(n for n in sel if n.startswith("fused_"))]) and len(sel) == 7
    # a kernel tilefish generated: its warps by the row template's rule (the kernel declares none)
    assert sel["lt_norm"]["candidates"] == {
        "generated": {"kernel": "lowered test_locked_export:lt_norm, template row, lowering 1", "launch": "grid (M,), 1 warp, 3 stages; D=256 BLOCK_D=256"}
    }
    assert sel["lt_norm"]["chosen"] == [{"at": "every call", "candidate": "generated", "chosen_by": "rule:row.warps", "entries": ["lt_norm"]}]
    # a prebuilt PTX with no alternative: the graph's code called it
    assert sel["lt_axpy"]["chosen"][0]["chosen_by"] == "call" and sel["lt_axpy"]["candidates"]["declared"]["kernel"].startswith("ptx tf_k (sha256 ")
    # cuBLASLt: the heuristic and what it is asked; each pin's nine attributes match pins[pid].config in the lock
    up = sel["lt_up"]
    assert up["candidates"] == {
        "heuristic": {
            "asks": "cuBLASLt's heuristic, the first of 8 answers, 16-byte alignment, within 8519680 B of workspace, no split-K (a bias or an epilogue)",
            "posture": "tilefish",
        }
    }
    assert [(g["at"], g["chosen_by"], g["entries"]) for g in up["chosen"]] == [("M=32", "heuristic:tilefish", ["lt_up.M32"]), ("M=64", "heuristic:tilefish", ["lt_up.M64"])]
    for g in up["chosen"]:
        pid = doc["library"]["lt_up"]["entries"][g["entries"][0]]
        assert g["config"] == doc["pins"][pid]["config"] == algo_fakes.decode(doc["pins"][pid]["algo"])
    assert up["problem"] == "a: Tensor[M, 256, bf16], b: Tensor[512, 256, bf16], bias: Tensor[512, bf16] -> Tensor[M, 512, bf16]; layout TN, f32 accumulate, epilogue bias"
    assert sel["lt_down"]["problem"].endswith("epilogue relu_bias, beta 1")
    # cuDNN: the pin read with the names of its knobs, the buckets that took the same pin together
    assert sel["lt_conv1d"]["chosen"] == [
        {"at": "T=64, T=128", "candidate": "heuristic", "chosen_by": "heuristic:instant", "entries": ["lt_conv1d.T64", "lt_conv1d.T128"], "pin": "engine 7: SWIZZLE=2 USE_TEX=0"}
    ]
    # the fused regions: what made them, and the rule of their warps
    fused = {n: r for n, r in sel.items() if n.startswith("fused_")}
    assert sorted(r["made_by"] for r in fused.values()) == ["rule:fusion.v2, lt_conv region 0 (cast, mul)", "rule:fusion.v2, lt_mlp region 0 (cast, silu, cast)"]
    assert all(r["chosen"][0]["chosen_by"] == "rule:elementwise.warps" for r in fused.values())
    # the locked export writes the exact same selection.json on CPU, verified by files["selection.json"]
    runtime.export(GRAPHS, tmp_path / "cpu", lock=lock)
    assert (tmp_path / "cpu" / "selection.json").read_bytes() == (gpu_dir / "selection.json").read_bytes()


def test_a_choice_per_architecture_and_per_bucket_reads_as_declared(ltk, monkeypatch, tmp_path):
    op = lt_rows()
    gpu_dir, lock, doc = lock_on_gpu(monkeypatch, tmp_path, ops=[op])
    rec = json.loads((gpu_dir / "selection.json").read_text())["selections"]["sm_103"]["lt_rows"]
    assert rec["candidates"] == {
        "fallback": {
            "by_bucket": {"4 warps, 3 stages, grid (cdiv(TB, 16),); BLOCK_T=16": "TB=64, TB=4096"},
            "for": "any other architecture (the fallback)",
            "kernel": "triton ltk:rows_a",
            "launch": "grid (cdiv(TB, 16),), 4 warps, 3 stages; BLOCK_T=16",
        },
        "sm_103": {
            "by_bucket": {"2 warps, 3 stages, grid (cdiv(TB, 32),); BLOCK_T=32": "TB=64", "8 warps, 2 stages, grid (cdiv(TB, 128),); BLOCK_T=128": "TB=4096"},
            "for": "sm_103",
            "kernel": "triton ltk:rows_a",
            "launch": "grid (cdiv(TB, 16),), 4 warps, 3 stages; BLOCK_T=16",
        },
        "sm_120": {
            "by_bucket": {"2 warps, 3 stages, grid (cdiv(TB, 16),); BLOCK_T=16": "TB=64, TB=4096"},
            "for": "sm_120",
            "kernel": "triton ltk:rows_b",
            "launch": "grid (cdiv(TB, 16),), 2 warps, 3 stages; BLOCK_T=16",
        },
    }
    assert rec["chosen"] == [
        {"at": "TB=64", "candidate": "sm_103", "chosen_by": "by_arch, by_bucket", "config": "2 warps, 3 stages, grid (cdiv(TB, 32),); BLOCK_T=32", "entries": ["lt_rows.TB64"]},
        {"at": "TB=4096", "candidate": "sm_103", "chosen_by": "by_arch, by_bucket", "config": "8 warps, 2 stages, grid (cdiv(TB, 128),); BLOCK_T=128", "entries": ["lt_rows.TB4096"]},
    ]
    runtime.export([op], tmp_path / "cpu", lock=lock)
    assert files_of(tmp_path / "cpu") == files_of(gpu_dir)
    # on another architecture, the implementation declared for it, or the fallback
    for arch, candidate in ((120, "sm_120"), (90, "fallback")):
        runtime.export([op], tmp_path / f"sm_{arch}", arch=arch)
        got = json.loads((tmp_path / f"sm_{arch}" / "selection.json").read_text())["selections"][f"sm_{arch}"]["lt_rows"]["chosen"]
        assert [(g["at"], g["candidate"], g["chosen_by"]) for g in got] == [("TB=64, TB=4096", candidate, "by_arch, by_bucket")]
    # changing selection.json's hash in the lock is refused
    with pytest.raises(TilefishLockError, match=r"a file the export wrote, 'selection.json', is not the lock's"):
        runtime.export([op], tmp_path / "edited", lock=edited(lock, tmp_path, lambda d: d["files"].update({"selection.json": "0" * 64})))


def test_a_declared_cublaslt_configuration_is_held_to_its_table_and_a_heuristic_one_to_the_lock(fake, monkeypatch, tmp_path):
    ops = [lt_up_table(), lt_up]
    gpu_dir, lock, doc = lock_on_gpu(monkeypatch, tmp_path, ops=ops)
    sel = json.loads((gpu_dir / "selection.json").read_text())["selections"]["sm_103"]
    rec = sel["lt_up_t"]
    assert rec["candidates"] == {"algos": {"tables": ["sm_103 with 30 SMs, cuBLASLt 120804"]}}
    assert rec["chosen"] == [{"at": "M=32, M=64", "candidate": "algos", "chosen_by": "algos", "config": CONFIG, "entries": ["lt_up_t.M32", "lt_up_t.M64"]}]
    assert sel["lt_up"]["chosen"][0]["chosen_by"] == "heuristic:tilefish"
    # both M=32 and M=64 of lt_up_t share the same algo+config -> 1 deduplicated pin in doc["pins"]
    t_pid = doc["library"]["lt_up_t"]["entries"]["lt_up_t.M32"]
    assert doc["library"]["lt_up_t"]["entries"]["lt_up_t.M64"] == t_pid
    runtime.export(ops, tmp_path / "cpu", lock=lock)
    assert files_of(tmp_path / "cpu") == files_of(gpu_dir)
    # a declared configuration is the table's: a tampered config in pins is refused before writing
    bad = edited(lock, tmp_path, lambda d: d["pins"][t_pid]["config"].update(tile_id=16))
    with pytest.raises(TilefishLockError, match=r"records cuBLASLt configuration .* for 'lt_up_t.M32', and the declaration's algos= table gives"):
        runtime.export(ops, tmp_path / "a", lock=bad)
    assert not (tmp_path / "a").exists()
    # a heuristic's is what cuBLASLt read on the device: no locked export can read it again, and selection.json's sha256 holds the lock to it
    h_pid = doc["library"]["lt_up"]["entries"]["lt_up.M32"]
    bad = edited(lock, tmp_path, lambda d: d["pins"][h_pid]["config"].update(tile_id=16))
    with pytest.raises(TilefishLockError, match=r"a file the export wrote, 'selection.json', is not the lock's"):
        runtime.export(ops, tmp_path / "b", lock=bad)
    # on the device, a declared configuration cuBLASLt reads back as another is refused: the selection would not say what runs
    with monkeypatch.context() as m:
        m.setattr(_library, "build_library", lambda spec, *, arch, canary=False, device_index=None: _library.BuiltLibrary(spec, f"sm_{arch}", algo_fakes.encode({**CONFIG, "stages_id": 9}), CUBLASLT, SMS))
        m.setattr(_selection, "decode_algo", algo_fakes.decode)
        with pytest.raises(TilefishBuildError, match=r"'lt_up_t.M32': cuBLASLt encodes the configuration its algos= table declares, .* as an algorithm that it reads back as .*'stages_id': 9"):
            runtime.export([lt_up_table()], tmp_path / "c", arch=ARCH)


def test_old_lock_schemas_and_missing_selection_json_are_refused(fake, monkeypatch, tmp_path):
    gpu_dir, lock, doc = lock_on_gpu(monkeypatch, tmp_path)
    for old in ("tilefish.lock.v1", "tilefish.lock.v2"):
        with pytest.raises(TilefishLockError, match=rf"is a {old} lock, and this tilefish reads tilefish.lock.v3.*re-lock"):
            runtime.export(GRAPHS, tmp_path / old, lock=edited(lock, tmp_path, lambda d, old=old: d.update(schema=old)))
    # an export directory without its selection.json (an older export's, or a file removed) is not locked
    (gpu_dir / "selection.json").unlink()
    with pytest.raises(TilefishLockError, match=r"has no selection.json: an export of this tilefish writes one"):
        runtime.write_lock(gpu_dir, tmp_path / "x.lock.json")


def test_tilefish_lock_cli_write_inspect_and_diff(fake, monkeypatch, tmp_path, capsys):
    gpu_dir, lock, doc = lock_on_gpu(monkeypatch, tmp_path)
    cli_lock = tmp_path / "cli.lock.json"
    assert _lock.main(["write", str(gpu_dir), str(cli_lock)]) == 0
    assert cli_lock.read_bytes() == lock.read_bytes()
    out = capsys.readouterr().out
    assert "sm_103" in out and "pins" in out
    assert _lock.main(["inspect", str(cli_lock)]) == 0
    inspected = capsys.readouterr().out
    assert "tilefish.lock.v3" in inspected and "pins:" in inspected and "SWIZZLE=2" in inspected
    assert _lock.main(["diff", str(lock), str(cli_lock)]) == 0
    mutated = edited(lock, tmp_path, lambda d: d["digests"].update(manifest="0" * 64), name="mut.lock.json")
    assert _lock.main(["diff", str(lock), str(mutated)]) == 1
    assert "digests.manifest" in capsys.readouterr().out
    assert _lock.main(["inspect", str(tmp_path / "nonexistent.lock.json")]) == 2


@tilefish.library("lt_gemm", acc=f32, impl="cublaslt.gemm")
def lt_gemm(a: Tensor[M, 256, bf16], b: Tensor[512, 256, bf16]) -> Tensor[M, 512, bf16]: ...


@tilefish.graph(fusion=tilefish.fusion(epilogues="library"))
def lt_epilogue(x: Tensor[M, 256, bf16], w: Tensor[512, 256, bf16], bias: Tensor[512, bf16]):
    return (lt_gemm(x, w).to(f32) + bias.to(f32)).to(bf16)  # a GEMM and the bias after it: one cublaslt.matmul with the bias epilogue


def test_an_operator_tilefish_made_says_what_made_it(fake, monkeypatch, tmp_path):
    gpu_dir, lock, doc = lock_on_gpu(monkeypatch, tmp_path, ops=lt_epilogue)
    sel = json.loads((gpu_dir / "selection.json").read_text())["selections"]["sm_103"]
    rec = sel["lt_gemm__bias"]
    assert rec["made_by"] == "rule:fusion.library-epilogue, lt_epilogue: lt_gemm and the bias after it"
    assert [g["chosen_by"] for g in rec["chosen"]] == ["heuristic:tilefish", "heuristic:tilefish"] and "lt_gemm" not in sel
    assert rec["problem"].endswith("layout TN, f32 accumulate, epilogue bias")
    assert list(doc["library"]) == ["lt_gemm__bias"]
    runtime.export(lt_epilogue, tmp_path / "cpu", lock=lock)
    assert files_of(tmp_path / "cpu") == files_of(gpu_dir)
