"""CPU tests for PlanRunner eager launch optimizations (no GPU required).

Covers:
1. `_directory_stamp` calls `entry.stat()` exactly once per file (no double stat).
2. `_replay_runner` skips directory scanning (`os.scandir`) on verified `pin=` cache hits,
   still reloads on new pin / `clear_caches()` / `trust_directory=True`.
3. `PlanRunner.__call__` and `prepare()` returning a reusable callable runner.
4. Lazy `TensorType` formatting in `_launch.bind_infos` / `_solve_one` (zero `TensorType.__repr__`
   calls on valid bindings; identical error messages on mismatches).
5. Single `inspect.Signature.bind` call in `PlanRunner._bind` (no duplicate bind via `bind_call`).
"""

import inspect
import os

import plan_fakes
import plan_model as pm
import pytest

import tilefish
from tilefish import TilefishManifestError, TilefishPreconditionError, _launch, _planrun
from tilefish.types import TensorType


@pytest.fixture
def exported_dir(tmp_path):
    directory = tmp_path / "plan"
    directory.mkdir()
    p = plan_fakes.export(tilefish.plan(pm.block), directory)
    yield directory, p
    _planrun.clear_caches()


def test_directory_stamp_stats_each_file_once(exported_dir, monkeypatch):
    directory, _ = exported_dir
    stat_calls = []
    real_scandir = os.scandir

    class CountingEntry:
        def __init__(self, entry):
            self._entry = entry
            self.name = entry.name

        def is_file(self):
            return self._entry.is_file()

        def stat(self):
            stat_calls.append(self._entry.name)
            return self._entry.stat()

    def counting_scandir(path):
        return [CountingEntry(e) for e in real_scandir(path)]

    monkeypatch.setattr(os, "scandir", counting_scandir)
    _, stamp = _planrun._directory_stamp(directory)
    file_count = len(stamp)
    assert file_count >= 2
    assert len(stat_calls) == file_count


def test_pinned_replay_runner_cache_hit_skips_scandir(exported_dir, monkeypatch):
    directory, p = exported_dir
    _planrun.clear_caches()

    scandir_calls = 0
    real_scandir = os.scandir

    def counting_scandir(path):
        nonlocal scandir_calls
        scandir_calls += 1
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", counting_scandir)

    # First call loads, verifies pin, and populates cache.
    runner = _planrun._replay_runner(pm.block, directory, p.digest, False)
    assert scandir_calls == 1

    # Subsequent calls with the same pin (Path or str) hit verified cache with 0 os.scandir calls.
    assert _planrun._replay_runner(pm.block, directory, p.digest, False) is runner
    assert _planrun._replay_runner(pm.block, str(directory), p.digest, False) is runner
    assert scandir_calls == 1

    # trust_directory=True still scans the directory to detect in-place edits.
    _planrun._replay_runner(pm.block, directory, None, True)
    assert scandir_calls == 2

    # Different pin misses verified cache and refuses after checking disk.
    with pytest.raises(TilefishManifestError, match="but the pin is"):
        _planrun._replay_runner(pm.block, directory, "0" * 64, False)
    assert scandir_calls >= 3

    # clear_caches() drops the verified pinned cache so the next call re-reads disk.
    _planrun.clear_caches()
    runner2 = _planrun._replay_runner(pm.block, directory, p.digest, False)
    assert runner2 is not runner
    assert scandir_calls >= 4


def test_lazy_type_repr_not_called_on_valid_bind_and_preserved_on_error(monkeypatch):
    repr_calls = 0
    real_repr = TensorType.__repr__

    def counting_repr(self):
        nonlocal repr_calls
        repr_calls += 1
        return real_repr(self)

    monkeypatch.setattr(TensorType, "__repr__", counting_repr)
    monkeypatch.setattr(TensorType, "__str__", counting_repr)

    sig = pm.block.signature
    infos = {
        "x": _launch.TensorInfo((64, pm.D_MODEL), "torch.bfloat16", 1 << 40, True, "cuda:0", 64 * pm.D_MODEL * 2, (pm.D_MODEL, 1), 2),
        "n": _launch.TensorInfo((), "torch.int32", 1 << 40, True, "cpu", 4, (), 4),
        "w_ln1": _launch.TensorInfo((pm.D_MODEL,), "torch.bfloat16", 1 << 41, True, "cuda:0", pm.D_MODEL * 2, (1,), 2),
        "w_qkv": _launch.TensorInfo((3 * pm.D_MODEL, pm.D_MODEL), "torch.bfloat16", 1 << 42, True, "cuda:0", 3 * pm.D_MODEL * pm.D_MODEL * 2, (pm.D_MODEL, 1), 2),
        "b_qkv": _launch.TensorInfo((3 * pm.D_MODEL,), "torch.bfloat16", 1 << 43, True, "cuda:0", 3 * pm.D_MODEL * 2, (1,), 2),
        "w_o": _launch.TensorInfo((pm.D_MODEL, pm.D_MODEL), "torch.bfloat16", 1 << 44, True, "cuda:0", pm.D_MODEL * pm.D_MODEL * 2, (pm.D_MODEL, 1), 2),
        "w_ln2": _launch.TensorInfo((pm.D_MODEL,), "torch.bfloat16", 1 << 45, True, "cuda:0", pm.D_MODEL * 2, (1,), 2),
        "w_up": _launch.TensorInfo((pm.D_FF, pm.D_MODEL), "torch.bfloat16", 1 << 46, True, "cuda:0", pm.D_FF * pm.D_MODEL * 2, (pm.D_MODEL, 1), 2),
        "w_down": _launch.TensorInfo((pm.D_MODEL, pm.D_FF), "torch.bfloat16", 1 << 47, True, "cuda:0", pm.D_MODEL * pm.D_FF * 2, (pm.D_FF, 1), 2),
    }
    dims = _launch.bind_infos("block", sig, infos)
    assert dims[pm.M] == 64
    assert repr_calls == 0

    # On mismatch, TensorType.__repr__ is evaluated lazily to produce the exact diagnostic.
    bad_infos = dict(infos)
    bad_infos["w_ln1"] = _launch.TensorInfo((pm.D_MODEL + 1,), "torch.bfloat16", 1 << 41, True, "cuda:0", (pm.D_MODEL + 1) * 2, (1,), 2)
    with pytest.raises(TilefishPreconditionError, match=r"argument 'w_ln1' \(Tensor\[D, bf16\]\): dimension 0 is 257, but the signature requires 256"):
        _launch.bind_infos("block", sig, bad_infos)
    assert repr_calls >= 1


def test_plan_runner_bind_calls_signature_bind_once(monkeypatch):
    from test_planrun import FakeBackend, FakeProvider, Weights

    be = FakeBackend()
    plan = tilefish.plan(pm.block)
    runner = _planrun.PlanRunner(plan, FakeProvider(), be)
    args = Weights(64).args()

    bind_calls = 0
    real_bind = inspect.Signature.bind

    def counting_bind(self, *a, **kw):
        nonlocal bind_calls
        bind_calls += 1
        return real_bind(self, *a, **kw)

    monkeypatch.setattr(inspect.Signature, "bind", counting_bind)
    runner._bind(args, {})
    assert bind_calls == 1


def test_plan_runner_is_callable_on_fake_backend():
    from test_planrun import FakeBackend, FakeProvider, Weights

    be = FakeBackend()
    plan = tilefish.plan(pm.block)
    runner = _planrun.PlanRunner(plan, FakeProvider(), be)
    runner.prepare(0)
    args = Weights(64).args()

    out = runner(*args)
    assert out.shape == (64, pm.D_MODEL)
    out2 = be.empty((64, pm.D_MODEL), "bf16", 0)
    assert runner(*args, outputs=out2) is out2
