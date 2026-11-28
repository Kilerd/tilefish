"""Coupled (explicit) multi-dim buckets and unused weight pruning (`prune_weights=True`)."""

import copy
import json

import plan_fakes
import pytest
from fake_torch import FakeTensor
from test_planrun import FakeBackend, FakeProvider

import tilefish
from tilefish import (
    Dim,
    Tensor,
    TilefishDeclarationError,
    TilefishManifestError,
    TilefishPlanError,
    TilefishPreconditionError,
    f32,
)
from tilefish import _plan
from tilefish._planrun import PlanRunner, weighted

F = Dim("F", buckets=[64, 128, 256])
Q = Dim("Q", buckets=[2, 4, 8])
U = Dim("U", divisible_by=16)


@tilefish.kernel
def scale_f(x: Tensor[F, 64, f32]) -> Tensor[F, 64, f32]:
    return x * x


@tilefish.kernel
def scale_q(q: Tensor[Q, 64, f32]) -> Tensor[Q, 64, f32]:
    return q + q


@tilefish.kernel
def scale_u(x: Tensor[U, 64, f32]) -> Tensor[U, 64, f32]:
    return x + x


@tilefish.kernel
def add_static(x: Tensor[16, 64, f32], w: Tensor[16, 64, f32]) -> Tensor[16, 64, f32]:
    return x + w


@tilefish.graph(inputs=("x", "q"))
def coupled_graph(x: Tensor[F, 64, f32], q: Tensor[Q, 64, f32]):
    return scale_f(x), scale_q(q)


@tilefish.graph(inputs=("x",))
def unbucketed_graph(x: Tensor[U, 64, f32]):
    return scale_u(x)


def tensors(**shapes):
    out, base = {}, 1 << 36
    for name, shape in shapes.items():
        out[name] = FakeTensor(shape, "f32", base)
        base += 1 << 32
    return out


# -- coupled / explicit multi-dim buckets -----------------------------------------------------------------------------------------------


def test_explicit_coupled_buckets_emit_bucket_mode_and_only_requested_combos():
    p = tilefish.plan(coupled_graph, [{"F": 64, "Q": 2}, {"F": 128, "Q": 4}])
    assert p.explicit_buckets is True
    assert p.doc["bucket_mode"] == "explicit"
    assert p.dims == {"F": (64, 128), "Q": (2, 4)}
    assert p.buckets() == [{"F": 64, "Q": 2}, {"F": 128, "Q": 4}]
    _plan.validate_doc(p.doc, made=True)


def test_explicit_buckets_deduplicate_sort_and_accept_dim_keys():
    a = tilefish.plan(coupled_graph, [{"Q": 4, "F": 128}, {"F": 64, "Q": 2}, {"F": 64, "Q": 2}])
    b = tilefish.plan(coupled_graph, [{F: 64, Q: 2}, {F: 128, Q: 4}])
    assert a.doc == b.doc
    assert a.digest == b.digest
    assert a.buckets() == [{"F": 64, "Q": 2}, {"F": 128, "Q": 4}]


def test_explicit_buckets_matching_full_cartesian_omit_bucket_mode():
    explicit = tilefish.plan(
        coupled_graph,
        [{"F": 64, "Q": 2}, {"F": 64, "Q": 4}, {"F": 128, "Q": 2}, {"F": 128, "Q": 4}],
    )
    cartesian = tilefish.plan(coupled_graph, {"F": [64, 128], "Q": [2, 4]})
    assert explicit.explicit_buckets is False
    assert "bucket_mode" not in explicit.doc
    assert explicit.doc == cartesian.doc
    assert explicit.digest == cartesian.digest


def test_explicit_buckets_single_combo_is_cartesian_not_explicit():
    p = tilefish.plan(coupled_graph, [{"F": 64, "Q": 2}])
    assert p.explicit_buckets is False
    assert "bucket_mode" not in p.doc
    assert p.dims == {"F": (64,), "Q": (2,)}


@pytest.mark.parametrize(
    "bad_buckets, match",
    [
        ([], "non-empty list"),
        (["not-a-dict"], "must be a mapping"),
        ([{"F": 64}], "missing dimension"),
        ([{"F": 64, "Q": 2, "Z": 1}], "not dimensions"),
        ([{"F": 64, "Q": True}], "positive int"),
        ([{"F": 64, "Q": 0}], "positive int"),
        ([{"F": 64, "Q": 3}], "not declared on Q"),
        ([{F: 64, "F": 64, Q: 2}], "gives dimension 'F' twice"),
        ("bad", "buckets= maps dimension names"),
    ],
)
def test_malformed_explicit_buckets_are_refused(bad_buckets, match):
    with pytest.raises(TilefishPlanError, match=match):
        tilefish.plan(coupled_graph, bad_buckets)


def test_explicit_buckets_enforce_divisible_by():
    with pytest.raises(TilefishPlanError, match="divisible_by=16"):
        tilefish.plan(unbucketed_graph, [{"U": 24}])


def test_validate_doc_strictly_checks_bucket_mode_and_explicit_invariants():
    base = tilefish.plan(coupled_graph, [{"F": 64, "Q": 2}, {"F": 128, "Q": 4}]).doc
    _plan.validate_doc(base, made=True)

    # unknown bucket_mode value
    for bad in ("cartesian", True, None, 1):
        d = copy.deepcopy(base)
        d["bucket_mode"] = bad
        with pytest.raises(TilefishManifestError, match="bucket_mode is the string 'explicit'"):
            _plan.validate_doc(d, made=True)

    # out-of-order buckets
    d = copy.deepcopy(base)
    d["buckets"] = list(reversed(d["buckets"]))
    with pytest.raises(TilefishManifestError, match="strictly increasing lexicographic order"):
        _plan.validate_doc(d, made=True)

    # duplicate bucket
    d = copy.deepcopy(base)
    d["buckets"].append(copy.deepcopy(d["buckets"][-1]))
    with pytest.raises(TilefishManifestError, match="strictly increasing lexicographic order"):
        _plan.validate_doc(d, made=True)

    # unused dim value in dims
    d = copy.deepcopy(base)
    d["dims"]["F"] = [64, 128, 256]
    with pytest.raises(TilefishManifestError, match="appear in no explicit bucket"):
        _plan.validate_doc(d, made=True)

    # bucket_mode="explicit" on a full Cartesian plan must be refused
    full = tilefish.plan(coupled_graph, {"F": [64, 128], "Q": [2, 4]}).doc
    full["bucket_mode"] = "explicit"
    with pytest.raises(TilefishManifestError, match="strict subset"):
        _plan.validate_doc(full, made=True)


def test_runner_accepts_planned_coupled_buckets_and_refuses_unplanned_cross_combo():
    p = tilefish.plan(coupled_graph, [{"F": 64, "Q": 2}, {"F": 128, "Q": 4}])
    runner = PlanRunner(p, FakeProvider(), FakeBackend())

    t = tensors(x1=(64, 64), q1=(2, 64), x2=(128, 64), q2=(4, 64))
    y1, z1 = runner.run((t["x1"], t["q1"]), {})
    assert (y1.shape, z1.shape) == ((64, 64), (2, 64))
    y2, z2 = runner.run((t["x2"], t["q2"]), {})
    assert (y2.shape, z2.shape) == ((128, 64), (4, 64))

    # F=64 and Q=4 are individually in dims, but (64, 4) is NOT a planned bucket
    with pytest.raises(TilefishPreconditionError, match="is not one of the buckets") as exc:
        runner.run((t["x1"], t["q2"]), {})
    assert exc.value.kind == "bucket"


def test_explicit_buckets_roundtrip_through_export_load_plan_and_rust_native(tmp_path):
    p = tilefish.plan(coupled_graph, [{"F": 64, "Q": 2}, {"F": 128, "Q": 4}])
    exported = plan_fakes.export(p, tmp_path / "coupled")
    on_disk = json.loads((tmp_path / "coupled" / "plan.json").read_text())
    assert on_disk["bucket_mode"] == "explicit"
    loaded = _plan.load_plan(tmp_path / "coupled", coupled_graph, pin=exported.digest)
    assert loaded.explicit_buckets is True
    assert loaded.buckets() == [{"F": 64, "Q": 2}, {"F": 128, "Q": 4}]
    assert loaded._native is not None
    assert loaded._native.explicit_buckets is True


# -- unused weight pruning --------------------------------------------------------------------------------------------------------------


@tilefish.graph(inputs=("x",), weights=("w_unused", "w_used"), prune_weights=True)
def pruned_leading(w_unused: Tensor[16, 64, f32], x: Tensor[16, 64, f32], w_used: Tensor[16, 64, f32]):
    return add_static(x, w_used)


@tilefish.graph(inputs=("x",), weights=("w_used", "w_unused"), prune_weights=False)
def unpruned_trailing(x: Tensor[16, 64, f32], w_used: Tensor[16, 64, f32], w_unused: Tensor[16, 64, f32]):
    return add_static(x, w_used)


@tilefish.graph(inputs=("x", "unused_in"), weights=("w_used", "w_returned", "w_unused"), prune_weights=True)
def pruned_keeps_inputs_and_returned_weights(
    x: Tensor[16, 64, f32],
    unused_in: Tensor[16, 64, f32],
    w_used: Tensor[16, 64, f32],
    w_returned: Tensor[16, 64, f32],
    w_unused: Tensor[16, 64, f32],
):
    return add_static(x, w_used), w_returned


def test_prune_weights_drops_only_unreferenced_weights():
    p_pruned = tilefish.plan(pruned_leading)
    assert p_pruned.weights == ["w_used"]
    assert "w_unused" not in [b["name"] for b in p_pruned.buffers]
    assert p_pruned.roles_declared is True
    _plan.validate_doc(p_pruned.doc, made=True)

    # plan(..., prune_weights=False) overrides decorator default
    p_kept = tilefish.plan(pruned_leading, prune_weights=False)
    assert p_kept.weights == ["w_unused", "w_used"]

    # plan(..., prune_weights=True) prunes even when decorator has default False
    p_default = tilefish.plan(unpruned_trailing)
    assert p_default.weights == ["w_used", "w_unused"]
    p_override = tilefish.plan(unpruned_trailing, prune_weights=True)
    assert p_override.weights == ["w_used"]

    # unused inputs and returned weights are preserved
    p_mixed = tilefish.plan(pruned_keeps_inputs_and_returned_weights)
    names = [b["name"] for b in p_mixed.buffers]
    assert "unused_in" in names
    assert "w_used" in names
    assert "w_returned" in names
    assert "w_unused" not in names
    assert p_mixed.weights == ["w_used", "w_returned"]


def test_prune_weights_rejects_non_bool():
    with pytest.raises(TilefishDeclarationError, match="prune_weights= is True or False"):

        @tilefish.graph(prune_weights=1)  # type: ignore[arg-type]
        def bad(x: Tensor[16, 64, f32], w: Tensor[16, 64, f32]):
            return add_static(x, w)

    with pytest.raises(TilefishPlanError, match="prune_weights= is True, False or None"):
        tilefish.plan(unpruned_trailing, prune_weights="yes")  # type: ignore[arg-type]


def test_runner_and_weighted_run_work_seamlessly_with_pruned_weights():
    p = tilefish.plan(pruned_leading)
    runner = PlanRunner(p, FakeProvider(), FakeBackend())
    t = tensors(w_unused=(16, 64), x=(16, 64), w_used=(16, 64))

    # Full positional signature call still works (matches reference mode)
    assert runner.run((t["w_unused"], t["x"], t["w_used"]), {}).shape == (16, 64)
    # Keyword call omitting pruned weight also works
    assert runner.run((), {"x": t["x"], "w_used": t["w_used"]}).shape == (16, 64)

    # WeightedRun only asks for surviving weights (w_used), and runs/captures with only inputs (x)
    with pytest.raises(TilefishPreconditionError, match="w_unused is not one"):
        weighted(runner, {"w_used": t["w_used"], "w_unused": t["w_unused"]})

    wr = weighted(runner, {"w_used": t["w_used"]})
    assert list(wr.weights) == ["w_used"]
    assert wr.run(t["x"]).shape == (16, 64)
    cap = wr.capture(t["x"])
    assert cap.outputs.shape == (16, 64)


def test_pruned_weights_roundtrip_through_export_load_plan_and_rust_native(tmp_path):
    p = tilefish.plan(pruned_leading)
    exported = plan_fakes.export(p, tmp_path / "pruned")
    loaded = _plan.load_plan(tmp_path / "pruned", pruned_leading, pin=exported.digest)
    assert loaded.weights == ["w_used"]
    assert loaded._native is not None
    assert [b["name"] for b in loaded._native.buffers if b["role"] == "weight"] == ["w_used"]
