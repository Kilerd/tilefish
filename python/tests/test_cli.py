"""CPU unit tests for the unified ``tilefish`` CLI (:mod:`tilefish.cli`)."""

import json
import subprocess
import sys

import pytest

import tilefish
from tilefish import cli
from test_locked_export import GRAPHS, fake, lock_on_gpu, lt_mlp  # noqa: F401


def test_version_and_help(capsys):
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    for cmd in ("version", "verify", "lock", "advise", "profile", "explain", "perf"):
        assert cmd in out

    assert cli.main(["--version"]) == 0
    assert tilefish.__version__ in capsys.readouterr().out

    assert cli.main(["version", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["tilefish"] == tilefish.__version__
    assert doc["lock_schema"] == "tilefish.lock.v3"
    assert isinstance(doc["compiler_recipe"], int) and doc["compiler_recipe"] >= 1
    assert "verify" in doc["commands"]

    assert cli.main(["not-a-command"]) == 2
    assert "unknown command" in capsys.readouterr().err


def test_verify_plan_set_pin_lock_and_failures(fake, monkeypatch, tmp_path, capsys):
    gpu_dir, lock, doc = lock_on_gpu(monkeypatch, tmp_path)

    # Plain verify (JSON + text)
    assert cli.main(["verify", str(gpu_dir), "--json"]) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["ok"] is True
    assert res["kind"] == "plan_set"
    assert res["manifest_digest"] == doc["digests"]["manifest"]
    assert res["set_digest"] == doc["digests"]["set"]
    assert res["lock_verified"] is False

    # Verify with matching --pin and --lock
    assert cli.main(["verify", str(gpu_dir), "--pin", doc["digests"]["set"], "--lock", str(lock), "--json"]) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["ok"] is True and res["pin_verified"] is True and res["lock_verified"] is True

    # Mismatched --pin fails with exit 1
    assert cli.main(["verify", str(gpu_dir), "--pin", "0" * 64, "--json"]) == 1
    res = json.loads(capsys.readouterr().out)
    assert res["ok"] is False and "pin mismatch" in res["error"]

    # Tampered file fails --lock verification with exit 1
    (gpu_dir / "extra.txt").write_text("tamper")
    assert cli.main(["verify", str(gpu_dir), "--lock", str(lock), "--json"]) == 1
    res = json.loads(capsys.readouterr().out)
    assert res["ok"] is False and "extra.txt" in res["error"]

    # Missing directory fails with exit 2
    assert cli.main(["verify", str(tmp_path / "missing"), "--json"]) == 2
    res = json.loads(capsys.readouterr().out)
    assert res["ok"] is False


def test_lock_subcommand_json_and_text(fake, monkeypatch, tmp_path, capsys):
    gpu_dir, lock, doc = lock_on_gpu(monkeypatch, tmp_path)
    out_lock = tmp_path / "cli_out.lock.json"

    assert cli.main(["lock", "write", str(gpu_dir), str(out_lock), "--json"]) == 0
    w = json.loads(capsys.readouterr().out)
    assert w["schema"] == "tilefish.lock.v3"
    assert w["digests"]["set"] == doc["digests"]["set"]
    assert out_lock.read_bytes() == lock.read_bytes()

    assert cli.main(["lock", "inspect", str(out_lock), "--json"]) == 0
    insp = json.loads(capsys.readouterr().out)
    assert insp["device"]["arch"] == "sm_103"
    assert insp["counts"]["pins"] == len(doc["pins"])

    assert cli.main(["lock", "diff", str(lock), str(out_lock), "--json"]) == 0
    d_same = json.loads(capsys.readouterr().out)
    assert d_same == {"identical": True, "diff_count": 0, "paths": []}

    mutated = tmp_path / "mutated.lock.json"
    mdoc = json.loads(lock.read_text())
    mdoc["digests"]["manifest"] = "0" * 64
    mutated.write_text(json.dumps(mdoc, indent=1, sort_keys=True) + "\n")
    assert cli.main(["lock", "diff", str(lock), str(mutated), "--json"]) == 1
    d_diff = json.loads(capsys.readouterr().out)
    assert d_diff["identical"] is False and "digests.manifest" in d_diff["paths"]


def test_advise_subcommand_and_python_m_entrypoint(fake, monkeypatch, tmp_path, capsys):
    gpu_dir, _, _ = lock_on_gpu(monkeypatch, tmp_path, ops=lt_mlp)
    assert cli.main(["advise", str(gpu_dir), "--json"]) == 0
    adv = json.loads(capsys.readouterr().out)
    assert adv["graph"] == "lt_mlp"
    assert "candidates" in adv

    proc = subprocess.run([sys.executable, "-m", "tilefish", "version", "--json"], capture_output=True, text=True, check=True)
    sub_doc = json.loads(proc.stdout)
    assert sub_doc["tilefish"] == tilefish.__version__
