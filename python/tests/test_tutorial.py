"""``docs/en/guide/tutorial.md`` runs as written.

* Every code block with a ``title="path"`` is a file of ``python/examples/tutorial/`` (the blocks of one file, in order, joined by two blank
  lines), so the page and the files cannot drift apart.
* The steps that need no GPU (the IR, the generated Triton, the type errors, the extern's compile spec, the plan) are run from that directory,
  and print exactly the output the page shows.
* On a GPU (marked ``gpu``): the Python steps run in a copy of the directory, jit, export, replay, the weights bound once, the lock and the export
  from the lock with the GPU hidden, which writes the same files, and the attention block of step 13 with its taps. The Rust and C++ hosts are built by the workspace and were run by hand.
"""

import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys

import pytest
from conftest import REPO_ROOT

PAGE = REPO_ROOT / "docs" / "en" / "guide" / "tutorial.md"
FILES = REPO_ROOT / "python" / "examples" / "tutorial"
CPU_COMMAND = re.compile(r'python (errors\.py|-c "import (tilefish, )?model;.*")\Z')


def blocks() -> "list[tuple[str, str, str]]":
    """``(language, info, body)`` of every fenced code block of the page, in order."""
    if not PAGE.exists() or not FILES.is_dir():
        pytest.skip("the tutorial is not available (not running from a source checkout)")
    return re.findall(r"^```(\w+)([^\n]*)\n(.*?)^```", PAGE.read_text(encoding="utf-8"), re.S | re.M)


def test_every_titled_block_is_a_file_of_the_example():
    files: "dict[str, list[str]]" = {}
    for _, info, body in blocks():
        m = re.search(r'title="([^"]+)"', info)
        if m:
            files.setdefault(m.group(1), []).append(body.rstrip("\n"))
    assert set(files) >= {"model.py", "kernels.py", "errors.py", "data.py", "run.py", "export.py", "lock.py", "cpu_export.py",
                          "host/src/main.rs", "cpp/main.cpp",
                          "attention_kernel.py", "attention_block.py", "run_attention.py"}
    for name, parts in files.items():
        assert (FILES / name).read_text(encoding="utf-8") == "\n\n\n".join(parts) + "\n", f"{name}: the page's blocks are not the file"


def cpu_steps() -> "list[tuple[list[str], str]]":
    """``(commands, output)`` of every shell block of the page that needs no GPU, with the text block that follows it."""
    found, bs = [], blocks()
    for (lang, _, body), nxt in zip(bs, bs[1:]):
        commands = [c for c in body.strip().split("\n") if c.strip()]
        if lang == "sh" and nxt[0] == "text" and all(CPU_COMMAND.match(c) for c in commands):
            found.append((commands, nxt[2]))
    return found


def test_the_cpu_steps_print_what_the_page_shows():
    steps = cpu_steps()
    assert len(steps) == 4  # the IR and the Triton source, the type errors, the extern's spec, the plan
    for commands, expected in steps:
        out = ""
        for command in commands:
            argv = shlex.split(command)
            r = subprocess.run([sys.executable, *argv[1:]], cwd=FILES, capture_output=True, text=True, check=True)
            out += r.stdout
        assert out.rstrip() == expected.rstrip(), f"{commands}: the output is not the page's"


@pytest.mark.gpu
def test_the_gpu_steps_run(tmp_path):
    work = tmp_path / "tutorial"
    work.mkdir()
    for f in FILES.glob("*.py"):
        shutil.copy(f, work / f.name)

    def run(script, **env):
        r = subprocess.run([sys.executable, script], cwd=work, capture_output=True, text=True, env={**os.environ, **env})
        assert r.returncode == 0, f"{script}:\n{r.stdout}\n{r.stderr}"
        return r.stdout

    out = run("run.py")
    assert "proj alone, bytes equal to F.linear: True" in out
    out = run("export.py")
    assert "replay equals jit: True" in out and "weights bound once, same bytes: True" in out
    assert {p.name for p in (work / "data").iterdir()} == {"x.bin", "w_norm.bin", "w.bin", "b.bin", "y.bin"}
    assert "wrote block.lock.json" in run("lock.py")
    assert "same plan digest as the GPU export: True" in run("cpu_export.py", CUDA_VISIBLE_DEVICES="")
    gpu, cpu = work / "build", work / "build-cpu"
    names = sorted(p.name for p in gpu.iterdir())
    assert names == sorted(p.name for p in cpu.iterdir())
    assert all((gpu / n).read_bytes() == (cpu / n).read_bytes() for n in names)
    out = run("run_attention.py")  # step 13: the attention block, its taps against torch
    assert "qkv       t0   elements equal 1.0000" in out and "out_proj alone on torch's input, equal to F.linear: True" in out


def test_the_example_directory_has_only_the_page_s_files():
    blocks()  # skips outside a source checkout
    shown = {"model.py", "kernels.py", "errors.py", "data.py", "run.py", "export.py", "lock.py", "cpu_export.py",
             "attention_kernel.py", "attention_block.py", "run_attention.py"}
    assert {p.name for p in FILES.glob("*.py")} == shown
    assert pathlib.Path(FILES / "host" / "Cargo.toml").exists()  # the workspace's copy of `cargo new host && cargo add tilefish`
