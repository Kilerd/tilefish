from importlib.metadata import version
from pathlib import Path
import tomllib

import tilefish


def test_version_matches_the_package_metadata():
    assert tilefish.__version__ == version("tilefish")


def test_python_and_rust_versions_are_aligned():
    root = Path(__file__).resolve().parents[2]
    py_ver = tomllib.loads((root / "python" / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    py_ext_ver = tomllib.loads((root / "crates" / "tilefish-py" / "Cargo.toml").read_text(encoding="utf-8"))[
        "package"
    ]["version"]
    rs_ver = tomllib.loads((root / "crates" / "tilefish" / "Cargo.toml").read_text(encoding="utf-8"))["package"][
        "version"
    ]
    assert tilefish.__version__ == py_ver == py_ext_ver == rs_ver
