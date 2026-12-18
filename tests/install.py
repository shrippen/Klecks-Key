"""CorridorKey's installation, for the tests that need the model: the environment the starter of `setup.sh` gives."""

import os
from pathlib import Path

import pytest

INSTALL = Path(os.environ.get("CORRIDORKEY_DIR") or Path.home() / ".local/share/klecks/corridorkey")
VENV = INSTALL / ".venv"
needs_install = pytest.mark.skipif(not (VENV / "pyvenv.cfg").exists(), reason="CorridorKey is not set up")


def python_env() -> dict:
    """What the starter sets: the interpreter's home and CorridorKey's code."""
    config = (VENV / "pyvenv.cfg").read_text().splitlines()
    home = next(line.removeprefix("home = ") for line in config if line.startswith("home = "))
    return {"CORRIDORKEY_DIR": str(INSTALL), "PYTHONHOME": str(Path(home).parent), "PYTHONPATH": str(INSTALL)}
