"""CorridorKey's own Python, for the tests that need it."""

import os
import subprocess
from pathlib import Path

import pytest

INSTALL = Path(os.environ.get("CORRIDORKEY_DIR") or Path.home() / ".local/share/klecks/corridorkey")
PYTHON = INSTALL / ".venv/bin/python"
LOOP = Path(__file__).parents[1] / "klecks_key"
ENVIRONMENT = os.environ | {"PYTHONPATH": f"{INSTALL}:{LOOP}", "CORRIDORKEY_DIR": str(INSTALL), "PYTHONDONTWRITEBYTECODE": "1"}

needs_install = pytest.mark.skipif(not PYTHON.exists(), reason="CorridorKey is not set up")


def python(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([PYTHON, *args], capture_output=True, text=True, env=ENVIRONMENT, timeout=300)
