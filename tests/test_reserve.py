"""The file that asks other programs to leave room on the card: what a reader sees, and that a dead service asks nothing."""

import fcntl
import os
import subprocess
import sys
from pathlib import Path

import pytest

import reserve

CARD = "0000:0D:00.0"


def read(path: Path) -> str | None:
    """As a reader does: None when nobody holds the lock."""
    with open(path) as file:
        try:
            fcntl.flock(file, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return file.read()
    return None


@pytest.fixture
def path(tmp_path):
    return tmp_path / "reserve"


def test_reader_sees_process_size_and_card(path):
    held = reserve.Reserve(path)
    assert read(path) == ""

    held.hold(12.5, CARD)
    assert read(path) == f"{os.getpid()} 12800 {CARD}\n"
    held.hold(0.5, CARD)
    assert read(path) == f"{os.getpid()} 512 {CARD}\n", "a shorter text must not keep the end of the longer one"

    held.withdraw()
    assert read(path) == ""


def test_killed_service_asks_nothing(path):
    script = f"import os, reserve; reserve.Reserve({str(path)!r}).hold(4, {CARD!r}); os.kill(os.getpid(), 9)"
    subprocess.run([sys.executable, "-c", script], cwd=Path(reserve.__file__).parent, check=False)
    assert CARD in path.read_text()
    assert read(path) is None
