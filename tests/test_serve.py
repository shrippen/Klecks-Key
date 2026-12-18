"""The whole program as a process: `klecks-key --fake` with the stand-in keyer, and how it ends without torch."""

import os
import subprocess
import sys

import numpy as np
import pytest

from harness import PATIENCE_S, REPO, SERVICE_VERSION, connect, head, socket_of, start
from install import needs_install, python_env


def test_service_as_a_process(tmp_path):
    """A client that finds the socket must not be turned away while torch is imported; the example of PROTOCOL.md works."""
    proc = start(tmp_path, "--fake")
    path = socket_of(tmp_path)
    try:
        client = connect(path)
        assert head(client)["service"] == SERVICE_VERSION

        second = start(tmp_path, "--fake")
        assert second.wait(PATIENCE_S) == 0, "a second service must leave"
        plate = np.full((4, 6, 3), (0.1, 0.9, 0.1), np.float16)
        client.send({"ask": "frame", "id": 1, "height": 4, "width": 6}, plate.tobytes())
        answer, key = client.receive()
        assert answer == {"id": 1, "status": "done", "hint": False, "hint_strength": 0.95}
        assert np.frombuffer(key, np.float32).reshape(4, 6, 4)[..., 3].max() == 0

        example = [sys.executable, REPO / "klecks_key/example.py"]
        done = subprocess.run(example, env=os.environ | {"XDG_RUNTIME_DIR": str(tmp_path)}, capture_output=True, text=True)
        assert done.stdout == "alpha on the subject 1.00, on the screen 0.00\n", done.stderr

        proc.terminate()
        proc.wait(PATIENCE_S)
        assert not path.exists(), "an end from outside must clean up, too; a download would go on alone"
    finally:
        proc.terminate()
        proc.wait()


def test_the_stand_in_leaves_the_log_alone(tmp_path, monkeypatch):
    """Twin of the journal test: with `--fake` the log goes to stderr only."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    proc = start(tmp_path, "--fake")
    try:
        socket_of(tmp_path)
        with pytest.raises(subprocess.TimeoutExpired):
            proc.wait(1)
    finally:
        proc.terminate()
        proc.wait()
    assert not (tmp_path / "state").exists()


@needs_install
def test_a_service_that_cannot_begin_says_why(tmp_path):
    """Torch is not in the installation: clients only see that nobody answers, so the log says it."""
    state = tmp_path / "state"
    env = python_env() | {"CORRIDORKEY_DIR": str(tmp_path), "PYTHONPATH": "", "XDG_STATE_HOME": str(state)}
    proc = start(tmp_path, env=env, stderr=subprocess.PIPE)
    error = proc.communicate(timeout=PATIENCE_S * 12)[1]
    assert proc.returncode != 0
    written = (state / "klecks-key/service.log").read_text()
    assert "the service broke off" in written and "torch" in written
    assert b"torch" in error, "an error is also said on stderr"
