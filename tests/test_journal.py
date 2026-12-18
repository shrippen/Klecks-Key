"""The service's log file: what stands in it, that it stays small, and that keying goes on without it."""

import logging
import subprocess

import journal
import pytest
from harness import PATIENCE_S, connect, socket_of, start_python as start, until


@pytest.fixture
def state(tmp_path, monkeypatch):
    monkeypatch.setenv(journal.STATE_ENV, str(tmp_path / "state"))
    before = list(journal.log.handlers)
    yield tmp_path / "state"
    for handler in set(journal.log.handlers) - set(before):
        journal.log.removeHandler(handler)
        handler.close()


def test_a_service_that_cannot_begin_says_why(state, tmp_path):
    """CorridorKey is not installed there: clients only see that nobody answers."""
    (tmp_path / "torch.py").write_text("raise ImportError('no torch here')")
    assert start(tmp_path).wait(PATIENCE_S) != 0
    written = journal.path().read_text()
    assert "the service broke off" in written and "ImportError" in written


def test_the_stand_in_leaves_the_log_alone(state, tmp_path):
    proc = start(tmp_path, "--fake")
    try:
        with pytest.raises(Exception, match="timed out"):
            proc.wait(1)
    finally:
        proc.terminate()
        proc.wait()
    assert not journal.path().exists()


def test_the_log_stays_small(state, monkeypatch):
    monkeypatch.setattr(journal, "SIZE_LIMIT", 1000)
    monkeypatch.setattr(journal.log, "level", logging.INFO)
    journal.to_file()
    for number in range(200):
        journal.log.info("line %d of a long day", number)
    files = sorted(path.name for path in journal.path().parent.iterdir())
    assert files == ["service.log", "service.log.1", "service.log.2"]
    assert "line 199 " in journal.path().read_text()


def test_one_long_message_is_shortened(state):
    journal.to_file()
    journal.log.error("began %s ended", "x" * 2 * journal.SIZE_LIMIT)
    written = journal.path().read_text()
    assert len(written) < 2 * journal.MESSAGE_LIMIT and "began" in written and "ended" in written


def test_nobody_else_reads_it(state):
    journal.to_file()
    assert journal.path().parent.stat().st_mode & 0o777 == 0o700


KEEPER = """
class Keeper:
    loaded = True
    def __init__(self, reserve): pass
    def claim(self, job): pass
    def frame(self, job, pixels): return b"key"
    def park(self): pass
"""


def test_the_service_with_a_model_is_quiet_on_stderr(state, tmp_path):
    """Its jobs are in the file only; a pipe nobody reads would fill up and stop it."""
    (tmp_path / "keeper.py").write_text(KEEPER)  # found first, as the installation is
    proc = start(tmp_path, stderr=subprocess.PIPE)
    try:
        client = connect(socket_of(tmp_path))
        client.receive()
        client.send({"ask": "frame", "id": 5, "height": 1, "width": 1}, b"pixels")
        assert client.receive()[0]["status"] == "done"
        until(lambda: "frame id 5, width 1, height 1: done" in journal.path().read_text())
    finally:
        proc.terminate()
    assert proc.communicate()[1] == b""


def test_a_job_says_nothing_on_stderr(state, capfd):
    """A client that does not read it would stop the service once the pipe is full."""
    journal.to_stderr(journal.OnStderr.ERRORS)
    journal.log.info("a job")
    journal.log.error("a failure")
    said = capfd.readouterr().err
    assert "a failure" in said and "a job" not in said


def test_without_a_place_for_it(state):
    state.write_text("a file where the folder should be")
    journal.to_file()
