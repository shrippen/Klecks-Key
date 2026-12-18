"""What the tests of the service share: starting it, connecting, and waiting for what it is doing.

The only file that reads the service's inner state (`_running`, `_waiting`, `_releasing`);
an inner change of the service meets only this file.
"""

import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import link
import service

HELLO = {"service": link.SERVICE_VERSION, "loop": 1, "commit": "c"}
PATIENCE_S = 5
QUIET_S = 0.3
SERVE = Path(service.__file__).with_name("serve.py")
BIN_ENV = "KLECKS_KEY_BIN"
BIN = Path(os.environ.get(BIN_ENV) or Path(__file__).parents[1] / "target" / "release" / "klecks-key")


def until(true) -> None:
    end = time.monotonic() + PATIENCE_S
    while not true():
        assert time.monotonic() < end, "did not happen"
        time.sleep(0.01)


def head(client) -> dict:
    return client.receive()[0]


def answer(client) -> tuple[dict, bytearray]:
    """The next one that is not the notice of a load."""
    found = client.receive()
    return client.receive() if found[0]["status"] == "loading" else found


def connect(path: Path, timeout: float = PATIENCE_S) -> link.Link:
    """As a program does: over the socket, with the greeting still to read."""
    sock = socket.socket(socket.AF_UNIX)
    sock.settimeout(timeout)
    sock.connect(str(path))
    return link.Link(sock)


def start(tmp_path, *words, **how) -> subprocess.Popen:
    """The program (`klecks-key`, or `$KLECKS_KEY_BIN`) as a process in its own runtime folder."""
    env = os.environ | {"XDG_RUNTIME_DIR": str(tmp_path), "CORRIDORKEY_DIR": str(tmp_path)}
    return subprocess.Popen([BIN, *words], env=env, **how)


def start_python(tmp_path, *words, **how) -> subprocess.Popen:
    """`serve.py`, the Python service that is still there until the model is ported, in its own runtime folder."""
    env = os.environ | {"XDG_RUNTIME_DIR": str(tmp_path), "CORRIDORKEY_DIR": str(tmp_path)}
    return subprocess.Popen([sys.executable, SERVE, *words], env=env, **how)


def socket_of(tmp_path) -> Path:
    """The socket of a service started in `tmp_path`, once it is there."""
    path = tmp_path / "klecks-key" / "key.sock"
    until(path.exists)
    return path


class FakeKeyer:
    """Answers a frame with its own pixels, and notes their first byte; `gate` closed holds the work."""

    def __init__(self):
        self.gate = threading.Event()
        self.gate.set()
        self.began = threading.Event()
        self.log: list[str] = []
        self.loaded = False
        self.claimed: list[int] = []

    def _wait(self, check) -> None:
        self.loaded = True
        self.began.set()
        while not self.gate.wait(0.01):
            check()

    def load(self, still):
        self.loaded = True

    def claim(self, job):
        self.claimed.append(job.width)

    def frame(self, job, pixels):
        self._wait(lambda: None)
        self.log.append(f"frame {pixels[0]}")
        return bytes(pixels)

    def clip(self, job, frames, clip):
        self.loaded = True
        clip.started(job.window)
        for head, pixels in frames:
            self._wait(clip.check)
            clip.give(head["plate"], pixels)

    def estimate(self, job):
        return {"need_gb": 1.0, "free_gb": 2.0, "window": job.window}

    def park(self):
        self.log.append("park")

    def drop(self):
        self.log.append("drop")
        self.loaded = False


class Running:
    def __init__(self, path: Path, **times):
        self.keyer = FakeKeyer()
        self.path = path
        self.listener = socket.socket(socket.AF_UNIX)
        self.listener.bind(str(path))
        self.listener.listen()
        self.lock = path.with_name("card.lock")
        self.service = service.Service(self.keyer, HELLO, service.CardLock(self.lock), **{"quiet": QUIET_S, **times})
        self.thread = threading.Thread(target=self.service.run, args=(self.listener,), daemon=True)
        self.thread.start()

    def client(self) -> link.Link:
        client = connect(self.path)
        assert client.receive()[0] == HELLO
        return client

    def wait_waiting(self, count: int) -> None:
        until(lambda: len(self.service._waiting) == count)

    def wait_idle(self) -> None:
        until(lambda: self.service._running is None)

    def wait_stopped(self) -> None:
        until(lambda: self.service._running.ended)

    def wait_releasing(self, releasing: bool = True) -> None:
        until(lambda: bool(self.service._releasing) == releasing)

    def wait_plates(self, count: int) -> None:
        """The running clip holds `count` plates not yet keyed."""
        until(lambda: self.service._running.frames.qsize() == count)

    def wait_plates_full(self) -> None:
        until(lambda: self.service._running is not None and self.service._running.frames.full())

    def wait_clip_backed_up(self) -> None:
        """A clip, running or waiting, whose plates fill the queue."""
        until(lambda: any(task is not None and task.frames.full() for task in self._tasks()))

    def wait_no_clip(self) -> None:
        until(lambda: not any(task is not None and task.is_clip for task in self._tasks()))

    def running_job(self):
        return self.service._running

    def _tasks(self) -> tuple:
        return (self.service._running, *self.service._waiting)
