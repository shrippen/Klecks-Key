"""The keying service's queue: who gets the card, who is refused, what a hang-up ends (a fake keyer, no card)."""

import fcntl
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import link
import service

HELLO = {"service": link.SERVICE_VERSION, "loop": 1, "commit": "c"}
PATIENCE_S = 5
QUIET_S = 0.3

BIG_KEY = 30_000_000


class FakeKeyer:
    """Answers a frame with its own pixels; `gate` closed holds the work."""

    def __init__(self):
        self.gate = threading.Event()
        self.gate.set()
        self.began = threading.Event()
        self.log: list[str] = []
        self.loaded = False

    def _wait(self, check) -> None:
        self.loaded = True
        self.began.set()
        while not self.gate.wait(0.01):
            check()

    def load(self, still):
        self.loaded = True

    def frame(self, job, pixels):
        self._wait(lambda: None)
        self.log.append(f"frame {job['id']}")
        return {"scale": job.get("scale")}, bytes(pixels)

    def clip(self, job, frames, clip):
        self.loaded = True
        clip.started(job["window"])
        for head, pixels in frames:
            self._wait(clip.check)
            clip.give(head["plate"], pixels)

    def estimate(self, job):
        return {"need_gb": 1.0, "free_gb": 2.0, "window": job["window"]}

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
        sock = socket.socket(socket.AF_UNIX)
        sock.settimeout(PATIENCE_S)
        sock.connect(str(self.path))
        client = link.Link(sock)
        assert client.receive()[0] == HELLO
        return client


@pytest.fixture
def running(tmp_path):
    found = Running(tmp_path / "s")
    yield found
    found.keyer.gate.set()
    found.listener.close()


def ask_frame(client, number, **more):
    client.send({"ask": "frame", "id": number, **more}, b"pixels")


def ask_clip(client, frames, sent=None):
    client.send({"ask": "clip", "id": 7, "frames": frames, "window": 4})
    for n in range(frames if sent is None else sent):
        client.send({"plate": n}, bytes([n]))


def head(client):
    return client.receive()[0]


def answer(client):
    """The next one that is not the notice of a load."""
    found = head(client)
    return head(client) if found["status"] == "loading" else found


def until(true):
    end = time.monotonic() + PATIENCE_S
    while not true():
        assert time.monotonic() < end, "did not happen"
        time.sleep(0.01)


def test_frame_comes_back_with_what_was_used(running):
    running.keyer.loaded = True
    client = running.client()
    ask_frame(client, 3, scale=0.5)
    assert client.receive() == ({"id": 3, "status": "done", "scale": 0.5}, b"pixels")


def test_clip_gives_every_frame_while_it_is_sent(running):
    running.keyer.loaded = True
    client = running.client()
    count = 3 * service.READ_AHEAD
    sender = threading.Thread(target=ask_clip, args=(client, count))
    sender.start()
    assert head(client) == {"id": 7, "status": "started", "window": 4}
    for n in range(count):
        assert client.receive() == ({"id": 7, "status": "frame", "frame": n}, bytes([n]))
    assert head(client)["status"] == "done"
    sender.join()


def test_newer_frame_takes_the_place_of_a_waiting_one(running):
    running.keyer.loaded = True
    running.keyer.gate.clear()
    client, other = running.client(), running.client()
    ask_frame(client, 1)
    assert running.keyer.began.wait(PATIENCE_S)
    ask_frame(other, 9)
    until(lambda: len(running.service._waiting) == 1)
    ask_frame(client, 2)
    ask_frame(client, 3)
    assert head(client) == {"id": 2, "status": "refused", "reason": "dropped", "text": "a newer frame was asked for"}
    running.keyer.gate.set()
    assert [head(client)["id"] for _ in range(2)] == [1, 3]
    assert head(other)["id"] == 9
    assert running.keyer.log == ["frame 1", "frame 9", "frame 3"]


def test_frame_is_refused_during_a_clip(running):
    running.keyer.gate.clear()
    client, keying = running.client(), running.client()
    ask_clip(keying, 1)
    assert running.keyer.began.wait(PATIENCE_S)
    ask_frame(client, 1)
    assert head(client)["reason"] == "busy"


def test_hang_up_ends_a_clip(running):
    running.keyer.loaded = True
    running.keyer.gate.clear()
    gone = running.client()
    ask_clip(gone, 1)
    assert running.keyer.began.wait(PATIENCE_S)
    gone.close()

    client = running.client()
    ask_clip(client, 0)  # its turn comes only when the clip above is over
    assert head(client)["status"] == "started"


def test_release_empties_the_card_for_the_lock(running):
    """As Klecks takes the card for a splat run: ask, then take the lock."""
    running.keyer.gate.clear()
    client, waiting, klecks = running.client(), running.client(), running.client()
    ask_clip(client, 1)
    assert running.keyer.began.wait(PATIENCE_S)
    ask_clip(waiting, 1)
    until(lambda: len(running.service._waiting) == 1)
    with open(running.lock) as lock:
        assert not take(lock), "a job runs"
        klecks.send({"ask": "release", "id": 1, "stop": True})
        assert head(klecks) == {"id": 1, "status": "done"}
        assert running.keyer.log[-1] == "drop"
        assert [head(client)["status"] for _ in range(2)] == ["loading", "started"]
        assert [head(c)["reason"] for c in (client, waiting)] == ["held", "held"]

        ask_frame(client, 2)
        assert head(client)["reason"] == "held", "the holder needs a moment to take the lock"
        assert take(lock)
        time.sleep(QUIET_S)
        ask_frame(client, 3)
        assert head(client)["reason"] == "held"
        client.send({"ask": "estimate", "id": 4, "window": 8})
        assert head(client)["reason"] == "held"

    running.keyer.gate.set()  # the lock is free, as after a crash of its holder
    ask_frame(client, 5)
    assert [head(client)["status"] for _ in range(2)] == ["loading", "done"]


def test_release_without_stop_waits_for_the_job(running):
    running.keyer.gate.clear()
    client, klecks = running.client(), running.client()
    ask_frame(client, 1)
    assert running.keyer.began.wait(PATIENCE_S)
    klecks.send({"ask": "release", "id": 1})
    time.sleep(0.1)
    assert "drop" not in running.keyer.log
    running.keyer.gate.set()
    assert [head(client)["status"] for _ in range(2)] == ["loading", "done"]
    assert head(klecks)["status"] == "done"
    assert running.keyer.log == ["frame 1", "drop"]


def take(lock) -> bool:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def test_estimate_and_unknown_question(running):
    client = running.client()
    client.send({"ask": "estimate", "id": 1, "window": 8})
    assert head(client) == {"id": 1, "status": "done", "need_gb": 1.0, "free_gb": 2.0, "window": 8}
    client.send({"ask": "sing", "id": 2})
    assert head(client)["reason"] == "bad"


def test_garbage_ends_only_its_own_connection(running):
    running.keyer.loaded = True
    sock = socket.socket(socket.AF_UNIX)
    sock.connect(str(running.path))
    sock.sendall(b"GET / HTTP/1.1\r\n\r\n")
    client = running.client()
    ask_frame(client, 1)
    assert head(client)["status"] == "done"


def test_idle_service_parks_the_model_then_ends(tmp_path):
    running = Running(tmp_path / "s", park_after=0.1, end_after=0.4)
    running.keyer.loaded = True
    client = running.client()
    ask_frame(client, 1)
    assert head(client)["status"] == "done"
    running.thread.join(PATIENCE_S)
    assert not running.thread.is_alive()
    assert running.keyer.log == ["frame 1", "park"]


def test_parked_model_leaves_the_lock(tmp_path):
    running = Running(tmp_path / "s", park_after=0.1)
    client = running.client()
    ask_frame(client, 1)
    assert answer(client)["status"] == "done"
    with open(running.lock) as lock:
        assert not take(lock), "the model is on the card"
        until(lambda: take(lock))
    assert running.keyer.log == ["frame 1", "park"]


def test_end_stops_an_idle_service_only(running):
    """So a client can make room for a newer version, and never takes another client's work away."""
    running.keyer.gate.clear()
    client, other = running.client(), running.client()
    running.keyer.loaded = True
    ask_frame(other, 1)
    assert running.keyer.began.wait(PATIENCE_S)
    client.send({"ask": "end", "id": 2})
    assert head(client)["reason"] == "busy"

    running.keyer.gate.set()
    assert head(other)["status"] == "done"
    until(lambda: running.service._running is None)
    client.send({"ask": "end", "id": 3})
    assert head(client) == {"id": 3, "status": "done"}
    running.thread.join(PATIENCE_S)
    assert not running.thread.is_alive()


def test_long_load_keeps_telling_and_can_be_stopped(running):
    """The first one may download the models: the client must see that it goes on, and may give up."""
    ticks = threading.Semaphore(0)

    def load(still):
        while True:
            ticks.acquire()
            still()

    running.keyer.load = load
    client = running.client()
    ask_frame(client, 1)
    ticks.release()
    assert [head(client)["status"] for _ in range(2)] == ["loading", "loading"]
    client.send({"ask": "cancel", "id": 1})
    until(lambda: running.service._running.cancelled.is_set())
    ticks.release()
    assert head(client)["reason"] == "cancelled"


def test_failure_tells_where(running):
    running.keyer.loaded = True
    running.keyer.frame = lambda job, pixels: {}["a bug"]  # KeyError: taken for a wrong question
    client = running.client()
    ask_frame(client, 1)
    assert head(client)["reason"] == "bad"
    running.keyer.frame = lambda job, pixels: 1 / 0
    ask_frame(client, 2)
    answer = head(client)
    assert answer["reason"] == "failed"
    assert "test_service.py" in answer["text"] and answer["text"].endswith("ZeroDivisionError: division by zero")


def test_client_that_stops_reading_loses_the_card(running, monkeypatch):
    running.keyer.loaded = True
    monkeypatch.setattr(link, "SEND_WAIT_S", 0.2)
    stuck, client = running.client(), running.client()
    stuck.send({"ask": "frame", "id": 1}, bytes(8 << 20))  # more than the socket holds; its answer is never read
    until(lambda: running.keyer.log)
    ask_frame(client, 2)
    assert head(client) == {"id": 2, "status": "done", "scale": None}


def test_cancel_ends_one_job_and_keeps_the_connection(running):
    running.keyer.loaded = True
    running.keyer.gate.clear()
    client = running.client()
    ask_clip(client, 2)
    assert running.keyer.began.wait(PATIENCE_S)
    client.send({"ask": "cancel", "id": 7})
    assert head(client)["status"] == "started"
    assert head(client) == {"id": 7, "status": "refused", "reason": "cancelled", "text": "stopped"}
    running.keyer.gate.set()
    ask_frame(client, 8)
    assert head(client)["id"] == 8


def test_cancel_takes_a_waiting_clip_out_of_the_queue(running):
    running.keyer.loaded = True
    running.keyer.gate.clear()
    other, client = running.client(), running.client()
    ask_frame(other, 1)
    assert running.keyer.began.wait(PATIENCE_S)
    ask_clip(client, 2)
    client.send({"ask": "cancel", "id": 7})
    assert head(client)["reason"] == "cancelled", "said while the other client's job still runs"
    ask_frame(client, 8)
    running.keyer.gate.set()
    assert head(client) == {"id": 8, "status": "done", "scale": None}, "the clip no longer counts"


@pytest.mark.parametrize("runs", [True, False])
def test_hang_up_is_seen_behind_waiting_plates(running, runs):
    """The connection's thread stops reading when enough plates wait; a hang-up must end the clip all the same."""
    running.keyer.loaded = True
    running.keyer.gate.clear()
    other, gone = running.client(), running.client()
    if not runs:
        ask_frame(other, 1)
        assert running.keyer.began.wait(PATIENCE_S)
    ask_clip(gone, 3 * service.READ_AHEAD)
    jobs = lambda: (running.service._running, *running.service._waiting)  # noqa: E731
    until(lambda: any(task is not None and task.frames.full() for task in jobs()))
    gone.close()
    until(lambda: not any(task is not None and task.is_clip for task in jobs()))


def test_release_lets_its_own_clip_end(running):
    """The plates come on the connection that asked for the release."""
    running.keyer.loaded = True
    client = running.client()
    ask_clip(client, 5, sent=2)
    assert [head(client)["status"] for _ in range(3)] == ["started", "frame", "frame"]
    client.send({"ask": "release", "id": 9})
    for n in range(2, 5):
        client.send({"plate": n}, b"p")
    assert [head(client)["status"] for _ in range(4)] == ["frame"] * 3 + ["done"]
    assert head(client) == {"id": 9, "status": "done"}


@pytest.mark.parametrize("hangs_up", [True, False])
def test_release_given_up_frees_the_service(running, hangs_up):
    running.keyer.loaded = True
    running.keyer.gate.clear()
    keying, klecks, client = running.client(), running.client(), running.client()
    ask_frame(keying, 1)
    assert running.keyer.began.wait(PATIENCE_S)
    klecks.send({"ask": "release", "id": 2})
    until(lambda: running.service._releasing)
    if hangs_up:
        klecks.close()
    else:
        klecks.send({"ask": "cancel", "id": 2})
        assert head(klecks)["reason"] == "cancelled"
    until(lambda: not running.service._releasing)
    ask_frame(client, 3)
    running.keyer.gate.set()
    assert head(client)["status"] == "done"


def test_stopped_by_a_release_that_is_given_up(running):
    """The client did not cancel, so it must not be told so."""
    running.keyer.loaded = True
    running.keyer.gate.clear()
    keying, klecks = running.client(), running.client()
    running.keyer.clip = lambda job, frames, clip: (running.keyer.began.set(), running.keyer.gate.wait(), clip.check())
    ask_clip(keying, 1)
    assert running.keyer.began.wait(PATIENCE_S)
    klecks.send({"ask": "release", "id": 1, "stop": True})
    until(lambda: running.service._releasing)
    klecks.close()
    until(lambda: not running.service._releasing)
    running.keyer.gate.set()
    assert head(keying)["reason"] == "held"


def test_own_cancel_stays_the_reason(running):
    """A release that comes after it changes nothing."""
    running.keyer.loaded = True
    running.keyer.gate.clear()
    client, klecks = running.client(), running.client()
    ask_frame(client, 1)
    assert running.keyer.began.wait(PATIENCE_S)
    client.send({"ask": "cancel", "id": 1})
    until(lambda: running.service._running.cancelled.is_set())
    klecks.send({"ask": "release", "id": 2, "stop": True})
    until(lambda: running.service._releasing)
    running.keyer.gate.set()
    assert head(client)["reason"] == "cancelled"


def test_cancelled_frame_gives_no_key(running):
    running.keyer.loaded = True
    running.keyer.gate.clear()
    client = running.client()
    ask_frame(client, 1)
    assert running.keyer.began.wait(PATIENCE_S)
    client.send({"ask": "cancel", "id": 1})
    until(lambda: running.service._running.cancelled.is_set())
    running.keyer.gate.set()
    assert head(client)["reason"] == "cancelled"


def test_ended_clip_keeps_no_plates(running):
    running.keyer.loaded = True
    running.keyer.gate.clear()
    client = running.client()
    ask_clip(client, 6)
    assert running.keyer.began.wait(PATIENCE_S)
    until(lambda: running.service._running.frames.qsize() == 5)
    task = running.service._running
    client.send({"ask": "cancel", "id": 7})
    assert [head(client)["status"] for _ in range(2)] == ["started", "refused"]
    until(lambda: running.service._running is None)
    assert task.frames.empty()


def test_ended_clip_keeps_no_plate_that_waited(running):
    """The connection's thread waits with one more plate when the clip ends."""
    running.keyer.loaded = True
    running.keyer.gate.clear()
    client, klecks = running.client(), running.client()
    ask_clip(client, 3 * service.READ_AHEAD)
    until(lambda: running.service._running is not None and running.service._running.frames.full())
    task = running.service._running
    klecks.send({"ask": "release", "id": 1, "stop": True})
    assert head(klecks)["status"] == "done"
    client.send({"ask": "sing", "id": 9})  # answered once all plates are read
    assert [head(client)["status"] for _ in range(3)] == ["started", "refused", "refused"]
    assert task.frames.empty()


def test_two_threads_may_end_a_job():
    """The worker and the connection's thread empty the same queue; the last plate may be gone after a look at it."""
    task = service.Task(None, {"ask": "clip"}, bytearray())
    task.frames.empty = lambda: False  # as it was before the other thread took the plate
    task.end()
    assert task.cancelled.is_set()


def test_key_cut_short_ends_the_connection(running, monkeypatch):
    """Nothing may follow half a key: the client would take it for the rest."""
    running.keyer.loaded = True
    monkeypatch.setattr(link, "SEND_WAIT_S", 0.2)
    stuck = running.client()
    size = 8 << 20
    stuck.send({"ask": "frame", "id": 1}, bytes(size))
    until(lambda: running.keyer.log)
    time.sleep(0.5)  # the service gives up on the first key
    with pytest.raises(OSError):
        stuck.send({"ask": "frame", "id": 2}, b"\xff" * size)
        stuck.receive()


def test_slow_client_holds_up_nobody(running):
    running.keyer.loaded = True
    slow, client = running.client(), running.client()
    slow.send({"ask": "frame", "id": 1}, bytes(8 << 20))  # its key is never read
    until(lambda: running.keyer.log)
    ask_frame(slow, 2)
    ask_frame(slow, 3)  # 2 is dropped, which nobody reads either
    time.sleep(0.2)
    began = time.monotonic()
    client.send({"ask": "estimate", "id": 1, "window": 8})
    assert head(client)["status"] == "done"
    klecks = running.client()
    klecks.send({"ask": "cancel", "id": 1})
    klecks.send({"ask": "estimate", "id": 2, "window": 8})
    assert head(klecks)["status"] == "done"
    assert time.monotonic() - began < 1


def test_estimate_does_not_keep_the_card(running):
    client = running.client()
    client.send({"ask": "estimate", "id": 1, "window": 8})
    assert head(client)["status"] == "done"
    with open(running.lock) as lock:
        assert take(lock), "no model is on the card"


def test_estimate_that_fails_is_answered(running):
    def estimate(job):
        raise RuntimeError("CUDA")

    running.keyer.estimate = estimate
    client = running.client()
    client.send({"ask": "estimate", "id": 1, "window": 8})
    assert head(client)["reason"] == "failed"


@pytest.fixture
def said(caplog, monkeypatch):
    """What the log says so far."""
    monkeypatch.setattr(service.log, "propagate", True)
    caplog.set_level("INFO", logger=service.log.name)
    return lambda: "\n".join(record.getMessage() for record in caplog.records)


def test_the_log_tells_how_each_job_went(running, said, caplog):
    """A line when a job begins, as the service may die in it, and one with its outcome; the trace of a failure."""
    client = running.client()
    ask_frame(client, 1, height=4, width=6, scale=0.5)
    assert answer(client)["status"] == "done"
    until(lambda: "frame id 1, width 6, height 4, scale 0.5: done, " in said())
    assert "frame id 1, width 6, height 4, scale 0.5: begins" in said()

    def frame(job, pixels):
        raise RuntimeError("CUDA out of memory")

    running.keyer.frame = frame
    ask_frame(client, 2)
    assert head(client)["reason"] == "failed"
    assert "frame id 2: failed (RuntimeError: CUDA out of memory), " in said()
    assert "Traceback" in caplog.text and "pixels" not in said()


def test_the_log_tells_of_clients_that_went(running, said):
    """One that hung up while its key was sent has no key; one that waited had no turn."""
    running.keyer.gate.clear()
    first, second = running.client(), running.client()
    ask_frame(first, 1)
    until(running.keyer.began.is_set)
    ask_frame(second, 2)
    until(lambda: len(running.service._waiting) == 1)
    second.close()
    until(lambda: "frame id 2: its client hung up before its turn, " in said())

    running.keyer.frame = None  # the first is in the old one
    first.close()
    running.keyer.gate.set()
    until(lambda: "frame id 1: " in said().partition("begins")[2])
    assert "frame id 1: done" not in said()


def test_a_message_without_a_job_is_refused(running):
    client = running.client()
    client.send({"id": 1})
    assert head(client)["reason"] == "bad"


def test_the_log_says_hung_up_only_of_one_that_did(running, said, monkeypatch):
    """A cancel that comes while the key is sent changes nothing for the client: it has its key."""
    client = running.client()
    real = service.Task.answer

    def answer_late(task, status, *pixels, **more):
        real(task, status, *pixels, **more)
        if status == "done":
            task.cancelled.set()

    monkeypatch.setattr(service.Task, "answer", answer_late)
    ask_frame(client, 1)
    assert answer(client)["status"] == "done"
    until(lambda: "frame id 1: done, " in said() or "hung up" in said())
    assert "hung up" not in said()


@pytest.mark.parametrize("ask", ["frame", "clip"])
def test_the_log_says_hung_up_of_one_that_left_its_key(running, said, ask):
    """A key too big for the socket's buffer: the sending fails when the client closes in the middle of it."""
    key = bytes(BIG_KEY)
    running.keyer.loaded = True
    running.keyer.frame = lambda job, pixels: ({}, key)
    running.keyer.clip = lambda job, plates, clip: clip.give(0, key)
    client = running.client()
    client.send({"ask": ask, "id": 1, "frames": 3})
    assert client._read(1)
    client.close()
    until(lambda: f"{ask} id 1" in said().rpartition("begins")[2])
    assert "its client hung up" in said().rpartition("begins")[2], said()


def test_a_client_cannot_fill_the_log(running, said):
    """Only sizes and numbers of a job are written; what else it sends may be long, private or deep."""
    deep = []
    for _ in range(900):
        deep = [deep]
    client = running.client()
    ask_frame(client, "/home/x/secret.mov" * 1000, width=deep, height=10**40, window=True)
    answer(client)
    until(lambda: "done" in said())
    assert "secret" not in said() and len(said()) < 500, len(said())


SERVE = Path(service.__file__).with_name("serve.py")


def start(tmp_path, *words, **how):
    env = os.environ | {"XDG_RUNTIME_DIR": str(tmp_path), "CORRIDORKEY_DIR": str(tmp_path)}
    return subprocess.Popen([sys.executable, SERVE, *words], env=env, **how)


def connect(tmp_path):
    path = tmp_path / "klecks-key" / "key.sock"
    until(path.exists)
    sock = socket.socket(socket.AF_UNIX)
    sock.settimeout(PATIENCE_S)
    sock.connect(str(path))
    return link.Link(sock)


def test_service_as_a_process(tmp_path):
    """A client that finds the socket must not be turned away while torch is imported; the example of PROTOCOL.md works."""
    proc = start(tmp_path, "--fake")
    path = tmp_path / "klecks-key" / "key.sock"
    until(path.exists)
    sock = socket.socket(socket.AF_UNIX)
    sock.settimeout(PATIENCE_S)
    try:
        sock.connect(str(path))
        client = link.Link(sock)
        assert head(client)["service"] == link.SERVICE_VERSION

        second = start(tmp_path, "--fake")
        assert second.wait(PATIENCE_S) == 0, "a second service must leave"
        plate = np.full((4, 6, 3), (0.1, 0.9, 0.1), np.float16)
        client.send({"ask": "frame", "id": 1, "height": 4, "width": 6}, plate.tobytes())
        answer, key = client.receive()
        assert answer == {"id": 1, "status": "done", "scale": 1.0, "hint": False, "hint_strength": 0.95}
        assert np.frombuffer(key, np.float32).reshape(4, 6, 4)[..., 3].max() == 0

        example = [sys.executable, SERVE.with_name("example.py")]
        done = subprocess.run(example, env=os.environ | {"XDG_RUNTIME_DIR": str(tmp_path)}, capture_output=True, text=True)
        assert done.stdout == "alpha on the subject 1.00, on the screen 0.00\n", done.stderr

        proc.terminate()
        proc.wait(PATIENCE_S)
        assert not path.exists(), "an end from outside must clean up, too; a download would go on alone"
    finally:
        proc.terminate()
        proc.wait()
