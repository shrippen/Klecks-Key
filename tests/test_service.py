"""The keying service's queue: who gets the card, who is refused, what a hang-up ends (a fake keyer, no card)."""

import fcntl
import json
import re
import socket
import threading
import time
from pathlib import Path

import pytest

import link
import service
from harness import PATIENCE_S, QUIET_S, Running, answer, connect, head, until

BIG_KEY = 30_000_000
BIG = {"height": 1024, "width": 1366}  # 8 MB of pixels: more than the socket holds
PIXEL_BYTES = 6
ESTIMATE = {"ask": "estimate", "id": 1, "height": 1, "width": 1, "frames": 1, "window": 8}
USED = {"hint": False, "hint_strength": 0.95}


@pytest.fixture
def running(tmp_path):
    found = Running(tmp_path / "s")
    yield found
    found.keyer.gate.set()
    found.listener.close()


def ask_frame(client, number, height=1, width=1, **more):
    client.send({"ask": "frame", "id": number, "height": height, "width": width, **more}, bytes([number]) * PIXEL_BYTES * height * width)


def ask_clip(client, frames, sent=None):
    client.send({"ask": "clip", "id": 7, "height": 1, "width": 1, "frames": frames, "window": 4})
    for n in range(frames if sent is None else sent):
        client.send({"plate": n}, plate(n))


def plate(n: int) -> bytes:
    return bytes([n]) * PIXEL_BYTES


def test_frame_comes_back_with_what_was_used(running):
    running.keyer.loaded = True
    client = running.client()
    ask_frame(client, 3, hint_strength=0.5)
    assert client.receive() == ({"id": 3, "status": "done", **USED, "hint_strength": 0.5}, plate(3))


def test_room_is_asked_for_before_the_model_is_loaded(running):
    running.keyer.load = lambda still: running.keyer.claimed.append("load")
    client = running.client()
    ask_frame(client, 1, width=2)
    answer(client)
    assert running.keyer.claimed == [2, "load"]


def test_clip_gives_every_frame_while_it_is_sent(running):
    running.keyer.loaded = True
    client = running.client()
    count = 3 * service.READ_AHEAD
    sender = threading.Thread(target=ask_clip, args=(client, count))
    sender.start()
    assert head(client) == {"id": 7, "status": "started", "window": 4}
    for n in range(count):
        assert client.receive() == ({"id": 7, "status": "frame", "frame": n}, plate(n))
    assert head(client)["status"] == "done"
    sender.join()


def test_newer_frame_takes_the_place_of_a_waiting_one(running):
    running.keyer.loaded = True
    running.keyer.gate.clear()
    client, other = running.client(), running.client()
    ask_frame(client, 1)
    assert running.keyer.began.wait(PATIENCE_S)
    ask_frame(other, 9)
    running.wait_waiting(1)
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
    ask_clip(client, 1, sent=0)  # its turn comes only when the clip above is over
    assert head(client)["status"] == "started"


def test_release_empties_the_card_for_the_lock(running):
    """As Klecks takes the card for a splat run: ask, then take the lock."""
    running.keyer.gate.clear()
    client, waiting, klecks = running.client(), running.client(), running.client()
    ask_clip(client, 1)
    assert running.keyer.began.wait(PATIENCE_S)
    ask_clip(waiting, 1)
    running.wait_waiting(1)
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
        client.send(ESTIMATE)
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


def test_park_leaves_the_card_until_the_next_job(running):
    """As resolve-linux-vst asks for it when Resolve's encoder finds no room."""
    client, resolve = running.client(), running.client()
    ask_frame(client, 1)
    assert [head(client)["status"] for _ in range(2)] == ["loading", "done"]
    running.wait_idle()
    resolve.send({"ask": "park", "id": 1})
    assert head(resolve) == {"id": 1, "status": "done"}
    assert running.keyer.log == ["frame 1", "park"]
    with open(running.lock) as lock:
        assert take(lock)

    ask_frame(client, 2)
    assert head(client)["status"] == "done", "neither refused nor loaded again"


def test_park_takes_no_job_away(running):
    running.keyer.loaded = True
    running.keyer.gate.clear()
    client, resolve = running.client(), running.client()
    ask_frame(client, 1)
    assert running.keyer.began.wait(PATIENCE_S)
    resolve.send({"ask": "park", "id": 1})
    assert head(resolve)["reason"] == "busy"
    running.keyer.gate.set()
    assert head(client)["status"] == "done"
    assert "park" not in running.keyer.log


def take(lock) -> bool:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def test_estimate_and_unknown_question(running):
    client = running.client()
    for ask in (ESTIMATE, {**ESTIMATE, "scale": 1.0}):  # an older Klecks still sends that scale
        client.send(ask)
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


def test_service_ends_soon_after_the_last_client_left(tmp_path):
    """A host that was closed must not keep the card for minutes."""
    running = Running(tmp_path / "s", left_after=0.2)
    running.keyer.loaded = True
    first, last = running.client(), running.client()
    ask_frame(first, 1)
    assert head(first)["status"] == "done"

    first.close()
    time.sleep(0.5)
    assert running.thread.is_alive(), "a client is still there"

    last.close()
    running.thread.join(PATIENCE_S)
    assert not running.thread.is_alive()
    assert running.keyer.log == ["frame 1"], "parking would only take time"


def test_who_comes_at_the_end_is_hung_up_without_a_hello(tmp_path):
    """Programs start the service again only when no hello came; after it their job would be lost."""
    running = Running(tmp_path / "s", left_after=0.1)
    running.client().close()
    running.thread.join(PATIENCE_S)
    assert not running.thread.is_alive()
    assert connect(running.path).receive() is None


def test_a_client_back_in_time_keeps_the_service(tmp_path):
    """Programs open a connection for every job."""
    running = Running(tmp_path / "s", left_after=0.5)
    running.keyer.loaded = True
    running.client().close()
    client = running.client()
    time.sleep(0.8)
    ask_frame(client, 1)
    assert head(client)["status"] == "done"


def test_service_waits_for_its_first_client(tmp_path):
    running = Running(tmp_path / "s", left_after=0.1)
    time.sleep(0.4)
    assert running.thread.is_alive()


def test_an_estimate_is_no_job(tmp_path):
    """A program that asks again and again until a clip fits must not keep the model on the card."""
    running = Running(tmp_path / "s", park_after=0.3, end_after=0.9)
    running.keyer.loaded = True
    client = running.client()
    ask_frame(client, 1)
    assert head(client)["status"] == "done"

    asked_until = time.monotonic() + 3
    while running.thread.is_alive() and time.monotonic() < asked_until:
        try:
            client.send(ESTIMATE)
            client.receive()
        except OSError:
            break  # it ended
        time.sleep(0.05)

    running.thread.join(0.5)
    assert running.keyer.log == ["frame 1", "park"]
    assert not running.thread.is_alive()


def test_parked_model_leaves_the_lock(tmp_path):
    running = Running(tmp_path / "s", park_after=0.1)
    client = running.client()
    ask_frame(client, 1)
    assert answer(client)[0]["status"] == "done"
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
    running.wait_idle()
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
    running.wait_stopped()
    ticks.release()
    assert head(client)["reason"] == "cancelled"


def test_failure_tells_where(running):
    running.keyer.loaded = True
    running.keyer.frame = lambda job, pixels: {}["a bug"]
    client = running.client()
    ask_frame(client, 1)
    assert head(client)["reason"] == "failed", "a bug of the service is no wrong question"
    running.keyer.frame = lambda job, pixels: 1 / 0
    ask_frame(client, 2)
    answer = head(client)
    assert answer["reason"] == "failed"
    assert "test_service.py" in answer["text"] and answer["text"].endswith("ZeroDivisionError: division by zero")


def test_client_that_stops_reading_loses_the_card(running, monkeypatch):
    running.keyer.loaded = True
    monkeypatch.setattr(link, "SEND_WAIT_S", 0.2)
    stuck, client = running.client(), running.client()
    ask_frame(stuck, 1, **BIG)  # its answer is never read
    until(lambda: running.keyer.log)
    ask_frame(client, 2)
    assert head(client) == {"id": 2, "status": "done", **USED}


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
    assert head(client) == {"id": 8, "status": "done", **USED}, "the clip no longer counts"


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
    running.wait_clip_backed_up()
    gone.close()
    running.wait_no_clip()


def test_release_lets_its_own_clip_end(running):
    """The plates come on the connection that asked for the release."""
    running.keyer.loaded = True
    client = running.client()
    ask_clip(client, 5, sent=2)
    assert [head(client)["status"] for _ in range(3)] == ["started", "frame", "frame"]
    client.send({"ask": "release", "id": 9})
    for n in range(2, 5):
        client.send({"plate": n}, plate(n))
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
    running.wait_releasing()
    if hangs_up:
        klecks.close()
    else:
        klecks.send({"ask": "cancel", "id": 2})
        assert head(klecks)["reason"] == "cancelled"
    running.wait_releasing(False)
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
    running.wait_releasing()
    klecks.close()
    running.wait_releasing(False)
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
    running.wait_stopped()
    klecks.send({"ask": "release", "id": 2, "stop": True})
    running.wait_releasing()
    running.keyer.gate.set()
    assert head(client)["reason"] == "cancelled"


def test_cancelled_frame_gives_no_key(running):
    running.keyer.loaded = True
    running.keyer.gate.clear()
    client = running.client()
    ask_frame(client, 1)
    assert running.keyer.began.wait(PATIENCE_S)
    client.send({"ask": "cancel", "id": 1})
    running.wait_stopped()
    running.keyer.gate.set()
    assert head(client)["reason"] == "cancelled"


def test_ended_clip_keeps_no_plates(running):
    running.keyer.loaded = True
    running.keyer.gate.clear()
    client = running.client()
    ask_clip(client, 6)
    assert running.keyer.began.wait(PATIENCE_S)
    running.wait_plates(5)
    task = running.running_job()
    client.send({"ask": "cancel", "id": 7})
    assert [head(client)["status"] for _ in range(2)] == ["started", "refused"]
    running.wait_idle()
    assert task.frames.empty()


def test_ended_clip_keeps_no_plate_that_waited(running):
    """The connection's thread waits with one more plate when the clip ends."""
    running.keyer.loaded = True
    running.keyer.gate.clear()
    client, klecks = running.client(), running.client()
    ask_clip(client, 3 * service.READ_AHEAD)
    running.wait_plates_full()
    task = running.running_job()
    klecks.send({"ask": "release", "id": 1, "stop": True})
    assert head(klecks)["status"] == "done"
    client.send({"ask": "sing", "id": 9})  # answered once all plates are read
    assert [head(client)["status"] for _ in range(3)] == ["started", "refused", "refused"]
    assert task.frames.empty()


def test_two_threads_may_end_a_job():
    """The worker and the connection's thread empty the same queue; the last plate may be gone after a look at it."""
    task = service.Task(None, {"ask": "clip"}, bytearray())
    task.frames.empty = lambda: False  # as it was before the other thread took the plate
    task.end(service.OVER)
    assert task.ended == service.OVER


def test_first_reason_of_an_end_counts():
    task = service.Task(None, {"ask": "clip"}, bytearray())
    task.stop(link.HELD)
    task.stop(service.HUNG_UP)
    task.end(service.OVER)
    assert task.ended == link.HELD


def test_key_cut_short_ends_the_connection(running, monkeypatch):
    """Nothing may follow half a key: the client would take it for the rest."""
    running.keyer.loaded = True
    monkeypatch.setattr(link, "SEND_WAIT_S", 0.2)
    stuck = running.client()
    ask_frame(stuck, 1, **BIG)
    until(lambda: running.keyer.log)
    time.sleep(0.5)  # the service gives up on the first key
    with pytest.raises(OSError):
        ask_frame(stuck, 2, **BIG)
        stuck.receive()


def test_slow_client_holds_up_nobody(running):
    running.keyer.loaded = True
    slow, client = running.client(), running.client()
    ask_frame(slow, 1, **BIG)  # its key is never read
    until(lambda: running.keyer.log)
    ask_frame(slow, 2)
    ask_frame(slow, 3)  # 2 is dropped, which nobody reads either
    time.sleep(0.2)
    began = time.monotonic()
    client.send(ESTIMATE)
    assert head(client)["status"] == "done"
    klecks = running.client()
    klecks.send({"ask": "cancel", "id": 1})
    klecks.send(ESTIMATE)
    assert head(klecks)["status"] == "done"
    assert time.monotonic() - began < 1


def test_estimate_does_not_keep_the_card(running):
    client = running.client()
    client.send(ESTIMATE)
    assert head(client)["status"] == "done"
    with open(running.lock) as lock:
        assert take(lock), "no model is on the card"


def test_estimate_that_fails_is_answered(running):
    def estimate(job):
        raise RuntimeError("CUDA")

    running.keyer.estimate = estimate
    client = running.client()
    client.send(ESTIMATE)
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
    ask_frame(client, 1, height=4, width=6)
    assert answer(client)[0]["status"] == "done"
    until(lambda: "frame id 1, width 6, height 4: done, " in said())
    assert "frame id 1, width 6, height 4: begins" in said()

    def frame(job, pixels):
        raise RuntimeError("CUDA out of memory")

    running.keyer.frame = frame
    ask_frame(client, 2)
    assert head(client)["reason"] == "failed"
    assert "frame id 2, width 1, height 1: failed (RuntimeError: CUDA out of memory), " in said()
    assert "Traceback" in caplog.text and "pixels" not in said()


def test_the_log_tells_of_clients_that_went(running, said):
    """One that hung up while its key was sent has no key; one that waited had no turn."""
    running.keyer.gate.clear()
    first, second = running.client(), running.client()
    ask_frame(first, 1)
    until(running.keyer.began.is_set)
    ask_frame(second, 2)
    running.wait_waiting(1)
    second.close()
    until(lambda: "frame id 2, width 1, height 1: its client hung up before its turn, " in said())

    running.keyer.frame = None  # the first is in the old one
    first.close()
    running.keyer.gate.set()
    until(lambda: "frame id 1, width 1, height 1: " in said().partition("begins")[2])
    assert "frame id 1, width 1, height 1: its client hung up, " in said()


def test_a_message_without_a_job_is_refused(running):
    client = running.client()
    client.send({"id": 1})
    assert head(client)["reason"] == "bad"


def test_the_log_says_hung_up_only_of_one_that_did(running, said, monkeypatch):
    """A cancel that comes while the key is sent changes nothing for the client: it has its key."""
    client = running.client()
    real = service.Task.answer

    def answer_late(task, status, *pixels, **more):
        reached = real(task, status, *pixels, **more)
        if status == "done":
            task.stop(link.CANCELLED)
        return reached

    monkeypatch.setattr(service.Task, "answer", answer_late)
    ask_frame(client, 1)
    assert answer(client)[0]["status"] == "done"
    until(lambda: "frame id 1, width 1, height 1: done, " in said() or "hung up" in said())
    assert "hung up" not in said()


@pytest.mark.parametrize("ask", ["frame", "clip"])
def test_the_log_says_hung_up_of_one_that_left_its_key(running, said, ask):
    """A key too big for the socket's buffer: the sending fails when the client closes in the middle of it."""
    key = bytes(BIG_KEY)
    running.keyer.loaded = True
    running.keyer.frame = lambda job, pixels: key
    running.keyer.clip = lambda job, plates, clip: clip.give(0, key)
    client = running.client()
    client.send({"ask": ask, "id": 1, "height": 1, "width": 1, "frames": 3, "window": 1}, plate(1) if ask == "frame" else b"")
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
    secret = "/home/x/secret.mov" * 1000
    client.send({"ask": "frame", "id": secret, "width": deep, "height": 10**40, "window": True})
    assert head(client)["reason"] == "bad"
    client.send({"ask": "frame", "id": secret, "width": 1, "height": 1, "window": deep}, plate(1))
    assert answer(client)[0]["status"] == "done"
    until(lambda: "done" in said())
    assert "secret" not in said() and len(said()) < 500, len(said())


@pytest.mark.parametrize(("change", "text"), [
    ({"height": None}, "height is a whole number above 0"),
    ({"width": 1.5}, "width is a whole number above 0"),
    ({"frames": 0}, "frames is a whole number above 0"),
    ({"window": True}, "window is a whole number above 0"),
    ({"scale": 0.5}, "scale is gone: the model works at the plate's size, so send a smaller plate"),
    ({"memory_share": 1.1}, "memory_share is above 0 and at most 1"),
    ({"hint_strength": -0.1}, "hint_strength is at least 0 and at most 1"),
    ({"carry_strength": "1"}, "carry_strength is at least 0 and at most 1"),
    ({"carry_strength": float("nan")}, "carry_strength is at least 0 and at most 1"),
])  # fmt: skip
def test_wrong_question_is_refused_before_its_turn(running, change, text):
    """Not somewhere in the keyer, where it looks like a fault of the service."""
    client = running.client()
    for ask in ("clip", "estimate"):
        client.send({**ESTIMATE, "ask": ask, **change})
        assert client.receive()[0] == {"id": 1, "status": "refused", "reason": "bad", "text": text}
    assert not running.keyer.began.is_set()


def test_missing_field_is_named(running):
    client = running.client()
    client.send({"ask": "clip", "id": 1, "height": 1, "width": 1, "frames": 2})
    assert head(client)["text"] == "window is missing"
    client.send({"ask": "frame", "id": 2, "width": 1}, plate(0))
    assert head(client)["text"] == "height is missing"


def test_pixels_of_another_size_are_refused(running):
    running.keyer.loaded = True
    client = running.client()
    ask_frame(client, 1, hint=True)
    assert head(client) == {"id": 1, "status": "refused", "reason": "bad", "text": "6 bytes of pixels instead of 8"}
    ask_clip(client, 2, sent=1)
    client.send({"plate": 1, "hint": True}, plate(1))
    assert [head(client)["status"] for _ in range(2)] == ["started", "frame"]
    assert head(client)["text"] == "6 bytes of pixels instead of 8"


def test_defaults_are_those_of_the_protocol():
    """PROTOCOL.md names each field's default in its tables."""
    text = (Path(service.__file__).parents[1] / "PROTOCOL.md").read_text()
    said = dict(re.findall(r"^\| `(\w+)` \| ([\d.]+|false) \|", text, re.M))
    job = link.Job.read({"ask": "frame", "height": 1, "width": 1})
    assert len(said) == 5
    assert {name: json.loads(default) for name, default in said.items()} == {name: getattr(job, name) for name in said}
