"""Who gets the keying model when. No torch: the keyer comes from outside (`keeper.py`), so tests give their own.

    connection threads ──► queue ──► one worker thread ──► keyer (the card)
                 └─ release: the queue is refused, the running job ends, the model goes

One job runs at a time, in the order asked. A frame is a preview: it is refused while a clip runs, and a newer one of
the same client takes the place of one that has not begun.
"""

import collections
import fcntl
import queue
import socket
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import link
from link import Link, Refused

READ_AHEAD = 8  # frames of a clip waiting here; the loop has its own queue
PARK_AFTER_S = 300.0  # without a job: the card's memory goes back, the model waits in RAM
END_AFTER_S = 1800.0  # without a job: the service ends
QUIET_S = 5.0  # after a release nobody gets the card: the one who asked takes the lock
LOOK_S = 0.2  # how often a blocked thread looks whether its job was cancelled


class CardLock:
    """Who may use the card: a file in the service's folder, locked with flock. The kernel frees it after a crash.

    The service holds it shared while its model is on the card. A program that needs the card for itself asks for
    `release` and then tries the exclusive lock, again and again until it has it.
    """

    def __init__(self, path: Path):
        self._file = open(path, "w")
        self.held = False

    def take(self) -> bool:
        if self.held:
            return True
        try:
            fcntl.flock(self._file, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        self.held = True
        return True

    def free(self) -> None:
        fcntl.flock(self._file, fcntl.LOCK_UN)
        self.held = False


TEXT_LIMIT = 2000  # characters of a failure's trace that go to the client: its end
HELD_TEXT = "the card is kept for another program"


class Cancelled(Exception):
    """The client hung up or asked for it, or another program wants the card."""


class Keyer(Protocol):
    """What does the work. `frame` and `clip` raise Refused, or Cancelled when `check` does."""

    loaded: bool  # the model is in memory

    def frame(self, job: dict, pixels: bytearray) -> tuple[dict, bytes]:
        """One frame: what was used (for the answer's head) and the key."""

    def clip(self, job: dict, frames: Iterator[tuple[dict, bytearray]], clip: "Clip") -> None:
        """Takes the clip's frames as they come, hands each key to `clip.give`."""

    def estimate(self, job: dict) -> dict:
        """What a clip needs on the card."""

    def park(self) -> None:
        """Off the card, quickly back."""

    def drop(self) -> None:
        """Off the card and out of RAM."""


@dataclass(eq=False)
class Task:
    """A job a client waits for."""

    link: Link
    job: dict
    pixels: bytearray
    cancelled: threading.Event = field(default_factory=threading.Event)
    frames: queue.Queue = field(default_factory=lambda: queue.Queue(READ_AHEAD))

    @property
    def is_clip(self) -> bool:
        return self.job["ask"] == link.ASK_CLIP

    def answer(self, status: str, pixels: bytes | memoryview = b"", **more) -> None:
        """A client that is gone has cancelled."""
        try:
            self.link.send({"id": self.job.get("id"), "status": status, **more}, pixels)
        except OSError:
            self.cancelled.set()

    def refuse(self, reason: str, text: str) -> None:
        self.answer(link.REFUSED, reason=reason, text=text)

    def check(self) -> None:
        if self.cancelled.is_set():
            raise Cancelled

    def feed(self, message: tuple[dict, bytearray]) -> None:
        """Connection thread: a frame of the clip; waits while the loop has enough, gives up with the job."""
        while not self.cancelled.is_set():
            try:
                return self.frames.put(message, timeout=LOOK_S)
            except queue.Full:
                continue

    def plates(self) -> Iterator[tuple[dict, bytearray]]:
        for _ in range(self.job["frames"]):
            while True:
                self.check()
                try:
                    message = self.frames.get(timeout=LOOK_S)
                    break
                except queue.Empty:
                    continue
            yield message


class Clip:
    """What a keyer sees of the clip it keys."""

    def __init__(self, task: Task):
        self._task = task
        self.check: Callable[[], None] = task.check

    def started(self, window: int) -> None:
        self._task.answer(link.STARTED, window=window)

    def give(self, frame: int, pixels: bytes | memoryview) -> None:
        self._task.answer(link.FRAME, pixels, frame=frame)
        self.check()


class Service:
    def __init__(
        self, keyer: Keyer, hello: dict, card: CardLock,
        park_after: float = PARK_AFTER_S, end_after: float = END_AFTER_S, quiet: float = QUIET_S,
    ):  # fmt: skip
        self._keyer = keyer
        self._hello = hello
        self._card = card
        self._park_after, self._end_after, self._quiet = park_after, end_after, quiet
        self._turn = threading.Condition()  # guards what follows
        self._waiting: collections.deque[Task] = collections.deque()
        self._running: Task | None = None
        self._quiet_until = 0.0
        self._ending = False
        self._last_use = time.monotonic()

    def run(self, listener: socket.socket) -> None:
        """Serves until nobody has asked for long."""
        threading.Thread(target=self._accept, args=(listener,), daemon=True).start()
        self._work()

    # --- connection threads ---

    def _accept(self, listener: socket.socket) -> None:
        while True:
            try:
                sock, _ = listener.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(Link(sock),), daemon=True).start()

    def _serve(self, client: Link) -> None:
        clip: Task | None = None
        try:
            client.send(self._hello)
            while message := client.receive():
                head, pixels = message
                if "plate" in head:
                    if clip is not None:
                        clip.feed(message)
                    continue
                task = Task(client, head, pixels)
                clip = task if head.get("ask") == link.ASK_CLIP else clip
                self._take(task)
        except OSError:
            pass  # gone in the middle of a message: the same as hung up
        finally:
            self._leave(client)
            client.close()

    def _take(self, task: Task) -> None:
        ask = task.job.get("ask")
        if ask in (link.ASK_FRAME, link.ASK_CLIP):
            return self._enqueue(task)
        if ask == link.ASK_RELEASE:
            return self._release(task)
        if ask == link.ASK_ESTIMATE:
            return self._estimate(task)
        if ask == link.ASK_CANCEL:
            return self._cancel(task)
        if ask == link.ASK_END:
            return self._end(task)
        task.refuse(link.BAD, f"nothing known about {ask!r}")

    def _enqueue(self, task: Task) -> None:
        with self._turn:
            if self._ending:
                raise link.Broken("the service ends")  # hung up: the client starts the next one
            if not self._may_use():
                task.cancelled.set()
                return task.refuse(link.HELD, HELD_TEXT)
            if not task.is_clip:
                if any(other.is_clip for other in (self._running, *self._waiting) if other is not None):
                    return task.refuse(link.BUSY, "a clip is being keyed")
                for old in [t for t in self._waiting if t.link is task.link and not t.is_clip]:
                    self._waiting.remove(old)
                    old.refuse(link.DROPPED, "a newer frame was asked for")
            self._waiting.append(task)
            self._turn.notify_all()

    def _may_use(self) -> bool:
        """Whether this service has the card or gets it now. Call with `_turn`."""
        if time.monotonic() < self._quiet_until:
            return False
        self._last_use = time.monotonic()
        return self._card.take()

    def _release(self, task: Task) -> None:
        """Refuses what waits, waits for what runs (or stops it), empties the card, then answers."""
        with self._turn:
            self._quiet_until = float("inf")  # nobody slips in while the job ends
            for other in self._waiting:
                other.cancelled.set()
                other.refuse(link.HELD, HELD_TEXT)
            self._waiting.clear()
            if self._running is not None and task.job.get("stop"):
                self._running.cancelled.set()
            self._turn.wait_for(lambda: self._running is None)
            self._keyer.drop()
            self._card.free()
            self._quiet_until = time.monotonic() + self._quiet
        task.answer(link.DONE)

    def _cancel(self, task: Task) -> None:
        """Ends the client's job of that id; the worker says so to the client when its turn comes."""
        with self._turn:
            for other in (self._running, *self._waiting):
                if other is not None and other.link is task.link and other.job.get("id") == task.job.get("id"):
                    other.cancelled.set()

    def _end(self, task: Task) -> None:
        """Ends the service unless it has work: nobody's job is taken away."""
        with self._turn:
            if self._running is not None or self._waiting:
                return task.refuse(link.BUSY, "a job waits or runs")
            self._ending = True
            task.answer(link.DONE)
            self._turn.notify_all()

    def _estimate(self, task: Task) -> None:
        with self._turn:
            if not self._may_use():
                return task.refuse(link.HELD, HELD_TEXT)
            self._turn.notify_all()  # the worker parks this, too
            try:
                found = self._keyer.estimate(task.job)
            except (KeyError, TypeError, ValueError) as error:
                return task.refuse(link.BAD, repr(error))
        task.answer(link.DONE, **found)

    def _leave(self, client: Link) -> None:
        with self._turn:
            for task in [t for t in (self._running, *self._waiting) if t is not None and t.link is client]:
                task.cancelled.set()
            self._waiting = collections.deque(t for t in self._waiting if t.link is not client)
            self._turn.notify_all()

    # --- the worker ---

    def _work(self) -> None:
        while (task := self._next()) is not None:
            self._do(task)
            with self._turn:
                self._running = None
                self._last_use = time.monotonic()
                self._turn.notify_all()

    def _next(self) -> Task | None:
        """The next job; parks the model and leaves the card while there is none. None: nobody asked for long."""
        with self._turn:
            while not self._waiting:
                idle = time.monotonic() - self._last_use
                if self._card.held and idle >= self._park_after:
                    self._keyer.park()
                    self._card.free()
                if self._ending or idle >= self._end_after:
                    return None
                self._turn.wait((self._park_after if self._card.held else self._end_after) - idle)
            self._running = self._waiting.popleft()
            return self._running

    def _do(self, task: Task) -> None:
        try:
            task.check()
            if not self._keyer.loaded:
                task.answer(link.LOADING)
            if task.is_clip:
                self._keyer.clip(task.job, task.plates(), Clip(task))
                task.answer(link.DONE)
            else:
                used, pixels = self._keyer.frame(task.job, task.pixels)
                task.answer(link.DONE, pixels, **used)
        except Cancelled:
            with self._turn:
                held = time.monotonic() < self._quiet_until
            task.refuse(link.HELD if held else link.CANCELLED, "stopped")
        except Refused as refusal:
            task.refuse(refusal.reason, str(refusal))
        except (KeyError, TypeError, ValueError) as error:
            traceback.print_exc(file=sys.stderr)
            task.refuse(link.BAD, repr(error))
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            task.refuse(link.FAILED, "".join(traceback.format_exception(error)).strip()[-TEXT_LIMIT:])
        finally:
            task.cancelled.set()  # frames that still come are read and forgotten
