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
import threading
import time
import traceback
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import link
from journal import log
from link import Job, Link, Refused

READ_AHEAD = 8  # frames of a clip waiting here
PARK_AFTER_S = 300.0  # without a job: the card's memory goes back, the model waits in RAM
END_AFTER_S = 1800.0  # without a job: the service ends
LEFT_AFTER_S = 10.0  # after the last client hung up: the service ends; some programs connect anew for every job
QUIET_S = 5.0  # after a release nobody gets the card: the one who asked takes the lock
LOOK_S = 0.2  # how often a blocked thread looks whether its job was stopped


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
SAID = ("id", "width", "height", "frames", "window")  # what the log says of a job, if it is a number
SAID_LIMIT = 1_000_000  # no number of a job is above it
REASON_LIMIT = 200  # characters
HELD_TEXT = "the card is kept for another program"
HUNG_UP = "its client hung up"
OVER = "over"  # it was answered


class Cancelled(Exception):
    """The client hung up or asked for it, or another program wants the card."""


class Keyer(Protocol):
    """What does the work; jobs and pixels were checked. `frame` and `clip` raise Refused, or Cancelled when `check` does."""

    loaded: bool  # the model is in memory

    def load(self, still: Callable[[], None]) -> None:
        """Into memory; asked before a job when it is not `loaded`. `still` goes on telling the client, or raises Cancelled."""

    def claim(self, job: Job) -> None:
        """Asks other programs to leave the job its room on the card; before `load`. Holds until `park` or `drop`."""

    def frame(self, job: Job, pixels: bytearray) -> bytes:
        """The key of one frame."""

    def clip(self, job: Job, frames: Iterator[tuple[dict, bytearray]], clip: "Clip") -> None:
        """Takes the clip's frames as they come, hands each key to `clip.give`."""

    def estimate(self, job: Job) -> dict:
        """What a clip needs on the card."""

    def park(self) -> None:
        """Off the card, quickly back."""

    def drop(self) -> None:
        """Off the card and out of RAM."""


@dataclass(eq=False)
class Task:
    """A job a client waits for."""

    link: Link
    head: dict
    pixels: bytearray
    job: Job | None = None  # once `head` was read; only of what the model is asked
    ended: str | None = None  # why nothing more is done with it: the reason of a refusal, HUNG_UP or OVER; see `stop`
    asked: float = field(default_factory=time.monotonic)
    frames: queue.Queue = field(default_factory=lambda: queue.Queue(READ_AHEAD))
    _ending: threading.Lock = field(default_factory=threading.Lock)

    @property
    def is_clip(self) -> bool:
        return self.head["ask"] == link.ASK_CLIP

    def stop(self, why: str) -> None:
        """The only way a job ends, from any thread; the first reason counts."""
        with self._ending:
            self.ended = self.ended or why

    def answer(self, status: str, pixels: bytes | memoryview = b"", **more) -> bool:
        """Whether it reached the client; one that is gone ends the job."""
        try:
            self.link.send({"id": self.head.get("id"), "status": status, **more}, pixels)
        except OSError:
            self.stop(HUNG_UP)
            return False
        return True

    def loading(self) -> None:
        self.check()
        self.answer(link.LOADING)

    def note(self, outcome: str) -> None:
        """Into the log. Of what the client sent only numbers, and the text of a refusal: the rest may be long or private."""
        asked = self.head.get("ask")
        ask = asked if asked in (link.ASK_FRAME, link.ASK_CLIP) else "request"
        numbers = [(name, self.head.get(name)) for name in SAID]
        said = [f"{name} {value:g}" for name, value in numbers if isinstance(value, (int, float)) and abs(value) < SAID_LIMIT]
        log.info("%s %s: %s, %.1f s after it was asked", ask, ", ".join(said), outcome, time.monotonic() - self.asked)

    def refuse(self, reason: str, text: str) -> None:
        self.note(f"{reason} ({text.rpartition('\n')[2][:REASON_LIMIT]})")
        self.answer(link.REFUSED, reason=reason, text=text)

    def tell_end(self) -> None:
        """The log, and the client if there is one, hear why a job was stopped."""
        if self.ended == HUNG_UP:
            return self.note(HUNG_UP)
        self.refuse(self.ended, "stopped")

    def read(self) -> None:
        """Raises Refused for a wrong question."""
        self.job = Job.read(self.head)
        if self.head["ask"] == link.ASK_FRAME:
            self.job.check(self.pixels, self.job.hint)

    def check(self) -> None:
        if self.ended:
            raise Cancelled

    def end(self, why: str) -> None:
        """Nothing more is done with it; plates that still come are read and forgotten."""
        self.stop(why)
        try:
            while True:
                self.frames.get_nowait()
        except queue.Empty:  # not asked before: another thread may be emptying it, too
            pass

    def feed(self, message: tuple[dict, bytearray]) -> None:
        """Connection thread: a frame of the clip; waits while the loop has enough, gives up with the job or the client."""
        while not self.ended:
            try:
                self.frames.put(message, timeout=LOOK_S)
                break
            except queue.Full:
                if self.link.gone():
                    raise link.Broken("hung up with plates unread") from None
        if self.ended:
            self.end(self.ended)  # it may have ended while this plate waited

    def plates(self) -> Iterator[tuple[dict, bytearray]]:
        for _ in range(self.job.frames):
            while True:
                self.check()
                try:
                    message = self.frames.get(timeout=LOOK_S)
                    break
                except queue.Empty:
                    continue
            head, pixels = message
            self.job.check(pixels, bool(head.get("hint")))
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


def _why(error: Exception) -> tuple[str, str]:
    """Reason and text of the refusal for what a keyer raised."""
    if isinstance(error, Refused):
        return error.reason, str(error)
    log.error("a job failed", exc_info=error)
    return link.FAILED, "".join(traceback.format_exception(error)).strip()[-TEXT_LIMIT:]


class Service:
    """`_turn` guards who has the card. Nothing is sent to a client while it is held: a slow one would stop all others."""

    def __init__(
        self, keyer: Keyer, hello: dict, card: CardLock,
        park_after: float = PARK_AFTER_S, end_after: float = END_AFTER_S, quiet: float = QUIET_S,
        left_after: float = LEFT_AFTER_S,
    ):  # fmt: skip
        self._keyer = keyer
        self._hello = hello
        self._card = card
        self._park_after, self._end_after, self._quiet = park_after, end_after, quiet
        self._left_after = left_after
        self._turn = threading.Condition()  # guards what follows
        self._waiting: collections.deque[Task] = collections.deque()
        self._running: Task | None = None
        self._releasing: list[Task] = []  # who waits for the card; nobody slips in before them
        self._quiet_until = 0.0
        self._ending = False  # no more jobs
        self._ended = False  # the worker stops
        self._last_use = time.monotonic()
        self._clients = 0  # connected now
        self._left_at: float | None = None  # when the last one hung up; None while one is there or before the first

    def run(self, listener: socket.socket) -> None:
        """Serves until there was no job for long, or all clients have left."""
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
        with self._turn:
            if self._ending:
                return client.close()  # without a hello: the client starts the next service
            self._clients += 1
            self._left_at = None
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
        ask = task.head.get("ask")
        if ask in (link.ASK_FRAME, link.ASK_CLIP):
            return self._enqueue(task)
        if ask == link.ASK_RELEASE:
            return self._release(task)
        if ask == link.ASK_PARK:
            return self._park(task)
        if ask == link.ASK_ESTIMATE:
            return self._estimate(task)
        if ask == link.ASK_CANCEL:
            return self._cancel(task)
        if ask == link.ASK_END:
            return self._end(task)
        task.refuse(link.BAD, f"nothing known about {ask!r}")

    def _enqueue(self, task: Task) -> None:
        dropped = []
        try:
            task.read()
            wrong = None
        except Refused as error:
            wrong = _why(error)
        with self._turn:
            if self._ending:
                raise link.Broken("the service ends")  # hung up: the client starts the next one
            refusal = wrong or self._against(task)
            if refusal is None:
                if not task.is_clip:
                    dropped = self._take_out(lambda t: t.link is task.link and not t.is_clip, link.DROPPED)
                self._waiting.append(task)
                self._turn.notify_all()
        if refusal is not None:
            task.stop(refusal[0])
            task.refuse(*refusal)
        for old in dropped:
            old.refuse(link.DROPPED, "a newer frame was asked for")

    def _against(self, task: Task) -> tuple[str, str] | None:
        """Why the job is not taken. Call with `_turn`."""
        if not self._may_use():
            return link.HELD, HELD_TEXT
        self._last_use = time.monotonic()  # a job, unlike an estimate
        if not task.is_clip and any(other.is_clip for other in (self._running, *self._waiting) if other is not None):
            return link.BUSY, "a clip is being keyed"
        return None

    def _take_out(self, which: Callable[[Task], bool], why: str) -> list[Task]:
        """Removes waiting jobs, ended. Call with `_turn`, refuse them after it."""
        found = [task for task in self._waiting if which(task)]
        for task in found:
            self._waiting.remove(task)
            task.end(why)
        return found

    def _kept(self) -> bool:
        """Whether the card is kept for who asked for its release. Call with `_turn`."""
        return bool(self._releasing) or time.monotonic() < self._quiet_until

    def _may_use(self) -> bool:
        """Whether this service has the card or gets it now. Call with `_turn`."""
        if self._kept():
            return False
        return self._card.take()

    def _release(self, task: Task) -> None:
        """Refuses what waits, stops what runs if asked to; the rest in a thread, as this one has plates to read."""
        with self._turn:
            self._releasing.append(task)
            refused = self._take_out(lambda _: True, link.HELD)
            if self._running is not None and task.head.get("stop"):
                self._running.stop(link.HELD)
        for other in refused:  # each on its own: a client that does not read must not hold up the release
            threading.Thread(target=other.refuse, args=(link.HELD, HELD_TEXT), daemon=True).start()
        threading.Thread(target=self._empty, args=(task,), daemon=True).start()

    def _empty(self, task: Task) -> None:
        """Waits for what runs, empties the card, then answers; gives up when the one who asked does."""
        with self._turn:
            self._turn.wait_for(lambda: self._running is None or task.ended)
            self._releasing.remove(task)
            if not task.ended:
                self._keyer.drop()
                self._card.free()
                self._quiet_until = time.monotonic() + self._quiet
                log.info("the card was released for another program")
        if task.ended:
            return task.tell_end()
        task.answer(link.DONE)

    def _has_work(self) -> bool:
        """Call with `_turn`."""
        return bool(self._running is not None or self._waiting or self._releasing)

    def _leave_card(self) -> None:
        """The model waits in RAM. Call with `_turn`, while nothing runs."""
        self._keyer.park()
        self._card.free()

    def _park(self, task: Task) -> None:
        """Leaves the card at once unless there is work; the next job brings the model back."""
        with self._turn:
            busy = self._has_work()
            if not busy and self._card.held:
                self._leave_card()
                log.info("the model left the card for another program")
        if busy:
            return task.refuse(link.BUSY, "a job waits or runs")
        task.answer(link.DONE)

    def _cancel(self, task: Task) -> None:
        """Ends the client's job of that id; one that runs is answered when it has stopped."""
        def meant(other: Task) -> bool:
            return other.link is task.link and other.head.get("id") == task.head.get("id")

        with self._turn:
            stopped = self._take_out(meant, link.CANCELLED)
            self._stop(meant, link.CANCELLED)
        for other in stopped:
            other.tell_end()

    def _stop(self, which: Callable[[Task], bool], why: str) -> None:
        """Stops the running job and waiting releases. Call with `_turn`."""
        for task in (self._running, *self._releasing):
            if task is not None and which(task):
                task.stop(why)
        self._turn.notify_all()

    def _end(self, task: Task) -> None:
        """Ends the service unless it has work: nobody's job is taken away."""
        with self._turn:
            busy = self._has_work()
            self._ending = self._ending or not busy
        if busy:
            return task.refuse(link.BUSY, "a job waits or runs")
        task.answer(link.DONE)
        with self._turn:  # only now: the process ends with the worker
            self._ended = True
            self._turn.notify_all()

    def _estimate(self, task: Task) -> None:
        refusal, found = None, {}
        try:
            task.read()
        except Refused as error:
            return task.refuse(*_why(error))
        with self._turn:
            had = self._card.held
            if not self._may_use():
                refusal = link.HELD, HELD_TEXT
            else:
                try:
                    found = self._keyer.estimate(task.job)
                except Exception as error:
                    refusal = _why(error)
                if not had:
                    self._card.free()  # nothing was put on the card
        if refusal is not None:
            return task.refuse(*refusal)
        task.answer(link.DONE, **found)

    def _leave(self, client: Link) -> None:
        with self._turn:
            left = self._take_out(lambda task: task.link is client, HUNG_UP)
            self._clients -= 1
            if not self._clients:
                self._left_at = time.monotonic()
            self._stop(lambda task: task.link is client, HUNG_UP)  # wakes the worker, too
        for task in left:
            task.note(f"{HUNG_UP} before its turn")

    # --- the worker ---

    def _work(self) -> None:
        while (task := self._next()) is not None:
            self._do(task)
            with self._turn:
                self._running = None
                self._last_use = time.monotonic()
                self._turn.notify_all()

    def _next(self) -> Task | None:
        """The next job; parks the model and leaves the card while there is none. None: no job for long, or all
        clients have left."""
        with self._turn:
            while not self._waiting:
                now = time.monotonic()
                idle = now - self._last_use
                alone = self._left_at is not None and now - self._left_at >= self._left_after
                if self._card.held and not alone and idle >= self._park_after:
                    self._leave_card()
                    log.info("no job for long: the model left the card")
                if self._ended or alone or idle >= self._end_after:
                    self._ending = True
                    return None  # the end of the process empties the card and frees its lock
                wait = (self._park_after if self._card.held else self._end_after) - idle
                if self._left_at is not None:
                    wait = min(wait, self._left_at + self._left_after - now)
                self._turn.wait(wait)
            self._running = self._waiting.popleft()
            return self._running

    def _do(self, task: Task) -> None:
        task.note("begins")
        try:
            task.check()
            self._keyer.claim(task.job)
            if not self._keyer.loaded:
                task.loading()
                self._keyer.load(task.loading)
                log.info("the model was loaded")
            if task.is_clip:
                self._keyer.clip(task.job, task.plates(), Clip(task))
                reached = task.answer(link.DONE)
            else:
                key = self._keyer.frame(task.job, task.pixels)
                task.check()
                reached = task.answer(link.DONE, key, **task.job.used())
            task.note("done" if reached else HUNG_UP)
        except Cancelled:
            task.tell_end()
        except Exception as error:
            task.refuse(*_why(error))
        finally:
            task.end(OVER)
