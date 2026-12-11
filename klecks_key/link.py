"""The bytes on the keying service's socket. Stdlib only. Clients frame their messages themselves, see PROTOCOL.md.

A message is SIZES (bytes of the head, bytes of the pixels), the head (JSON), the pixels. Per connection:

    service ──► client   hello: {"service", "loop", "commit"}
    client  ──► service  {"ask": "frame", "id", "height", "width", ...}   pixels: the plate, then the hint if "hint"
    service ──► client   {"id", "status": "loading"}                      only when the model has to be loaded first
                         {"id", "status": "done", ...}                    pixels: the key
    client  ──► service  {"ask": "clip", "id", "frames", "window", ...}, then per frame {"plate": n, "hint": bool}
    service ──► client   {"id", "status": "started", "window"}, then per frame {"id", "status": "frame", "frame": n},
                         {"id", "status": "done"}; frames come while the client still sends
    client  ──► service  {"ask": "estimate", "height", "width", "frames", "window"}
    client  ──► service  {"ask": "release", "stop": bool}                 empties the card, see `service.CardLock`

    client  ──► service  {"ask": "cancel", "id"}                          ends that job; its own answer says so

    client  ──► service  {"ask": "end"}                                   ends a service that has nothing to do

    plate: float16 linear Rec.709, H x W x 3; hint: float16, H x W; key: float32 linear foreground and alpha, H x W x 4.

A job ends early when the client hangs up. A refusal: {"id", "status": "refused", "reason", "text"}.
"""

import json
import select
import socket
import struct
import threading
from dataclasses import dataclass

SERVICE_VERSION = 1  # raise it when an older client would misread or miss something

SIZES = struct.Struct("<IQ")
TIMEVAL = struct.Struct("@ll")
SEND_WAIT_S = 60.0  # a client that takes nothing for this long is gone
HEAD_LIMIT = 1 << 16
PIXELS_LIMIT = 1 << 31

ASK_FRAME = "frame"
ASK_CLIP = "clip"
ASK_ESTIMATE = "estimate"
ASK_RELEASE = "release"
ASK_CANCEL = "cancel"
ASK_END = "end"

DONE = "done"
LOADING = "loading"  # the model was not in memory: the first answer of a job may take minutes
STARTED = "started"
FRAME = "frame"
REFUSED = "refused"

HELD = "held"  # somebody keeps the card for something else
BUSY = "busy"  # a clip is being keyed
DROPPED = "dropped"  # the same client asked for a newer frame before this one began
CANCELLED = "cancelled"
MEMORY = "memory"
BAD = "bad"
FAILED = "failed"

RGB = 3
SAMPLE_BYTES = 2  # of a plate and a hint: float16
WHOLE = ("height", "width", "frames", "window")  # 1 or more
SHARES = ("scale", "memory_share")  # above 0, at most 1
STRENGTHS = ("hint_strength", "carry_strength")  # 0 to 1


class Broken(ConnectionError):
    """The other side hung up in the middle of a message, or sent none."""


class Refused(Exception):
    """Why a job is not done: `reason` for the program, the text for its log."""

    def __init__(self, reason: str, text: str):
        super().__init__(text)
        self.reason = reason


@dataclass(frozen=True)
class Job:
    """What a client asks of the model, read and checked once for every keyer; the defaults are those of PROTOCOL.md."""

    height: int
    width: int
    frames: int = 1
    window: int = 1
    scale: float = 1.0
    hint: bool = False
    hint_strength: float = 0.95
    carry_strength: float = 0.95
    memory_share: float = 1.0
    low_memory: bool = False

    @classmethod
    def read(cls, head: dict) -> "Job":
        """Raises Refused for a wrong question. A frame is a clip of one, whatever it says of `frames` and `window`."""
        whole = WHOLE[:2] if head["ask"] == ASK_FRAME else WHOLE
        for name in whole:
            if name not in head:
                raise Refused(BAD, f"{name} is missing")
            if type(head[name]) is not int or head[name] < 1:
                raise Refused(BAD, f"{name} is a whole number above 0")

        given = {name: head[name] for name in whole}
        for name in (*SHARES, *STRENGTHS):
            if name not in head:
                continue
            value, lowest = head[name], "above 0" if name in SHARES else "at least 0"
            if type(value) not in (int, float) or not 0 <= value <= 1 or (name in SHARES and value == 0):
                raise Refused(BAD, f"{name} is {lowest} and at most 1")
            given[name] = float(value)
        return cls(**given, hint=bool(head.get("hint")), low_memory=bool(head.get("low_memory")))

    def check(self, pixels: bytes | bytearray, hint: bool) -> None:
        """Raises Refused when `pixels` are not a plate of this size, with the hint behind it if there is one."""
        wanted = self.height * self.width * (RGB + hint) * SAMPLE_BYTES
        if len(pixels) != wanted:
            raise Refused(BAD, f"{len(pixels)} bytes of pixels instead of {wanted}")

    def used(self) -> dict:
        """What the answer to a frame repeats."""
        return {"scale": self.scale, "hint": self.hint, "hint_strength": self.hint_strength}


class Link:
    """One connection. Several threads may send, one may receive."""

    def __init__(self, sock: socket.socket):
        self._sock = sock
        whole, part = divmod(SEND_WAIT_S, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, TIMEVAL.pack(int(whole), int(part * 1e6)))
        self._sending = threading.Lock()

    def send(self, head: dict, pixels: bytes | memoryview = b"") -> None:
        """A failure may leave half a message behind, so it ends the connection."""
        text = json.dumps(head).encode()
        with self._sending:
            try:
                self._sock.sendall(SIZES.pack(len(text), len(pixels)) + text)
                if pixels:
                    self._sock.sendall(pixels)
            except OSError:
                self._shut()
                raise

    def gone(self) -> bool:
        """Whether the other side hung up, also while messages of it are still unread."""
        poll = select.poll()
        poll.register(self._sock, select.POLLRDHUP)
        return bool(poll.poll(0))

    def receive(self) -> tuple[dict, bytearray] | None:
        """The next message; None when the other side hung up."""
        sizes = self._read(SIZES.size, may_end=True)
        if sizes is None:
            return None
        head_size, pixels_size = SIZES.unpack(sizes)
        if head_size > HEAD_LIMIT or pixels_size > PIXELS_LIMIT:
            raise Broken("no message of the keying service")
        try:
            head = json.loads(self._read(head_size))
        except ValueError as error:
            raise Broken("a head that is no JSON") from error
        if not isinstance(head, dict):
            raise Broken("a head that is no object")
        return head, self._read(pixels_size)

    def close(self) -> None:
        """Ends a `receive` that waits in another thread, too."""
        self._shut()
        self._sock.close()

    def _shut(self) -> None:
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def _read(self, size: int, may_end: bool = False) -> bytearray | None:
        data = bytearray(size)
        view = memoryview(data)
        got = 0
        while got < size:
            step = self._sock.recv_into(view[got:])
            if step:
                got += step
                continue
            if may_end and got == 0:
                return None
            raise Broken("the other side hung up in a message")
        return data
