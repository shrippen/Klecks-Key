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

ANSWERED = {"scale": 1.0, "hint": False, "hint_strength": 0.95}  # a frame's fields that its answer repeats, with defaults


def used(job: dict) -> dict:
    return {name: job.get(name, default) for name, default in ANSWERED.items()}


class Broken(ConnectionError):
    """The other side hung up in the middle of a message, or sent none."""


class Refused(Exception):
    """Why a job is not done: `reason` for the program, the text for its log."""

    def __init__(self, reason: str, text: str):
        super().__init__(text)
        self.reason = reason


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
