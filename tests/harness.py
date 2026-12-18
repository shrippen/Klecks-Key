"""What the tests of the program share: starting it, and a client that speaks `PROTOCOL.md`."""

import json
import os
import re
import socket
import struct
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).parents[1]
SERVICE_VERSION = int(re.search(r"SERVICE_VERSION: u32 = (\d+)", (REPO / "src/link.rs").read_text())[1])
PATIENCE_S = 5
BIN_ENV = "KLECKS_KEY_BIN"
BIN = Path(os.environ.get(BIN_ENV) or REPO / "target/release/klecks-key")
SIZES = struct.Struct("<IQ")


def until(true) -> None:
    end = time.monotonic() + PATIENCE_S
    while not true():
        assert time.monotonic() < end, "did not happen"
        time.sleep(0.01)


class Link:
    """One connection, as a client writes it (`example.py` has the same in a few lines)."""

    def __init__(self, sock: socket.socket):
        self._sock = sock
        self._stream = sock.makefile("rb")

    def send(self, head: dict, pixels: bytes = b"") -> None:
        text = json.dumps(head).encode()
        self._sock.sendall(SIZES.pack(len(text), len(pixels)) + text + pixels)

    def receive(self) -> tuple[dict, bytes]:
        head, pixels = SIZES.unpack(self._stream.read(SIZES.size))
        return json.loads(self._stream.read(head)), self._stream.read(pixels)

    def close(self) -> None:
        self._stream.close()
        self._sock.close()


def head(client: Link) -> dict:
    return client.receive()[0]


def answer(client: Link) -> tuple[dict, bytes]:
    """The next one that is not the notice of a load."""
    found = client.receive()
    return client.receive() if found[0]["status"] == "loading" else found


def connect(path: Path, timeout: float = PATIENCE_S) -> Link:
    """As a program does: over the socket, with the greeting still to read."""
    sock = socket.socket(socket.AF_UNIX)
    sock.settimeout(timeout)
    sock.connect(str(path))
    return Link(sock)


def start(tmp_path, *words, env: dict | None = None, **how) -> subprocess.Popen:
    """The program (`klecks-key`, or `$KLECKS_KEY_BIN`) as a process in its own runtime folder."""
    env = os.environ | {"XDG_RUNTIME_DIR": str(tmp_path), "CORRIDORKEY_DIR": str(tmp_path)} | (env or {})
    return subprocess.Popen([BIN, *words], env=env, **how)


def socket_of(tmp_path) -> Path:
    """The socket of a service started in `tmp_path`, once it is there."""
    path = tmp_path / "klecks-key" / "key.sock"
    until(path.exists)
    return path
