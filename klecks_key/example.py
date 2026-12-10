"""Keys one frame: `python example.py`. The service must run (`python serve.py --fake` needs no card). See PROTOCOL.md."""

import json
import os
import socket
import struct

import numpy as np

SIZES = struct.Struct("<IQ")


def send(sock: socket.socket, head: dict, pixels: bytes = b"") -> None:
    text = json.dumps(head).encode()
    sock.sendall(SIZES.pack(len(text), len(pixels)) + text + pixels)


def receive(stream) -> tuple[dict, bytes]:
    head, pixels = SIZES.unpack(stream.read(SIZES.size))
    return json.loads(stream.read(head)), stream.read(pixels)


height, width = 270, 480
plate = np.full((height, width, 3), (0.05, 0.35, 0.07), np.float16)  # a green screen, linear
plate[80:200, 180:300] = (0.45, 0.25, 0.18)  # and something before it

with socket.socket(socket.AF_UNIX) as sock:
    sock.connect(os.environ["XDG_RUNTIME_DIR"] + "/klecks-key/key.sock")
    stream = sock.makefile("rb")
    assert receive(stream)[0]["service"] == 1
    send(sock, {"ask": "frame", "id": 1, "height": height, "width": width}, plate.tobytes())
    answer, pixels = receive(stream)
    while answer["status"] == "loading":
        answer, pixels = receive(stream)

assert answer["status"] == "done", answer
key = np.frombuffer(pixels, np.float32).reshape(height, width, 4)
print(f"alpha on the subject {key[140, 240, 3]:.2f}, on the screen {key[20, 20, 3]:.2f}")
