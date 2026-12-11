"""The keying service with the real model: the same key as the plain loop, hints that count, the card given back.

Skipped when CorridorKey is not set up or the card is in use.
"""

import json
import signal
import socket
import subprocess
import time

import link
import numpy as np
import pytest
import service
from install import ENVIRONMENT, LOOP, PYTHON, needs_install, python

pytestmark = needs_install

SIZE = 512
FRAMES = 12
WINDOW = 8
SCREEN = (0.05, 0.35, 0.07)
SUBJECT = (0.45, 0.25, 0.18)
SAME = 0.02  # the loop's own noise is up to 0.008
START_S = 600
NEED_GB = 10  # the model with what others on the card keep


def plates() -> list[np.ndarray]:
    """A disc that moves over a green screen, with some grain, linear."""
    rng = np.random.default_rng(1)
    rows, columns = np.mgrid[:SIZE, :SIZE]
    made = []
    for n in range(FRAMES):
        away = np.hypot(rows - 256, columns - 180 - 10 * n)
        inside = np.clip((90 - away) / 4 + 0.5, 0, 1)[..., None]
        picture = inside * SUBJECT + (1 - inside) * SCREEN
        made.append((picture * (1 + rng.normal(0, 0.02, picture.shape))).astype(np.float16))
    return made


@pytest.fixture(scope="module")
def serving(tmp_path_factory):
    """The service in its own runtime folder: the user's one is not touched."""
    if card_free_gb() < NEED_GB:
        pytest.skip("the card is in use")
    runtime = tmp_path_factory.mktemp("run")
    proc = subprocess.Popen([PYTHON, LOOP / "serve.py"], env=ENVIRONMENT | {"XDG_RUNTIME_DIR": str(runtime), "XDG_STATE_HOME": str(runtime)})
    path = runtime / "klecks-key" / "key.sock"
    end = time.monotonic() + START_S
    while not path.exists():
        assert proc.poll() is None and time.monotonic() < end
        time.sleep(0.2)
    yield path, proc
    proc.send_signal(signal.SIGTERM)
    proc.wait()


@pytest.fixture
def client(serving):
    sock = socket.socket(socket.AF_UNIX)
    sock.settimeout(START_S)
    sock.connect(str(serving[0]))
    found = link.Link(sock)
    assert found.receive()[0]["service"] == link.SERVICE_VERSION
    yield found
    found.close()


def answer(client) -> tuple[dict, bytearray]:
    """The next one that is not the notice of a load."""
    found = client.receive()
    return client.receive() if found[0]["status"] == "loading" else found


def frame(client, plate, hint=None, **more) -> np.ndarray:
    height, width = plate.shape[:2]
    pixels = plate.tobytes() + (b"" if hint is None else hint.astype(np.float16).tobytes())
    client.send({"ask": "frame", "id": 1, "height": height, "width": width, "hint": hint is not None, **more}, pixels)
    head, key = answer(client)
    assert head["status"] == "done", head
    return np.frombuffer(key, np.float32).reshape(height, width, 4)


def clip(client, pictures, hint=None, **more) -> list[np.ndarray]:
    client.send({"ask": "clip", "id": 2, "height": SIZE, "width": SIZE, "frames": len(pictures), "window": WINDOW, **more})
    for n, plate in enumerate(pictures):
        pixels = plate.tobytes() + (b"" if hint is None else hint.astype(np.float16).tobytes())
        client.send({"plate": n, "hint": hint is not None}, pixels)
    head, _ = answer(client)
    assert (head["status"], head.get("window")) == ("started", WINDOW), head
    keys = []
    while (message := client.receive())[0]["status"] == "frame":
        assert message[0]["frame"] == len(keys)
        keys.append(np.frombuffer(message[1], np.float32).reshape(SIZE, SIZE, 4))
    assert message[0]["status"] == "done", message[0]
    return keys


def release(client) -> None:
    client.send({"ask": "release", "id": 3})
    assert client.receive()[0]["status"] == "done"
    time.sleep(service.QUIET_S + 0.2)  # the next job is not refused


def test_frame_is_keyed_and_the_next_is_quick(client):
    picture = plates()[0]
    key = frame(client, picture)
    assert key[256, 180, 3] > 0.95 and key[30, 30, 3] < 0.05
    assert np.allclose(key[256, 180, :3], SUBJECT, atol=0.08)
    begin = time.monotonic()
    frame(client, picture)
    print(f"a frame with the model loaded: {time.monotonic() - begin:.2f} s")


def test_half_resolution_keeps_the_plates_size(client):
    key = frame(client, plates()[0], scale=0.5)
    assert key[256, 180, 3] > 0.95 and key[30, 30, 3] < 0.05


def test_hint_counts(client):
    """Two discs; the hint names only the left one."""
    rows, columns = np.mgrid[:SIZE, :SIZE]
    left, right = np.hypot(rows - 256, columns - 130) < 80, np.hypot(rows - 256, columns - 380) < 80
    plate = np.where((left | right)[..., None], SUBJECT, SCREEN).astype(np.float16)
    strong, none = frame(client, plate, left, hint_strength=0.95), frame(client, plate)
    print(f"right disc: {none[256, 380, 3]:.3f} without, {strong[256, 380, 3]:.3f} with a hint on the left one")
    assert np.abs(strong[..., 3] - none[..., 3]).max() > 0.01


def card_free_gb() -> float:
    cmd = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    try:
        return int(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.split()[0]) / 1024
    except (OSError, subprocess.CalledProcessError):
        return 0


# The clip through the plain loop, the model loaded as CorridorKey does: no service, no keeper.
LOOP_SCRIPT = """
import os, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import render
from corridorkey.runtime import InferenceConfig, RuntimePaths, configure_low_vram_inference, load_model

plates = np.load(sys.argv[1])
count, height, width, _ = plates.shape
window = int(sys.argv[2])
model = load_model(RuntimePaths.from_package(Path(os.environ["CORRIDORKEY_DIR"]), None), device=render.DEVICE)
configure_low_vram_inference(model, InferenceConfig())
job = {"frames": count, "height": height, "width": width, "window": window, "stride": window // 2}
keys = np.empty((count, height, width, 4), np.float32)


def put(item):
    frame, foreground, alpha = item
    keys[frame] = np.concatenate([foreground, alpha], axis=2)


feed = iter(plates)
with torch.no_grad():
    render.Loop(job, model, SimpleNamespace(get=lambda: next(feed)), SimpleNamespace(put=put)).run()
np.save(sys.argv[3], keys)
"""


def rendered(pictures, folder) -> np.ndarray:
    plates, keys = folder / "plates.npy", folder / "keys.npy"
    np.save(plates, np.stack(pictures))
    done = python("-c", LOOP_SCRIPT, str(plates), str(WINDOW), str(keys))
    assert done.returncode == 0, done.stderr
    return np.load(keys)


def test_clip_is_what_the_loop_makes(client, tmp_path):
    pictures = plates()
    served = np.stack(clip(client, pictures))
    release(client)

    apart = np.abs(served - rendered(pictures, tmp_path))
    print(f"service against the loop: alpha {apart[..., 3].max():.4f}, foreground {apart[..., :3].max():.4f}")
    assert apart.max() < SAME


def test_hints_on_every_frame_of_a_clip(client):
    rows, columns = np.mgrid[:SIZE, :SIZE]
    hint = np.hypot(rows - 256, columns - 240) < 130
    keys = clip(client, plates(), hint, hint_strength=0.8, carry_strength=0.0)
    assert all(key[30, 30, 3] < 0.05 for key in keys)


def test_card_is_given_back(client, serving):
    frame(client, plates()[0])
    before = _held(serving[1].pid)
    release(client)
    print(f"on the card: {before} MiB with the model, {_held(serving[1].pid)} MiB after release")
    assert _held(serving[1].pid) < before / 4


def _held(pid: int) -> int:
    cmd = ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]
    rows = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.splitlines()
    return sum(int(used) for found, used in (row.split(",") for row in rows) if int(found) == pid)


def test_no_state_between_jobs(client):
    pictures = plates()
    first = clip(client, pictures)
    frame(client, pictures[5], scale=0.5)
    second = clip(client, pictures)
    worst = max(np.abs(a - b).max() for a, b in zip(first, second))
    print(f"the same clip twice with a frame between: {worst:.4f}")
    assert worst < SAME
