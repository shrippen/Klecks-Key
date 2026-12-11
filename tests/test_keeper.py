"""Which hints the keeper's loop gives the model: CorridorKey's Python on the CPU, no model runs. Skipped when it is not set up."""

import json

import pytest
from install import needs_install, python

SCRIPT = """
import json, sys
from types import SimpleNamespace
import numpy as np
import torch
import keeper, plan, render

render.DEVICE = "cpu"
SIZE, WINDOW = 64, 4


def quality(levels, carried=(), **more):
    '''The first window's hint quality per frame; levels: the hint's value per frame, None: no hint.'''
    def frames():
        for level in levels:
            plate = np.zeros((SIZE, SIZE, 3), np.float16).tobytes()
            hint = b"" if level is None else np.full((SIZE, SIZE), level, np.float16).tobytes()
            yield {"hint": level is not None}, plate + hint

    job = {"frames": WINDOW, "height": SIZE, "width": SIZE, "window": WINDOW, "stride": 2, "hint_strength": 0.8, **more}
    plates = keeper.Plates(frames(), job, (SIZE, SIZE))
    model = SimpleNamespace(foundations=SimpleNamespace(rvm=None), stage1=None, stage2=None)
    loop = plates.loop = keeper.ServedLoop(job, model, plates, None, None, False)
    for _ in levels:
        plates.get()
    for frame in carried:
        loop.carry[frame] = torch.ones(1, *loop.shape)
    found = loop.hints(plan.Window(0, 0, WINDOW, WINDOW))[1][0]
    return [round(float(q), 2) for q in found]


print(json.dumps({
    "none": quality([None] * 4),
    "some": quality([None, 1, None, 1]),
    "nobody": quality([0, 0.04, 0, 0]),
    "nobody at first": quality([0, 1, 1, 1]),
    "carried first": quality([1, 1, 1, 1], carried=(0, 1), carry_strength=0.9),
    "never carried": quality([1, 1, None, 1], carried=(0, 1), carry_strength=0),
}))
"""


@needs_install
def test_hints_per_frame():
    done = python("-c", SCRIPT)
    assert done.returncode == 0, done.stderr

    near = pytest.approx
    found = json.loads(done.stdout.strip().splitlines()[-1])
    assert found == {
        "none": [-1] * 4,
        "some": near([0, 0.8, 0, 0.8], abs=0.01),
        "nobody": [-1] * 4,
        "nobody at first": near([0, 0.8, 0.8, 0.8], abs=0.01),
        "carried first": near([0.9, 0.9, 0.8, 0.8], abs=0.01),
        "never carried": near([0.8, 0.8, 0, 0.8], abs=0.01),
    }


# A clip that fails in its first cycle: what is left of its loop once the failure is dealt with.
FAIL_SCRIPT = """
import gc, json, weakref
from types import SimpleNamespace
import numpy as np
import keeper, render

gc.disable()
render.DEVICE = "cpu"
loops = []


class Failing(keeper.ServedLoop):
    def run(self):
        loops.append(weakref.ref(self))
        self.frames.get()
        raise RuntimeError("as a card that is full")


keeper.ServedLoop = Failing
served = keeper.Keeper()
served._model = SimpleNamespace(foundations=SimpleNamespace(rvm=None), stage1=None, stage2=None)
job = {"frames": 4, "height": 64, "width": 64, "window": 4}
plate = ({}, np.zeros((64, 64, 3), np.float16).tobytes())
try:
    served._run(job, iter([plate] * 4), None, None, False)
except RuntimeError:
    pass
served._budget_gb = lambda job: 0.0
print(json.dumps({"left": sum(loop() is not None for loop in loops), "window": served.estimate(job)["window"]}))
"""


@needs_install
def test_failed_clip_leaves_nothing_behind():
    """Its views would stay on the card until Python happens to collect them."""
    done = python("-c", FAIL_SCRIPT)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().splitlines()[-1]) == {"left": 0, "window": 0}


# The models are missing: a stand-in for setup.sh "downloads" them, fails, or takes for ever.
FETCH_SCRIPT = """
import json, sys
from pathlib import Path
import keeper, link
from service import Cancelled

place = Path(sys.argv[1])
found = {}


def fetch(name, script, still=lambda: None):
    keeper.SETUP = place / name
    keeper.SETUP.write_text("#!/bin/sh\\n" + script)
    keeper.SETUP.chmod(0o755)
    keeper.STILL_S = 0.1
    try:
        keeper.fetch_models(still)
        found[name] = "there"
    except (Cancelled, link.Refused) as error:
        found[name] = type(error).__name__
        found[name + " text"] = str(error)


def stop():
    raise Cancelled


fetch("good", f'echo "$1" > {place}/asked')
fetch("bad", "echo no room >&2; exit 1")
fetch("slow", f"echo $$ > {place}/pid; sleep 600", stop)
found["asked"] = (place / "asked").read_text().strip()
found["left"] = (place / "pid").exists() and Path("/proc", (place / "pid").read_text().strip()).exists()


def full(*args, **more):
    raise keeper.torch.cuda.OutOfMemoryError("full")


keeper.SETUP = place / "good"
keeper.load_model = full
try:
    keeper.Keeper().load(lambda: None)
except Exception as error:
    found["full card"] = getattr(error, "reason", repr(error))
print(json.dumps(found))
"""


@needs_install
def test_missing_models_are_fetched(tmp_path):
    done = python("-c", FETCH_SCRIPT, str(tmp_path))
    assert done.returncode == 0, done.stderr
    found = json.loads(done.stdout.strip().splitlines()[-1])
    more = {"bad text": "the models could not be fetched: no room", "slow text": "", "full card": "memory"}
    assert found == {"good": "there", "bad": "Refused", "slow": "Cancelled", "asked": "--models", "left": False, **more}


# What passes between the client and the loop: the pixels in and out, and the second try when the card is full.
PIXELS_SCRIPT = """
import json
from types import SimpleNamespace
import numpy as np
import torch
import keeper, link, protocol, render

render.DEVICE = "cpu"
found = {}
job = {"height": 90, "width": 120, "frames": 1, "window": 2, "scale": 0.5}
plate = np.empty((90, 120, 3), np.float16)
plate[:, :60] = 0.1, 0.4, 0.2
plate[:, 60:] = 0.5, 0.3, 0.7


class Echo(keeper.ServedLoop):
    '''Gives each plate back as the foreground, and its red as the alpha.'''

    def run(self):
        for frame in range(self.total):
            seen = self.frames.get()
            found["seen"] = seen.shape
            self.results.put((frame, protocol.Output.ALPHA, seen[..., :1].astype(np.float32)))
            self.results.put((frame, protocol.Output.FG, seen.astype(np.float32)))


def served(loop):
    keeper.ServedLoop = loop
    made = keeper.Keeper()
    made._model = SimpleNamespace(foundations=SimpleNamespace(rvm=None), stage1=None, stage2=None)
    made.park = lambda: found.__setitem__("parked", found.get("parked", 0) + 1)
    return made


keeper.Keeper._budget_gb = lambda self, job: 100.0
used, key = served(Echo).frame(job, bytearray(plate.tobytes()))
key = np.frombuffer(key, np.float32).reshape(90, 120, 4)
found["used"] = used
found["left"], found["right"] = key[45, 10].tolist(), key[45, 110].tolist()
found["sizes"] = [keeper._inner({"height": 1080, "width": 1920, "scale": scale}) for scale in (1, 0.5, 2 / 3)]

for name, pixels in (("short", plate.tobytes()[:-2]), ("long", plate.tobytes() + bytes(2))):
    try:
        served(Echo).frame(job, bytearray(pixels))
    except ValueError as error:
        found[name] = str(error)


def full(times):
    '''A loop for which the card is full the first `times` times, and which tries had the whole model on the card.'''
    tries = []

    class Full(Echo):
        def run(self):
            tries.append(self._resident)
            if len(tries) <= times:
                raise torch.cuda.OutOfMemoryError("full")
            super().run()

    return Full, tries


for name, times, more in (("once", 1, {}), ("twice", 2, {}), ("low memory", 1, {"low_memory": True})):
    found["parked"] = 0
    loop, tries = full(times)
    try:
        served(loop).frame(job | more, bytearray(plate.tobytes()))
        outcome = "keyed"
    except link.Refused as error:
        outcome = error.reason
    found[name] = [outcome, tries, found["parked"]]

loop, tries = full(1)
clip = SimpleNamespace(started=lambda window: None, give=lambda frame, key: None, check=lambda: None)
try:
    served(loop).clip(job, iter([({}, bytearray(plate.tobytes()))]), clip)
except link.Refused as error:
    found["clip"] = [error.reason, tries]
print(json.dumps(found))
"""


@needs_install
def test_pixels_between_client_and_loop():
    done = python("-c", PIXELS_SCRIPT)
    assert done.returncode == 0, done.stderr
    found = json.loads(done.stdout.strip().splitlines()[-1])

    near = pytest.approx
    assert found["seen"] == [45, 60, 3]
    assert found["sizes"] == [[1080, 1920], [540, 960], [720, 1280]]
    assert found["left"] == near([0.1, 0.4, 0.2, 0.1], abs=1e-3)  # red, green, blue, alpha, at the plate's size
    assert found["right"] == near([0.5, 0.3, 0.7, 0.5], abs=1e-3)
    assert found["used"] == {"scale": 0.5, "hint": False, "hint_strength": 0.95}
    assert found["short"] == "32399 values instead of 32400"
    assert found["long"] == "32401 values instead of 32400"

    assert found["once"] == ["keyed", [True, False], 1]  # first with the whole model on the card, then a group at a time
    assert found["twice"] == ["memory", [True, False], 2]
    assert found["low memory"] == ["memory", [False], 1]
    assert found["clip"] == ["memory", [False]]
