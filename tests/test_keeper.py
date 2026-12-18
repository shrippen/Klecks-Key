"""Which hints the keeper's loop gives the model: CorridorKey's Python on the CPU, no model runs. Skipped when it is not set up."""

import json

import pytest
from install import needs_install, python

SCRIPT = """
import json, sys
from types import SimpleNamespace
import numpy as np
import torch
import keeper, link, plan, render

render.DEVICE = "cpu"
SIZE, WINDOW = 64, 4


def quality(levels, carried=(), **more):
    '''The first window's hint quality per frame; levels: the hint's value per frame, None: no hint.'''
    def frames():
        for level in levels:
            plate = np.zeros((SIZE, SIZE, 3), np.float16).tobytes()
            hint = b"" if level is None else np.full((SIZE, SIZE), level, np.float16).tobytes()
            yield {"hint": level is not None}, plate + hint

    job = link.Job(SIZE, SIZE, WINDOW, WINDOW, hint_strength=0.8, **more)
    plates = keeper.Plates(frames(), job)
    model = SimpleNamespace(foundations=SimpleNamespace(rvm=None), stage1=None, stage2=None)
    loop = plates.loop = keeper.ServedLoop(job, WINDOW, model, plates, None, None, False)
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
import keeper, link, render

gc.disable()
render.DEVICE = "cpu"
loops = []


class Failing(keeper.ServedLoop):
    def run(self):
        loops.append(weakref.ref(self))
        self.frames.get()
        raise RuntimeError("as a card that is full")


keeper.ServedLoop = Failing
served = keeper.Keeper(None)
served._model = SimpleNamespace(foundations=SimpleNamespace(rvm=None), stage1=None, stage2=None)
job = link.Job(64, 64, 4, 4)
plate = ({}, np.zeros((64, 64, 3), np.float16).tobytes())
try:
    served._run(job, 4, iter([plate] * 4), None, None, False)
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
    keeper.Keeper(None).load(lambda: None)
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
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import torch
import keeper, link, plan, render

render.DEVICE = "cpu"
found = {}
job = link.Job(90, 120, window=2)
plate = np.empty((90, 120, 3), np.float16)
plate[:, :60] = 0.1, 0.4, 0.2
plate[:, 60:] = 0.5, 0.3, 0.7
plate[60:] += 0.1


class Echo(keeper.ServedLoop):
    '''Gives each plate back as the foreground, and its red as the alpha.'''

    def run(self):
        for frame in range(self.total):
            seen = self.frames.get()
            found["seen"] = seen.shape
            self.results.put((frame, seen.astype(np.float32), seen[..., :1].astype(np.float32)))


def served(loop):
    keeper.ServedLoop = loop
    made = keeper.Keeper(None)
    made._model = SimpleNamespace(foundations=SimpleNamespace(rvm=None), stage1=None, stage2=None)
    made._unload = lambda: found.__setitem__("parked", found.get("parked", 0) + 1)
    return made


keeper.Keeper._budget_gb = lambda self, job: 100.0
held = []
keeper.Keeper._hold = lambda self, job, need_gb: held.append(round(need_gb, 3))
key = served(Echo).frame(job, bytearray(plate.tobytes()))
key = np.frombuffer(key, np.float32).reshape(90, 120, 4)
found["left"], found["right"], found["below"] = (key[at].tolist() for at in ((20, 10), (20, 110), (80, 10)))
found["edge"] = key[20, 58:62, 0].tolist()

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


for name, times, asked in (("once", 1, job), ("twice", 2, job), ("low memory", 1, replace(job, low_memory=True))):
    found["parked"] = 0
    loop, tries = full(times)
    try:
        served(loop).frame(asked, bytearray(plate.tobytes()))
        outcome = "keyed"
    except link.Refused as error:
        outcome = error.reason
    found[name] = [outcome, tries, found["parked"]]

found["parked"] = 0
loop, tries = full(1)
clip = SimpleNamespace(started=lambda window: None, give=lambda frame, key: None, check=lambda: None)
try:
    served(loop).clip(job, iter([({}, bytearray(plate.tobytes()))]), clip)
except link.Refused as error:
    found["clip"] = [error.reason, tries, found["parked"]]
found["refused"] = held == [round(plan.need_gb(90, 120, job.frames, job.window), 3)] * 2
held.clear()
served(Echo).clip(job, iter([({}, bytearray(plate.tobytes()))]), clip)
found["held"] = held == [round(need, 3) for need in (plan.need_gb(90, 120, job.frames, job.window), plan.frame_need_gb(90, 120))]
print(json.dumps(found))
"""


@needs_install
def test_pixels_between_client_and_loop():
    done = python("-c", PIXELS_SCRIPT)
    assert done.returncode == 0, done.stderr
    found = json.loads(done.stdout.strip().splitlines()[-1])

    near = pytest.approx
    assert found["seen"] == [90, 120, 3]
    assert found["left"] == near([0.1, 0.4, 0.2, 0.1], abs=1e-3)  # red, green, blue, alpha
    assert found["right"] == near([0.5, 0.3, 0.7, 0.5], abs=1e-3)
    assert found["below"] == near([0.2, 0.5, 0.3, 0.2], abs=1e-3)
    assert found["edge"] == near([0.1, 0.1, 0.5, 0.5], abs=1e-3)

    assert found["once"] == ["keyed", [True, False], 1]  # first with the whole model on the card, then a group at a time
    assert found["twice"] == ["memory", [True, False], 2]
    assert found["low memory"] == ["memory", [False], 1]
    assert found["clip"] == ["memory", [False], 1]
    assert found["refused"], "the next try needs the room of the window"
    assert found["held"], "a clip asks for the room of its window, and for a frame's once it is over"


# When the room asked for is given back: the model is parked because nobody works, and dropped; not after each job.
ROOM_SCRIPT = """
import json
from types import SimpleNamespace
import keeper, link, render

render.DEVICE = "cpu"
said = []
room = SimpleNamespace(hold=lambda gib, card: said.append("hold"), withdraw=lambda: said.append("withdraw"))
keeper.torch.cuda.get_device_properties = lambda device: SimpleNamespace(total_memory=24 * 2**30)
keeper._card = lambda: "0000:0D:00.0"
made = keeper.Keeper(room)
job = link.Job(64, 64)
for leave in (made.park, made.drop):
    made.claim(job)
    leave()
print(json.dumps(said))
"""


@needs_install
def test_room_is_given_back_when_nobody_works():
    """The service may live on for half an hour; Resolve should have the whole card by then."""
    done = python("-c", ROOM_SCRIPT)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().splitlines()[-1]) == ["hold", "withdraw"] * 2


# A card so full that not even CUDA's context fits: every call that makes one fails, with another error than torch's own.
FULL_SCRIPT = """
import json
from types import SimpleNamespace
import torch
import keeper, link, plan


def no_context(*args, **more):
    raise torch.AcceleratorError("CUDA error: out of memory")


said = []
keeper.torch.cuda.mem_get_info = keeper.load_model = no_context
keeper.torch.cuda.get_device_properties = lambda device: SimpleNamespace(
    total_memory=24 * 2**30, pci_domain_id=0, pci_bus_id=13, pci_device_id=0)
keeper.fetch_models = lambda still: None
made = keeper.Keeper(SimpleNamespace(hold=lambda gib, card: said.append([round(gib, 3), card]), withdraw=lambda: None))
made.claim(link.Job(1080, 1920))
made.claim(link.Job(1080, 1920, low_memory=True))
made.claim(link.Job(1080, 1920, 200, 8))
wanted = [plan.frame_need_gb(1080, 1920), plan.frame_least_gb(1080, 1920), plan.need_gb(1080, 1920, 200, 8)]
try:
    made.load(lambda: None)
except link.Refused as error:
    reason = error.reason
window = made.estimate(link.Job(1080, 1920, 200, 8))["window"]
print(json.dumps([window, said == [[round(gib + plan.CONTEXT_GB, 3), "0000:0D:00.0"] for gib in wanted], reason]))
"""


@needs_install
def test_room_is_asked_for_on_a_full_card():
    """Just then it is needed; without it Resolve never hears of it and the next job fails the same way."""
    done = python("-c", FULL_SCRIPT)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().splitlines()[-1]) == [0, True, "memory"]
