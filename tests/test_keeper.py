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
