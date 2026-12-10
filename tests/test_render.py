"""The render loop's parts in CorridorKey's own Python, on the CPU and without the model. Skipped when it is not set up."""

import json
import os
import subprocess
from pathlib import Path

import pytest

INSTALL = Path(os.environ.get("CORRIDORKEY_DIR") or Path.home() / ".local/share/klecks/corridorkey")
PYTHON = INSTALL / ".venv/bin/python"
LOOP = Path(__file__).parents[1] / "klecks_key"

VIEWS_SCRIPT = """
import json, numpy as np, torch
import render
from corridorkey import color_utils as cu
from corridorkey import video_io as vio

height, width = 100, 120
ramp = np.linspace(-0.5, 30.0, height * width * 3, dtype=np.float32).reshape(height, width, 3)
ramp[:, :, 1] = ramp[::-1, ::-1, 0]  # the channels differ
frame = ramp.astype(np.float16)
pad = render.plan.pads(height, width)
display, model = render.views(torch.from_numpy(frame), pad)

full_h, full_w = render.plan.padded(height, width)
raw = frame.astype(np.float32)
shown = np.clip(cu.linear_to_srgb(np.maximum(raw, 0.0)), 0.0, 1.0)
shown, _ = vio.center_pad_to_shape(shown, full_h, full_w)
coded, _ = vio.center_pad_to_shape(cu.linear_to_asinh(raw), full_h, full_w)
want_display = torch.from_numpy(shown.transpose(2, 0, 1)).to(torch.bfloat16)
want_model = torch.from_numpy(coded.transpose(2, 0, 1)).to(torch.bfloat16)
print(json.dumps({
    "display": float((display.float() - want_display.float()).abs().max()),
    "model": float((model.float() - want_model.float()).abs().max()),
    "shape": list(display.shape),
}))
"""

# The hint quality of the second window's frames, by how strong the matte of the first window was; a stand-in for stage 1.
CARRY_SCRIPT = """
import json
from types import SimpleNamespace
import torch
import render

render.DEVICE = "cpu"
found = {}
for name, level in (("nobody", 0.04), ("someone", 0.6)):
    asked = []

    def stage1(rgb, hint, moge, hint_quality, **rest):
        asked.append([round(float(q), 2) for q in hint_quality[0]])
        count, size = rgb.shape[1], rgb.shape[-2:]
        return {"aux": torch.full((1, count, 1, *size), level), "baton": torch.zeros(1, count, 2, 8, 8)}

    job = {"frames": 12, "height": 100, "width": 120, "window": 8, "stride": 4, "outputs": [], "despill": 0.5, "hint": None}
    loop = render.Loop(job, SimpleNamespace(foundations=SimpleNamespace(rvm=None), stage1=stage1, stage2=None), None, None)
    loop.take = lambda first, end: loop.model_view.update({t: torch.zeros(3, *loop.shape) for t in range(first, end)})
    loop.features = lambda first, end: [d.update({t: torch.zeros(1) for t in range(first, end)}) for d in (loop.moge, loop.cradio)]
    loop.use = lambda group: None
    loop.refine = lambda ready: None
    loop.run()
    found[name] = asked[1]
print(json.dumps(found))
"""

# The quality the first window's hint gets, for a hint that shows nobody and one that shows someone; no model runs.
FIRST_HINT_SCRIPT = """
import json, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch
from PIL import Image
import render

render.DEVICE = "cpu"
found = {}
for name, level in (("nobody", 0), ("someone", 255)):
    path = Path(tempfile.mkdtemp(dir=sys.argv[1])) / "hint.png"
    Image.fromarray(np.full((100, 120), level, np.uint8)).save(path)
    job = {"frames": 8, "height": 100, "width": 120, "window": 8, "stride": 4, "outputs": [], "despill": 0.5, "hint": str(path)}
    model = SimpleNamespace(foundations=SimpleNamespace(rvm=None), stage1=None, stage2=None)
    loop = render.Loop(job, model, None, None)
    loop.take = loop.features = lambda first, end: None
    loop.use = lambda group: None
    loop.stage1 = lambda window, windows, ready: found.__setitem__(name, round(float(loop.hints(window)[1][0, 0]), 2))
    loop.run()
print(json.dumps(found))
"""

needs_install = pytest.mark.skipif(not PYTHON.exists(), reason="CorridorKey is not set up")


def _python_with_loop(code: str, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": f"{INSTALL}{os.pathsep}{LOOP}", "PYTHONDONTWRITEBYTECODE": "1", "CORRIDORKEY_DIR": str(INSTALL)}
    return subprocess.run([PYTHON, "-c", code, *args], capture_output=True, text=True, env=env, timeout=300)


@needs_install
def test_views_equal_corridorkeys_on_a_ramp_below_zero_and_above_one():
    done = _python_with_loop(VIEWS_SCRIPT)
    assert done.returncode == 0, done.stderr

    found = json.loads(done.stdout.strip().splitlines()[-1])
    assert found["shape"] == [3, 128, 128]
    assert found["display"] == 0.0
    assert found["model"] == 0.0


@needs_install
def test_an_empty_matte_is_not_carried_on():
    """Windows 0 to 8 and 4 to 12: the first one's matte is the hint for frames 4 to 7, when it shows someone."""
    done = _python_with_loop(CARRY_SCRIPT)
    assert done.returncode == 0, done.stderr

    assert json.loads(done.stdout.strip().splitlines()[-1]) == {"nobody": [-1.0] * 8, "someone": [0.95] * 4 + [0.0] * 4}


@needs_install
def test_a_hint_that_shows_nobody_is_none(tmp_path):
    """A keying resumed at an empty frame gets that frame's kept alpha as its hint."""
    done = _python_with_loop(FIRST_HINT_SCRIPT, str(tmp_path))
    assert done.returncode == 0, done.stderr

    assert json.loads(done.stdout.strip().splitlines()[-1]) == {"nobody": -1.0, "someone": 0.95}
