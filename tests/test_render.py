"""The render loop's parts in CorridorKey's own Python, on the CPU and without the model. Skipped when it is not set up."""

import json

from install import needs_install, python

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

    job = {"frames": 12, "height": 100, "width": 120, "window": 8, "stride": 4}
    loop = render.Loop(job, SimpleNamespace(foundations=SimpleNamespace(rvm=None), stage1=stage1, stage2=None), None, None)
    loop.take = lambda first, end: loop.model_view.update({t: torch.zeros(3, *loop.shape) for t in range(first, end)})
    loop.features = lambda first, end: [d.update({t: torch.zeros(1) for t in range(first, end)}) for d in (loop.moge, loop.cradio)]
    loop.use = lambda group: None
    loop.refine = lambda ready: None
    loop.run()
    found[name] = asked[1]
print(json.dumps(found))
"""

@needs_install
def test_views_equal_corridorkeys_on_a_ramp_below_zero_and_above_one():
    done = python("-c", VIEWS_SCRIPT)
    assert done.returncode == 0, done.stderr

    found = json.loads(done.stdout.strip().splitlines()[-1])
    assert found["shape"] == [3, 128, 128]
    assert found["display"] == 0.0
    assert found["model"] == 0.0


@needs_install
def test_an_empty_matte_is_not_carried_on():
    """Windows 0 to 8 and 4 to 12: the first one's matte is the hint for frames 4 to 7, when it shows someone."""
    done = python("-c", CARRY_SCRIPT)
    assert done.returncode == 0, done.stderr

    assert json.loads(done.stdout.strip().splitlines()[-1]) == {"nobody": [-1.0] * 8, "someone": [0.95] * 4 + [0.0] * 4}


# A finished frame from CorridorKey's render to the client's key, enlarged: the same bits as with the channels copied in order.
ORDER_SCRIPT = """
import json
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
import keeper, render

render.DEVICE = "cpu"
rng = np.random.default_rng(1)
colour, alpha = (rng.random((1, 180, 320, channels), np.float32) for channels in (3, 1))
render._render_predictions_exr_torch = lambda *_: {"fg": colour, "alpha": alpha}
keys = []
job = {"frames": 1, "height": 180, "width": 320, "window": 2, "stride": 1}
model = SimpleNamespace(foundations=SimpleNamespace(rvm=None), stage1=None, stage2=lambda view, baton: view)
loop = render.Loop(job, model, None, keeper.Keys((271, 480), lambda frame, key: keys.append(np.frombuffer(key, np.float32))))
loop.use = lambda group: None
loop.refine([(0, np.zeros((2, 8, 8), np.float16), torch.zeros(3, 8, 8))])

key = np.concatenate([colour[0][..., [2, 1, 0]], alpha[0]], axis=2)
want = F.interpolate(torch.from_numpy(key).permute(2, 0, 1)[None], size=(271, 480), mode="bilinear", align_corners=False)
print(json.dumps(float(np.abs(keys[0] - want[0].permute(1, 2, 0).numpy().ravel()).max())))
"""


@needs_install
def test_enlarged_key_keeps_its_bits():
    """The resizing rounds by how the picture lies in memory; a reversed view instead of a copy came out different."""
    done = python("-c", ORDER_SCRIPT)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().splitlines()[-1]) == 0.0
