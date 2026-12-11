"""The render loop around the CorridorKey 2.0 model. Derived from CorridorKey 2.0 (`runtime.py`), see NOTICE.md.

Runs inside CorridorKey's own Python. Imports only the standard library, numpy, torch, the installed `corridorkey`
package and its neighbour `plan`.

Same numbers as `infer.py --low_vram` (the model, dtypes and order of the maths are CorridorKey's), but:
  - each frame goes to the card once; the display (sRGB) and model (asinh) views are made there and kept for all passes;
  - the passes run per cycle of frames (`plan.py`), not one pass over the whole clip each: no files in between.
  - a matte that shows nobody is no hint for the next window (`carry_on`), so who enters later is found.

    frame ─► GPU ─► display view ─► RVM, C-RADIO, MoGe ─► features (RAM)
                └─► model view ─► stage 1 per Hann window ─► batons (RAM) ─► stage 2 ─► results out
"""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn.functional as F

import plan
from corridorkey import color_utils as cu
from corridorkey.runtime import _build_foundation_inputs, _render_predictions_exr_torch
from corridorkey.video_io import taper_weights, window_starts

DEVICE = "cuda"
HINT_QUALITY = 0.95  # CorridorKey's defaults for the first-frame hint and for the hint carried between windows
NO_HINT = -1.0
EMPTY_MATTE = 0.05  # a matte that stays below this shows nobody
EPS = 1e-6
OUTPUTS = {"alpha", "fg"}  # what CorridorKey renders here: no despill, cutout or checkerboard
RGB_ORDER = [2, 1, 0]  # CorridorKey renders BGR; a copy, as a reversed view is resized with other rounding
GROUPS = ("foundations", "stage1", "stage2")


def views(frame: torch.Tensor, pad: tuple[int, int, int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """(display, model) views of a linear H x W x 3 frame on the card: CHW, bf16, padded as CorridorKey's reader does.

    Display: sRGB of the frame, clipped to 0..1 (RVM, C-RADIO, MoGe). Model: asinh of the linear frame (stage 1 and 2).
    """
    linear = frame.float().permute(2, 0, 1)[None]
    left, right, top, bottom = pad
    display = cu.linear_to_srgb(linear.clamp(min=0.0)).clamp(0.0, 1.0)
    model = cu.linear_to_asinh(linear)
    return tuple(F.pad(view, (left, right, top, bottom), mode="reflect")[0].to(torch.bfloat16) for view in (display, model))


def carry_on(carry: dict[int, torch.Tensor], first: int, aux: torch.Tensor) -> None:
    """Keeps the mattes `aux` (Tx1xHxW) of the frames from `first` on as hints for the next window, an empty one not.

    An empty hint says "nobody here": someone who enters the shot later would stay transparent to its end.
    """
    for frame, matte in enumerate(aux, start=first):
        if float(matte.max()) < EMPTY_MATTE:
            carry.pop(frame, None)
            continue
        carry[frame] = matte.clone()


class Loop:
    """One job: the model, the frames coming in, the results going out.

    `frames.get()` gives the next plate (H x W x 3, float16 RGB), `results.put((frame, foreground, alpha))` takes a
    finished one: float32 RGB and one channel, linear.
    """

    def __init__(self, job: dict, model, frames, results):
        self.model = model
        self.frames = frames
        self.results = results
        self.total = job["frames"]
        height, width = job["height"], job["width"]
        self.shape = plan.padded(height, width)
        self.pad = plan.pads(height, width)
        self.window, self.stride = job["window"], job["stride"]
        self.meta = {
            "native_hw": (height, width), "output_hw": (height, width), "model_native_hw": (height, width),
            "shape_hw": self.shape, "pad": self.pad,
        }  # fmt: skip
        self.groups = {name: getattr(model, name) for name in GROUPS}
        self.rvm = model.foundations.rvm
        self.rvm_state = None
        self.display: dict[int, torch.Tensor] = {}
        self.model_view: dict[int, torch.Tensor] = {}
        self.rvm_feat: dict[int, torch.Tensor] = {}
        self.moge: dict[int, torch.Tensor] = {}
        self.cradio: dict[int, torch.Tensor] = {}
        self.live_acc: dict[int, np.ndarray] = {}
        self.live_w: dict[int, float] = {}
        self.carry: dict[int, torch.Tensor] = {}

    def use(self, group: str) -> None:
        """Puts `group` on the card and the others off it."""
        for name, module in self.groups.items():
            if name != group:
                module.cpu()
        torch.cuda.empty_cache()
        self.groups[group].cuda()

    def run(self) -> None:
        cycle = plan.cycle_frames(self.window, self.stride)
        cycles = plan.make_cycles(self.total, self.window, self.stride, cycle)
        starts = window_starts(self.total, self.window, self.stride)
        assert starts == plan.window_starts(self.total, self.window, self.stride)
        for step in cycles:
            self.take(step.first, step.end)
            self.features(step.first, step.end)
            ready: list = []
            if step.windows:
                self.use("stage1")
            for window in step.windows:
                self.stage1(window, len(starts), ready)
            if ready:
                self.refine(ready)

    def take(self, first: int, end: int) -> None:
        """Each frame to the card once, its two views made there."""
        for frame in range(first, end):
            plate = torch.from_numpy(self.frames.get()).to(DEVICE)
            self.display[frame], self.model_view[frame] = views(plate, self.pad)

    def features(self, first: int, end: int) -> None:
        """RVM (recurrent, from frame 0), C-RADIO and MoGe features of the frames, kept in RAM; then the display views go."""
        self.use("foundations")
        self.rvm_pass(first, end)
        self.vfm_pass(first, end)
        self.display.clear()

    def stack(self, source: dict, first: int, end: int) -> torch.Tensor:
        return torch.stack([source[t] for t in range(first, end)])

    def rvm_pass(self, first: int, end: int) -> None:
        if self.rvm is None:
            return
        height, width = self.shape
        mean = self.model.foundations.rvm_mean.view(1, 1, -1, 1, 1).float().cpu()
        std = self.model.foundations.rvm_std.view(1, 1, -1, 1, 1).float().cpu().clamp(min=EPS)
        for t0 in range(first, end, min(self.window, plan.RVM_STEP)):
            t1 = min(t0 + min(self.window, plan.RVM_STEP), end)
            count = t1 - t0
            rgb = self.stack(self.display, t0, t1).unsqueeze(0).float()
            small = F.interpolate(
                rgb.reshape(count, 3, height, width), size=(height // 4, width // 4), mode="bilinear", align_corners=False
            ).reshape(1, count, 3, height // 4, width // 4).clamp(0.0, 1.0)  # fmt: skip
            with torch.autocast(DEVICE, dtype=torch.bfloat16):
                feats, self.rvm_state = self.rvm(small, state=self.rvm_state)
            feats = (feats.float().cpu() - mean) / std
            for j in range(count):
                self.rvm_feat[t0 + j] = torch.from_numpy(feats[0, j].numpy().astype(np.float16))

    def vfm_pass(self, first: int, end: int) -> None:
        for t0 in range(first, end, plan.FOUNDATION_STEP):
            t1 = min(t0 + plan.FOUNDATION_STEP, end)
            count = t1 - t0
            rgb = self.stack(self.display, t0, t1).unsqueeze(0)
            radio, moge = _build_foundation_inputs(rgb)
            with torch.autocast(DEVICE, dtype=torch.bfloat16):
                found = self.model.foundations(
                    rgb_cradio=radio.reshape(count, 3, *radio.shape[-2:]), rgb_moge=moge.reshape(count, 3, *moge.shape[-2:])
                )
            moge_cpu = found["moge"].float().cpu()
            cradio_cpu = found["cradio"].float().cpu() if self.model.stage1.cradio_dim > 0 else None
            for j in range(count):
                self.moge[t0 + j] = moge_cpu[j]
                if cradio_cpu is not None:
                    self.cradio[t0 + j] = cradio_cpu[j]

    def hints(self, window: plan.Window) -> tuple[torch.Tensor, torch.Tensor]:
        """The hint pictures and their quality for the window, from `carry`: earlier windows' alpha."""
        height, width = self.shape
        count = window.end - window.first
        hint = torch.zeros(1, count, 1, height, width, dtype=torch.bfloat16, device=DEVICE)
        quality = torch.zeros(1, count, dtype=torch.bfloat16, device=DEVICE)
        present = False
        for j, t in enumerate(range(window.first, window.end)):
            if t in self.carry:
                hint[0, j], quality[0, j], present = self.carry[t], HINT_QUALITY, True
        if not present:
            quality.fill_(NO_HINT)
        return hint, quality

    def stage1(self, window: plan.Window, windows: int, ready: list) -> None:
        """Stage 1 over one Hann window; frames no later window touches go to `ready` with their baton."""
        first, end = window.first, window.end
        count = end - first
        height, width = self.shape
        hint, quality = self.hints(window)
        rgb = self.stack(self.model_view, first, end).unsqueeze(0)
        moge = self.stack(self.moge, first, end).unsqueeze(0).to(DEVICE).float()
        cradio = self.stack(self.cradio, first, end).unsqueeze(0).to(DEVICE).float()
        rvm = None
        if self.rvm is not None:
            rvm = self.stack(self.rvm_feat, first, end).unsqueeze(0).to(DEVICE).float()
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            out = self.model.stage1(rgb, hint, moge, cradio_feat=cradio, rvm_feat=rvm, t_stride=1.0, hint_quality=quality)
        baton = out["baton"][0].float()

        aux = F.interpolate(out["aux"][0, :, 0:1].float(), size=(height, width), mode="bilinear", align_corners=False)
        aux = aux.clamp(0.0, 1.0).to(torch.bfloat16)
        carry_on(self.carry, first, aux)
        for old in [t for t in self.carry if t < window.final]:
            del self.carry[old]

        weights = taper_weights(
            count, max(0, self.window - self.stride), is_first=window.index == 0, is_last=window.index == windows - 1,
            device="cpu", dtype=torch.float32,
        )  # fmt: skip
        weighted = (baton * weights.to(DEVICE).view(count, 1, 1, 1)).to("cpu").numpy()
        for j, t in enumerate(range(first, end)):
            if t not in self.live_acc:
                self.live_acc[t], self.live_w[t] = weighted[j].copy(), float(weights[j])
                continue
            self.live_acc[t] += weighted[j]
            self.live_w[t] += float(weights[j])
        self.flush(window.final, ready)

    def flush(self, limit: int, ready: list) -> None:
        """Frames below `limit` are final: their baton is the weighted mean of the windows that saw them."""
        for t in sorted(t for t in self.live_acc if t < limit):
            baton = (self.live_acc.pop(t) / max(self.live_w.pop(t), EPS)).astype(np.float16)
            ready.append((t, baton, self.model_view.pop(t)))
            for features in (self.moge, self.cradio, self.rvm_feat):
                features.pop(t, None)

    def refine(self, ready: list) -> None:
        """Stage 2 and the render of the final frames; their results go out."""
        self.use("stage2")
        for t, baton, view in ready:
            baton_t = torch.from_numpy(baton[None, None]).to(DEVICE).float()
            with torch.inference_mode(), torch.autocast(DEVICE, dtype=torch.bfloat16):
                logits = self.model.stage2(view[None, None], baton_t)
                logits = logits[0] if isinstance(logits, tuple) else logits
            rendered = _render_predictions_exr_torch(self.meta, OUTPUTS, None, logits[0])
            self.results.put((t, rendered["fg"][0][..., RGB_ORDER], rendered["alpha"][0]))
