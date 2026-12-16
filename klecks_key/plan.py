"""What the render loop does in which order, and how big a Hann window the card allows. No torch.

A clip of N frames is cut into Hann windows (`window` frames, one every `stride`). The loop takes the frames in
cycles. In each cycle every model group runs once over what the cycle holds, so one group at a time may sit on the card:

    cycle k:  take in frames ─► foundations (RVM, C-RADIO, MoGe) ─► stage 1 on each window that is whole
              ─► stage 2 on the frames no later window touches ─► results out

A window that reaches past the cycle waits for the next one, with the views and features of its frames.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

QUANTUM = 128  # the model's shape is a multiple of this, the picture padded
RVM_STEP = 8  # RVM runs over at most this many frames at a time
FOUNDATION_STEP = 4
LOOP_VERSION = 2  # raise it when a change of the loop changes the pixels: a keying of an older loop is not resumed
CYCLE_FRAMES = 96  # about; the cycle is the next multiple of what Hann windows and RVM steps need
MIN_WINDOW, MAX_WINDOW = 2, 80  # frames the model sees together
MODEL_GB = 5.5  # the groups together, beside what the largest of them needs to work
GIB = 2**30
BF16_BYTES = 2
CHANNELS = 3
MEGA = 1e6

# Peak GPU memory in GiB of one model group over a window of `frames`, by megapixels of the padded picture: the
# measured table of CorridorKey's `runtime.py` for its low-VRAM mode (a group at a time), which this loop runs.
_FRAMES = (1, 2, 4, 8, 24, 48, 80)
_PEAK_GB = (
    (0.98, (2.71, 2.78, 2.94, 3.25, 4.54, 6.57, 9.50)),
    (2.21, (2.80, 2.97, 3.35, 4.12, 7.69, 13.20, 20.56)),
    (3.93, (2.92, 3.23, 3.85, 5.09, 10.09, 17.57, 27.75)),
    (8.36, (3.25, 3.92, 5.28, 8.38, 20.78, 39.66, 64.65)),
)
MARGIN_SCALE = 1.1
MARGIN_GB = 0.3
CONTEXT_GB = 0.6  # what CUDA and torch hold beside the tensors, measured on a 3090


@dataclass(frozen=True)
class Window:
    """Hann window `index` over frames `first` to `end` (end excluded); after it, frames below `final` are done."""

    index: int
    first: int
    end: int
    final: int


@dataclass(frozen=True)
class Cycle:
    """Frames `first` to `end` (excluded) are taken in; then `windows` run, in order."""

    first: int
    end: int
    windows: tuple[Window, ...]


def padded(height: int, width: int) -> tuple[int, int]:
    """The model's shape: each side up to the next multiple of QUANTUM."""
    return (max(QUANTUM, -(-height // QUANTUM) * QUANTUM), max(QUANTUM, -(-width // QUANTUM) * QUANTUM))


def pads(height: int, width: int) -> tuple[int, int, int, int]:
    """(left, right, top, bottom) that centre the picture in `padded`, as upstream's `center_pad_to_shape`."""
    full_h, full_w = padded(height, width)
    top, left = (full_h - height) // 2, (full_w - width) // 2
    return left, full_w - width - left, top, full_h - height - top


def stride_of(window: int) -> int:
    """Each Hann window overlaps the next by half."""
    return max(1, window // 2)


def window_starts(total: int, window: int, stride: int) -> list[int]:
    """First frame of each Hann window, as upstream's `video_io.window_starts`."""
    if total <= window:
        return [0]
    starts = list(range(0, total - window + 1, stride))
    if starts[-1] != total - window:
        starts.append(total - window)
    return starts


def cycle_frames(window: int, stride: int) -> int:
    """At least CYCLE_FRAMES and `window`, rounded up to what the windows (one per `stride`) and RVM steps divide evenly."""
    unit = math.lcm(stride, RVM_STEP)
    return -(-max(CYCLE_FRAMES, window) // unit) * unit


def make_cycles(total: int, window: int, stride: int, cycle: int) -> list[Cycle]:
    """The cycles of a clip: every frame taken in once, every window run once, in order."""
    starts = window_starts(total, window, stride)
    windows = [
        Window(i, first, min(first + window, total), starts[i + 1] if i + 1 < len(starts) else total)
        for i, first in enumerate(starts)
    ]
    cycles = []
    first = waiting = 0
    while first < total:
        end = min(first + cycle, total)
        run = []
        while waiting < len(windows) and windows[waiting].end <= end:
            run.append(windows[waiting])
            waiting += 1
        cycles.append(Cycle(first, end, tuple(run)))
        first = end
    return cycles


def _lerp(x: float, points: Sequence[tuple[float, float]]) -> float:
    """Piecewise linear through `points`, extended past the ends from the last two (upstream's `_interp`)."""
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x <= x1 or (x1, y1) == points[-1]:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return points[0][1]


def peak_gb(megapixels: float, frames: int) -> float:
    """Estimated peak GiB of a model group over a window of `frames` frames (upstream's `estimate_peak_vram_gb`)."""
    frames = max(frames, _FRAMES[0])
    by_frames = [
        max(_lerp(megapixels, [(mp, peaks[i]) for mp, peaks in _PEAK_GB]), _PEAK_GB[0][1][i]) for i in range(len(_FRAMES))
    ]
    return _lerp(frames, list(zip(_FRAMES, by_frames)))


def need_gb(height: int, width: int, frames: int, window: int) -> float:
    """What a window of `window` needs on the card: the peak with upstream's margin, plus the views a cycle holds.

    The views are two per frame of the cycle (display for the foundations, model for the rest) and the model
    views of the frames a window still waits on.
    """
    full_h, full_w = padded(height, width)
    peak = peak_gb(full_h * full_w / MEGA, min(window, frames))
    view = full_h * full_w * CHANNELS * BF16_BYTES / GIB
    held = 2 * cycle_frames(window, stride_of(window)) + window
    return peak * MARGIN_SCALE + MARGIN_GB + held * view


def frame_least_gb(height: int, width: int) -> float:
    """What a single frame needs with one model group at a time on the card."""
    full_h, full_w = padded(height, width)
    return peak_gb(full_h * full_w / MEGA, 1) * MARGIN_SCALE + MARGIN_GB


def frame_need_gb(height: int, width: int) -> float:
    """What a single frame needs with the whole model on the card."""
    return MODEL_GB + frame_least_gb(height, width)


def largest_window(free_gb: float, height: int, width: int, frames: int) -> int:
    """The longest window that fits `free_gb`; 0: none."""
    fitting = [w for w in range(MIN_WINDOW, MAX_WINDOW + 1) if need_gb(height, width, frames, w) <= free_gb]
    return max(fitting, default=0)
