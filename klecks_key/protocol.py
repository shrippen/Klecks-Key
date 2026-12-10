"""The wire format between a program that keys and `render.py`. Stdlib only: both sides import it.

    driver ── stdin ──► render.py    line 1: the job (JSON); then the frames, raw float16 RGB, H x W x 3, one after another
    driver ◄─ stdout ── render.py    progress lines (JSON), then the program's own text; errors on stderr (same pipe)
    driver ◄─ result fd ─ render.py  per result: HEADER, then h x w x channels float32 (RGB, RGBA for the cutout)
"""

import struct
from enum import Enum

# Little endian: frame in the job (counted from 0), output code, height, width, channels.
HEADER = struct.Struct("<IBIII")
FRAME_BYTES = 2  # a float16 sample
RESULT_BYTES = 4  # a float32 sample
RGB = 3


class Output(Enum):
    """What `render.py` sends per frame; the value is the byte in the header."""

    ALPHA = 0
    FG = 1
    CUTOUT = 2
    CHECKER = 3


# Keys of a progress line, and what they name.
KEY_PHASE = "phase"
KEY_DONE = "done"
KEY_TOTAL = "total"
KEY_ERROR = "error"
PHASE_LOAD = "load"
PHASE_FRAMES = "frames"
ERROR_OOM = "oom"
