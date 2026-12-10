"""A keyer without a model or a card, for developing a client: `serve.py --fake`. Green is background, all else subject."""

from collections.abc import Iterator

import numpy as np

import link
from service import Clip

RGB = 3
HINT_PULL = 0.5
SOFTNESS = 8.0  # how quickly more green than red and blue turns into background


class FakeKeyer:
    loaded = True

    def load(self, still) -> None:
        pass

    def frame(self, job: dict, pixels: bytearray) -> tuple[dict, bytes]:
        return link.used(job), _key(job, pixels)

    def clip(self, job: dict, frames: Iterator[tuple[dict, bytearray]], clip: Clip) -> None:
        clip.started(job["window"])
        for number, (_, pixels) in enumerate(frames):
            clip.give(number, _key(job, pixels))

    def estimate(self, job: dict) -> dict:
        return {"need_gb": 1.0, "free_gb": 8.0, "window": job["window"]}

    def park(self) -> None:
        pass

    def drop(self) -> None:
        pass


def _key(job: dict, pixels: bytearray) -> bytes:
    height, width = job["height"], job["width"]
    values = np.frombuffer(pixels, np.float16).astype(np.float32)
    plate, hint = values[: height * width * RGB].reshape(height, width, RGB), values[height * width * RGB :]
    green = plate[..., 1] - np.maximum(plate[..., 0], plate[..., 2])
    alpha = np.clip(1.0 - SOFTNESS * green, 0.0, 1.0)
    if hint.size:  # half as opaque outside a hint of full strength
        alpha *= 1.0 - HINT_PULL * job.get("hint_strength", 1.0) * (1.0 - hint.reshape(height, width))
    return np.dstack([plate, alpha]).astype(np.float32).tobytes()
