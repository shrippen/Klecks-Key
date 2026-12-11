"""The loaded CorridorKey 2.0 model of the keying service: single frames and clips through `render.py`'s loop.

    plate ─► internal resolution ─► loop ─► alpha and foreground ─► the plate's size

A single frame is a clip of one. For it the whole model stays on the card when that fits, so the next one is quick;
a clip changes the model's groups per cycle, as `render.py` does.
"""

import gc
import math
import os
import signal
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import link
import plan
import render
from corridorkey.runtime import InferenceConfig, RuntimePaths, configure_low_vram_inference, load_model
from journal import log
from link import RGB, Job
from service import TEXT_LIMIT, Clip

INSTALL_ENV = "CORRIDORKEY_DIR"
PLATE = np.float16
SETUP = Path(__file__).resolve().parents[1] / "setup.sh"
STILL_S = 10.0  # how often a client hears that the models still come
ROUNDING = 1e-6  # 720 x 0.55 is 396, not 397


class ServedLoop(render.Loop):
    """The loop with what a client may ask beyond one plain run: a hint on any frame, both strengths, and an end."""

    def __init__(self, job: Job, window: int, model, frames, results, clip: Clip | None, resident: bool):
        height, width = _inner(job)
        run = {"frames": job.frames, "height": height, "width": width, "window": window, "stride": plan.stride_of(window)}
        super().__init__(run, model, frames, results)
        self._clip = clip
        self._resident = resident
        self._strength = job.hint_strength
        self._carry_strength = job.carry_strength
        self.given: dict[int, torch.Tensor] = {}  # frame -> hint, padded like the views, in RAM

    def use(self, group: str) -> None:
        if not self._resident:
            return super().use(group)
        for module in self.groups.values():
            module.cuda()

    def stage1(self, window: plan.Window, windows: int, ready: list) -> None:
        if self._clip is not None:
            self._clip.check()
        super().stage1(window, windows, ready)

    def hints(self, window: plan.Window) -> tuple[torch.Tensor, torch.Tensor]:
        """As upstream: a carried matte goes before the client's own hint, unless its strength is 0."""
        if self._carry_strength <= 0.0:
            self.carry.clear()
        hint, quality = super().hints(window)
        carried = [t in self.carry for t in range(window.first, window.end)]
        own = [t in self.given and not held for t, held in zip(range(window.first, window.end), carried)]
        if any(own) and not any(carried):
            quality.zero_()  # "no hint on this frame" instead of "no hint at all"
        for j, t in enumerate(range(window.first, window.end)):
            if own[j]:
                hint[0, j], quality[0, j] = self.given[t].to(hint), self._strength
            elif carried[j]:
                quality[0, j] = self._carry_strength
        for t in [t for t in self.given if t < window.final]:
            del self.given[t]
        return hint, quality


class Plates:
    """The loop's queue of frames: shrinks what the client sends and keeps its hints where the loop finds them."""

    def __init__(self, frames: Iterator[tuple[dict, bytearray]], job: Job):
        self._frames = frames
        self._full = (job.height, job.width)
        self._size = _inner(job)
        self._next = 0
        self.loop: ServedLoop | None = None

    def get(self) -> np.ndarray:
        _, pixels = next(self._frames)
        height, width = self._full
        plate_size = height * width * RGB
        values = np.frombuffer(pixels, PLATE)
        hint = values[plate_size:]
        if hint.size and hint.max() >= render.EMPTY_MATTE:  # one that shows nobody is none, as in `render.carry_on`
            hint = _resized(hint.reshape(height, width, 1), self._size, "area").clip(0.0, 1.0)
            left, right, top, bottom = plan.pads(*self._size)
            padded = np.pad(hint[..., 0], ((top, bottom), (left, right)))
            self.loop.given[self._next] = torch.from_numpy(padded[None]).to(torch.bfloat16)
        self._next += 1
        return _resized(values[:plate_size].reshape(height, width, RGB), self._size, "area").astype(PLATE)


class Keys:
    """The loop's queue of results: a frame's foreground and alpha together, at the plate's size, to `give`."""

    def __init__(self, full: tuple[int, int], give):
        self._full = full
        self._give = give

    def put(self, item: tuple[int, np.ndarray, np.ndarray]) -> None:
        frame, foreground, alpha = item
        key = np.concatenate([foreground, alpha], axis=2)
        key = np.ascontiguousarray(_resized(key, self._full, "bilinear"), np.float32)
        self._give(frame, memoryview(key).cast("B"))


def _resized(image: np.ndarray, size: tuple[int, int], mode: str) -> np.ndarray:
    if image.shape[:2] == size:
        return image
    flat = torch.from_numpy(image.astype(np.float32)).permute(2, 0, 1)[None]
    edges = {} if mode == "area" else {"align_corners": False}
    return F.interpolate(flat, size=size, mode=mode, **edges)[0].permute(1, 2, 0).numpy()


def _inner(job: Job) -> tuple[int, int]:
    """Height and width the model works at: the plate's times `scale`, rounded up."""
    return tuple(math.ceil(side * job.scale - ROUNDING) for side in (job.height, job.width))


def fetch_models(still: Callable[[], None]) -> None:
    """Has `setup.sh` fetch the models that are missing, from their makers; nothing when all are there."""
    said = tempfile.TemporaryFile("w+", errors="replace")
    run = subprocess.Popen([SETUP, "--models"], stdin=subprocess.DEVNULL, stdout=said, stderr=said, start_new_session=True)
    try:
        while True:
            try:
                code = run.wait(STILL_S)
                break
            except subprocess.TimeoutExpired:
                still()
    except BaseException:
        os.killpg(run.pid, signal.SIGTERM)  # the download is a child of the script; what is there stays for the next time
        run.wait()
        raise
    if code:
        said.seek(0)
        text = said.read().strip()
        log.error("the models could not be fetched:\n%s", text)
        raise link.Refused(link.FAILED, "the models could not be fetched: " + text[-TEXT_LIMIT:])


class Keeper:
    def __init__(self):
        self._model = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self, still: Callable[[], None]) -> None:
        fetch_models(still)
        paths = RuntimePaths.from_package(Path(os.environ[INSTALL_ENV]), None)
        try:
            self._model = load_model(paths, device=render.DEVICE)
            configure_low_vram_inference(self._model, InferenceConfig())
            full = False
        except torch.cuda.OutOfMemoryError:
            full = True
        if full:  # only now: the error itself holds what was loaded so far
            self.drop()
            raise link.Refused(link.MEMORY, "the card has no room for the model")
        self.park()

    def frame(self, job: Job, pixels: bytearray) -> bytes:
        answer: list = []
        resident = not job.low_memory and plan.frame_need_gb(*_inner(job)) <= self._budget_gb(job)
        for whole in (True, False) if resident else (False,):
            try:
                self._run(job, 1, iter([({}, pixels)]), lambda _, key: answer.append(key), None, whole)
                break
            except torch.cuda.OutOfMemoryError as error:
                self.park()
                if not whole:
                    raise link.Refused(link.MEMORY, "the card has no room for this frame") from error
        return answer[0]

    def clip(self, job: Job, frames: Iterator[tuple[dict, bytearray]], clip: Clip) -> None:
        window = max(plan.MIN_WINDOW, min(job.window, self._largest(job)))  # it tries even when the estimate says no
        clip.started(window)
        try:
            self._run(job, window, frames, clip.give, clip, False)
        except torch.cuda.OutOfMemoryError as error:
            self.park()
            raise link.Refused(link.MEMORY, "the card has no room for this clip") from error

    def estimate(self, job: Job) -> dict:
        need = plan.need_gb(*_inner(job), job.frames, job.window)
        return {"need_gb": need, "free_gb": self._budget_gb(job), "window": self._largest(job)}

    def park(self) -> None:
        if self._model is None:
            return
        for name in render.GROUPS:
            getattr(self._model, name).cpu()
        gc.collect()
        torch.cuda.empty_cache()

    def drop(self) -> None:
        self._model = None
        gc.collect()
        torch.cuda.empty_cache()

    def _run(self, job: Job, window: int, frames, give, clip: Clip | None, resident: bool) -> None:
        plates = Plates(frames, job)
        loop = ServedLoop(job, window, self._model, plates, Keys((job.height, job.width), give), clip, resident)
        plates.loop = loop
        try:
            with torch.no_grad():
                loop.run()
        finally:
            plates.loop = None  # they hold each other: a job that failed would stay on the card

    def _budget_gb(self, job: Job) -> float:
        """What this process may use: free now or its own already, at most the client's share of the card."""
        free, total = torch.cuda.mem_get_info()
        own = torch.cuda.memory_reserved()
        return min(free + own, job.memory_share * total) / plan.GIB

    def _largest(self, job: Job) -> int:
        return plan.largest_window(self._budget_gb(job), *_inner(job), job.frames)
