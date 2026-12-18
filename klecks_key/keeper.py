"""The loaded CorridorKey 2.0 model of the keying service: single frames and clips through `render.py`'s loop.

    plate ─► loop ─► alpha and foreground, at the plate's size

A single frame is a clip of one. For it the whole model stays on the card when that fits, so the next one is quick;
a clip changes the model's groups per cycle, as `render.py` does.
"""

import gc
import os
import signal
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import torch

import link
import plan
import render
from corridorkey.runtime import InferenceConfig, RuntimePaths, configure_low_vram_inference, load_model
from journal import log
from link import RGB, Job
from reserve import Reserve
from service import TEXT_LIMIT, Clip

INSTALL_ENV = "CORRIDORKEY_DIR"
PLATE = np.float16
SETUP = Path(__file__).resolve().parents[1] / "setup.sh"
STILL_S = 10.0  # how often a client hears that the models still come


class ServedLoop(render.Loop):
    """The loop with what a client may ask beyond one plain run: a hint on any frame, both strengths, and an end."""

    def __init__(self, job: Job, window: int, model, frames, results, clip: Clip | None, resident: bool):
        run = {"frames": job.frames, "height": job.height, "width": job.width, "window": window, "stride": plan.stride_of(window)}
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
    """The loop's queue of frames: turns what the client sends into pictures and keeps its hints where the loop finds them."""

    def __init__(self, frames: Iterator[tuple[dict, bytearray]], job: Job):
        self._frames = frames
        self._size = (job.height, job.width)
        self._next = 0
        self.loop: ServedLoop | None = None

    def get(self) -> np.ndarray:
        _, pixels = next(self._frames)
        height, width = self._size
        plate_size = height * width * RGB
        values = np.frombuffer(pixels, PLATE)
        hint = values[plate_size:]
        if hint.size and hint.max() >= render.EMPTY_MATTE:  # one that shows nobody is none, as in `render.carry_on`
            hint = hint.reshape(height, width).clip(0.0, 1.0)
            left, right, top, bottom = plan.pads(*self._size)
            padded = np.pad(hint, ((top, bottom), (left, right)))
            self.loop.given[self._next] = torch.from_numpy(padded[None]).to(torch.bfloat16)
        self._next += 1
        return values[:plate_size].reshape(height, width, RGB)


class Keys:
    """The loop's queue of results: a frame's foreground and alpha together, to `give`."""

    def __init__(self, give):
        self._give = give

    def put(self, item: tuple[int, np.ndarray, np.ndarray]) -> None:
        frame, foreground, alpha = item
        key = np.concatenate([foreground, alpha], axis=2)
        key = np.ascontiguousarray(key, np.float32)
        self._give(frame, memoryview(key).cast("B"))


def _card() -> str:
    """The PCI address of the card, as NVIDIA's libraries write it: 0000:0D:00.0."""
    found = torch.cuda.get_device_properties(render.DEVICE)
    return f"{found.pci_domain_id:04X}:{found.pci_bus_id:02X}:{found.pci_device_id:02X}.0"


def _no_room(error: RuntimeError) -> bool:
    """Is the card full? Where CUDA's context does not fit, torch raises another error than its OutOfMemoryError."""
    return isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error)


def _frame_gb(job: Job) -> float:
    """A frame asks for room for the whole model: one group at a time costs seconds a frame, so others make room."""
    if job.low_memory:
        return plan.frame_least_gb(job.height, job.width)
    return plan.frame_need_gb(job.height, job.width)


def _window_gb(job: Job, window: int) -> float:
    return plan.need_gb(job.height, job.width, job.frames, window)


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
    def __init__(self, reserve: Reserve):
        self._model = None
        self._reserve = reserve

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
        except RuntimeError as error:
            if not _no_room(error):
                raise
            full = True
        if full:  # only now: the error itself holds what was loaded so far
            self._forget()
            raise link.Refused(link.MEMORY, "the card has no room for the model")
        self._unload()

    def claim(self, job: Job) -> None:
        """Room for one frame, or for the window a clip would like."""
        self._hold(job, _frame_gb(job) if job.frames == 1 else _window_gb(job, job.window))

    def frame(self, job: Job, pixels: bytearray) -> bytes:
        answer: list = []
        resident = not job.low_memory and plan.frame_need_gb(job.height, job.width) <= self._budget_gb(job)
        for whole in (True, False) if resident else (False,):
            try:
                self._run(job, 1, iter([({}, pixels)]), lambda _, key: answer.append(key), None, whole)
                break
            except torch.cuda.OutOfMemoryError as error:
                self._unload()
                if not whole:
                    raise link.Refused(link.MEMORY, "the card has no room for this frame") from error
        return answer[0]

    def clip(self, job: Job, frames: Iterator[tuple[dict, bytearray]], clip: Clip) -> None:
        window = max(plan.MIN_WINDOW, min(job.window, self._largest(job)))  # it tries even when the estimate says no
        self._hold(job, _window_gb(job, window))
        clip.started(window)
        after = _frame_gb(job)
        try:
            self._run(job, window, frames, clip.give, clip, False)
        except torch.cuda.OutOfMemoryError as error:
            self._unload()
            after = _window_gb(job, job.window)  # the client may try again, and others make room until then
            raise link.Refused(link.MEMORY, "the card has no room for this clip") from error
        finally:
            self._hold(job, after)

    def estimate(self, job: Job) -> dict:
        return {"need_gb": _window_gb(job, job.window), "free_gb": self._budget_gb(job), "window": self._largest(job)}

    def park(self) -> None:
        self._reserve.withdraw()
        self._unload()

    def _unload(self) -> None:
        """The model from the card into RAM; the room stays asked for, the next job may be a moment away."""
        if self._model is None:
            return
        for name in render.GROUPS:
            getattr(self._model, name).cpu()
        gc.collect()
        torch.cuda.empty_cache()

    def drop(self) -> None:
        self._reserve.withdraw()
        self._forget()

    def _forget(self) -> None:
        self._model = None
        gc.collect()
        torch.cuda.empty_cache()

    def _run(self, job: Job, window: int, frames, give, clip: Clip | None, resident: bool) -> None:
        plates = Plates(frames, job)
        loop = ServedLoop(job, window, self._model, plates, Keys(give), clip, resident)
        plates.loop = loop
        try:
            with torch.no_grad():
                loop.run()
        finally:
            plates.loop = None  # they hold each other: a job that failed would stay on the card

    def _hold(self, job: Job, need_gb: float) -> None:
        """Must not touch the card: on a full one not even CUDA's context fits, and `mem_get_info` makes it."""
        total = torch.cuda.get_device_properties(render.DEVICE).total_memory
        self._reserve.hold(min(need_gb + plan.CONTEXT_GB, job.memory_share * total / plan.GIB), _card())

    def _budget_gb(self, job: Job) -> float:
        """What this process may use: free now or its own already, at most the client's share of the card."""
        try:
            free, total = torch.cuda.mem_get_info()
        except RuntimeError as error:
            if not _no_room(error):
                raise
            return 0.0
        own = torch.cuda.memory_reserved()
        return min(free + own, job.memory_share * total) / plan.GIB

    def _largest(self, job: Job) -> int:
        return plan.largest_window(self._budget_gb(job), job.height, job.width, job.frames)
