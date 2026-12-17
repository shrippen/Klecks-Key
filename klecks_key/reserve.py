"""Asks other programs to leave room on the card: a file they may read (`PROTOCOL.md`, "Room on the card").

DaVinci Resolve keeps all the memory it once had and fills the card, so the model finds none. A library in Resolve that
reads this file (resolve-linux-vst has one) makes it give back what it only hoards.
"""

import fcntl
import os
from pathlib import Path

MIB_PER_GIB = 1024


class Reserve:
    """Counts while this process holds the file's lock; the kernel frees it after a crash, so no old reserve stays."""

    def __init__(self, path: Path):
        self._file = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
        os.ftruncate(self._file, 0)
        fcntl.flock(self._file, fcntl.LOCK_EX)  # a reader holds it for a moment only

    def hold(self, gib: float, card: str) -> None:
        """This process needs `gib` on the card with that PCI address, what it occupies already included."""
        self._write(f"{os.getpid()} {round(gib * MIB_PER_GIB)} {card}\n")

    def withdraw(self) -> None:
        self._write("")

    def _write(self, text: str) -> None:
        """The new text over the old one, then the rest cut off: a reader in between sees a whole first line."""
        os.pwrite(self._file, text.encode(), 0)
        os.ftruncate(self._file, len(text))
