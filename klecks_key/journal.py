"""The service's log: when it began and ended, each job with its outcome, errors with their trace. No picture.

It stays on this computer: `service.log` of about 1 MB and two older ones. Clients throw stderr away, so without it
nobody learns why a job failed.
"""

import logging
import logging.handlers
import os
from enum import Enum
from pathlib import Path

STATE_ENV = "XDG_STATE_HOME"
FOLDER, NAME = "klecks-key", "service.log"
SIZE_LIMIT = 1_000_000
OLDER_FILES = 2
MESSAGE_LIMIT = 20_000  # characters; what is longer loses its middle
LINE = "%(asctime)s %(levelname)s %(message)s"

log = logging.getLogger("klecks_key")


class OnStderr(Enum):
    """What goes to stderr, too. Nothing that each job says: a client that gives a pipe and never reads it stops us."""

    ALL = logging.INFO  # for a person at a terminal
    ERRORS = logging.ERROR


class _Short(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        if len(text) <= MESSAGE_LIMIT:
            return text
        half = MESSAGE_LIMIT // 2
        return f"{text[:half]}\n[...]\n{text[-half:]}"


def path() -> Path:
    state = os.environ.get(STATE_ENV) or Path.home() / ".local" / "state"
    return Path(state) / FOLDER / NAME


def to_stderr(what: OnStderr) -> None:
    log.setLevel(logging.INFO)
    log.propagate = False
    _add(logging.StreamHandler(), what.value)


def to_file() -> None:
    """Only the one service that runs may call this: two writers would break the turn of the files."""
    try:
        path().parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        _add(logging.handlers.RotatingFileHandler(path(), maxBytes=SIZE_LIMIT, backupCount=OLDER_FILES, encoding="utf-8"))
    except OSError as error:  # keying goes on without a log
        log.warning("no log file: %s", error)


def _add(handler: logging.Handler, level: int = logging.INFO) -> None:
    handler.setLevel(level)
    handler.setFormatter(_Short(LINE))
    log.addHandler(handler)
