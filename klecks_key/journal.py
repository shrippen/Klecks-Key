"""The service's log: when it began and ended, each job with its outcome, errors with their trace. No picture, no path.

It stays on this computer: `service.log` of at most 1 MB and two older ones. Clients throw stderr away, so without it
nobody learns why a job failed.
"""

import logging
import logging.handlers
import os
from pathlib import Path

STATE_ENV = "XDG_STATE_HOME"
FOLDER, NAME = "klecks-key", "service.log"
SIZE_LIMIT = 1_000_000
OLDER_FILES = 2
LINE = "%(asctime)s %(levelname)s %(message)s"

log = logging.getLogger("klecks_key")


def path() -> Path:
    state = os.environ.get(STATE_ENV) or Path.home() / ".local" / "state"
    return Path(state) / FOLDER / NAME


def to_stderr() -> None:
    log.setLevel(logging.INFO)
    log.propagate = False
    _add(logging.StreamHandler())


def to_file() -> None:
    """Only the one service that runs may call this: two writers would break the turn of the files."""
    try:
        path().parent.mkdir(parents=True, exist_ok=True)
        _add(logging.handlers.RotatingFileHandler(path(), maxBytes=SIZE_LIMIT, backupCount=OLDER_FILES, encoding="utf-8"))
    except OSError as error:  # keying goes on without a log
        log.warning("no log file: %s", error)


def _add(handler: logging.Handler) -> None:
    handler.setFormatter(logging.Formatter(LINE))
    log.addHandler(handler)
