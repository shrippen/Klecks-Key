"""The keying service: CorridorKey 2.0 kept loaded for every program of the user that asks.

Runs in CorridorKey's own Python: `python serve.py`, started by the first client that finds nobody listening on the
socket. One per user: a second one ends at once. Who gets the card when is in `service.py`, the model in `keeper.py`,
what is said on the socket in `link.py`.
"""

import fcntl
import os
import signal
import socket
import subprocess
import sys
from pathlib import Path

FOLDER = "klecks-key"
SOCKET = "key.sock"
LOCK = "key.lock"
CARD_LOCK = "card.lock"
RESERVE = "reserve"  # what other programs leave free
FAKE = "--fake"  # no model, no card: for developing a client
INSTALL_ENV = "CORRIDORKEY_DIR"
INSTALL = Path(os.environ.get(INSTALL_ENV) or Path.home() / ".local" / "share" / "klecks" / "corridorkey")


def folder() -> Path:
    """The user's own folder for the socket; nobody else can enter it."""
    base = os.environ.get("XDG_RUNTIME_DIR")
    if not base:
        sys.exit("XDG_RUNTIME_DIR is not set")
    path = Path(base) / FOLDER
    path.mkdir(mode=0o700, exist_ok=True)
    return path


def commit() -> str:
    found = subprocess.run(["git", "-C", INSTALL, "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return found.stdout.strip()


def main() -> None:
    place = folder()
    lock = open(place / LOCK, "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return  # another one serves

    path = place / SOCKET
    path.unlink(missing_ok=True)
    listener = socket.socket(socket.AF_UNIX)
    listener.bind(str(path))
    path.chmod(0o600)
    listener.listen()  # now: an early client waits for the hello instead of being turned away

    os.environ.setdefault(INSTALL_ENV, str(INSTALL))
    sys.path.insert(0, str(INSTALL))
    # Late: torch takes seconds, and a second service must not wait for it.
    import journal
    import link
    import plan
    from service import CardLock, Service

    fake = FAKE in sys.argv[1:]
    journal.to_stderr(journal.OnStderr.ALL if fake else journal.OnStderr.ERRORS)
    if not fake:
        journal.to_file()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit())  # as an error where it works: it stops a download, the socket goes
    try:
        if fake:
            from fake import FakeKeyer

            keyer = FakeKeyer()
        else:
            from keeper import Keeper
            from reserve import Reserve

            keyer = Keeper(Reserve(place / RESERVE))
        hello = {"service": link.SERVICE_VERSION, "loop": plan.LOOP_VERSION, "commit": commit()}
        journal.log.info("the service began: %s", hello)
        Service(keyer, hello, CardLock(place / CARD_LOCK)).run(listener)
    except Exception:
        journal.log.exception("the service broke off")
        raise
    finally:
        path.unlink(missing_ok=True)
        journal.log.info("the service ended")


if __name__ == "__main__":
    main()
