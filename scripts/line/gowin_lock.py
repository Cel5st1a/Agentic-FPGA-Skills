"""Keep Gowin builds, RTL simulation and the bench mutually exclusive."""

import os
from contextlib import contextmanager
from pathlib import Path

LOCK_PATH = Path(__file__).resolve().parents[4] / "runs/.eda-gowin.lock"


@contextmanager
def exclusive():
    temporary = getattr(os, "O_TEMPORARY", 0)
    fd = os.open(LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_RDWR | temporary)
    try:
        os.write(fd, str(os.getpid()).encode())
        yield
    finally:
        os.close(fd)
        if not temporary:
            LOCK_PATH.unlink()
