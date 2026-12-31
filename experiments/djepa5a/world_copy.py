"""Give each cavern its world database without writing it out again.

The game builds a fresh database from its scenario files whenever a cavern starts: about 8 MB of
writes, and practice starts hundreds of thousands of caverns. Here each process builds one, then
starts every later cavern from a clone. On APFS a clone shares its blocks with the original.
"""

import ctypes
import os
import shutil
import sys
from multiprocessing.util import get_temp_dir
from pathlib import Path


def clone(old, new):
    if sys.platform == "darwin":
        if ctypes.CDLL(None).clonefile(os.fsencode(old), os.fsencode(new), 0) == 0:
            return
    shutil.copyfile(old, new)  # Another file system, or the two are on different disks.


def prepare():
    """Put a ready database at DRIFTMOOR_WORLD_DB, unless one is there or none was asked for."""
    path = os.environ.get("DRIFTMOOR_WORLD_DB")
    if not path or Path(path).exists():
        return
    from engine.world_db import WorldDatabase

    # The folder is this process's own, and is removed when the process ends.
    first = Path(get_temp_dir()) / f"world-{os.getpid()}.sqlite3"
    if not first.exists():
        WorldDatabase(first).bootstrap_if_needed()
    clone(first, path)
