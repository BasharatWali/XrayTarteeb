"""Hot folder: process files dropped into a directory (e.g. a CR reader export).

Each file is moved to _processed/ or _failed/ after handling, so nothing is
triaged twice and nothing is silently skipped.
"""

from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path

from ..service import TriageService

log = logging.getLogger(__name__)

SUFFIXES = {".dcm", ".dicom", ".png", ".jpg", ".jpeg", ""}


def _stable(p: Path, wait_s: float = 1.0) -> bool:
    """True when the file size has stopped changing (copy finished)."""
    s1 = p.stat().st_size
    time.sleep(wait_s)
    return p.exists() and p.stat().st_size == s1 and s1 > 0


def watch(service: TriageService, folder: Path, interval_s: float = 5.0, once: bool = False) -> int:
    folder = Path(folder)
    done, failed = folder / "_processed", folder / "_failed"
    done.mkdir(parents=True, exist_ok=True)
    failed.mkdir(exist_ok=True)
    handled = 0
    while True:
        for p in sorted(folder.iterdir()):
            if not p.is_file() or p.name.startswith(".") or p.suffix.lower() not in SUFFIXES:
                continue
            if not _stable(p, 0.2 if once else 1.0):
                continue
            try:
                out = service.process(p, channel="watch_folder")
                target = failed if any(f.code == "decode_error" for f in out.result.quality_flags) else done
            except Exception as e:  # noqa: BLE001 - paths can contain patient names: log the type only
                log.error("failed to process a file from the watch folder: %s", type(e).__name__)
                target = failed
            shutil.move(str(p), target / p.name)
            handled += 1
        if once:
            return handled
        time.sleep(interval_s)
