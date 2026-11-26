"""Keyed pseudonyms so logs and events never carry raw patient identifiers.

The key is generated on first use and stays on the hospital server. The same
patient maps to the same reference within a site, and the reference cannot be
reversed or matched across sites without the key.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from pathlib import Path


class Pseudonymizer:
    def __init__(self, key: bytes):
        if len(key) < 16:
            raise ValueError("pseudonym key must be at least 16 bytes")
        self._key = key

    @classmethod
    def from_key_file(cls, path: str | Path) -> "Pseudonymizer":
        path = Path(path).expanduser()
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(secrets.token_bytes(32))
        return cls(path.read_bytes())

    def ref(self, identifier: str | None) -> str | None:
        if not identifier:
            return None
        digest = hmac.new(self._key, identifier.strip().encode(), hashlib.sha256).hexdigest()
        return f"sub-{digest[:16]}"
