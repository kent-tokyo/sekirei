"""Small artifact primitives shared by release and diagnostic scripts.

These helpers deliberately perform no policy decisions.  They only provide
one implementation of byte hashing, canonical JSON hashing, and durable
same-directory JSON replacement.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TextIO


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of the exact bytes at *path*."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(value: Any) -> str:
    """Hash a JSON value using the repository's stable compact encoding."""
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_write_json(path: Path, value: Any) -> None:
    """Durably replace *path* with one formatted JSON document.

    Existing output remains intact if serialization or writing fails before
    replacement.
    """
    with atomic_text_writer(path) as output:
        json.dump(value, output, ensure_ascii=False, indent=2, sort_keys=True)
        output.write("\n")


@contextmanager
def atomic_text_writer(path: Path) -> Iterator[TextIO]:
    """Write UTF-8 text and replace *path* after the new contents are synced.

    The temporary file lives beside the destination, so ``os.replace`` stays
    on one filesystem.
    """
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as output:
            temporary = Path(output.name)
            yield output
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

