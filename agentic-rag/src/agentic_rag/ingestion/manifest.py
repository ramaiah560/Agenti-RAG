"""Step 4 - Incremental re-indexing via content hashes.

The manifest maps source path -> sha256 of file bytes. On each run:
  new file        -> index
  changed hash    -> delete old points for that source, re-index
  missing file    -> delete points
  unchanged       -> skip
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class Plan:
    to_index: list[tuple[Path, str]]   # (path, hash)
    to_reindex: list[tuple[Path, str]]
    to_delete: list[str]
    unchanged: int


class Manifest:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.entries: dict[str, str] = (
            json.loads(self.path.read_text()) if self.path.exists() else {})

    def plan(self, files: list[Path]) -> Plan:
        seen, new, changed, same = set(), [], [], 0
        for f in files:
            key, h = f.as_posix(), file_hash(f)
            seen.add(key)
            if key not in self.entries:
                new.append((f, h))
            elif self.entries[key] != h:
                changed.append((f, h))
            else:
                same += 1
        deleted = [k for k in self.entries if k not in seen]
        return Plan(new, changed, deleted, same)

    def record(self, source: str, h: str) -> None:
        self.entries[source] = h

    def forget(self, source: str) -> None:
        self.entries.pop(source, None)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.entries, indent=2))
