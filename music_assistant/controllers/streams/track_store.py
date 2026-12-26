"""Bounded storage for complete encoded tracks. Call from worker threads."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, BinaryIO

from music_assistant_models.media_items import AudioFormat

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True)
class TrackKey:
    """Identify a track within one provider account."""

    instance: str
    digest: str

    @classmethod
    def create(cls, instance: str, account: str | None, item: str) -> TrackKey:
        """Build a filesystem-safe key without retaining account names or item ids."""
        identity = json.dumps([account, item]).encode()
        return cls(
            hashlib.sha256(instance.encode()).hexdigest(), hashlib.sha256(identity).hexdigest()
        )


@dataclass(frozen=True)
class Limits:
    """Capacity in bytes and maximum age in seconds, with zero age meaning unlimited."""

    capacity: int
    age: int


@dataclass
class Entry:
    """Information needed to replay an encoded track."""

    size: int
    created: float
    audio_format: AudioFormat
    duration: float | None


class TrackStore:
    """Serialize index changes and reserve space for in-progress streams."""

    def __init__(self, root: Path, capacity: int) -> None:
        """Create a cache with a combined byte limit."""
        self.root = root
        self.capacity = capacity
        self._lock = threading.Lock()
        self._entries: OrderedDict[TrackKey, Entry] = OrderedDict()
        self._pending: dict[TrackKey, Entry] = {}
        self._writers: dict[TrackKey, BinaryIO] = {}

    def load(self) -> None:
        """Restore persisted LRU order and remove interrupted writes."""
        with self._lock:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
            for path in self.root.glob("*.part"):
                path.unlink(missing_ok=True)
            for path in self.root.glob("*.audio"):
                if not path.with_suffix(".json").is_file():
                    path.unlink(missing_ok=True)
            for info in sorted(self.root.glob("*.json"), key=lambda path: path.stat().st_mtime):
                try:
                    instance, digest = info.stem.split(".")
                    entry = self._read_entry(info)
                except Exception:  # noqa: BLE001 - discard malformed metadata from earlier runs
                    info.unlink(missing_ok=True)
                    info.with_suffix(".audio").unlink(missing_ok=True)
                    continue
                self._entries[TrackKey(instance, digest)] = entry
            self._trim(None, self.capacity)

    def resize(self, capacity: int) -> None:
        """Apply a changed budget without opening another index over active files."""
        with self._lock:
            self.capacity = capacity
            for key in list(self._pending):
                self._discard(key)
            self._trim(None, capacity)

    def lookup(self, key: TrackKey, limits: Limits) -> Entry | None:
        """Return metadata only for a complete, unexpired file."""
        with self._lock:
            self._prune(key.instance, limits)
            if (entry := self._entries.get(key)) is not None:
                try:
                    if self._path(key).stat().st_size == entry.size:
                        return entry
                except FileNotFoundError:
                    pass
                self._discard(key)
            return None

    def open_track(self, key: TrackKey, limits: Limits) -> BinaryIO | None:
        """Pin the file by descriptor so eviction cannot interrupt playback."""
        with self._lock:
            self._prune(key.instance, limits)
            if not (entry := self._entries.get(key)):
                return None
            path = self._path(key)
            try:
                os.utime(path.with_suffix(".json"))
                source = path.open("rb")
            except FileNotFoundError:
                self._discard(key)
                return None
            if os.fstat(source.fileno()).st_size != entry.size:
                source.close()
                self._discard(key)
                return None
            self._entries.move_to_end(key)
            return source

    def reserve(self, key: TrackKey, entry: Entry, limits: Limits) -> bool:
        """Reserve the declared response length without displacing another writer."""
        with self._lock:
            if key in self._entries or key in self._pending:
                return False
            if not 0 < entry.size <= min(self.capacity, limits.capacity):
                return False
            if self._reserved(key.instance) + entry.size > limits.capacity:
                return False
            if self._reserved(None) + entry.size > self.capacity:
                return False
            self._prune(key.instance, limits)
            self._trim(key.instance, limits.capacity - entry.size)
            self._trim(None, self.capacity - entry.size)
            self._writers[key] = self._path(key).with_suffix(".part").open("xb")
            self._pending[key] = entry
            return True

    def append(self, key: TrackKey, entry: Entry, chunk: bytes) -> bool:
        """Append only to the reservation that owns this stream."""
        with self._lock:
            if self._pending.get(key) is not entry:
                return False
            target = self._writers[key]
            if target.tell() + len(chunk) > entry.size:
                return False
            target.write(chunk)
            return True

    def finish(self, key: TrackKey, entry: Entry, complete: bool) -> None:
        """Publish at EOF or release an interrupted reservation."""
        with self._lock:
            if self._pending.get(key) is not entry:
                return
            del self._pending[key]
            path = self._path(key)
            part = path.with_suffix(".part")
            try:
                self._writers.pop(key).close()
                if complete and part.stat().st_size == entry.size:
                    metadata = {
                        "size": entry.size,
                        "created": entry.created,
                        "format": entry.audio_format.to_dict(),
                        "duration": entry.duration,
                    }
                    part.replace(path)
                    path.with_suffix(".json").write_text(json.dumps(metadata))
                    self._entries[key] = entry
            finally:
                if key not in self._entries:
                    self._discard(key)

    def usage(self, instance: str, *, clear: bool = False) -> int:
        """Count a provider's bytes and optionally clear its completed and pending tracks."""
        with self._lock:
            namespace = hashlib.sha256(instance.encode()).hexdigest()
            size = 0
            for key, entry in (self._entries | self._pending).items():
                if key.instance == namespace:
                    size += entry.size
                    if clear:
                        self._discard(key)
            return size

    @staticmethod
    def _read_entry(info: Path) -> Entry:
        data = json.loads(info.read_text())
        entry = Entry(
            int(data["size"]),
            float(data["created"]),
            AudioFormat.from_dict(data["format"]),
            data["duration"],
        )
        if not entry.size or info.with_suffix(".audio").stat().st_size != entry.size:
            raise ValueError("Incomplete track")
        return entry

    def _path(self, key: TrackKey) -> Path:
        return self.root / f"{key.instance}.{key.digest}.audio"

    def _discard(self, key: TrackKey) -> None:
        self._pending.pop(key, None)
        if writer := self._writers.pop(key, None):
            writer.close()
        self._entries.pop(key, None)
        for suffix in (".part", ".json", ".audio"):
            self._path(key).with_suffix(suffix).unlink(missing_ok=True)

    def _reserved(self, instance: str | None) -> int:
        return sum(
            entry.size
            for key, entry in self._pending.items()
            if instance is None or key.instance == instance
        )

    def _prune(self, instance: str, limits: Limits) -> None:
        if limits.age:
            cutoff = time.time() - limits.age
            for key, entry in list(self._entries.items()):
                if key.instance == instance and entry.created <= cutoff:
                    self._discard(key)
        self._trim(instance, limits.capacity)

    def _trim(self, instance: str | None, capacity: int) -> None:
        candidates = [
            (key, entry.size)
            for key, entry in self._entries.items()
            if instance is None or key.instance == instance
        ]
        excess = sum(size for _, size in candidates) + self._reserved(instance) - capacity
        for key, size in candidates:
            if excess <= 0:
                break
            self._discard(key)
            excess -= size
