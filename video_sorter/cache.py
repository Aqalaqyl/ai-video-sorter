"""Remember frame embeddings so the next search does not re-read every video."""

from __future__ import annotations

import io
import sqlite3
import struct
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from video_sorter.model import DEFAULT_MODEL_ID

CACHE_VERSION = 1


@dataclass(frozen=True)
class CachedFrames:
    embeddings: np.ndarray
    thumbnails: list[bytes]


def file_identity(path: Path) -> str:
    return str(path.expanduser().absolute())


def _mtime_ns(path: Path) -> int:
    stat = path.stat()
    return int(getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1_000_000_000)))


def pack_frames(embeddings: np.ndarray, thumbnails: list[bytes]) -> bytes:
    array = np.ascontiguousarray(embeddings, dtype=np.float32)
    array_buffer = io.BytesIO()
    np.savez_compressed(array_buffer, embeddings=array)
    array_bytes = array_buffer.getvalue()
    blob = io.BytesIO()
    blob.write(struct.pack("<I", len(array_bytes)))
    blob.write(array_bytes)
    blob.write(struct.pack("<H", len(thumbnails)))
    for thumb in thumbnails:
        blob.write(struct.pack("<I", len(thumb)))
        blob.write(thumb)
    return blob.getvalue()


def unpack_frames(blob: bytes) -> CachedFrames | None:
    try:
        view = memoryview(blob)
        offset = 0
        (array_size,) = struct.unpack_from("<I", view, offset)
        offset += 4
        array_bytes = bytes(view[offset : offset + array_size])
        offset += array_size
        (thumb_count,) = struct.unpack_from("<H", view, offset)
        offset += 2
        thumbnails: list[bytes] = []
        for _ in range(thumb_count):
            (size,) = struct.unpack_from("<I", view, offset)
            offset += 4
            thumbnails.append(bytes(view[offset : offset + size]))
            offset += size
        if offset != len(blob):
            return None
        with np.load(io.BytesIO(array_bytes)) as loaded:
            embeddings = np.array(loaded["embeddings"], dtype=np.float32)
    except (ValueError, KeyError, OSError, struct.error):
        return None
    if embeddings.ndim != 2 or len(thumbnails) != embeddings.shape[0]:
        return None
    return CachedFrames(embeddings=embeddings, thumbnails=thumbnails)


class EmbeddingCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, timeout=30, check_same_thread=False)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        columns = [row[1] for row in self._conn.execute("PRAGMA table_info(embeddings)")]
        if columns and "model" not in columns:
            self._conn.execute(
                """
                CREATE TABLE embeddings_v2 (
                    path TEXT NOT NULL,
                    frame_count INTEGER NOT NULL,
                    version INTEGER NOT NULL,
                    model TEXT NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    size INTEGER NOT NULL,
                    data BLOB NOT NULL,
                    PRIMARY KEY (path, frame_count, version, model)
                )
                """
            )
            self._conn.execute(
                """
                INSERT INTO embeddings_v2 (path, frame_count, version, model, mtime_ns, size, data)
                SELECT path, frame_count, version, ?, mtime_ns, size, data FROM embeddings
                """,
                (DEFAULT_MODEL_ID,),
            )
            self._conn.execute("DROP TABLE embeddings")
            self._conn.execute("ALTER TABLE embeddings_v2 RENAME TO embeddings")
        else:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    path TEXT NOT NULL,
                    frame_count INTEGER NOT NULL,
                    version INTEGER NOT NULL,
                    model TEXT NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    size INTEGER NOT NULL,
                    data BLOB NOT NULL,
                    PRIMARY KEY (path, frame_count, version, model)
                )
                """
            )
        self._conn.commit()

    def get(self, path: Path, frame_count: int, model: str = "") -> CachedFrames | None:
        try:
            stat = path.stat()
        except OSError:
            return None
        with self._lock:
            row = self._conn.execute(
                """
                SELECT mtime_ns, size, data FROM embeddings
                WHERE path = ? AND frame_count = ? AND version = ? AND model = ?
                """,
                (file_identity(path), frame_count, CACHE_VERSION, model),
            ).fetchone()
        if row is None:
            return None
        mtime_ns, size, data = row
        if mtime_ns != _mtime_ns(path) or size != stat.st_size:
            return None
        return unpack_frames(data)

    def put(self, path: Path, frame_count: int, frames: CachedFrames, model: str = "") -> None:
        stat = path.stat()
        blob = pack_frames(frames.embeddings, frames.thumbnails)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO embeddings (path, frame_count, version, model, mtime_ns, size, data)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(path, frame_count, version, model) DO UPDATE SET
                    mtime_ns = excluded.mtime_ns,
                    size = excluded.size,
                    data = excluded.data
                """,
                (
                    file_identity(path),
                    frame_count,
                    CACHE_VERSION,
                    model,
                    _mtime_ns(path),
                    stat.st_size,
                    blob,
                ),
            )
            self._conn.commit()

    def relocate(self, source: Path, destination: Path) -> None:
        """Point cached frames at a video after it has been moved."""
        try:
            stat = destination.stat()
        except OSError:
            return
        new_identity = file_identity(destination)
        old_identity = file_identity(source)
        with self._lock:
            self._conn.execute("DELETE FROM embeddings WHERE path = ?", (new_identity,))
            self._conn.execute(
                """
                UPDATE embeddings
                SET path = ?, mtime_ns = ?, size = ?
                WHERE path = ?
                """,
                (new_identity, _mtime_ns(destination), stat.st_size, old_identity),
            )
            self._conn.commit()

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM embeddings")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
