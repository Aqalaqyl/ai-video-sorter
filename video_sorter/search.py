"""Score every video in a folder against a description the user typed."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from video_sorter.cache import CachedFrames, EmbeddingCache
from video_sorter.media import MediaError, extract_frames, list_videos, thumbnail_jpeg
from video_sorter.model import ModelError
from video_sorter.scoring import aggregate_frame_scores, match_label

logger = logging.getLogger(__name__)


class SearchCancelled(Exception):
    """The user stopped the search."""


@dataclass(frozen=True)
class VideoMatch:
    path: Path
    score: float
    label: str
    thumbnail: bytes | None
    error: str | None = None


@dataclass(frozen=True)
class SearchResult:
    matches: list[VideoMatch]
    videos_found: int
    query: str


class Embedder(Protocol):
    """The small surface the search needs from the vision model."""

    def ensure_loaded(self) -> None:
        """Load model weights if they are not already in memory."""

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        """Return one normalized vector per image, shape ``(n, d)``."""

    def embed_query(self, query: str) -> np.ndarray:
        """Return one normalized vector for the user's description."""


def search_videos(
    folder: Path,
    query: str,
    recursive: bool,
    embedder: Embedder,
    cache: EmbeddingCache,
    *,
    mode: str = "mostly",
    frame_count: int = 6,
    cancel_event: threading.Event | None = None,
    progress=None,
) -> SearchResult:
    """Score videos in ``folder`` against ``query``.

    ``progress`` is called as ``progress(done, total, message)``. ``total`` is 0
    while the model is loading and no count is meaningful yet.
    """
    text = " ".join(query.split())
    videos = list_videos(folder, recursive)
    if not videos:
        return SearchResult(matches=[], videos_found=0, query=text)

    def report(done: int, total: int, message: str) -> None:
        if progress is not None:
            progress(done, total, message)

    def cancelled() -> bool:
        return cancel_event is not None and cancel_event.is_set()

    if cancelled():
        raise SearchCancelled()
    model_name = getattr(embedder, "label", None) or "the vision model"
    if getattr(embedder, "uses_local_files", False):
        report(0, 0, f"Loading {model_name}.")
    else:
        report(
            0,
            0,
            f"Loading {model_name}. The first time you use a model, it is downloaded and kept on this computer.",
        )
    embedder.ensure_loaded()
    text_embedding = np.asarray(embedder.embed_query(text), dtype=np.float32)
    text_embedding = text_embedding / max(float(np.linalg.norm(text_embedding)), 1e-8)
    model_id = str(getattr(embedder, "model_id", "") or "")

    matches: list[VideoMatch] = []
    total = len(videos)
    for index, path in enumerate(videos, start=1):
        if cancelled():
            raise SearchCancelled()
        report(index - 1, total, f"Reading {index} of {total}: {path.name}")
        try:
            matches.append(
                _score_video(path, text_embedding, embedder, cache, mode, frame_count, model_id)
            )
        except ModelError:
            raise
        except Exception as error:
            logger.warning("Could not score %s", path, exc_info=True)
            message = _short_error(str(error).strip() or "Could not read this video.")
            matches.append(VideoMatch(path, -1.0, "Could not read", None, message))

    report(total, total, "Updating the list.")
    matches.sort(key=lambda match: (match.error is not None, -match.score, match.path.name.lower()))
    return SearchResult(matches=matches, videos_found=total, query=text)


def _score_video(
    path: Path,
    text_embedding: np.ndarray,
    embedder: Embedder,
    cache: EmbeddingCache,
    mode: str,
    frame_count: int,
    model_id: str,
) -> VideoMatch:
    cached = cache.get(path, frame_count, model_id)
    if cached is not None and (cached.embeddings.ndim != 2 or cached.embeddings.shape[0] == 0):
        cached = None
    if cached is None:
        try:
            frames = extract_frames(path, frame_count)
        except MediaError as error:
            return VideoMatch(path, -1.0, "Could not read", None, _short_error(str(error)))
        embeddings = np.asarray(embedder.embed_images(frames), dtype=np.float32)
        thumbnails = [thumbnail_jpeg(frame) for frame in frames]
        cached = CachedFrames(embeddings=embeddings, thumbnails=thumbnails)
        try:
            cache.put(path, frame_count, cached, model_id)
        except OSError:
            logger.warning("Could not cache embeddings for %s", path, exc_info=True)
    similarities = cached.embeddings @ text_embedding
    scores = [float(value) for value in similarities]
    score = aggregate_frame_scores(scores, mode)
    best_index = max(range(len(scores)), key=scores.__getitem__) if scores else 0
    thumbnail = cached.thumbnails[best_index] if cached.thumbnails else None
    return VideoMatch(path, score, match_label(score), thumbnail)


def _short_error(message: str) -> str:
    text = " ".join(message.split())
    if len(text) > 180:
        return text[:177] + "..."
    return text or "Could not read this video."
