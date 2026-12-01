"""List videos and pull a handful of frames from each one."""

from __future__ import annotations

import io
import logging
import math
import os
import subprocess
from pathlib import Path

from PIL import Image

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mkv",
    ".mov",
    ".avi",
    ".webm",
    ".m4v",
    ".wmv",
    ".mpeg",
    ".mpg",
    ".flv",
    ".m2ts",
    ".mts",
    ".3gp",
}

DEFAULT_FRAME_COUNT = 6


class MediaError(Exception):
    """A file could not be read as a video."""


def list_videos(folder: Path, recursive: bool) -> list[Path]:
    """Return video files in ``folder``, skipping hidden names."""
    videos: list[Path] = []
    if recursive:
        for root, dirs, files in os.walk(folder, onerror=_log_walk_error):
            dirs[:] = [name for name in dirs if not name.startswith(".")]
            for name in files:
                path = Path(root) / name
                if _is_video(path):
                    videos.append(path)
    else:
        try:
            entries = list(folder.iterdir())
        except OSError as error:
            raise MediaError(f"Could not read that folder. {error}") from error
        videos = [path for path in entries if _is_video(path)]
    videos.sort(key=lambda path: str(path).lower())
    return videos


def _is_video(path: Path) -> bool:
    try:
        return path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS and not path.name.startswith(".")
    except OSError:
        return False


def _log_walk_error(error: OSError) -> None:
    logger.warning("Skipping a folder that could not be read: %s", error)


def sample_times(duration: float, count: int) -> list[float]:
    """Pick timestamps spread through the video, away from the very edges."""
    count = max(1, count)
    if not math.isfinite(duration) or duration <= 0.2:
        return [0.0]
    margin = min(duration * 0.08, 1.5)
    if duration <= margin * 2 + 0.2:
        return [duration / 2]
    start = margin
    end = duration - margin
    if count == 1:
        return [(start + end) / 2]
    span = end - start
    return [start + span * index / (count - 1) for index in range(count)]


def frame_is_usable(image: Image.Image) -> bool:
    """False for blank, nearly black frames that say nothing about the video."""
    small = image.convert("L").resize((32, 32))
    reader = getattr(small, "get_flattened_data", small.getdata)
    pixels = list(reader())
    mean = sum(pixels) / len(pixels)
    variance = sum((pixel - mean) ** 2 for pixel in pixels) / len(pixels)
    return not (mean < 8 and variance < 30)


def probe_duration(path: Path) -> float:
    result = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ]
    )
    text = result.stdout.decode("utf-8", errors="replace").strip()
    try:
        duration = float(text)
    except ValueError:
        return 0.0
    if not math.isfinite(duration) or duration < 0:
        return 0.0
    return duration


def has_video_stream(path: Path) -> bool:
    result = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "csv=p=0",
            str(path),
        ]
    )
    return "video" in result.stdout.decode("utf-8", errors="replace")


def extract_frame(path: Path, timestamp: float) -> Image.Image:
    result = _run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{max(0.0, timestamp):.3f}",
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-an",
            "-sn",
            "-vf",
            "scale=480:-2",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "pipe:1",
        ]
    )
    if not result.stdout:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise MediaError(detail or "Could not read a frame from this video.")
    try:
        with Image.open(io.BytesIO(result.stdout)) as image:
            image.load()
            return image.convert("RGB")
    except (OSError, ValueError) as error:
        raise MediaError("Could not read a frame from this video.") from error


def extract_frames(path: Path, count: int = DEFAULT_FRAME_COUNT) -> list[Image.Image]:
    if not has_video_stream(path):
        raise MediaError("This file has no video stream.")
    times = sample_times(probe_duration(path), count)
    frames: list[Image.Image] = []
    last_error = "Could not read frames from this video."
    for timestamp in times:
        try:
            frames.append(extract_frame(path, timestamp))
        except MediaError as error:
            last_error = str(error)
    if not frames:
        raise MediaError(last_error)
    usable = [frame for frame in frames if frame_is_usable(frame)]
    return usable or frames


def thumbnail_jpeg(image: Image.Image, width: int = 480) -> bytes:
    preview = image.convert("RGB")
    if preview.width > width:
        height = max(1, int(preview.height * width / preview.width))
        preview = preview.resize((width, height), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    preview.save(buffer, format="JPEG", quality=75)
    return buffer.getvalue()


def _run(command: list[str]) -> subprocess.CompletedProcess[bytes]:
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            check=False,
            timeout=45,
        )
    except subprocess.TimeoutExpired as error:
        raise MediaError("Reading this video took too long.") from error
    except FileNotFoundError as error:
        program = command[0]
        raise MediaError(f"{program} is not installed.") from error
    if result.returncode != 0 and not result.stdout:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise MediaError(detail or f"{command[0]} could not read this file.")
    return result
