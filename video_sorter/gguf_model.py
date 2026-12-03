"""Load a local GGUF vision model and rate frames against a description.

A GGUF vision model is two files: the language model and a vision projector
whose name usually contains ``mmproj``. Both stay on this computer.
"""

from __future__ import annotations

import base64
import hashlib
import io
import logging
import re
import struct
from pathlib import Path

import numpy as np
from PIL import Image

from video_sorter.model import ModelChoice, ModelError
from video_sorter.scoring import score_from_percent

logger = logging.getLogger(__name__)

_GGUF_MAGIC = b"GGUF"
_STRING = 8
_ARRAY = 9
_TYPE_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_PROJECTOR_ARCHITECTURES = {"clip", "mmproj", "vision"}
_PERCENT = re.compile(r"\d{1,3}")


class _Reader:
    def __init__(self, handle) -> None:
        self.handle = handle

    def read(self, size: int) -> bytes:
        data = self.handle.read(size)
        if len(data) != size:
            raise ModelError("This GGUF file is incomplete.")
        return data

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.read(8))[0]

    def string(self) -> str:
        return self.read(self.u64()).decode("utf-8", errors="replace")

    def skip_value(self, value_type: int) -> None:
        if value_type == _STRING:
            self.read(self.u64())
            return
        if value_type == _ARRAY:
            element = self.u32()
            count = self.u64()
            for _ in range(count):
                self.skip_value(element)
            return
        size = _TYPE_SIZES.get(value_type)
        if size is None:
            raise ModelError("This GGUF file uses a value this program cannot read.")
        self.read(size)


def read_architecture(path: Path) -> str:
    """Return ``general.architecture`` from a GGUF header, or an empty string."""
    try:
        with path.open("rb") as handle:
            reader = _Reader(handle)
            if reader.read(4) != _GGUF_MAGIC:
                return ""
            version = reader.u32()
            if version < 2:
                return ""
            reader.u64()
            count = reader.u64()
            seen = 0
            for _ in range(count):
                if handle.tell() > 2_000_000:
                    return ""
                key = reader.string()
                value_type = reader.u32()
                if key == "general.architecture" and value_type == _STRING:
                    return reader.string()
                reader.skip_value(value_type)
                seen += 1
                if seen > 64:
                    return ""
    except (OSError, ModelError):
        return ""
    return ""


def is_projector_file(path: Path) -> bool:
    if "mmproj" in path.name.lower():
        return True
    return read_architecture(path).lower() in _PROJECTOR_ARCHITECTURES


def gguf_files_in(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() == ".gguf")


def split_gguf_files(files: list[Path]) -> tuple[Path | None, Path | None]:
    """Pick the language model and the vision projector from a list of GGUF files."""
    projectors = [path for path in files if is_projector_file(path)]
    languages = [path for path in files if path not in projectors]
    language = max(languages, key=lambda path: path.stat().st_size) if languages else None
    projector = min(projectors, key=lambda path: path.stat().st_size) if projectors else None
    if language is not None and projector is None and len(files) == 2:
        projector = next(path for path in files if path != language)
    elif language is None and projector is not None and len(files) == 2:
        language = next(path for path in files if path != projector)
    elif language is None and projector is None and len(files) == 2:
        ordered = sorted(files, key=lambda path: path.stat().st_size, reverse=True)
        return ordered[0], ordered[1]
    return language, projector


def _sibling(path: Path, projector: bool) -> Path | None:
    files = [
        item
        for item in path.parent.iterdir()
        if item.is_file() and item.suffix.lower() == ".gguf" and item != path
    ]
    language, found = split_gguf_files(files + [path])
    if projector:
        return found if found != path else None
    return language if language != path else None


def apply_browse(model_text: str, weights_text: str, chosen: str, kind: str) -> tuple[str, str]:
    """Decide what the Model and Weights fields should say after a browse."""
    path = Path(chosen).expanduser()
    if kind == "folder":
        files = gguf_files_in(path)
        if not files:
            return str(path), ""
        language, projector = split_gguf_files(files)
        return (
            str(language) if language is not None else str(path),
            str(projector) if projector is not None else "",
        )
    if path.suffix.lower() != ".gguf":
        return model_text, str(path)
    if is_projector_file(path):
        model_path = Path(model_text).expanduser() if model_text else None
        if model_path is None or not model_path.is_file() or model_path.suffix.lower() != ".gguf" or is_projector_file(model_path):
            sibling = _sibling(path, projector=False)
            model_text = str(sibling) if sibling is not None else model_text
        return model_text, str(path)
    weight_path = Path(weights_text).expanduser() if weights_text else None
    if weight_path is None or not weight_path.is_file() or not is_projector_file(weight_path):
        sibling = _sibling(path, projector=True)
        weights_text = str(sibling) if sibling is not None else ""
    return str(path), weights_text


def gguf_choice(model_text: str, weights_text: str) -> ModelChoice | None:
    """Return a GGUF model choice, or None when these fields are not a GGUF model."""
    model_path = Path(model_text).expanduser() if model_text else None
    weight_path = Path(weights_text).expanduser() if weights_text else None
    model_is_gguf = _is_gguf(model_path)
    weights_is_gguf = _is_gguf(weight_path)
    folder = model_path if model_path is not None and model_path.is_dir() else None
    if model_text.startswith("local-dir:"):
        folder = Path(model_text.removeprefix("local-dir:")).expanduser()
    files = gguf_files_in(folder) if folder is not None else []
    if not model_is_gguf and not weights_is_gguf and not files:
        return None
    language, projector = _resolve_pair(model_path, weight_path, files, model_is_gguf, weights_is_gguf)
    if language is None or projector is None:
        raise ModelError(
            "A GGUF vision model needs two files: the model, and the vision file "
            "whose name usually contains mmproj. Put the model in Model and the "
            "vision file in Weights, or choose a folder that contains both."
        )
    if not language.is_file() or not projector.is_file():
        raise ModelError("One of the GGUF files could not be found.")
    return ModelChoice(language.name, f"gguf:{language}", str(projector))


def _is_gguf(path: Path | None) -> bool:
    return path is not None and path.is_file() and path.suffix.lower() == ".gguf"


def _resolve_pair(model_path, weight_path, files, model_is_gguf, weights_is_gguf):
    if model_is_gguf and weights_is_gguf:
        if is_projector_file(model_path) and not is_projector_file(weight_path):
            return weight_path, model_path
        return model_path, weight_path
    if files:
        return split_gguf_files(files)
    if model_is_gguf:
        if is_projector_file(model_path):
            return _sibling(model_path, projector=False), model_path
        return model_path, _sibling(model_path, projector=True)
    if weights_is_gguf:
        if is_projector_file(weight_path):
            return _sibling(weight_path, projector=False), weight_path
        return weight_path, _sibling(weight_path, projector=True)
    return None, None


def parse_match_percent(text: str) -> int | None:
    """Read the first 0–100 number from a model's short reply."""
    match = _PERCENT.search(text or "")
    if match is None:
        return None
    return max(0, min(100, int(match.group())))


class GgufMatcher:
    """Rate pictures with a local GGUF language model and its vision file."""

    uses_local_files = True

    def __init__(self, model_path: Path | str, mmproj_path: Path | str, label: str | None = None) -> None:
        self.model_path = Path(model_path)
        self.mmproj_path = Path(mmproj_path)
        self.base_model_id = f"gguf:{self.model_path}|{self.mmproj_path}"
        self.model_id = self.base_model_id
        self.label = label or self.model_path.name
        self._query = ""
        self._llm = None

    def close(self) -> None:
        self._llm = None

    def ensure_loaded(self) -> None:
        if self._llm is not None:
            return
        if not self.model_path.is_file() or not self.mmproj_path.is_file():
            raise ModelError("One of the GGUF files could not be found.")
        try:
            from llama_cpp import Llama
            from llama_cpp.llama_chat_format import MTMDChatHandler
        except ImportError as error:
            raise ModelError(
                "GGUF models need an extra package. Run setup.sh, then start Video Sorter again."
            ) from error
        try:
            handler = MTMDChatHandler(clip_model_path=str(self.mmproj_path), verbose=False, use_gpu=False)
            self._llm = Llama(
                model_path=str(self.model_path),
                chat_handler=handler,
                n_ctx=4096,
                n_threads=max(1, min(8, _cpu_count())),
                n_gpu_layers=0,
                logits_all=True,
                verbose=False,
            )
        except Exception as error:
            raise ModelError(
                f"{self.label} could not be loaded. Check that the model file and the mmproj file belong together.\n\n{error}"
            ) from error

    def embed_query(self, query: str) -> np.ndarray:
        self._query = " ".join(query.split())
        digest = hashlib.sha256(self._query.encode("utf-8")).hexdigest()[:16]
        self.model_id = f"{self.base_model_id}|{digest}"
        return np.array([1.0], dtype=np.float32)

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        self.ensure_loaded()
        if not self._query:
            raise ModelError("Type a description before searching with a GGUF model.")
        scores = [score_from_percent(self._rate(image)) for image in images]
        return np.array([[score] for score in scores], dtype=np.float32)

    def _rate(self, image: Image.Image) -> int:
        prompt = (
            f'Rate how well this picture matches the description "{self._query}". '
            "Reply with only an integer from 0 to 100."
        )
        try:
            reply = self._complete(image, prompt)
        except ModelError:
            raise
        except Exception as error:
            raise ModelError(f"{self.label} could not look at a frame.\n\n{error}") from error
        percent = parse_match_percent(reply)
        if percent is None:
            logger.info("GGUF model replied %r instead of a number", reply)
            return 0
        return percent

    def _complete(self, image: Image.Image, prompt: str) -> str:
        assert self._llm is not None
        response = self._llm.create_chat_completion(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": _data_uri(image)}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            temperature=0.0,
            max_tokens=16,
        )
        content = response["choices"][0]["message"]["content"]
        if isinstance(content, list):
            return " ".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
        return str(content or "")


def _data_uri(image: Image.Image) -> str:
    frame = image.convert("RGB")
    frame.thumbnail((768, 768), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    frame.save(buffer, format="JPEG", quality=85)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _cpu_count() -> int:
    import os

    return os.cpu_count() or 1
