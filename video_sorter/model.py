"""Open-source vision models used to compare frames with a description.

The model runs on this computer. Video files are never uploaded.
"""

from __future__ import annotations

import logging
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "ViT-B-32"
DEFAULT_PRETRAINED = "openai"
DEFAULT_MODEL_ID = f"{DEFAULT_MODEL_NAME}/{DEFAULT_PRETRAINED}"
CUSTOM_MODEL = "Custom…"


class ModelError(Exception):
    """The vision model could not be loaded."""


@dataclass(frozen=True)
class ModelChoice:
    """One vision model the user can search with."""

    label: str
    model_name: str
    pretrained: str

    @property
    def model_id(self) -> str:
        if self.model_name.startswith(("hf-hub:", "local-dir:")):
            return self.model_name
        if self.model_name.startswith("gguf:"):
            return f"{self.model_name}|{self.pretrained}"
        return f"{self.model_name}/{self.pretrained}"


PRESETS: tuple[ModelChoice, ...] = (
    ModelChoice("CLIP ViT-B/32 (default, smaller)", DEFAULT_MODEL_NAME, DEFAULT_PRETRAINED),
    ModelChoice("CLIP ViT-B/16 (sharper)", "ViT-B-16", "openai"),
    ModelChoice("CLIP ViT-L/14 (more accurate, slower)", "ViT-L-14", "openai"),
    ModelChoice("LAION ViT-B/32", "ViT-B-32", "laion2b_s34b_b79k"),
    ModelChoice("LAION ViT-L/14", "ViT-L-14", "laion2b_s32b_b82k"),
)


def needs_quick_gelu(model_name: str, pretrained: str) -> bool:
    """True when this pretrained tag was trained with QuickGELU."""
    if not pretrained or model_name.startswith(("hf-hub:", "local-dir:")):
        return False
    try:
        import open_clip
    except ImportError:
        return False
    config = open_clip.get_pretrained_cfg(model_name, pretrained) or {}
    return bool(config.get("quick_gelu"))


def resolve_model(label: str, custom_model: str = "", custom_weights: str = "") -> ModelChoice:
    """Turn the form values into a model, or raise ModelError."""
    if label != CUSTOM_MODEL:
        for preset in PRESETS:
            if preset.label == label:
                return preset
        return PRESETS[0]
    return parse_custom_model(custom_model, custom_weights)


def parse_custom_model(model_name: str, weights: str) -> ModelChoice:
    """Accept an OpenCLIP name, a Hugging Face id, a folder, or a weight file."""
    name = " ".join(model_name.split())
    weights = " ".join(weights.split())
    if not name:
        raise ModelError("Type the vision model to use, or pick one from the list.")
    if name.startswith("hf-hub:"):
        if name == "hf-hub:":
            raise ModelError("Type a Hugging Face model like hf-hub:owner/name.")
        return ModelChoice(name, name, "")
    from video_sorter.gguf_model import gguf_choice

    gguf = gguf_choice(name, weights)
    if gguf is not None:
        return gguf
    if name.startswith("local-dir:"):
        folder = Path(name.removeprefix("local-dir:")).expanduser()
        if not folder.is_dir():
            raise ModelError(f"That model folder does not exist:\n{folder}")
        spec = f"local-dir:{folder}"
        return ModelChoice(spec, spec, "")
    direct = Path(name).expanduser()
    try:
        is_directory = direct.is_dir()
    except OSError:
        is_directory = False
    if is_directory:
        spec = f"local-dir:{direct}"
        return ModelChoice(spec, spec, "")
    if not weights and "/" in name and not name.startswith(("/", "~")) and "\\" not in name:
        model, _, tag = name.rpartition("/")
        if model and tag and ":" not in model:
            name, weights = model, tag
    if not weights:
        raise ModelError(
            "Type a weights tag such as openai, or browse to a weight file. "
            "A Hugging Face model looks like hf-hub:owner/name."
        )
    weight_path = Path(weights).expanduser()
    looks_like_file = weights.startswith(("~", "/", ".")) or "\\" in weights or weights.lower().endswith(
        (".pt", ".bin", ".pth", ".safetensors", ".ckpt", ".gguf")
    )
    if looks_like_file:
        if not weight_path.is_file():
            raise ModelError(f"That weight file does not exist:\n{weight_path}")
        weights = str(weight_path)
    label = weights if Path(weights).is_file() else f"{name}/{weights}"
    return ModelChoice(label, name, weights)


class ClipMatcher:
    """Compare pictures with text using an OpenCLIP vision model."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        model_name: str = DEFAULT_MODEL_NAME,
        pretrained: str = DEFAULT_PRETRAINED,
        label: str | None = None,
    ) -> None:
        self.cache_dir = cache_dir
        self.model_name = model_name
        self.pretrained = pretrained or None
        choice = ModelChoice(label or "", model_name, pretrained or "")
        self.model_id = choice.model_id
        self.label = label or self.model_id
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._torch = None

    def ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            import open_clip
        except ImportError as error:
            raise ModelError(
                "The vision model is not installed. Run setup.sh, then start Video Sorter again."
            ) from error
        try:
            logger.info("Loading vision model %s", self.label)
            os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
            warnings.filterwarnings(
                "ignore",
                message=".*unauthenticated requests to the HF Hub.*",
            )
            model, _, preprocess = open_clip.create_model_and_transforms(
                self.model_name,
                pretrained=self.pretrained,
                device="cpu",
                force_quick_gelu=needs_quick_gelu(self.model_name, self.pretrained or ""),
                cache_dir=str(self.cache_dir) if self.cache_dir else None,
            )
            model.eval()
            torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
        except Exception as error:
            raise ModelError(
                f"{self.label} could not be downloaded or loaded. "
                "Check the model name and your internet connection, then try again.\n\n"
                f"{error}"
            ) from error
        self._torch = torch
        self._model = model
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer(self.model_name)

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        self.ensure_loaded()
        assert self._torch is not None
        assert self._model is not None
        assert self._preprocess is not None
        batch = self._torch.stack([self._preprocess(image) for image in images])
        with self._torch.inference_mode():
            features = self._model.encode_image(batch)
            features = features / features.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return features.detach().cpu().numpy().astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        self.ensure_loaded()
        assert self._torch is not None
        assert self._model is not None
        assert self._tokenizer is not None
        text = " ".join(query.split())
        prompts = [
            f"a photo of {text}",
            f"a still frame from a video of {text}",
            text,
        ]
        tokens = self._tokenizer(prompts)
        with self._torch.inference_mode():
            features = self._model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            combined = features.mean(dim=0)
            combined = combined / combined.norm().clamp(min=1e-8)
        return combined.detach().cpu().numpy().astype(np.float32)
