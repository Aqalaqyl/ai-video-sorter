"""Open-source vision model used to compare frames with a description.

The model runs on this computer. Video files are never uploaded.
"""

from __future__ import annotations

import logging
import os
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

MODEL_NAME = "ViT-B-32"
PRETRAINED = "openai"


class ModelError(Exception):
    """The vision model could not be loaded."""


class ClipMatcher:
    """Compare pictures with text using OpenAI's CLIP ViT-B/32 model."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = cache_dir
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
            logger.info("Loading the vision model (first run downloads about 350 MB).")
            os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
            warnings.filterwarnings(
                "ignore",
                message=".*unauthenticated requests to the HF Hub.*",
            )
            model, _, preprocess = open_clip.create_model_and_transforms(
                MODEL_NAME,
                pretrained=PRETRAINED,
                device="cpu",
                force_quick_gelu=True,
                cache_dir=str(self.cache_dir) if self.cache_dir else None,
            )
            model.eval()
            torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
        except Exception as error:
            raise ModelError(
                "The vision model could not be downloaded or loaded. "
                "Check your internet connection, then try the search again.\n\n"
                f"{error}"
            ) from error
        self._torch = torch
        self._model = model
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer(MODEL_NAME)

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
