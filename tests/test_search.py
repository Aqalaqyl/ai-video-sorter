import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from tests.test_media import make_color_video
from video_sorter.cache import EmbeddingCache
from video_sorter.scoring import match_percent
from video_sorter.search import search_videos


class ColorEmbedder:
    """Stand-in for the vision model: it matches the average color of a frame."""

    def __init__(self) -> None:
        self.image_calls = 0

    def ensure_loaded(self) -> None:
        return None

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        self.image_calls += 1
        rows = []
        for image in images:
            pixels = np.asarray(image.resize((16, 16)), dtype=np.float32)
            color = pixels.mean(axis=(0, 1))
            norm = float(np.linalg.norm(color))
            rows.append(color / max(norm, 1e-8))
        return np.stack(rows).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        colors = {
            "red": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "blue": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        }
        vector = colors[query.strip().lower()]
        return vector / float(np.linalg.norm(vector))


class SearchTests(unittest.TestCase):
    def test_red_query_ranks_the_red_video_first_and_reuses_the_cache(self):
        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            make_color_video(folder / "red.mp4", "red")
            make_color_video(folder / "blue.mp4", "blue")
            nested = folder / "nested"
            nested.mkdir()
            make_color_video(nested / "also-red.mp4", "red")
            cache = EmbeddingCache(folder / "embeddings.sqlite")
            embedder = ColorEmbedder()

            result = search_videos(
                folder,
                "red",
                True,
                embedder,
                cache,
                frame_count=2,
            )
            self.assertEqual(result.videos_found, 3)
            self.assertEqual(result.matches[0].path.name, "also-red.mp4")
            by_name = {match.path.name: match for match in result.matches}
            self.assertGreater(by_name["red.mp4"].score, by_name["blue.mp4"].score)
            self.assertGreaterEqual(match_percent(by_name["red.mp4"].score), 80)
            self.assertLessEqual(match_percent(by_name["blue.mp4"].score), 20)
            self.assertEqual(by_name["red.mp4"].label, f"{match_percent(by_name['red.mp4'].score)}%")
            self.assertIsNotNone(by_name["red.mp4"].thumbnail)
            calls_after_first = embedder.image_calls

            again = search_videos(folder, "blue", True, embedder, cache, frame_count=2)
            self.assertEqual(embedder.image_calls, calls_after_first)
            again_by_name = {match.path.name: match for match in again.matches}
            self.assertGreater(again_by_name["blue.mp4"].score, again_by_name["red.mp4"].score)
            cache.close()

    def test_a_different_model_does_not_reuse_frame_embeddings(self):
        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            make_color_video(folder / "red.mp4", "red")
            cache = EmbeddingCache(folder / "embeddings.sqlite")
            embedder = ColorEmbedder()
            embedder.model_id = "color-a"
            search_videos(folder, "red", False, embedder, cache, frame_count=2)
            calls_after_first = embedder.image_calls
            embedder.model_id = "color-b"
            search_videos(folder, "red", False, embedder, cache, frame_count=2)
            self.assertGreater(embedder.image_calls, calls_after_first)
            cache.close()

    def test_a_folder_with_no_videos_is_empty(self):
        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            (folder / "notes.txt").write_text("hello", encoding="utf-8")
            cache = EmbeddingCache(folder / "embeddings.sqlite")
            result = search_videos(folder, "red", False, ColorEmbedder(), cache)
            self.assertEqual(result.videos_found, 0)
            self.assertEqual(result.matches, [])
            cache.close()

    def test_an_unreadable_video_is_reported_without_stopping_the_search(self):
        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            (folder / "bad.mp4").write_bytes(b"this is not a video")
            make_color_video(folder / "red.mp4", "red")
            cache = EmbeddingCache(folder / "embeddings.sqlite")
            result = search_videos(folder, "red", False, ColorEmbedder(), cache, frame_count=1)
            by_name = {match.path.name: match for match in result.matches}
            self.assertIsNotNone(by_name["bad.mp4"].error)
            self.assertIsNone(by_name["red.mp4"].error)
            self.assertGreater(by_name["red.mp4"].score, 0.5)
            cache.close()

    def test_subfolders_are_skipped_unless_requested(self):
        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            make_color_video(folder / "red.mp4", "red")
            nested = folder / "nested"
            nested.mkdir()
            make_color_video(nested / "blue.mp4", "blue")
            cache = EmbeddingCache(folder / "embeddings.sqlite")
            result = search_videos(folder, "red", False, ColorEmbedder(), cache, frame_count=1)
            self.assertEqual([match.path.name for match in result.matches], ["red.mp4"])
            cache.close()


if __name__ == "__main__":
    unittest.main()
