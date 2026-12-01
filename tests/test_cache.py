import tempfile
import unittest
from pathlib import Path

import numpy as np

from video_sorter.cache import EmbeddingCache, pack_frames, unpack_frames


class CacheTests(unittest.TestCase):
    def test_pack_round_trip(self):
        embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        thumbs = [b"one", b"two"]
        restored = unpack_frames(pack_frames(embeddings, thumbs))
        self.assertIsNotNone(restored)
        assert restored is not None
        self.assertTrue(np.allclose(restored.embeddings, embeddings))
        self.assertEqual(restored.thumbnails, thumbs)

    def test_corrupt_blob_is_ignored(self):
        self.assertIsNone(unpack_frames(b"nope"))

    def test_cache_hits_follow_the_file_and_miss_after_a_change(self):
        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            video = folder / "clip.mp4"
            video.write_bytes(b"original")
            cache = EmbeddingCache(folder / "embeddings.sqlite")
            embeddings = np.ones((1, 2), dtype=np.float32)
            cache.put(video, 2, unpack_frames(pack_frames(embeddings, [b"jpg"])) or _fail())
            self.assertIsNotNone(cache.get(video, 2))
            self.assertIsNone(cache.get(video, 4))
            video.write_bytes(b"changed!")
            self.assertIsNone(cache.get(video, 2))

    def test_relocate_keeps_the_embedding_with_the_file(self):
        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            source = folder / "source.mp4"
            source.write_bytes(b"video-bytes")
            cache = EmbeddingCache(folder / "embeddings.sqlite")
            embeddings = np.array([[0.2, 0.4]], dtype=np.float32)
            cached = unpack_frames(pack_frames(embeddings, [b"thumb"]))
            assert cached is not None
            cache.put(source, 1, cached)
            destination = folder / "moved" / "source.mp4"
            destination.parent.mkdir()
            source.replace(destination)
            cache.relocate(source, destination)
            restored = cache.get(destination, 1)
            self.assertIsNotNone(restored)
            assert restored is not None
            self.assertTrue(np.allclose(restored.embeddings, embeddings))
            self.assertIsNone(cache.get(source, 1))
            cache.close()


def _fail():
    raise AssertionError("packed frames could not be read back")


if __name__ == "__main__":
    unittest.main()
