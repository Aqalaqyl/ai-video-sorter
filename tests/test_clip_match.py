"""Check that the real vision model can tell two different pictures apart.

This downloads the CLIP weights the first time it runs (about 350 MB).
Skip it with the default test run by leaving RUN_CLIP_TESTS unset.
"""

import os
import subprocess
import tempfile
import unittest
import urllib.request
from pathlib import Path

CAT_URL = "https://upload.wikimedia.org/wikipedia/commons/3/3a/Cat03.jpg"
CAR_URL = "https://upload.wikimedia.org/wikipedia/commons/1/1c/2017_Porsche_911_Carrera_S.jpg"


def _download(url: str, path: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "video-sorter-test"})
    with urllib.request.urlopen(request, timeout=60) as response:
        path.write_bytes(response.read())


def _still_video(image: Path, video: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-loop",
            "1",
            "-i",
            str(image),
            "-t",
            "2",
            "-r",
            "1",
            "-pix_fmt",
            "yuv420p",
            "-vf",
            "scale=320:240",
            str(video),
        ],
        check=True,
    )


@unittest.skipUnless(os.environ.get("RUN_CLIP_TESTS") == "1", "Set RUN_CLIP_TESTS=1 to download and run CLIP")
class ClipMatchTests(unittest.TestCase):
    def test_cat_and_car_queries_rank_the_matching_video_first(self):
        from video_sorter.cache import EmbeddingCache
        from video_sorter.locations import model_cache_dir
        from video_sorter.model import ClipMatcher
        from video_sorter.search import search_videos

        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            cat_image = folder / "cat.jpg"
            car_image = folder / "car.jpg"
            _download(CAT_URL, cat_image)
            _download(CAR_URL, car_image)
            _still_video(cat_image, folder / "cat.mp4")
            _still_video(car_image, folder / "car.mp4")
            cache = EmbeddingCache(folder / "embeddings.sqlite")
            matcher = ClipMatcher(model_cache_dir())

            cats = search_videos(folder, "a cat", False, matcher, cache, frame_count=2)
            by_name = {match.path.name: match.score for match in cats.matches}
            self.assertGreater(by_name["cat.mp4"], by_name["car.mp4"])
            self.assertGreater(by_name["cat.mp4"], by_name["car.mp4"] + 0.03)

            cars = search_videos(folder, "a car", False, matcher, cache, frame_count=2)
            by_name = {match.path.name: match.score for match in cars.matches}
            self.assertGreater(by_name["car.mp4"], by_name["cat.mp4"])
            cache.close()


if __name__ == "__main__":
    unittest.main()
