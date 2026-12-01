import subprocess
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from video_sorter.media import (
    extract_frames,
    frame_is_usable,
    list_videos,
    sample_times,
)


def make_color_video(path: Path, color: str, duration: float = 1.5) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=160x120:d={duration}",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )


class MediaTests(unittest.TestCase):
    def test_sample_times_stay_inside_the_video(self):
        times = sample_times(10, 5)
        self.assertEqual(len(times), 5)
        self.assertGreater(times[0], 0)
        self.assertLess(times[-1], 10)
        self.assertEqual(times, sorted(times))

    def test_very_short_videos_use_one_safe_timestamp(self):
        self.assertEqual(sample_times(0.0, 4), [0.0])
        self.assertEqual(sample_times(float("nan"), 4), [0.0])

    def test_blank_frames_are_rejected_and_colored_frames_are_kept(self):
        black = Image.new("RGB", (32, 32), (0, 0, 0))
        red = Image.new("RGB", (32, 32), (220, 20, 20))
        self.assertFalse(frame_is_usable(black))
        self.assertTrue(frame_is_usable(red))

    def test_list_videos_skips_other_files_and_can_include_subfolders(self):
        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            (folder / "notes.txt").write_text("hello", encoding="utf-8")
            (folder / "clip.mp4").write_bytes(b"")
            nested = folder / "nested"
            nested.mkdir()
            (nested / "more.mov").write_bytes(b"")
            (folder / ".hidden.mp4").write_bytes(b"")
            top = list_videos(folder, recursive=False)
            self.assertEqual([path.name for path in top], ["clip.mp4"])
            everything = list_videos(folder, recursive=True)
            self.assertEqual(sorted(path.name for path in everything), ["clip.mp4", "more.mov"])

    def test_extract_frames_reads_a_generated_video(self):
        with tempfile.TemporaryDirectory() as raw:
            video = Path(raw) / "red.mp4"
            make_color_video(video, "red")
            frames = extract_frames(video, count=3)
            self.assertGreaterEqual(len(frames), 1)
            self.assertEqual(frames[0].mode, "RGB")
            self.assertGreater(frames[0].size[0], 0)


if __name__ == "__main__":
    unittest.main()
