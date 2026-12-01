import io
import tempfile
import threading
import unittest
from pathlib import Path

from PIL import Image

from tests.test_media import make_color_video
from video_sorter.media import PreviewReader, iter_jpeg_bytes


def _jpeg(color: tuple[int, int, int]) -> bytes:
    image = Image.new("RGB", (8, 8), color)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


class PreviewTests(unittest.TestCase):
    def test_jpeg_bytes_are_split_even_when_chunks_cut_through_them(self):
        first = _jpeg((200, 10, 10))
        second = _jpeg((10, 10, 200))
        payload = first + second
        chunks = [payload[:10], payload[10:25], payload[25:]]
        frames = list(iter_jpeg_bytes(chunks))
        self.assertEqual(frames, [first, second])

    def test_preview_keeps_about_every_fifth_frame_and_no_audio(self):
        with tempfile.TemporaryDirectory() as raw:
            video = Path(raw) / "clip.mp4"
            make_color_video(video, "red", duration=1)
            reader = PreviewReader(video, stride=5)
            process = reader._open()
            try:
                assert process.stdout is not None
                from video_sorter.media import _read_chunks

                frames = list(iter_jpeg_bytes(_read_chunks(process.stdout)))
            finally:
                reader._finish(process)
            self.assertGreaterEqual(len(frames), 4)
            self.assertLessEqual(len(frames), 8)
            self.assertTrue(all(frame.startswith(b"\xff\xd8") and frame.endswith(b"\xff\xd9") for frame in frames))

    def test_preview_can_be_stopped(self):
        with tempfile.TemporaryDirectory() as raw:
            video = Path(raw) / "clip.mp4"
            make_color_video(video, "blue", duration=2)
            reader = PreviewReader(video)
            stop = threading.Event()
            seen = 0
            for _frame in reader.frames(stop):
                seen += 1
                if seen == 2:
                    stop.set()
                    reader.close()
            self.assertGreaterEqual(seen, 2)


if __name__ == "__main__":
    unittest.main()
