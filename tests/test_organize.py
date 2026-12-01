import tempfile
import unittest
from pathlib import Path

from video_sorter.organize import move_videos, undo_moves, unique_destination


class OrganizeTests(unittest.TestCase):
    def test_unique_destination_adds_a_number(self):
        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            (folder / "clip.mp4").write_bytes(b"a")
            (folder / "clip (1).mp4").write_bytes(b"b")
            self.assertEqual(unique_destination(folder, "clip.mp4").name, "clip (2).mp4")

    def test_move_renames_collisions_and_undo_puts_the_file_back(self):
        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            source_dir = folder / "inbox"
            dest = folder / "cooking"
            source_dir.mkdir()
            dest.mkdir()
            original = source_dir / "dinner.mp4"
            original.write_bytes(b"dinner")
            (dest / "dinner.mp4").write_bytes(b"already")

            results = move_videos([original], dest)
            self.assertTrue(results[0].moved)
            self.assertIsNotNone(results[0].destination)
            assert results[0].destination is not None
            self.assertEqual(results[0].destination.name, "dinner (1).mp4")
            self.assertEqual(results[0].destination.read_bytes(), b"dinner")
            self.assertFalse(original.exists())

            undone = undo_moves(results)
            self.assertTrue(undone[0].restored)
            self.assertEqual(original.read_bytes(), b"dinner")
            self.assertFalse(results[0].destination.exists())

    def test_files_already_in_the_destination_are_left_alone(self):
        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            video = folder / "stay.mp4"
            video.write_bytes(b"stay")
            results = move_videos([video], folder)
            self.assertFalse(results[0].moved)
            self.assertEqual(video.read_bytes(), b"stay")

    def test_missing_files_are_reported(self):
        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            missing = folder / "gone.mp4"
            results = move_videos([missing], folder / "out")
            self.assertFalse(results[0].moved)
            self.assertIn("no longer", results[0].detail)


if __name__ == "__main__":
    unittest.main()
