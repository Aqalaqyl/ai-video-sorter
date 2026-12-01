import tempfile
import unittest
from pathlib import Path

from tests.test_media import make_color_video
from tests.test_search import ColorEmbedder
from video_sorter.cache import EmbeddingCache
from video_sorter.scoring import suggested_percent
from video_sorter.search import search_videos


class GuiTests(unittest.TestCase):
    def setUp(self):
        try:
            import tkinter as tk

            probe = tk.Tk()
            probe.withdraw()
            probe.update_idletasks()
            probe.destroy()
        except Exception as error:
            self.skipTest(f"No display available: {error}")

    def test_suggested_videos_are_checked_and_can_be_moved_and_undone(self):
        from video_sorter.gui import App

        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            library = folder / "library"
            library.mkdir()
            make_color_video(library / "red.mp4", "red")
            make_color_video(library / "blue.mp4", "blue")
            cache = EmbeddingCache(folder / "embeddings.sqlite")
            result = search_videos(library, "red", False, ColorEmbedder(), cache, frame_count=2)
            app = App(
                embedder=ColorEmbedder(),
                cache=cache,
                settings_file=folder / "settings.json",
            )
            try:
                app.folder_var.set(str(library))
                app.query_var.set("red")
                app.show_matches(result)
                app.update_idletasks()

                rows = {
                    app.tree.set(iid, "file"): app.tree.set(iid, "move")
                    for iid in app.tree.get_children()
                }
                self.assertEqual(rows["red.mp4"], "Yes")
                self.assertEqual(rows["blue.mp4"], "No")
                percents = {
                    app.tree.set(iid, "file"): app.tree.set(iid, "match")
                    for iid in app.tree.get_children()
                }
                self.assertTrue(percents["red.mp4"].endswith("%"))
                self.assertGreater(int(percents["red.mp4"].rstrip("%")), int(percents["blue.mp4"].rstrip("%")))
                self.assertIn("red.mp4", app.preview_title.cget("text"))
                cutoff = suggested_percent([match.score for match in result.matches])
                self.assertIsNotNone(cutoff)

                destination = folder / "keep"
                app.move_checked_to(destination, confirm=False)
                self.assertTrue((destination / "red.mp4").is_file())
                self.assertFalse((library / "red.mp4").exists())
                self.assertTrue((library / "blue.mp4").is_file())
                self.assertNotIn("red.mp4", [app.tree.set(iid, "file") for iid in app.tree.get_children()])

                app.undo_last_move(confirm=False)
                self.assertTrue((library / "red.mp4").is_file())
                self.assertFalse((destination / "red.mp4").exists())
                names = [app.tree.set(iid, "file") for iid in app.tree.get_children()]
                self.assertIn("red.mp4", names)
            finally:
                app.destroy()
                cache.close()


if __name__ == "__main__":
    unittest.main()
