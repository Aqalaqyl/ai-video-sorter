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
                from video_sorter.gui import CHECKED_BOX, UNCHECKED_BOX

                self.assertEqual(rows["red.mp4"], CHECKED_BOX)
                self.assertEqual(rows["blue.mp4"], UNCHECKED_BOX)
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

    def test_a_custom_model_is_shown_and_remembered(self):
        from video_sorter.gui import App
        from video_sorter.model import CUSTOM_MODEL, PRESETS

        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            settings = folder / "settings.json"
            cache = EmbeddingCache(folder / "embeddings.sqlite")
            app = App(embedder=ColorEmbedder(), cache=cache, settings_file=settings)
            try:
                self.assertEqual(app.model_var.get(), PRESETS[0].label)
                app.update_idletasks()
                self.assertFalse(app.custom_row.winfo_ismapped())
                app.model_var.set(CUSTOM_MODEL)
                app._toggle_custom_model()
                app.custom_model_var.set("hf-hub:owner/name")
                app.update_idletasks()
                self.assertTrue(app.custom_row.winfo_ismapped())
                app._save_settings()
                app._prepare_embedder()
                self.assertIsInstance(app.embedder, ColorEmbedder)
            finally:
                app.destroy()
            again = App(embedder=ColorEmbedder(), cache=cache, settings_file=settings)
            try:
                self.assertEqual(again.model_var.get(), CUSTOM_MODEL)
                self.assertEqual(again.custom_model_var.get(), "hf-hub:owner/name")
                again.update_idletasks()
                self.assertTrue(again.custom_row.winfo_ismapped())
            finally:
                again.destroy()

            model_dir = folder / "my-model"
            model_dir.mkdir()
            app = App(embedder=ColorEmbedder(), cache=cache, settings_file=settings)
            try:
                from video_sorter import gui as gui_module

                app.custom_weights_var.set("openai")
                original = gui_module.filedialog.askdirectory
                gui_module.filedialog.askdirectory = lambda **_kwargs: str(model_dir)
                try:
                    app._browse_model_folder()
                finally:
                    gui_module.filedialog.askdirectory = original
                self.assertEqual(app.model_var.get(), CUSTOM_MODEL)
                self.assertEqual(app.custom_model_var.get(), str(model_dir))
                self.assertEqual(app.custom_weights_var.get(), "")
                app.update_idletasks()
                self.assertTrue(app.custom_row.winfo_ismapped())
            finally:
                app.destroy()
                cache.close()

    def test_browsing_a_folder_of_gguf_files_fills_both_fields(self):
        import struct

        from video_sorter.gui import App
        from video_sorter.model import CUSTOM_MODEL

        def write_gguf(path: Path, architecture: str) -> None:
            key = b"general.architecture"
            value = architecture.encode()
            blob = bytearray(b"GGUF")
            blob += struct.pack("<I", 3)
            blob += struct.pack("<Q", 0)
            blob += struct.pack("<Q", 1)
            blob += struct.pack("<Q", len(key)) + key
            blob += struct.pack("<I", 8)
            blob += struct.pack("<Q", len(value)) + value
            path.write_bytes(blob)

        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            write_gguf(folder / "demo.gguf", "llama")
            write_gguf(folder / "mmproj-demo.gguf", "clip")
            cache = EmbeddingCache(folder / "embeddings.sqlite")
            app = App(embedder=ColorEmbedder(), cache=cache, settings_file=folder / "settings.json")
            try:
                from video_sorter import gui as gui_module

                original = gui_module.filedialog.askdirectory
                gui_module.filedialog.askdirectory = lambda **_kwargs: str(folder)
                try:
                    app._browse_model_folder()
                finally:
                    gui_module.filedialog.askdirectory = original
                self.assertEqual(app.model_var.get(), CUSTOM_MODEL)
                self.assertEqual(Path(app.custom_model_var.get()).name, "demo.gguf")
                self.assertEqual(Path(app.custom_weights_var.get()).name, "mmproj-demo.gguf")
            finally:
                app.destroy()
                cache.close()

    def test_browsing_a_folder_of_gguf_files_fills_both_fields(self):
        import struct

        from video_sorter.gui import App
        from video_sorter.model import CUSTOM_MODEL

        def write_gguf(path: Path, architecture: str) -> None:
            key = b"general.architecture"
            value = architecture.encode()
            blob = bytearray(b"GGUF")
            blob += struct.pack("<I", 3)
            blob += struct.pack("<Q", 0)
            blob += struct.pack("<Q", 1)
            blob += struct.pack("<Q", len(key)) + key
            blob += struct.pack("<I", 8)
            blob += struct.pack("<Q", len(value)) + value
            path.write_bytes(blob)

        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            write_gguf(folder / "demo.gguf", "llama")
            write_gguf(folder / "mmproj-demo.gguf", "clip")
            cache = EmbeddingCache(folder / "embeddings.sqlite")
            app = App(embedder=ColorEmbedder(), cache=cache, settings_file=folder / "settings.json")
            try:
                from video_sorter import gui as gui_module

                original = gui_module.filedialog.askdirectory
                gui_module.filedialog.askdirectory = lambda **_kwargs: str(folder)
                try:
                    app._browse_model_folder()
                finally:
                    gui_module.filedialog.askdirectory = original
                self.assertEqual(app.model_var.get(), CUSTOM_MODEL)
                self.assertEqual(Path(app.custom_model_var.get()).name, "demo.gguf")
                self.assertEqual(Path(app.custom_weights_var.get()).name, "mmproj-demo.gguf")
            finally:
                app.destroy()
                cache.close()


if __name__ == "__main__":
    unittest.main()
