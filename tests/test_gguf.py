import struct
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from video_sorter.gguf_model import (
    GgufMatcher,
    apply_browse,
    parse_match_percent,
    read_architecture,
)
from video_sorter.model import ModelError, parse_custom_model
from video_sorter.scoring import match_percent


def write_gguf(path: Path, architecture: str, payload: bytes = b"") -> None:
    key = b"general.architecture"
    value = architecture.encode("utf-8")
    blob = bytearray()
    blob += b"GGUF"
    blob += struct.pack("<I", 3)
    blob += struct.pack("<Q", 0)
    blob += struct.pack("<Q", 1)
    blob += struct.pack("<Q", len(key)) + key
    blob += struct.pack("<I", 8)
    blob += struct.pack("<Q", len(value)) + value
    blob += payload
    path.write_bytes(blob)


class GgufFileTests(unittest.TestCase):
    def test_architecture_is_read_from_the_header(self):
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "model.gguf"
            write_gguf(path, "llama", b"not-really-weights")
            self.assertEqual(read_architecture(path), "llama")

    def test_a_folder_fills_the_model_and_the_vision_file(self):
        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            write_gguf(folder / "demo-Q4.gguf", "llama", b"x" * 40)
            write_gguf(folder / "mmproj-demo.gguf", "clip", b"y" * 10)
            model, weights = apply_browse("", "", str(folder), "folder")
            self.assertEqual(Path(model).name, "demo-Q4.gguf")
            self.assertEqual(Path(weights).name, "mmproj-demo.gguf")
            choice = parse_custom_model(model, weights)
            self.assertTrue(choice.model_name.startswith("gguf:"))
            self.assertEqual(choice.label, "demo-Q4.gguf")
            self.assertTrue(choice.model_id.endswith("mmproj-demo.gguf"))

    def test_the_files_can_be_chosen_in_either_field(self):
        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            language = folder / "demo.gguf"
            vision = folder / "mmproj-demo.gguf"
            write_gguf(language, "qwen2", b"m" * 30)
            write_gguf(vision, "clip", b"v" * 8)
            model, weights = apply_browse("", "", str(vision), "file")
            self.assertEqual(Path(model).name, "demo.gguf")
            self.assertEqual(Path(weights).name, "mmproj-demo.gguf")
            swapped = parse_custom_model(str(vision), str(language))
            self.assertTrue(swapped.model_name.endswith("demo.gguf"))
            self.assertTrue(swapped.pretrained.endswith("mmproj-demo.gguf"))

    def test_a_gguf_model_without_a_vision_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "only-text.gguf"
            write_gguf(path, "llama", b"m" * 20)
            with self.assertRaises(ModelError):
                parse_custom_model(str(path), "")

    def test_a_plain_weight_file_is_not_treated_as_gguf(self):
        with tempfile.TemporaryDirectory() as raw:
            weights = Path(raw) / "model.pt"
            weights.write_bytes(b"weights")
            choice = parse_custom_model("ViT-B-32", str(weights))
            self.assertEqual(choice.model_name, "ViT-B-32")
            self.assertFalse(choice.model_name.startswith("gguf:"))

    def test_a_reply_becomes_the_match_percentage(self):
        self.assertEqual(parse_match_percent("82"), 82)
        self.assertEqual(parse_match_percent("The rating is 7 out of 100."), 7)
        self.assertIsNone(parse_match_percent("no number here"))
        with tempfile.TemporaryDirectory() as raw:
            language = Path(raw) / "demo.gguf"
            vision = Path(raw) / "mmproj-demo.gguf"
            write_gguf(language, "llama", b"m")
            write_gguf(vision, "clip", b"v")
            matcher = GgufMatcher(language, vision)
            matcher._llm = object()
            matcher._complete = lambda image, prompt: "64"
            matcher.embed_query("a red car")
            first = matcher.model_id
            vectors = matcher.embed_images([Image.new("RGB", (8, 8), (200, 0, 0))])
            self.assertEqual(match_percent(float(vectors[0, 0])), 64)
            matcher.embed_query("a blue boat")
            self.assertNotEqual(matcher.model_id, first)


if __name__ == "__main__":
    unittest.main()
