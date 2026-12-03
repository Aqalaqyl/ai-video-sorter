import tempfile
import unittest
from pathlib import Path

from video_sorter.model import (
    CUSTOM_MODEL,
    DEFAULT_MODEL_ID,
    PRESETS,
    ModelError,
    needs_quick_gelu,
    parse_custom_model,
    resolve_model,
)


class ModelChoiceTests(unittest.TestCase):
    def test_the_default_preset_is_the_built_in_clip_model(self):
        choice = resolve_model(PRESETS[0].label)
        self.assertEqual(choice.model_id, DEFAULT_MODEL_ID)
        self.assertEqual(choice.model_name, "ViT-B-32")
        self.assertEqual(choice.pretrained, "openai")

    def test_an_unknown_preset_falls_back_to_the_default(self):
        self.assertEqual(resolve_model("not a model").model_id, DEFAULT_MODEL_ID)

    def test_a_model_and_tag_can_be_typed_together(self):
        choice = parse_custom_model("ViT-L-14/openai", "")
        self.assertEqual(choice.model_name, "ViT-L-14")
        self.assertEqual(choice.pretrained, "openai")
        self.assertEqual(choice.model_id, "ViT-L-14/openai")

    def test_a_hugging_face_id_does_not_need_a_weights_tag(self):
        choice = resolve_model(CUSTOM_MODEL, "hf-hub:owner/name", "")
        self.assertEqual(choice.model_id, "hf-hub:owner/name")
        self.assertEqual(choice.pretrained, "")

    def test_a_local_folder_is_accepted(self):
        with tempfile.TemporaryDirectory() as raw:
            choice = parse_custom_model(f"local-dir:{raw}", "")
            self.assertTrue(choice.model_id.startswith("local-dir:"))
            self.assertTrue(Path(choice.model_id.removeprefix("local-dir:")).is_dir())
            plain = parse_custom_model(raw, "openai")
            self.assertEqual(plain.model_id, f"local-dir:{Path(raw)}")
            self.assertEqual(plain.pretrained, "")

    def test_a_weight_file_is_accepted_and_a_missing_one_is_rejected(self):
        with tempfile.TemporaryDirectory() as raw:
            weights = Path(raw) / "model.pt"
            weights.write_bytes(b"weights")
            choice = parse_custom_model("ViT-B-32", str(weights))
            self.assertEqual(choice.model_name, "ViT-B-32")
            self.assertEqual(choice.pretrained, str(weights))
        with self.assertRaises(ModelError):
            parse_custom_model("ViT-B-32", "/tmp/video-sorter-missing-weights.pt")

    def test_custom_model_requires_a_name_and_weights(self):
        with self.assertRaises(ModelError):
            resolve_model(CUSTOM_MODEL, "", "")
        with self.assertRaises(ModelError):
            resolve_model(CUSTOM_MODEL, "ViT-B-32", "")

    def test_openai_clip_uses_quick_gelu_and_laion_does_not(self):
        self.assertTrue(needs_quick_gelu("ViT-B-32", "openai"))
        self.assertTrue(needs_quick_gelu("ViT-L-14", "openai"))
        self.assertFalse(needs_quick_gelu("ViT-B-32", "laion2b_s34b_b79k"))
        self.assertFalse(needs_quick_gelu("hf-hub:owner/name", ""))


if __name__ == "__main__":
    unittest.main()
