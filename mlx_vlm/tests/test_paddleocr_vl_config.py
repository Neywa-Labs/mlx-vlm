"""Offline regression tests for PaddleOCR-VL configuration compatibility."""

import copy
import unittest
from dataclasses import asdict, fields

import mlx.core as mx

from mlx_vlm.models.paddleocr_vl.config import ModelConfig, TextConfig, VisionConfig
from mlx_vlm.models.paddleocr_vl.vision import VisionModel


def _tiny_vision_config(model_type="paddleocr_vl"):
    return VisionConfig(
        model_type=model_type,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_channels=3,
        image_size=4,
        patch_size=2,
        spatial_merge_size=1,
    )


def _hf_nested_config():
    return {
        "model_type": "paddleocr_vl",
        "text_config": {
            "model_type": "paddleocr_vl",
            "hidden_size": 1024,
            "num_hidden_layers": 18,
            "intermediate_size": 3072,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "max_position_embeddings": 131072,
            "rope_theta": 500000.0,
            "vocab_size": 103424,
            "head_dim": 128,
            "rope_parameters": {
                "rope_type": "default",
                "mrope_section": [16, 24, 24],
            },
        },
        "vision_config": {
            "model_type": "paddleocr_vl_vision",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_channels": 3,
            "image_size": 4,
            "patch_size": 2,
            "spatial_merge_size": 1,
        },
        "ignore_index": -100,
        "image_token_id": 100295,
        "video_token_id": 100296,
        "vision_start_token_id": 101305,
        "vision_end_token_id": 101306,
        "eos_token_id": 2,
    }


def _refresh_config_like_loader(config, params):
    from mlx_vlm.models import paddleocr_vl
    from mlx_vlm.utils import update_module_configs

    return update_module_configs(config, paddleocr_vl, params, ["text", "vision"])


class TestPaddleOCRVLConfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_device = mx.default_device()
        mx.set_default_device(mx.cpu)

    @classmethod
    def tearDownClass(cls):
        mx.set_default_device(cls.previous_device)

    def test_hf_nested_config_builds_typed_configs_and_vision_model(self):
        params = _hf_nested_config()
        nested_text_config = params["text_config"]
        original_nested_text_config = copy.deepcopy(nested_text_config)

        config = ModelConfig.from_dict(params)
        config = _refresh_config_like_loader(config, params)

        self.assertEqual(nested_text_config, original_nested_text_config)
        self.assertIsInstance(params["text_config"], dict)
        self.assertEqual(params["text_config"]["head_dim"], 128)
        self.assertIsInstance(config.text_config, TextConfig)
        self.assertIsInstance(config.vision_config, VisionConfig)
        self.assertIs(type(config.text_config.head_dim), int)
        self.assertEqual(config.text_config.head_dim, 128)
        self.assertEqual(config.text_config.num_hidden_layers, 18)
        self.assertEqual(
            config.text_config.rope_parameters["mrope_section"], [16, 24, 24]
        )
        self.assertEqual(config.vision_config.model_type, "paddleocr_vl_vision")
        self.assertEqual(config.image_token_id, 100295)
        self.assertEqual(config.vision_end_token_id, 101306)

        vision = VisionModel(config.vision_config)
        mx.eval(vision.parameters())
        self.assertEqual(vision.model_type, "paddleocr_vl_vision")
        self.assertEqual(len(vision.layers), 1)

    def test_nested_text_config_merges_flat_fallbacks_for_loader(self):
        params = {
            "model_type": "paddleocr_vl",
            "text_config": {"head_dim": 128, "hidden_size": 1024},
            "hidden_size": 512,
            "num_hidden_layers": 18,
            "intermediate_size": 3072,
            "use_bias": True,
            "vision_config": asdict(_tiny_vision_config("paddleocr_vl_vision")),
        }
        nested_text_config = params["text_config"]
        original_nested_text_config = copy.deepcopy(nested_text_config)

        config = ModelConfig.from_dict(params)
        config = _refresh_config_like_loader(config, params)

        self.assertEqual(nested_text_config, original_nested_text_config)
        self.assertEqual(params["text_config"]["hidden_size"], 1024)
        self.assertEqual(params["text_config"]["head_dim"], 128)
        self.assertEqual(config.text_config.hidden_size, 1024)
        self.assertEqual(config.text_config.head_dim, 128)
        self.assertEqual(config.text_config.num_hidden_layers, 18)
        self.assertEqual(config.text_config.intermediate_size, 3072)
        self.assertIs(config.text_config.use_bias, True)

    def test_legacy_flat_config_remains_supported(self):
        params = {
            "model_type": "paddleocr_vl",
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": 256,
            "head_dim": 16,
            "use_bias": False,
            "image_token_id": 99,
            "vision_config": asdict(_tiny_vision_config()),
        }

        config = ModelConfig.from_dict(params)
        config = _refresh_config_like_loader(config, params)

        self.assertIsInstance(config.text_config, TextConfig)
        self.assertIsInstance(config.vision_config, VisionConfig)
        self.assertEqual(config.text_config.hidden_size, 64)
        self.assertEqual(config.text_config.num_hidden_layers, 2)
        self.assertEqual(config.text_config.head_dim, 16)
        self.assertIs(config.text_config.use_bias, False)
        self.assertEqual(config.image_token_id, 99)
        self.assertEqual(config.vision_config.model_type, "paddleocr_vl")

    def test_text_config_defaults_have_correct_scalar_types(self):
        config = TextConfig()
        expected_types = {
            "model_type": str,
            "hidden_size": int,
            "num_hidden_layers": int,
            "intermediate_size": int,
            "num_attention_heads": int,
            "rms_norm_eps": float,
            "vocab_size": int,
            "num_key_value_heads": int,
            "max_position_embeddings": int,
            "rope_theta": float,
            "rope_traditional": bool,
            "rope_scaling": dict,
            "use_cache": bool,
            "hidden_act": str,
            "pad_token_id": int,
            "bos_token_id": int,
            "eos_token_id": int,
            "use_bias": bool,
            "head_dim": int,
            "rope_parameters": type(None),
        }

        self.assertEqual(
            {field.name for field in fields(TextConfig)}, set(expected_types)
        )
        for name, expected_type in expected_types.items():
            with self.subTest(field=name):
                self.assertIs(type(getattr(config, name)), expected_type)

        self.assertEqual(config.hidden_act, "silu")
        self.assertEqual(config.pad_token_id, 0)
        self.assertEqual(config.bos_token_id, 1)
        self.assertEqual(config.eos_token_id, 2)
        self.assertIs(config.use_bias, False)
        self.assertEqual(config.head_dim, 128)

    def test_model_config_token_id_defaults_are_scalars(self):
        config = ModelConfig(
            text_config=TextConfig(), vision_config=_tiny_vision_config()
        )

        self.assertIs(type(config.vision_end_token_id), int)
        self.assertIs(type(config.eos_token_id), int)
        self.assertEqual(config.vision_end_token_id, 101306)
        self.assertEqual(config.eos_token_id, 2)

    def test_vision_model_accepts_both_supported_model_types(self):
        for model_type in ("paddleocr_vl", "paddleocr_vl_vision"):
            with self.subTest(model_type=model_type):
                vision = VisionModel(_tiny_vision_config(model_type))
                self.assertEqual(vision.model_type, model_type)

    def test_vision_model_still_rejects_unknown_model_type(self):
        with self.assertRaisesRegex(
            ValueError, "Unsupported model type: not_paddleocr_vl"
        ):
            VisionModel(_tiny_vision_config("not_paddleocr_vl"))


if __name__ == "__main__":
    unittest.main()
