"""
Unit tests for LLaVA training workflow components.

Tests the core building blocks: conversation templates, projector construction,
data preprocessing, and argument parsing.
"""

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

# Add project root to path
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)


class TestConversation:
    """Tests for conversation template formatting."""

    def test_vicuna_v1_template(self):
        from src.data.conversation import conv_templates

        conv = conv_templates["v1"].copy()
        conv.append_message(conv.roles[0], "Hello!")
        conv.append_message(conv.roles[1], "Hi there!")
        prompt = conv.get_prompt()

        assert "USER: Hello!" in prompt
        assert "ASSISTANT: Hi there!" in prompt

    def test_plain_template(self):
        from src.data.conversation import conv_templates

        conv = conv_templates["plain"].copy()
        conv.append_message(conv.roles[0], "An image of a cat")
        conv.append_message(conv.roles[1], "A fluffy orange cat sitting on a couch")
        prompt = conv.get_prompt()

        assert "An image of a cat" in prompt
        assert "A fluffy orange cat sitting on a couch" in prompt

    def test_conversation_copy(self):
        from src.data.conversation import conv_templates

        conv1 = conv_templates["v1"].copy()
        conv1.append_message(conv1.roles[0], "Test")
        conv2 = conv_templates["v1"].copy()

        # conv2 should not have conv1's messages
        assert len(conv2.messages) == 0
        assert len(conv1.messages) == 1

    def test_all_templates_exist(self):
        from src.data.conversation import conv_templates

        expected = ["v0", "v1", "llava_v1", "plain", "mpt"]
        for name in expected:
            assert name in conv_templates, f"Missing template: {name}"


class TestProjector:
    """Tests for vision-language projector construction."""

    def test_linear_projector(self):
        from src.models.projector import build_vision_projector

        proj = build_vision_projector(1024, 4096, "linear")
        assert isinstance(proj, torch.nn.Linear)
        assert proj.in_features == 1024
        assert proj.out_features == 4096

    def test_mlp2x_gelu_projector(self):
        from src.models.projector import build_vision_projector

        proj = build_vision_projector(1024, 4096, "mlp2x_gelu")
        assert isinstance(proj, torch.nn.Sequential)
        assert len(proj) == 3  # Linear, GELU, Linear

        # Check dimensions
        assert proj[0].in_features == 1024
        assert proj[0].out_features == 4096
        assert proj[2].in_features == 4096
        assert proj[2].out_features == 4096

    def test_mlp3x_gelu_projector(self):
        from src.models.projector import build_vision_projector

        proj = build_vision_projector(1024, 4096, "mlp3x_gelu")
        assert isinstance(proj, torch.nn.Sequential)
        assert len(proj) == 5  # Linear, GELU, Linear, GELU, Linear

    def test_identity_projector(self):
        from src.models.projector import build_vision_projector

        proj = build_vision_projector(1024, 4096, "identity")
        x = torch.randn(2, 10, 1024)
        out = proj(x)
        assert torch.equal(x, out)

    def test_unknown_projector_raises(self):
        from src.models.projector import build_vision_projector

        with pytest.raises(ValueError, match="Unknown projector type"):
            build_vision_projector(1024, 4096, "unknown_type")

    def test_mlp2x_forward(self):
        from src.models.projector import build_vision_projector

        proj = build_vision_projector(1024, 4096, "mlp2x_gelu")
        x = torch.randn(2, 576, 1024)
        out = proj(x)
        assert out.shape == (2, 576, 4096)


class TestDataPreprocessing:
    """Tests for data preprocessing utilities."""

    def test_preprocess_multimodal(self):
        from src.data.dataset import preprocess_multimodal
        from src.data.conversation import DEFAULT_IMAGE_TOKEN

        sources = [[
            {"from": "human", "value": f"{DEFAULT_IMAGE_TOKEN}\nWhat is this?"},
            {"from": "gpt", "value": "This is a cat."},
        ]]
        result = preprocess_multimodal(sources)

        # Image token should be at the beginning
        assert result[0][0]["value"].startswith(DEFAULT_IMAGE_TOKEN)

    def test_tokenizer_image_token(self):
        from src.data.dataset import _tokenizer_image_token
        from src.data.conversation import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX

        # Create a mock tokenizer
        tokenizer = MagicMock()
        tokenizer.bos_token_id = 1

        def mock_tokenize(text, **kwargs):
            result = MagicMock()
            # Return simple token ids based on text content
            tokens = [1] + [ord(c) for c in text[:5]]
            result.input_ids = [torch.tensor(tokens)]
            return result

        tokenizer.side_effect = mock_tokenize
        tokenizer.__call__ = mock_tokenize

        prompt = f"Hello {DEFAULT_IMAGE_TOKEN} world"
        result = _tokenizer_image_token(prompt, tokenizer)
        assert isinstance(result, torch.Tensor)
        assert IMAGE_TOKEN_INDEX in result.tolist()


class TestConfig:
    """Tests for configuration loading."""

    def test_load_yaml_config(self):
        from src.utils.config import load_config

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("model:\n  version: v1\ntraining:\n  learning_rate: 1e-3\n")
            f.flush()
            config = load_config(f.name)

        os.unlink(f.name)
        assert config["model"]["version"] == "v1"
        assert config["training"]["learning_rate"] == 1e-3

    def test_missing_config_raises(self):
        from src.utils.config import load_config

        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/config.yaml")


class TestArguments:
    """Tests for argument dataclasses."""

    def test_model_arguments_defaults(self):
        from src.training.arguments import ModelArguments

        args = ModelArguments()
        assert args.mm_projector_type == "mlp2x_gelu"
        assert args.mm_vision_select_layer == -2
        assert args.tune_mm_mlp_adapter is False
        assert args.mm_use_im_start_end is False

    def test_data_arguments_defaults(self):
        from src.training.arguments import DataArguments

        args = DataArguments()
        assert args.lazy_preprocess is True
        assert args.is_multimodal is True
        assert args.image_aspect_ratio == "square"

    def test_training_arguments_defaults(self):
        from src.training.arguments import TrainingArguments

        args = TrainingArguments(output_dir="/tmp/test")
        assert args.optim == "adamw_torch"
        assert args.model_max_length == 2048
        assert args.group_by_modality_length is False
        assert args.lora_enable is False
