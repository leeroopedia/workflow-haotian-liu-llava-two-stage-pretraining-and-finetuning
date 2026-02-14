"""
CLIP Vision Tower wrapper for LLaVA.

Wraps the HuggingFace CLIPVisionModel to expose a consistent interface for
feature extraction, supporting layer selection and delayed loading.
"""

import logging
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModel

logger = logging.getLogger(__name__)


class CLIPVisionTower(nn.Module):
    """CLIP Vision Encoder for extracting image features.

    Wraps a pretrained CLIP vision model and provides feature extraction from
    a configurable hidden layer. By default, the vision tower is frozen (no
    gradient computation) to preserve pretrained visual representations.

    Args:
        vision_tower_name: HuggingFace model ID or local path for CLIP
            (e.g., "openai/clip-vit-large-patch14-336").
        select_layer: Which transformer layer to extract features from.
            Use negative indexing (e.g., -2 for second-to-last layer).
        select_feature: Which feature to return:
            - "patch": Patch tokens only (excludes CLS token)
            - "cls_patch": CLS token concatenated with patch tokens
        delay_load: If True, defer model loading until load_model() is called.
    """

    def __init__(
        self,
        vision_tower_name: str,
        select_layer: int = -2,
        select_feature: str = "patch",
        delay_load: bool = False,
    ) -> None:
        super().__init__()

        self.is_loaded = False
        self.vision_tower_name = vision_tower_name
        self.select_layer = select_layer
        self.select_feature = select_feature

        if not delay_load:
            self.load_model()
        else:
            self.cfg_only = CLIPVisionConfig.from_pretrained(vision_tower_name)

    def load_model(self) -> None:
        """Load the CLIP vision model and image processor.

        Loads weights from HuggingFace and freezes all parameters.
        """
        logger.info(f"Loading vision tower: {self.vision_tower_name}")
        self.image_processor = CLIPImageProcessor.from_pretrained(
            self.vision_tower_name
        )
        self.vision_tower = CLIPVisionModel.from_pretrained(
            self.vision_tower_name
        )
        self.vision_tower.requires_grad_(False)
        self.is_loaded = True
        logger.info("Vision tower loaded and frozen")

    def feature_select(self, image_forward_outs: torch.Tensor) -> torch.Tensor:
        """Select features from the specified hidden layer.

        Args:
            image_forward_outs: Hidden states from the CLIP vision model.

        Returns:
            Selected feature tensor of shape (batch, num_tokens, hidden_dim).
        """
        image_features = image_forward_outs.hidden_states[self.select_layer]
        if self.select_feature == "patch":
            # Exclude CLS token (index 0)
            image_features = image_features[:, 1:]
        elif self.select_feature == "cls_patch":
            image_features = image_features
        else:
            raise ValueError(f"Unknown select_feature: {self.select_feature}")
        return image_features

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Extract visual features from input images.

        Args:
            images: Preprocessed image tensor of shape (batch, C, H, W).

        Returns:
            Feature tensor of shape (batch, num_patches, hidden_dim).
            For ViT-L/14@336px: (batch, 576, 1024) with patch selection.
        """
        if not self.is_loaded:
            raise RuntimeError("Vision tower not loaded. Call load_model() first.")

        if isinstance(images, list):
            image_features = []
            for image in images:
                output = self.vision_tower(
                    image.to(
                        device=self.device, dtype=self.dtype
                    ).unsqueeze(0),
                    output_hidden_states=True,
                )
                image_features.append(self.feature_select(output))
            image_features = torch.cat(image_features, dim=0)
        else:
            output = self.vision_tower(
                images.to(device=self.device, dtype=self.dtype),
                output_hidden_states=True,
            )
            image_features = self.feature_select(output)

        return image_features

    @property
    def device(self) -> torch.device:
        return self.vision_tower.device if self.is_loaded else torch.device("cpu")

    @property
    def dtype(self) -> torch.dtype:
        return self.vision_tower.dtype if self.is_loaded else torch.float32

    @property
    def config(self) -> CLIPVisionConfig:
        if self.is_loaded:
            return self.vision_tower.config
        return self.cfg_only

    @property
    def hidden_size(self) -> int:
        return self.config.hidden_size

    @property
    def num_patches_per_side(self) -> int:
        return self.config.image_size // self.config.patch_size

    @property
    def num_patches(self) -> int:
        return self.num_patches_per_side ** 2
