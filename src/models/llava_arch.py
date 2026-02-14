"""
Core LLaVA architecture mixins.

Provides the multimodal integration layer between the vision encoder, projector,
and language model. LlavaMetaModel handles vision module initialization and
LlavaMetaForCausalLM handles multimodal input preparation during forward/generate.
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from src.data.conversation import IGNORE_INDEX, IMAGE_TOKEN_INDEX
from src.models.projector import build_vision_projector
from src.models.vision_encoder import CLIPVisionTower

logger = logging.getLogger(__name__)


class LlavaMetaModel:
    """Mixin for initializing and managing LLaVA's vision modules.

    Provides methods to set up the vision tower and projector, and to load
    pretrained projector weights. This mixin is intended to be mixed into
    a HuggingFace PreTrainedModel.
    """

    def init_vision_modules(
        self,
        vision_tower_name: str,
        mm_projector_type: str = "mlp2x_gelu",
        mm_vision_select_layer: int = -2,
        mm_vision_select_feature: str = "patch",
        pretrain_mm_mlp_adapter: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Initialize the vision tower and projector.

        Sets up the CLIP vision tower and the MLP projector that bridges
        vision features to the language model's embedding space.

        Args:
            vision_tower_name: HuggingFace model ID for CLIP vision encoder.
            mm_projector_type: Projector architecture type.
            mm_vision_select_layer: Which CLIP layer to extract features from.
            mm_vision_select_feature: Feature type ("patch" or "cls_patch").
            pretrain_mm_mlp_adapter: Optional path to pretrained projector weights
                (used in Stage 2 to load Stage 1 projector).

        Returns:
            Dict with "image_processor" for the vision tower's preprocessor.
        """
        logger.info(f"Initializing vision tower: {vision_tower_name}")
        self.vision_tower = CLIPVisionTower(
            vision_tower_name,
            select_layer=mm_vision_select_layer,
            select_feature=mm_vision_select_feature,
        )

        # Store config for later reference
        self.config.mm_vision_tower = vision_tower_name
        self.config.mm_projector_type = mm_projector_type
        self.config.mm_vision_select_layer = mm_vision_select_layer
        self.config.mm_vision_select_feature = mm_vision_select_feature
        self.config.mm_hidden_size = self.vision_tower.hidden_size

        logger.info(f"Building projector: {mm_projector_type}")
        self.mm_projector = build_vision_projector(
            mm_hidden_size=self.vision_tower.hidden_size,
            hidden_size=self.config.hidden_size,
            projector_type=mm_projector_type,
        )

        # Load pretrained projector weights (Stage 2 loads Stage 1 weights)
        if pretrain_mm_mlp_adapter is not None:
            logger.info(
                f"Loading pretrained projector from: {pretrain_mm_mlp_adapter}"
            )
            mm_projector_weights = torch.load(
                pretrain_mm_mlp_adapter, map_location="cpu"
            )
            # Filter to only projector keys
            projector_state = {
                k.replace("model.mm_projector.", ""): v
                for k, v in mm_projector_weights.items()
                if "mm_projector" in k
            }
            if not projector_state:
                # Weights may not have the prefix
                projector_state = mm_projector_weights
            self.mm_projector.load_state_dict(projector_state, strict=False)
            logger.info("Pretrained projector weights loaded")

        return {"image_processor": self.vision_tower.image_processor}

    def get_vision_tower(self) -> Optional[CLIPVisionTower]:
        """Get the vision tower module.

        Returns:
            The CLIPVisionTower instance, or None if not initialized.
        """
        vision_tower = getattr(self, "vision_tower", None)
        if isinstance(vision_tower, list):
            vision_tower = vision_tower[0]
        return vision_tower


class LlavaMetaForCausalLM(ABC):
    """Mixin for LLaVA causal language model with multimodal support.

    Provides the core multimodal logic: encoding images through the vision
    tower and projector, and preparing mixed text+image inputs for the
    language model's forward pass.
    """

    @abstractmethod
    def get_model(self) -> nn.Module:
        """Return the underlying model with vision modules attached."""
        pass

    def get_vision_tower(self) -> Optional[CLIPVisionTower]:
        return self.get_model().get_vision_tower()

    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        """Encode images through the vision tower and projector.

        Args:
            images: Preprocessed image tensor (batch, C, H, W).

        Returns:
            Projected image features (batch, num_patches, llm_hidden_dim).
        """
        image_features = self.get_model().vision_tower(images)
        image_features = self.get_model().mm_projector(image_features)
        return image_features

    def prepare_inputs_labels_for_multimodal(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Any],
        labels: Optional[torch.Tensor],
        images: Optional[torch.Tensor],
    ) -> Tuple:
        """Merge text and image embeddings for the language model.

        Finds IMAGE_TOKEN_INDEX positions in input_ids, replaces them with
        encoded image feature vectors, and adjusts labels and attention mask
        accordingly.

        Args:
            input_ids: Token IDs with image placeholders (batch, seq_len).
            position_ids: Position IDs tensor.
            attention_mask: Attention mask tensor.
            past_key_values: Cached key-value pairs from previous forward.
            labels: Target labels tensor.
            images: Preprocessed image tensor, or None for text-only.

        Returns:
            Tuple of (input_ids_or_None, position_ids, attention_mask,
            past_key_values, inputs_embeds, labels) where inputs_embeds
            replaces input_ids when images are present.
        """
        vision_tower = self.get_vision_tower()
        if vision_tower is None or images is None or input_ids.shape[1] == 1:
            return (
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                None,
                labels,
            )

        image_features = self.encode_images(images)

        # Process each sample in the batch
        new_input_embeds = []
        new_labels = [] if labels is not None else None
        embed_tokens = self.get_model().embed_tokens

        for batch_idx in range(input_ids.shape[0]):
            cur_input_ids = input_ids[batch_idx]
            cur_labels = labels[batch_idx] if labels is not None else None

            # Find image token positions
            image_token_indices = torch.where(
                cur_input_ids == IMAGE_TOKEN_INDEX
            )[0]

            if len(image_token_indices) == 0:
                # No image tokens in this sample
                cur_embeds = embed_tokens(cur_input_ids)
                new_input_embeds.append(cur_embeds)
                if new_labels is not None:
                    new_labels.append(cur_labels)
                continue

            # Get image features for this sample
            cur_image_features = image_features[batch_idx]

            # Split input around image tokens and interleave with image features
            segments = []
            label_segments = [] if cur_labels is not None else None
            prev_pos = 0

            for img_idx in image_token_indices:
                img_idx = img_idx.item()
                # Text segment before image token
                if img_idx > prev_pos:
                    text_ids = cur_input_ids[prev_pos:img_idx]
                    segments.append(embed_tokens(text_ids))
                    if label_segments is not None:
                        label_segments.append(cur_labels[prev_pos:img_idx])

                # Image features (replace single image token with all patches)
                segments.append(cur_image_features.unsqueeze(0) if cur_image_features.dim() == 1 else cur_image_features)
                if label_segments is not None:
                    label_segments.append(
                        torch.full(
                            (cur_image_features.shape[0],),
                            IGNORE_INDEX,
                            device=cur_labels.device,
                            dtype=cur_labels.dtype,
                        )
                    )
                prev_pos = img_idx + 1

            # Remaining text after last image token
            if prev_pos < len(cur_input_ids):
                text_ids = cur_input_ids[prev_pos:]
                segments.append(embed_tokens(text_ids))
                if label_segments is not None:
                    label_segments.append(cur_labels[prev_pos:])

            new_input_embeds.append(torch.cat(segments, dim=0))
            if new_labels is not None:
                new_labels.append(torch.cat(label_segments, dim=0))

        # Pad to max length in batch
        max_len = max(embeds.shape[0] for embeds in new_input_embeds)
        batch_size = len(new_input_embeds)
        embed_dim = new_input_embeds[0].shape[-1]

        padded_embeds = torch.zeros(
            batch_size, max_len, embed_dim,
            device=new_input_embeds[0].device,
            dtype=new_input_embeds[0].dtype,
        )
        padded_attention = torch.zeros(
            batch_size, max_len,
            device=input_ids.device,
            dtype=attention_mask.dtype if attention_mask is not None else torch.long,
        )
        padded_labels = (
            torch.full(
                (batch_size, max_len),
                IGNORE_INDEX,
                device=input_ids.device,
                dtype=labels.dtype if labels is not None else torch.long,
            )
            if new_labels is not None
            else None
        )

        for i, embeds in enumerate(new_input_embeds):
            seq_len = embeds.shape[0]
            padded_embeds[i, :seq_len] = embeds
            padded_attention[i, :seq_len] = 1
            if padded_labels is not None:
                padded_labels[i, :seq_len] = new_labels[i]

        position_ids = padded_attention.long().cumsum(-1) - 1
        position_ids.masked_fill_(padded_attention == 0, 1)

        return (
            None,  # input_ids is None because we use inputs_embeds
            position_ids,
            padded_attention,
            past_key_values,
            padded_embeds,
            padded_labels,
        )
