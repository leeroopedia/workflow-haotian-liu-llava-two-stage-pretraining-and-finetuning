"""
LLaVA-LLaMA model: multimodal language model combining LLaMA with CLIP vision.

This module defines the LLaVA model class that extends LLaMA with vision
capabilities through the LlavaMetaModel and LlavaMetaForCausalLM mixins.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from torch import nn
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    LlamaModel,
)
from transformers.modeling_outputs import CausalLMOutputWithPast

from src.models.llava_arch import LlavaMetaForCausalLM, LlavaMetaModel

logger = logging.getLogger(__name__)


class LlavaConfig(LlamaConfig):
    """Configuration class for LLaVA-LLaMA model.

    Extends LlamaConfig with multimodal-specific fields.
    """

    model_type = "llava_llama"


class LlavaLlamaModel(LlavaMetaModel, LlamaModel):
    """LLaVA backbone model combining LLaMA with vision modules.

    Inherits vision tower and projector initialization from LlavaMetaModel
    and the LLaMA transformer stack from LlamaModel.
    """

    config_class = LlavaConfig

    def __init__(self, config: LlamaConfig) -> None:
        super(LlavaLlamaModel, self).__init__(config)


class LlavaLlamaForCausalLM(LlamaForCausalLM, LlavaMetaForCausalLM):
    """LLaVA-LLaMA causal language model for multimodal generation.

    Combines the LLaMA language model with vision encoding capabilities.
    In the forward pass, image tokens in the input are replaced with
    encoded visual features from the CLIP+projector pipeline.

    This model supports:
        - Image-conditioned text generation
        - Multi-turn visual conversation
        - Both Stage 1 (projector-only) and Stage 2 (full model) training
    """

    config_class = LlavaConfig

    def __init__(self, config: LlamaConfig) -> None:
        super(LlamaForCausalLM, self).__init__(config)
        self.model = LlavaLlamaModel(config)
        self.pretraining_tp = getattr(config, "pretraining_tp", 1)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_model(self) -> LlavaLlamaModel:
        """Return the underlying LlavaLlamaModel.

        Returns:
            The model instance with vision modules.
        """
        return self.model

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        """Forward pass with multimodal input handling.

        If images are provided, replaces IMAGE_TOKEN_INDEX positions in
        input_ids with encoded visual features before passing to the
        language model.

        Args:
            input_ids: Token IDs (batch, seq_len).
            attention_mask: Attention mask (batch, seq_len).
            position_ids: Position IDs (batch, seq_len).
            past_key_values: Cached key-value pairs for generation.
            inputs_embeds: Pre-computed input embeddings.
            labels: Target labels for loss computation.
            use_cache: Whether to return key-value cache.
            output_attentions: Whether to return attention weights.
            output_hidden_states: Whether to return hidden states.
            images: Preprocessed image tensor (batch, C, H, W).
            return_dict: Whether to return a CausalLMOutputWithPast.

        Returns:
            CausalLMOutputWithPast or tuple with loss, logits, etc.
        """
        if inputs_embeds is None:
            (
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                inputs_embeds,
                labels,
            ) = self.prepare_inputs_labels_for_multimodal(
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                labels,
                images,
            )

        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

    def generate(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        images: Optional[torch.FloatTensor] = None,
        image_sizes: Optional[List[Tuple[int, int]]] = None,
        **kwargs,
    ) -> torch.LongTensor:
        """Generate text conditioned on images and text prompt.

        Prepares multimodal inputs then delegates to the base model's
        generate method.

        Args:
            input_ids: Token IDs with image placeholders.
            images: Preprocessed image tensor.
            image_sizes: Original image sizes (for variable-resolution support).
            **kwargs: Additional generation arguments (temperature, top_p, etc.).

        Returns:
            Generated token ID tensor.
        """
        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)

        if images is not None:
            (
                _,
                position_ids,
                attention_mask,
                _,
                inputs_embeds,
                _,
            ) = self.prepare_inputs_labels_for_multimodal(
                input_ids,
                position_ids,
                attention_mask,
                None,
                None,
                images,
            )
        else:
            inputs_embeds = self.get_model().embed_tokens(input_ids)

        return super().generate(
            position_ids=position_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )


# Register model with AutoModel
AutoConfig.register("llava_llama", LlavaConfig)
AutoModelForCausalLM.register(LlavaConfig, LlavaLlamaForCausalLM)
