"""
Unified model loading for LLaVA checkpoints.

Handles loading from various checkpoint formats:
    - Full LLaVA model checkpoints (Stage 2 output)
    - LoRA adapter checkpoints
    - Base LLM + pretrained projector (Stage 1 output)

Returns a ready-to-use tuple of (tokenizer, model, image_processor, context_len).
"""

import logging
import os
from typing import Optional, Tuple

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

logger = logging.getLogger(__name__)

# Ensure LLaVA model is registered
from src.models.llava_llama import (  # noqa: F401
    LlavaConfig,
    LlavaLlamaForCausalLM,
)


def load_pretrained_model(
    model_path: str,
    model_base: Optional[str] = None,
    model_name: Optional[str] = None,
    load_8bit: bool = False,
    load_4bit: bool = False,
    device_map: str = "auto",
    device: str = "cuda",
    use_flash_attn: bool = False,
) -> Tuple:
    """Load a pretrained LLaVA model with all components.

    Supports three loading modes:
        1. Full checkpoint: model_path points to a complete LLaVA model.
        2. LoRA checkpoint: model_base is the base LLM, model_path has adapters.
        3. Projector-only: model_base is the base LLM, model_path has mm_projector.bin.

    Args:
        model_path: Path to the model checkpoint (HuggingFace ID or local).
        model_base: Path to base model (needed for LoRA or projector-only loading).
        model_name: Model name for determining model type. Auto-detected if None.
        load_8bit: Load model in 8-bit quantization.
        load_4bit: Load model in 4-bit quantization (QLoRA-style).
        device_map: Device mapping strategy for model parallelism.
        device: Target device ("cuda", "cpu").
        use_flash_attn: Enable Flash Attention 2 for faster training/inference.

    Returns:
        Tuple of (tokenizer, model, image_processor, context_len) where:
            - tokenizer: HuggingFace tokenizer
            - model: LlavaLlamaForCausalLM instance
            - image_processor: CLIPImageProcessor
            - context_len: Maximum context length

    Example:
        >>> tokenizer, model, processor, ctx_len = load_pretrained_model(
        ...     model_path="liuhaotian/llava-v1.5-13b",
        ...     device_map="auto",
        ... )
    """
    if model_name is None:
        model_name = os.path.basename(model_path).lower()

    kwargs = {"device_map": device_map}
    if use_flash_attn:
        kwargs["attn_implementation"] = "flash_attention_2"

    if load_8bit:
        kwargs["load_in_8bit"] = True
    elif load_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    else:
        kwargs["torch_dtype"] = torch.float16

    # Determine loading mode
    if model_base is not None:
        # Check if this is a LoRA checkpoint
        is_lora = os.path.exists(os.path.join(model_path, "adapter_config.json"))

        if is_lora:
            return _load_lora_model(model_path, model_base, kwargs)
        else:
            return _load_projector_model(model_path, model_base, kwargs)
    else:
        return _load_full_model(model_path, model_name, kwargs)


def _load_full_model(
    model_path: str,
    model_name: str,
    kwargs: dict,
) -> Tuple:
    """Load a full LLaVA model checkpoint."""
    logger.info(f"Loading full LLaVA model from: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    model = LlavaLlamaForCausalLM.from_pretrained(model_path, **kwargs)

    # Load vision tower
    vision_tower = model.get_vision_tower()
    if vision_tower is not None and not vision_tower.is_loaded:
        vision_tower.load_model()
        vision_tower.to(device=model.device, dtype=model.dtype)

    image_processor = vision_tower.image_processor if vision_tower else None
    context_len = getattr(model.config, "max_position_embeddings", 2048)

    logger.info(f"Model loaded. Context length: {context_len}")
    return tokenizer, model, image_processor, context_len


def _load_lora_model(
    model_path: str,
    model_base: str,
    kwargs: dict,
) -> Tuple:
    """Load a LoRA adapter checkpoint on top of a base model."""
    from peft import PeftModel

    logger.info(f"Loading LoRA model. Base: {model_base}, Adapter: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
    model = LlavaLlamaForCausalLM.from_pretrained(model_base, **kwargs)

    # Load non-LoRA trainable weights (projector, embeddings)
    non_lora_path = os.path.join(model_path, "non_lora_trainables.bin")
    if os.path.exists(non_lora_path):
        non_lora_weights = torch.load(non_lora_path, map_location="cpu")
        # Remove prefix if present
        clean_weights = {}
        for k, v in non_lora_weights.items():
            clean_key = k.replace("base_model.model.", "")
            clean_weights[clean_key] = v
        model.load_state_dict(clean_weights, strict=False)

    # Apply LoRA adapter
    model = PeftModel.from_pretrained(model, model_path)
    logger.info("LoRA adapter loaded")

    vision_tower = model.get_vision_tower()
    if vision_tower is not None and not vision_tower.is_loaded:
        vision_tower.load_model()
        vision_tower.to(device=model.device, dtype=model.dtype)

    image_processor = vision_tower.image_processor if vision_tower else None
    context_len = getattr(model.config, "max_position_embeddings", 2048)

    return tokenizer, model, image_processor, context_len


def _load_projector_model(
    model_path: str,
    model_base: str,
    kwargs: dict,
) -> Tuple:
    """Load a base model with a separately-trained projector."""
    logger.info(
        f"Loading base model with projector. Base: {model_base}, "
        f"Projector: {model_path}"
    )

    tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
    model = LlavaLlamaForCausalLM.from_pretrained(model_base, **kwargs)

    # Load projector weights
    projector_path = os.path.join(model_path, "mm_projector.bin")
    if os.path.exists(projector_path):
        mm_projector_weights = torch.load(projector_path, map_location="cpu")
        model.load_state_dict(mm_projector_weights, strict=False)
        logger.info("Projector weights loaded from mm_projector.bin")

    vision_tower = model.get_vision_tower()
    if vision_tower is not None and not vision_tower.is_loaded:
        vision_tower.load_model()
        vision_tower.to(device=model.device, dtype=model.dtype)

    image_processor = vision_tower.image_processor if vision_tower else None
    context_len = getattr(model.config, "max_position_embeddings", 2048)

    return tokenizer, model, image_processor, context_len
