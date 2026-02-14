"""
Argument dataclasses for LLaVA training configuration.

Defines three groups of arguments:
    - ModelArguments: Model architecture and vision module settings
    - DataArguments: Dataset paths and preprocessing options
    - TrainingArguments: Training hyperparameters (extends HuggingFace TrainingArguments)
"""

from dataclasses import dataclass, field
from typing import Optional

import transformers


@dataclass
class ModelArguments:
    """Arguments for model architecture configuration.

    Controls the base LLM, vision encoder, projector architecture,
    and which components are frozen or trainable during each stage.

    Attributes:
        model_name_or_path: HuggingFace model ID or local path for the base LLM.
        version: Conversation template version ("v0", "v1", "plain", etc.).
        freeze_backbone: Whether to freeze the entire LLM backbone.
        tune_mm_mlp_adapter: If True, only train the projector (Stage 1 mode).
        vision_tower: HuggingFace model ID for the CLIP vision encoder.
        mm_vision_select_layer: Which CLIP layer to extract features from (-2 = second-to-last).
        mm_vision_select_feature: Feature type: "patch" (exclude CLS) or "cls_patch".
        pretrain_mm_mlp_adapter: Path to pretrained projector weights (for Stage 2).
        mm_projector_type: Projector architecture ("linear", "mlp2x_gelu", "identity").
        mm_use_im_start_end: Whether to use image start/end special tokens.
        mm_use_im_patch_token: Whether to add image patch token to vocabulary.
    """

    model_name_or_path: str = field(
        default="lmsys/vicuna-13b-v1.5",
        metadata={"help": "Path to base language model."},
    )
    version: str = field(
        default="v1",
        metadata={"help": "Conversation template version."},
    )
    freeze_backbone: bool = field(
        default=False,
        metadata={"help": "Whether to freeze the LLM backbone."},
    )
    tune_mm_mlp_adapter: bool = field(
        default=False,
        metadata={"help": "If True, only train the projector (Stage 1)."},
    )
    vision_tower: Optional[str] = field(
        default=None,
        metadata={"help": "Path to CLIP vision encoder."},
    )
    mm_vision_select_layer: int = field(
        default=-2,
        metadata={"help": "Which CLIP hidden layer to extract features from."},
    )
    mm_vision_select_feature: str = field(
        default="patch",
        metadata={"help": "Feature type: 'patch' or 'cls_patch'."},
    )
    pretrain_mm_mlp_adapter: Optional[str] = field(
        default=None,
        metadata={"help": "Path to pretrained projector weights (for Stage 2)."},
    )
    mm_projector_type: str = field(
        default="mlp2x_gelu",
        metadata={"help": "Projector architecture type."},
    )
    mm_use_im_start_end: bool = field(
        default=False,
        metadata={"help": "Use image start/end special tokens."},
    )
    mm_use_im_patch_token: bool = field(
        default=False,
        metadata={"help": "Add image patch token to vocabulary."},
    )


@dataclass
class DataArguments:
    """Arguments for dataset configuration.

    Controls data paths and preprocessing options.

    Attributes:
        data_path: Path to JSON file containing conversation data.
        image_folder: Directory containing referenced images.
        lazy_preprocess: Whether to use lazy data loading.
        is_multimodal: Whether the dataset contains images.
        image_aspect_ratio: How to handle aspect ratios ("square" or "pad").
    """

    data_path: str = field(
        default=None,
        metadata={"help": "Path to the training data JSON file."},
    )
    image_folder: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the image directory."},
    )
    lazy_preprocess: bool = field(
        default=True,
        metadata={"help": "Whether to use lazy data loading."},
    )
    is_multimodal: bool = field(
        default=True,
        metadata={"help": "Whether the dataset includes images."},
    )
    image_aspect_ratio: str = field(
        default="square",
        metadata={"help": "Aspect ratio handling: 'square' or 'pad'."},
    )


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    """Extended training arguments for LLaVA.

    Adds LLaVA-specific training options on top of the HuggingFace
    TrainingArguments.

    Attributes:
        optim: Optimizer choice.
        model_max_length: Maximum sequence length for training.
        freeze_mm_mlp_adapter: Whether to freeze the projector during training.
        mm_projector_lr: Separate learning rate for the projector.
        group_by_modality_length: Group image and text samples for efficient batching.
        lora_enable: Whether to enable LoRA training.
        lora_r: LoRA rank.
        lora_alpha: LoRA alpha scaling factor.
        lora_dropout: LoRA dropout rate.
        bits: Quantization bits (4, 8, or 16).
    """

    optim: str = field(default="adamw_torch")
    model_max_length: int = field(
        default=2048,
        metadata={"help": "Maximum sequence length for training."},
    )
    freeze_mm_mlp_adapter: bool = field(
        default=False,
        metadata={"help": "Whether to freeze the projector."},
    )
    mm_projector_lr: Optional[float] = field(
        default=None,
        metadata={"help": "Separate learning rate for the projector."},
    )
    group_by_modality_length: bool = field(
        default=False,
        metadata={"help": "Group samples by modality for efficient batching."},
    )
    lora_enable: bool = field(default=False)
    lora_r: int = field(default=64)
    lora_alpha: int = field(default=16)
    lora_dropout: float = field(default=0.05)
    bits: int = field(default=16)
