#!/usr/bin/env python3
"""
Main training entry point for LLaVA two-stage training.

Handles both Stage 1 (feature alignment pretraining) and Stage 2 (visual
instruction tuning) depending on the configuration provided.

Usage:
    # Stage 1: Pretrain projector
    deepspeed --num_gpus 8 scripts/train.py \
        --config config/experiments/pretrain_v1_5_13b.yaml

    # Stage 2: Finetune full model
    deepspeed --num_gpus 8 scripts/train.py \
        --config config/experiments/finetune_v1_5_13b.yaml

    # Or with direct arguments (overrides config):
    deepspeed --num_gpus 8 scripts/train.py \
        --model_name_or_path lmsys/vicuna-13b-v1.5 \
        --vision_tower openai/clip-vit-large-patch14-336 \
        --data_path ./data/llava_pretrain/blip_laion_cc_sbu_558k.json \
        --image_folder ./data/llava_pretrain/images \
        --tune_mm_mlp_adapter True \
        --output_dir ./checkpoints/llava-v1.5-13b-pretrain \
        --bf16 True \
        --num_train_epochs 1 \
        --per_device_train_batch_size 32 \
        --learning_rate 1e-3 \
        --deepspeed config/deepspeed/zero2.json
"""

import logging
import os
import sys
from pathlib import Path

# Add project root to path
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import torch
import transformers
from transformers import AutoTokenizer, HfArgumentParser

from src.data.conversation import (
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IMAGE_PATCH_TOKEN,
    conv_templates,
)
from src.data.dataset import DataCollatorForSupervisedDataset, LazySupervisedDataset
from src.models.llava_llama import LlavaLlamaForCausalLM
from src.training.arguments import DataArguments, ModelArguments, TrainingArguments
from src.training.trainer import LLaVATrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def train() -> None:
    """Run the LLaVA training pipeline.

    Parses arguments, sets up the model with vision modules, creates the
    dataset and trainer, then runs training. Supports both Stage 1
    (projector-only) and Stage 2 (full model) training.
    """
    # Parse arguments
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))

    # Support --config flag for YAML configs
    if "--config" in sys.argv:
        config_idx = sys.argv.index("--config")
        config_path = sys.argv[config_idx + 1]
        # Remove config args from sys.argv so HfArgumentParser doesn't see them
        remaining_args = sys.argv[:config_idx] + sys.argv[config_idx + 2 :]

        from src.utils.config import load_config

        config = load_config(config_path)

        # Build flat arg list from config
        config_args = []
        for section in ["model", "data", "training"]:
            for key, value in config.get(section, {}).items():
                config_args.append(f"--{key}")
                config_args.append(str(value))

        # Remaining CLI args override config
        sys.argv = remaining_args + config_args
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # Determine training stage
    is_stage1 = model_args.tune_mm_mlp_adapter
    stage_name = "Stage 1 (Feature Alignment)" if is_stage1 else "Stage 2 (Instruction Tuning)"
    logger.info(f"Starting {stage_name} training")

    # Load base language model
    logger.info(f"Loading base model: {model_args.model_name_or_path}")
    compute_dtype = torch.float16
    if training_args.bf16:
        compute_dtype = torch.bfloat16
    elif training_args.fp16:
        compute_dtype = torch.float16

    model_kwargs = {
        "torch_dtype": compute_dtype,
    }

    if model_args.vision_tower is not None:
        model = LlavaLlamaForCausalLM.from_pretrained(
            model_args.model_name_or_path, **model_kwargs
        )
    else:
        from transformers import LlamaForCausalLM
        model = LlamaForCausalLM.from_pretrained(
            model_args.model_name_or_path, **model_kwargs
        )

    model.config.use_cache = False

    # Freeze backbone if requested
    if model_args.freeze_backbone:
        model.model.requires_grad_(False)
        logger.info("LLM backbone frozen")

    # Load tokenizer
    logger.info("Loading tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.unk_token

    # Initialize vision modules
    if model_args.vision_tower is not None:
        result = model.get_model().init_vision_modules(
            vision_tower_name=model_args.vision_tower,
            mm_projector_type=model_args.mm_projector_type,
            mm_vision_select_layer=model_args.mm_vision_select_layer,
            mm_vision_select_feature=model_args.mm_vision_select_feature,
            pretrain_mm_mlp_adapter=model_args.pretrain_mm_mlp_adapter,
        )
        image_processor = result["image_processor"]

        # Move vision tower to correct dtype
        vision_tower = model.get_model().get_vision_tower()
        if vision_tower is not None:
            vision_tower.to(dtype=compute_dtype)

        # Stage 1: Freeze everything except projector
        if model_args.tune_mm_mlp_adapter:
            model.requires_grad_(False)
            for p in model.get_model().mm_projector.parameters():
                p.requires_grad = True
            logger.info(
                "Stage 1 mode: Only projector parameters are trainable "
                f"({sum(p.numel() for p in model.get_model().mm_projector.parameters()):,} params)"
            )

        # Freeze projector if explicitly requested
        if training_args.freeze_mm_mlp_adapter:
            for p in model.get_model().mm_projector.parameters():
                p.requires_grad = False
            logger.info("Projector frozen")

        # Store config for saving
        model.config.mm_use_im_start_end = model_args.mm_use_im_start_end
        model.config.mm_use_im_patch_token = model_args.mm_use_im_patch_token
        model.config.image_aspect_ratio = data_args.image_aspect_ratio
        model.config.tokenizer_padding_side = tokenizer.padding_side
        model.config.tokenizer_model_max_length = training_args.model_max_length
    else:
        image_processor = None

    # Enable gradient checkpointing
    if training_args.gradient_checkpointing:
        model.enable_input_require_grads()

    # Log trainable parameter count
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(
        f"Trainable parameters: {trainable_params:,} / {total_params:,} "
        f"({100 * trainable_params / total_params:.2f}%)"
    )

    # Create dataset
    logger.info("Creating training dataset")
    train_dataset = LazySupervisedDataset(
        data_path=data_args.data_path,
        tokenizer=tokenizer,
        image_folder=data_args.image_folder or "",
        image_processor=image_processor,
        conv_version=model_args.version,
        model_max_length=training_args.model_max_length,
        image_aspect_ratio=data_args.image_aspect_ratio,
        mm_use_im_start_end=model_args.mm_use_im_start_end,
    )
    logger.info(f"Dataset size: {len(train_dataset)} samples")

    # Create data collator
    data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)

    # Propagate custom args for the trainer
    training_args.tune_mm_mlp_adapter = model_args.tune_mm_mlp_adapter

    # Create trainer
    trainer = LLaVATrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    # Train
    logger.info("Starting training")
    if list(Path(training_args.output_dir).glob("checkpoint-*")):
        logger.info("Resuming from checkpoint")
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    # Save final model
    logger.info(f"Saving model to {training_args.output_dir}")
    trainer.save_state()
    trainer.save_model(training_args.output_dir)

    if is_stage1:
        # Also save projector separately for convenience
        projector_state = {}
        for name, param in model.named_parameters():
            if "mm_projector" in name:
                projector_state[name] = param.cpu().detach()
        projector_path = os.path.join(training_args.output_dir, "mm_projector.bin")
        torch.save(projector_state, projector_path)
        logger.info(f"Projector weights saved to {projector_path}")

    logger.info(f"{stage_name} training completed successfully!")


if __name__ == "__main__":
    train()
