"""
Custom HuggingFace Trainer for LLaVA training.

Extends the base Trainer with:
    - Modality-length-grouped sampling for efficient batching
    - Separate optimizer parameter groups for the projector
    - Projector-only checkpoint saving for Stage 1
"""

import logging
import os
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import Sampler
from transformers import Trainer
from transformers.trainer import get_parameter_names, ALL_LAYERNORM_LAYERS

logger = logging.getLogger(__name__)


class LengthGroupedSampler(Sampler):
    """Sampler that groups samples by sequence length for efficient batching.

    Groups similar-length samples together to minimize padding waste. When
    group_by_modality is True, additionally separates image and text-only
    samples into distinct groups.

    Args:
        batch_size: Number of samples per batch.
        lengths: List of sample lengths (positive = image, negative = text-only).
        world_size: Number of distributed processes.
        group_by_modality: Whether to separate image and text samples.
        generator: Random number generator for shuffling.
    """

    def __init__(
        self,
        batch_size: int,
        lengths: List[int],
        world_size: int = 1,
        group_by_modality: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> None:
        self.batch_size = batch_size
        self.world_size = world_size
        self.lengths = lengths
        self.group_by_modality = group_by_modality
        self.generator = generator

    def __len__(self) -> int:
        return len(self.lengths)

    def __iter__(self):
        if self.group_by_modality:
            # Separate image and text samples
            image_indices = [i for i, l in enumerate(self.lengths) if l > 0]
            text_indices = [i for i, l in enumerate(self.lengths) if l <= 0]

            # Shuffle within each group
            image_indices = self._shuffle(image_indices)
            text_indices = self._shuffle(text_indices)

            # Interleave groups in mega-batches
            megabatch_size = self.batch_size * self.world_size
            image_batches = [
                image_indices[i : i + megabatch_size]
                for i in range(0, len(image_indices), megabatch_size)
            ]
            text_batches = [
                text_indices[i : i + megabatch_size]
                for i in range(0, len(text_indices), megabatch_size)
            ]

            # Interleave
            all_batches = []
            i, j = 0, 0
            while i < len(image_batches) or j < len(text_batches):
                if i < len(image_batches):
                    all_batches.append(image_batches[i])
                    i += 1
                if j < len(text_batches):
                    all_batches.append(text_batches[j])
                    j += 1

            indices = [idx for batch in all_batches for idx in batch]
        else:
            indices = self._shuffle(list(range(len(self.lengths))))

        return iter(indices)

    def _shuffle(self, indices: List[int]) -> List[int]:
        """Shuffle indices using the generator."""
        perm = torch.randperm(len(indices), generator=self.generator).tolist()
        return [indices[p] for p in perm]


class LLaVATrainer(Trainer):
    """Custom Trainer for LLaVA two-stage training.

    Key customizations:
        - Modality-aware sampling to group image/text samples separately
        - Separate learning rate for the projector via parameter groups
        - Stage 1 checkpoint saving (projector weights only)
    """

    def _get_train_sampler(self) -> Optional[Sampler]:
        """Create a training sampler with optional modality grouping.

        If group_by_modality_length is enabled, returns a LengthGroupedSampler
        that separates image and text samples for efficient batching.

        Returns:
            Sampler instance, or None to use default.
        """
        if not self.args.group_by_modality_length:
            return super()._get_train_sampler()

        if not hasattr(self.train_dataset, "modality_lengths"):
            return super()._get_train_sampler()

        lengths = self.train_dataset.modality_lengths
        return LengthGroupedSampler(
            batch_size=self.args.per_device_train_batch_size,
            lengths=lengths,
            world_size=self.args.world_size,
            group_by_modality=True,
        )

    def create_optimizer(self) -> torch.optim.Optimizer:
        """Create optimizer with optional separate projector learning rate.

        If mm_projector_lr is set, creates two parameter groups:
            1. Projector parameters with mm_projector_lr
            2. All other parameters with the base learning rate

        Returns:
            Configured optimizer.
        """
        if self.optimizer is not None:
            return self.optimizer

        mm_projector_lr = getattr(self.args, "mm_projector_lr", None)

        if mm_projector_lr is None:
            return super().create_optimizer()

        logger.info(
            f"Using separate projector LR: {mm_projector_lr} "
            f"(base LR: {self.args.learning_rate})"
        )

        # Separate parameters into projector and non-projector groups
        decay_parameters = get_parameter_names(self.model, ALL_LAYERNORM_LAYERS)
        decay_parameters = [name for name in decay_parameters if "bias" not in name]

        projector_params_decay = []
        projector_params_no_decay = []
        other_params_decay = []
        other_params_no_decay = []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue

            is_projector = "mm_projector" in name
            is_decay = name in decay_parameters

            if is_projector and is_decay:
                projector_params_decay.append(param)
            elif is_projector and not is_decay:
                projector_params_no_decay.append(param)
            elif not is_projector and is_decay:
                other_params_decay.append(param)
            else:
                other_params_no_decay.append(param)

        optimizer_grouped_parameters = [
            {
                "params": other_params_decay,
                "weight_decay": self.args.weight_decay,
                "lr": self.args.learning_rate,
            },
            {
                "params": other_params_no_decay,
                "weight_decay": 0.0,
                "lr": self.args.learning_rate,
            },
            {
                "params": projector_params_decay,
                "weight_decay": self.args.weight_decay,
                "lr": mm_projector_lr,
            },
            {
                "params": projector_params_no_decay,
                "weight_decay": 0.0,
                "lr": mm_projector_lr,
            },
        ]

        # Remove empty groups
        optimizer_grouped_parameters = [
            g for g in optimizer_grouped_parameters if len(g["params"]) > 0
        ]

        optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(
            self.args
        )
        self.optimizer = optimizer_cls(
            optimizer_grouped_parameters, **optimizer_kwargs
        )
        return self.optimizer

    def _save_checkpoint(self, model: Any, trial: Any, metrics: Optional[Dict] = None) -> None:
        """Save checkpoint, with special handling for Stage 1.

        In Stage 1 (tune_mm_mlp_adapter=True), only saves the projector
        weights as mm_projector.bin instead of the full model.

        Args:
            model: The model to save.
            trial: Optuna trial (if applicable).
            metrics: Training metrics.
        """
        tune_mm_mlp_adapter = getattr(self.args, "tune_mm_mlp_adapter", False)

        if tune_mm_mlp_adapter:
            # Stage 1: Save only projector weights
            output_dir = os.path.join(
                self.args.output_dir,
                f"checkpoint-{self.state.global_step}",
            )
            os.makedirs(output_dir, exist_ok=True)

            # Extract projector weights
            projector_state = {}
            for name, param in self.model.named_parameters():
                if "mm_projector" in name:
                    projector_state[name] = param.cpu().detach()

            projector_path = os.path.join(output_dir, "mm_projector.bin")
            torch.save(projector_state, projector_path)
            logger.info(f"Saved projector weights to {projector_path}")
        else:
            # Stage 2: Save full model
            super()._save_checkpoint(model, trial, metrics=metrics)

    def _save(self, output_dir: Optional[str] = None, state_dict: Optional[Dict] = None) -> None:
        """Save the final model after training completes.

        In Stage 1, saves only the projector weights. In Stage 2, saves
        the complete model.

        Args:
            output_dir: Directory to save to.
            state_dict: Optional state dict to save.
        """
        tune_mm_mlp_adapter = getattr(self.args, "tune_mm_mlp_adapter", False)

        if tune_mm_mlp_adapter:
            output_dir = output_dir or self.args.output_dir
            os.makedirs(output_dir, exist_ok=True)

            projector_state = {}
            for name, param in self.model.named_parameters():
                if "mm_projector" in name:
                    projector_state[name] = param.cpu().detach()

            projector_path = os.path.join(output_dir, "mm_projector.bin")
            torch.save(projector_state, projector_path)
            logger.info(f"Saved final projector weights to {projector_path}")
        else:
            super()._save(output_dir, state_dict)
