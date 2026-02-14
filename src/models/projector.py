"""
Vision-language projector builder for LLaVA.

The projector bridges CLIP visual features and the language model's embedding
space. The default architecture is a two-layer MLP with GELU activation
(mlp2x_gelu), which maps from the CLIP hidden dimension to the LLM hidden
dimension.
"""

import logging
import re
from typing import Optional

import torch.nn as nn

logger = logging.getLogger(__name__)


class IdentityMap(nn.Module):
    """Identity mapping projector (no-op)."""

    def forward(self, x, *args, **kwargs):
        return x

    @property
    def config(self):
        return {"mm_projector_type": "identity"}


def build_vision_projector(
    mm_hidden_size: int,
    hidden_size: int,
    projector_type: str = "mlp2x_gelu",
) -> nn.Module:
    """Build a vision-to-language projector module.

    Constructs the projection layer(s) that map CLIP visual features into
    the language model's embedding space.

    Supported types:
        - "linear": Single linear layer.
        - "mlpNx_gelu": N-layer MLP with GELU activations.
          e.g., "mlp2x_gelu" creates: Linear -> GELU -> Linear.
        - "identity": No transformation (pass-through).

    Args:
        mm_hidden_size: Input dimension (CLIP hidden size, e.g., 1024).
        hidden_size: Output dimension (LLM hidden size, e.g., 5120).
        projector_type: Architecture type string.

    Returns:
        nn.Module implementing the projection.

    Raises:
        ValueError: If projector_type is not recognized.

    Example:
        >>> projector = build_vision_projector(1024, 5120, "mlp2x_gelu")
        >>> # Creates: Linear(1024, 5120) -> GELU -> Linear(5120, 5120)
    """
    if projector_type == "linear":
        logger.info(f"Building linear projector: {mm_hidden_size} -> {hidden_size}")
        return nn.Linear(mm_hidden_size, hidden_size)

    mlp_match = re.match(r"^mlp(\d+)x_gelu$", projector_type)
    if mlp_match:
        mlp_depth = int(mlp_match.group(1))
        logger.info(
            f"Building {mlp_depth}-layer MLP projector: "
            f"{mm_hidden_size} -> {hidden_size}"
        )
        modules = [nn.Linear(mm_hidden_size, hidden_size)]
        for _ in range(1, mlp_depth):
            modules.append(nn.GELU())
            modules.append(nn.Linear(hidden_size, hidden_size))
        return nn.Sequential(*modules)

    if projector_type == "identity":
        logger.info("Using identity projector (no transformation)")
        return IdentityMap()

    raise ValueError(f"Unknown projector type: {projector_type}")
