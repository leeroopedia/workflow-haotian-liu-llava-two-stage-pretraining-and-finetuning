#!/usr/bin/env python3
"""
Extract the multimodal projector weights from a LLaVA checkpoint.

After Stage 1 pretraining (or any training run), this script extracts
just the mm_projector weights from a full checkpoint. This is useful for:
    - Creating a lightweight projector file to initialize Stage 2
    - Sharing projector weights without the full model

Usage:
    python scripts/extract_mm_projector.py \
        --model-path ./checkpoints/llava-v1.5-13b-pretrain \
        --output ./checkpoints/llava-v1.5-13b-pretrain/mm_projector.bin
"""

import argparse
import json
import logging
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def extract_projector(model_path: str, output_path: str) -> None:
    """Extract mm_projector weights from a model checkpoint.

    Handles both single-file and sharded (split) checkpoints. Searches for
    all state dict keys containing 'mm_projector' and saves them to a
    separate .bin file.

    Args:
        model_path: Path to the model checkpoint directory.
        output_path: Path for the output .bin file with projector weights.
    """
    model_path = Path(model_path)

    # Check for sharded checkpoint index
    index_path = model_path / "pytorch_model.bin.index.json"
    single_path = model_path / "pytorch_model.bin"

    if index_path.exists():
        logger.info("Found sharded checkpoint, loading index")
        with open(index_path, "r") as f:
            index = json.load(f)

        # Find which shard files contain projector weights
        weight_map = index.get("weight_map", {})
        projector_shards = set()
        for key, shard_file in weight_map.items():
            if "mm_projector" in key:
                projector_shards.add(shard_file)

        if not projector_shards:
            logger.error("No mm_projector weights found in the checkpoint index")
            sys.exit(1)

        logger.info(f"Projector weights found in shards: {projector_shards}")

        # Load only the relevant shards
        projector_state = {}
        for shard_file in projector_shards:
            shard_path = model_path / shard_file
            logger.info(f"Loading shard: {shard_file}")
            state_dict = torch.load(shard_path, map_location="cpu")
            for key, value in state_dict.items():
                if "mm_projector" in key:
                    projector_state[key] = value

    elif single_path.exists():
        logger.info("Loading single checkpoint file")
        state_dict = torch.load(single_path, map_location="cpu")
        projector_state = {
            k: v for k, v in state_dict.items() if "mm_projector" in k
        }
    else:
        # Try safetensors format
        safetensors_files = list(model_path.glob("*.safetensors"))
        if safetensors_files:
            try:
                from safetensors.torch import load_file
            except ImportError:
                logger.error("safetensors package required. Install with: pip install safetensors")
                sys.exit(1)

            projector_state = {}
            for sf in safetensors_files:
                logger.info(f"Loading safetensors file: {sf.name}")
                state_dict = load_file(str(sf))
                for key, value in state_dict.items():
                    if "mm_projector" in key:
                        projector_state[key] = value
        else:
            logger.error(
                f"No checkpoint files found in {model_path}. "
                "Expected pytorch_model.bin, pytorch_model.bin.index.json, "
                "or *.safetensors files."
            )
            sys.exit(1)

    if not projector_state:
        logger.error("No mm_projector weights found in the checkpoint")
        sys.exit(1)

    # Log extracted weights
    logger.info(f"Extracted {len(projector_state)} projector weight tensors:")
    total_params = 0
    for key, value in sorted(projector_state.items()):
        num_params = value.numel()
        total_params += num_params
        logger.info(f"  {key}: {list(value.shape)} ({num_params:,} params)")
    logger.info(f"Total projector parameters: {total_params:,}")

    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(projector_state, str(output_path))
    logger.info(f"Projector weights saved to: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract mm_projector weights from a LLaVA checkpoint.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to the model checkpoint directory.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for the projector .bin file. "
        "Defaults to {model_path}/mm_projector.bin.",
    )
    args = parser.parse_args()

    output = args.output or os.path.join(args.model_path, "mm_projector.bin")
    extract_projector(args.model_path, output)


if __name__ == "__main__":
    main()
