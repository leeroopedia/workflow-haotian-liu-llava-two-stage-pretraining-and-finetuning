#!/usr/bin/env python3
"""
Validate a trained LLaVA checkpoint by loading it and running a test inference.

Confirms that the model loads correctly and can generate coherent responses
to a multimodal (image + text) query.

Usage:
    python scripts/validate_checkpoint.py \
        --model-path ./checkpoints/llava-v1.5-13b \
        --image-file ./test_image.jpg \
        --query "Describe this image in detail."

    # For LoRA checkpoints:
    python scripts/validate_checkpoint.py \
        --model-path ./checkpoints/llava-v1.5-13b-lora \
        --model-base lmsys/vicuna-13b-v1.5 \
        --image-file ./test_image.jpg \
        --query "What do you see?"
"""

import argparse
import logging
import sys
from pathlib import Path

import torch
from PIL import Image

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.data.conversation import (
    DEFAULT_IMAGE_TOKEN,
    IMAGE_TOKEN_INDEX,
    conv_templates,
)
from src.models.builder import load_pretrained_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def validate(
    model_path: str,
    model_base: str = None,
    image_file: str = None,
    query: str = "Describe this image.",
    conv_mode: str = "llava_v1",
    temperature: float = 0.2,
    max_new_tokens: int = 512,
) -> str:
    """Load a LLaVA model and run a test inference.

    Args:
        model_path: Path to the model checkpoint.
        model_base: Base model path (for LoRA checkpoints).
        image_file: Path to a test image (optional).
        query: Text query to send to the model.
        conv_mode: Conversation template to use.
        temperature: Sampling temperature.
        max_new_tokens: Maximum number of tokens to generate.

    Returns:
        Generated response text.
    """
    # Load model
    logger.info("Loading model for validation...")
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=model_path,
        model_base=model_base,
    )
    logger.info("Model loaded successfully")

    # Prepare image if provided
    images = None
    if image_file:
        logger.info(f"Loading image: {image_file}")
        image = Image.open(image_file).convert("RGB")
        image_tensor = image_processor.preprocess(image, return_tensors="pt")[
            "pixel_values"
        ][0]
        images = image_tensor.unsqueeze(0).to(model.device, dtype=model.dtype)

        # Add image token to query
        if DEFAULT_IMAGE_TOKEN not in query:
            query = DEFAULT_IMAGE_TOKEN + "\n" + query

    # Build conversation prompt
    conv = conv_templates[conv_mode].copy()
    conv.append_message(conv.roles[0], query)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()

    # Tokenize
    from src.data.dataset import _tokenizer_image_token

    if images is not None:
        input_ids = _tokenizer_image_token(prompt, tokenizer).unsqueeze(0)
    else:
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids

    input_ids = input_ids.to(model.device)

    # Generate
    logger.info("Running inference...")
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids=input_ids,
            images=images,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            max_new_tokens=max_new_tokens,
            use_cache=True,
        )

    # Decode
    response = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]
    # Strip the prompt from the response
    response = response.strip()

    logger.info(f"Query: {query}")
    logger.info(f"Response: {response}")

    return response


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate a trained LLaVA checkpoint.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to the model checkpoint.",
    )
    parser.add_argument(
        "--model-base",
        type=str,
        default=None,
        help="Base model path (for LoRA checkpoints).",
    )
    parser.add_argument(
        "--image-file",
        type=str,
        default=None,
        help="Path to a test image.",
    )
    parser.add_argument(
        "--query",
        type=str,
        default="Describe this image in detail.",
        help="Text query for the model.",
    )
    parser.add_argument(
        "--conv-mode",
        type=str,
        default="llava_v1",
        help="Conversation template mode.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="Maximum new tokens to generate.",
    )

    args = parser.parse_args()
    validate(
        model_path=args.model_path,
        model_base=args.model_base,
        image_file=args.image_file,
        query=args.query,
        conv_mode=args.conv_mode,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
    )


if __name__ == "__main__":
    main()
