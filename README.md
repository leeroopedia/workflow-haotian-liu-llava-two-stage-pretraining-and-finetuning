# LLaVA Two-Stage Pretraining and Finetuning

> Train a LLaVA vision-language model from scratch using the two-stage recipe: first align vision and language representations, then finetune the full model on instruction-following data.

## Overview

### What is this?

This workflow implements the complete [LLaVA](https://llava-vl.github.io/) training pipeline, which connects a pre-trained CLIP vision encoder to a large language model (such as Vicuna or LLaMA) through a learned projection layer. The result is a multimodal model that can understand images and respond to visual questions in natural language.

### Why use this?

Training a vision-language model from scratch typically requires complex integration between a vision encoder, a language model, and multimodal training data. This workflow packages the entire LLaVA training recipe into a clean, reproducible pipeline with two stages that can be run sequentially. Without this, you would need to manually coordinate frozen/unfrozen parameters, dataset formatting, DeepSpeed configurations, and checkpoint management across multiple training phases.

### When to use this?

Use this workflow when you want to:

- **Replicate LLaVA-1.5** training from a base language model and CLIP vision encoder
- **Train a custom vision-language model** using the LLaVA architecture on your own data
- **Understand the LLaVA training recipe** through well-documented, modular code

**Example use cases:**
- Building a domain-specific visual assistant (medical imaging, document understanding, etc.)
- Reproducing LLaVA-1.5 results for research benchmarking
- Creating a multimodal chatbot that can process and reason about images

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPUs (8x A100 80GB recommended for full 13B training)
- ~100GB disk space for model weights and datasets

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-haotian-liu-llava-two-stage-pretraining-and-finetuning.git
cd workflow-haotian-liu-llava-two-stage-pretraining-and-finetuning
pip install -r requirements.txt
```

### Basic Usage

```bash
# Stage 1: Pretrain the projector (aligns vision and language)
bash scripts/pretrain.sh

# Stage 2: Finetune the full model on instruction-following data
bash scripts/finetune.sh

# Validate the trained model
python scripts/validate_checkpoint.py \
    --model-path ./checkpoints/llava-v1.5-13b \
    --image-file test_image.jpg \
    --query "Describe this image in detail."
```

---

## Project Structure

```
workflow-haotian-liu-llava-two-stage-pretraining-and-finetuning/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── deepspeed/
│   │   ├── zero2.json              # DeepSpeed ZeRO-2 config (Stage 1)
│   │   └── zero3.json              # DeepSpeed ZeRO-3 config (Stage 2)
│   └── experiments/
│       ├── pretrain_v1_5_13b.yaml  # Stage 1 experiment config
│       └── finetune_v1_5_13b.yaml  # Stage 2 experiment config
├── src/
│   ├── data/
│   │   ├── conversation.py         # Conversation templates (Vicuna, LLaMA-2, etc.)
│   │   └── dataset.py              # Lazy-loading dataset and data collator
│   ├── models/
│   │   ├── vision_encoder.py       # CLIP vision tower wrapper
│   │   ├── projector.py            # Vision-language projector (MLP)
│   │   ├── llava_arch.py           # Multimodal architecture mixins
│   │   ├── llava_llama.py          # LLaVA-LLaMA model class
│   │   └── builder.py              # Unified model loading utility
│   ├── training/
│   │   ├── arguments.py            # Argument dataclasses
│   │   └── trainer.py              # Custom HuggingFace Trainer
│   └── utils/
│       └── config.py               # YAML config loader
├── scripts/
│   ├── train.py                    # Main training entry point
│   ├── pretrain.sh                 # Stage 1 launch script
│   ├── finetune.sh                 # Stage 2 launch script
│   ├── extract_mm_projector.py     # Projector weight extraction utility
│   └── validate_checkpoint.py      # Checkpoint validation and test inference
└── tests/
    └── test_components.py          # Unit tests
```

**Why this structure?** The repository follows ML training workflow conventions: `config/` separates hyperparameters from code, `src/` groups by responsibility (data, models, training), `scripts/` provides clear entry points, and `tests/` ensures component correctness. DeepSpeed configs live under `config/deepspeed/` because they vary between training stages.

---

## Configuration

The training pipeline can be configured via YAML files or command-line arguments. YAML configs are stored in `config/experiments/` and cover three sections:

### Key Parameters

| Parameter | Stage | Description | Default |
|-----------|-------|-------------|---------|
| `model_name_or_path` | Both | Base LLM (HuggingFace ID or local path) | `lmsys/vicuna-13b-v1.5` |
| `vision_tower` | Both | CLIP vision encoder | `openai/clip-vit-large-patch14-336` |
| `mm_projector_type` | Both | Projector architecture | `mlp2x_gelu` |
| `tune_mm_mlp_adapter` | Stage 1 | Only train projector (freeze LLM) | `true` |
| `pretrain_mm_mlp_adapter` | Stage 2 | Path to Stage 1 projector weights | — |
| `version` | Both | Conversation template (`plain` for Stage 1, `v1` for Stage 2) | — |
| `learning_rate` | Both | Learning rate (`1e-3` for Stage 1, `2e-5` for Stage 2) | — |
| `per_device_train_batch_size` | Both | Batch size per GPU | `32` / `16` |
| `group_by_modality_length` | Stage 2 | Group image/text samples for efficient batching | `true` |
| `mm_projector_lr` | Stage 2 | Separate learning rate for projector | `None` |
| `deepspeed` | Both | Path to DeepSpeed config | `zero2.json` / `zero3.json` |

### Using YAML configs

```bash
deepspeed --num_gpus 8 scripts/train.py \
    --config config/experiments/pretrain_v1_5_13b.yaml
```

### Using command-line overrides

```bash
deepspeed --num_gpus 8 scripts/train.py \
    --config config/experiments/pretrain_v1_5_13b.yaml \
    --learning_rate 5e-4 \
    --num_train_epochs 2
```

---

## Detailed Usage

### Step-by-Step Guide

#### Step 1: Environment Setup

Install dependencies and verify GPU availability:

```bash
pip install -r requirements.txt
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}, GPUs: {torch.cuda.device_count()}')"
```

Flash Attention 2 is recommended for memory efficiency:

```bash
pip install flash-attn --no-build-isolation
```

#### Step 2: Data Preparation

**Stage 1** requires image-caption pairs (558K BLIP captions):

```
data/llava_pretrain/
├── blip_laion_cc_sbu_558k.json
└── images/
    ├── 00001.jpg
    ├── 00002.jpg
    └── ...
```

**Stage 2** requires instruction-following data (665K mixed):

```
data/llava_instruct/
├── llava_v1_5_mix665k.json
└── images/
    ├── coco/
    ├── gqa/
    ├── ocr_vqa/
    ├── textvqa/
    └── vg/
```

Both datasets use JSON list format:

```json
[
  {
    "id": "unique_id",
    "image": "image_filename.jpg",
    "conversations": [
      {"from": "human", "value": "<image>\nDescribe this image."},
      {"from": "gpt", "value": "The image shows a cat sitting on a windowsill."}
    ]
  }
]
```

#### Step 3: Stage 1 — Feature Alignment Pretraining

Trains only the 2-layer MLP projector (~20M parameters) while keeping the LLM and CLIP vision encoder frozen:

```bash
bash scripts/pretrain.sh
```

Or with custom settings:

```bash
NUM_GPUS=4 MODEL_NAME=lmsys/vicuna-7b-v1.5 \
    OUTPUT_DIR=./checkpoints/llava-v1.5-7b-pretrain \
    bash scripts/pretrain.sh
```

**Output:** `./checkpoints/llava-v1.5-13b-pretrain/mm_projector.bin`

#### Step 4: Stage 2 — Visual Instruction Tuning

Unfreezes the LLM and trains the full model using the Stage 1 projector as initialization:

```bash
bash scripts/finetune.sh
```

**Output:** Full LLaVA model checkpoint at `./checkpoints/llava-v1.5-13b/`

#### Step 5: Checkpoint Validation

Verify the trained model loads and generates:

```bash
python scripts/validate_checkpoint.py \
    --model-path ./checkpoints/llava-v1.5-13b \
    --image-file path/to/test_image.jpg \
    --query "What is happening in this image?"
```

Extract projector weights from a full checkpoint:

```bash
python scripts/extract_mm_projector.py \
    --model-path ./checkpoints/llava-v1.5-13b \
    --output ./projector_weights/mm_projector.bin
```

### Training Stage Comparison

| Aspect | Stage 1 (Pretrain) | Stage 2 (Finetune) |
|--------|-------------------|-------------------|
| **Goal** | Align vision-language representations | Instruction following |
| **Trainable** | Projector only (~20M params) | Full LLM + projector |
| **Frozen** | LLM + CLIP vision encoder | CLIP vision encoder |
| **Data** | 558K image-caption pairs | 665K instruction-following samples |
| **Conv format** | `plain` (simple captions) | `v1` (Vicuna conversation) |
| **Learning rate** | 1e-3 | 2e-5 |
| **Batch size** | 32 per GPU | 16 per GPU |
| **DeepSpeed** | ZeRO Stage 2 | ZeRO Stage 3 |
| **Epochs** | 1 | 1 |

### Hardware Requirements

| Configuration | Stage 1 | Stage 2 |
|--------------|---------|---------|
| LLaVA-v1.5-7B | 4x A100 40GB | 8x A100 40GB |
| LLaVA-v1.5-13B | 8x A100 40GB | 8x A100 80GB |

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Organization

- **`src/data/`**: Conversation templates and dataset classes. The `LazySupervisedDataset` lazily loads and preprocesses multimodal samples.
- **`src/models/`**: Model components. The vision encoder wraps CLIP, the projector bridges modalities, and `llava_llama.py` integrates everything into a single model class.
- **`src/training/`**: Custom `LLaVATrainer` extends HuggingFace Trainer with modality-grouped sampling and projector-aware checkpointing.

---

## References

- [LLaVA: Visual Instruction Tuning](https://arxiv.org/abs/2304.08485) — Liu et al., 2023
- [Improved Baselines with Visual Instruction Tuning (LLaVA-1.5)](https://arxiv.org/abs/2310.03744) — Liu et al., 2023
- [Original LLaVA Repository](https://github.com/haotian-liu/LLaVA)
- [LLaVA Project Page](https://llava-vl.github.io/)

---

## License

This workflow implementation is provided for educational and research purposes. The original LLaVA code is released under the [Apache 2.0 License](https://github.com/haotian-liu/LLaVA/blob/main/LICENSE). Model weights may be subject to the licenses of their base models (LLaMA, Vicuna, CLIP).
