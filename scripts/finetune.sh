#!/bin/bash
# Stage 2: Visual Instruction Tuning
# Trains the full model (LLM + projector) on instruction-following data,
# loading pretrained projector weights from Stage 1.
#
# Requirements:
#   - 8x GPUs (A100 80GB recommended)
#   - LLaVA-Instruct 665K dataset
#   - Pretrained projector from Stage 1
#   - Base LLM (e.g., Vicuna-13B-v1.5)
#
# Usage:
#   bash scripts/finetune.sh

set -e

NUM_GPUS=${NUM_GPUS:-8}
MODEL_NAME=${MODEL_NAME:-"lmsys/vicuna-13b-v1.5"}
VISION_TOWER=${VISION_TOWER:-"openai/clip-vit-large-patch14-336"}
DATA_PATH=${DATA_PATH:-"./data/llava_instruct/llava_v1_5_mix665k.json"}
IMAGE_FOLDER=${IMAGE_FOLDER:-"./data/llava_instruct/images"}
PRETRAIN_PROJECTOR=${PRETRAIN_PROJECTOR:-"./checkpoints/llava-v1.5-13b-pretrain/mm_projector.bin"}
OUTPUT_DIR=${OUTPUT_DIR:-"./checkpoints/llava-v1.5-13b"}

echo "=== LLaVA Stage 2: Visual Instruction Tuning ==="
echo "GPUs: ${NUM_GPUS}"
echo "Base model: ${MODEL_NAME}"
echo "Vision tower: ${VISION_TOWER}"
echo "Data: ${DATA_PATH}"
echo "Pretrained projector: ${PRETRAIN_PROJECTOR}"
echo "Output: ${OUTPUT_DIR}"
echo "=================================================="

# Verify Stage 1 projector exists
if [ ! -f "${PRETRAIN_PROJECTOR}" ]; then
    echo "ERROR: Pretrained projector not found at ${PRETRAIN_PROJECTOR}"
    echo "Run Stage 1 (scripts/pretrain.sh) first."
    exit 1
fi

deepspeed --num_gpus ${NUM_GPUS} scripts/train.py \
    --model_name_or_path ${MODEL_NAME} \
    --version v1 \
    --data_path ${DATA_PATH} \
    --image_folder ${IMAGE_FOLDER} \
    --vision_tower ${VISION_TOWER} \
    --mm_projector_type mlp2x_gelu \
    --pretrain_mm_mlp_adapter ${PRETRAIN_PROJECTOR} \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio pad \
    --group_by_modality_length True \
    --bf16 True \
    --output_dir ${OUTPUT_DIR} \
    --num_train_epochs 1 \
    --per_device_train_batch_size 16 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 1 \
    --learning_rate 2e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --save_steps 50000 \
    --save_total_limit 1 \
    --deepspeed config/deepspeed/zero3.json

echo "Stage 2 finetuning complete. Full model saved to: ${OUTPUT_DIR}"
