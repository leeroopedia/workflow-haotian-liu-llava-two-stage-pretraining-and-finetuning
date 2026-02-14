#!/bin/bash
# Stage 1: Feature Alignment Pretraining
# Trains only the MLP projector to align CLIP visual features with the LLM.
#
# Requirements:
#   - 8x GPUs (A100 80GB recommended)
#   - LLaVA-Pretrain 558K dataset (BLIP captions from LAION/CC/SBU)
#   - Base LLM (e.g., Vicuna-13B-v1.5)
#
# Usage:
#   bash scripts/pretrain.sh

set -e

NUM_GPUS=${NUM_GPUS:-8}
MODEL_NAME=${MODEL_NAME:-"lmsys/vicuna-13b-v1.5"}
VISION_TOWER=${VISION_TOWER:-"openai/clip-vit-large-patch14-336"}
DATA_PATH=${DATA_PATH:-"./data/llava_pretrain/blip_laion_cc_sbu_558k.json"}
IMAGE_FOLDER=${IMAGE_FOLDER:-"./data/llava_pretrain/images"}
OUTPUT_DIR=${OUTPUT_DIR:-"./checkpoints/llava-v1.5-13b-pretrain"}

echo "=== LLaVA Stage 1: Feature Alignment Pretraining ==="
echo "GPUs: ${NUM_GPUS}"
echo "Base model: ${MODEL_NAME}"
echo "Vision tower: ${VISION_TOWER}"
echo "Data: ${DATA_PATH}"
echo "Output: ${OUTPUT_DIR}"
echo "=================================================="

deepspeed --num_gpus ${NUM_GPUS} scripts/train.py \
    --model_name_or_path ${MODEL_NAME} \
    --version plain \
    --data_path ${DATA_PATH} \
    --image_folder ${IMAGE_FOLDER} \
    --vision_tower ${VISION_TOWER} \
    --mm_projector_type mlp2x_gelu \
    --tune_mm_mlp_adapter True \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --bf16 True \
    --output_dir ${OUTPUT_DIR} \
    --num_train_epochs 1 \
    --per_device_train_batch_size 32 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 1 \
    --learning_rate 1e-3 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --save_steps 24000 \
    --save_total_limit 1 \
    --deepspeed config/deepspeed/zero2.json

echo "Stage 1 pretraining complete. Projector saved to: ${OUTPUT_DIR}/mm_projector.bin"
