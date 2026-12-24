#!/usr/bin/env bash
set -euo pipefail

GPU_NUM_PER_NODE=${GPU_NUM_PER_NODE:-4}
BASE_MODEL_PATH=${BASE_MODEL_PATH:-leloy/Anole-7b-v0.1-hf}
DATA_DIR=${DATA_DIR:-../data}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/}
NOTE=${NOTE:-lcvn_uni}
MAX_SOURCE_LENGTH=${MAX_SOURCE_LENGTH:-3100}

torchrun --nproc_per_node="${GPU_NUM_PER_NODE}" train.py \
    --model anole \
    --base_model_path "${BASE_MODEL_PATH}" \
    --data lcvn \
    --data_dir "${DATA_DIR}" \
    --val_split val_seen \
    --decoder_type anole \
    --image_seq_length 784 \
    --max_source_length "${MAX_SOURCE_LENGTH}" \
    --input_format anole \
    --output "${OUTPUT_DIR}" \
    --note "${NOTE}" \
    --report_to none \
    --do_train \
    --bfloat16 "$@"
