#!/bin/bash
set -euo pipefail

WORKSPACE="$(pwd)"
export PYTHONPATH=${WORKSPACE}/src:${WORKSPACE}/mindspeed_bridge:$PYTHONPATH
export HF_PATH="your hf path"
export HCCL_CONNECT_TIMEOUT=3600
export HCCL_EXEC_TIMEOUT=3600


NPUS_PER_NODE=16
MASTER_ADDR=localhost
MASTER_PORT=6305
NNODES=4
NODE_RANK=0
WORLD_SIZE=$(($NPUS_PER_NODE*$NNODES))

DISTRIBUTED_ARGS="
    --nproc_per_node $NPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

mkdir -p ./logs

TP=2
PP=8
EP=4
CP=4
CP_TYPE="kvallgather_cp_algo"
NUM_LAYERS=48

RECIPE="qwen35_vl_122b_a3b_sft_config"
SEQ_LENGTH=1024
TRAIN_ITERS=2000
GLOBAL_BATCH_SIZE=16
MICRO_BATCH_SIZE=2
LOG_INTERVAL=1
TRAIN_JSON="your train.jsonl"
TRAIN_IMAGES="your images"


CLI_OVERRIDES="\
    model.seq_length=$SEQ_LENGTH \
    train.train_iters=$TRAIN_ITERS \
    train.global_batch_size=$GLOBAL_BATCH_SIZE \
    train.micro_batch_size=$MICRO_BATCH_SIZE \
    checkpoint.save=${WORKSPACE}/results/${RECIPE}_sft \
    dataset.train_data_path=${TRAIN_JSON} \
    dataset.image_folder=${TRAIN_IMAGES} \
    logger.log_interval=$LOG_INTERVAL \
    model.tensor_model_parallel_size=${TP} \
    model.pipeline_model_parallel_size=${PP} \
    model.expert_model_parallel_size=${EP} \
    model.context_parallel_size=${CP} \
    model.context_parallel_algo=${CP_TYPE} \
    dataset.pack_sequences_in_batch=True \
    model.use_ascend_gdn=True \
    model.num_layers=${NUM_LAYERS}"


torchrun $DISTRIBUTED_ARGS scripts/training/run_recipe.py \
    --recipe $RECIPE \
    --step_func qwen3_vl_step \
    $CLI_OVERRIDES | tee ./logs/qwen35_vl_122b_sft.log
