#!/bin/bash

pkill -9 sglang
sleep 3
ray stop --force
pkill -9 ray
pkill -9 python
sleep 3
pkill -9 ray
pkill -9 python
pkill -9 redis

set -ex

MASTER_ADDR=127.0.0.1
MASTER_PORT=$2
NNODES=1
CLUSTER_SIZE=$NNODES
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=0
USE_FUSED_KERNELS=True

LOCAL_ADDR=${MASTER_ADDR:-"127.0.0.1"}


MODEL_NAME="qwen3-next"
TOTAL_PARAMS="2B"
ACTIVE_PARAMS="0.5B"  # Inferred from A0.5B in file paths
LEARNING_RATE="4e-3"      # From OPTIMIZER_ARGS
GLOBAL_BATCH_SIZE="2048"   # From SFT_ARGS

WANDB_RUN_NAME="${MODEL_NAME}-${TOTAL_PARAMS}-A${ACTIVE_PARAMS}-lr${LEARNING_RATE}-bsz${GLOBAL_BATCH_SIZE}-kimi-ZCE"

# Force wandb to run offline (no network calls).
export WANDB_MODE=offline

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
if [ "$NVLINK_COUNT" -gt 0 ]; then
    HAS_NVLINK=1
else
    HAS_NVLINK=0
fi
echo "HAS_NVLINK: $HAS_NVLINK (detected $NVLINK_COUNT NVLink references)"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
source "${SCRIPT_DIR}/models/qwen3-kimi-2B-A0.5B-ZCE.sh"

CKPT_ARGS=(
   --hf-checkpoint /mnt/shared-storage-user/p1-shared/shengli/llms/pretrain/96255_ZCE/
   --ref-load /mnt/shared-storage-user/p1-shared/shengli/llms/pretrain/96255_ZCE_torch_dist/
   --load /mnt/shared-storage-user/p1-shared/shengli/runs/pretrain_decay/${WANDB_RUN_NAME}/
   --save /mnt/shared-storage-user/p1-shared/shengli/runs/pretrain_decay/${WANDB_RUN_NAME}/
   --save-interval 2048
)

EVAL_ARGS=(
   --eval-interval 512
   
   --eval-prompt-data c4 /mnt/shared-storage-user/p1-shared/fanyuchen/pretrain/pretrain/eval_data/c4.jsonl pes2o /mnt/shared-storage-user/p1-shared/fanyuchen/pretrain/pretrain/eval_data/pes2o.jsonl pile /mnt/shared-storage-user/p1-shared/fanyuchen/pretrain/pretrain/eval_data/pile.jsonl s2orc /mnt/shared-storage-user/p1-shared/fanyuchen/pretrain/pretrain/eval_data/s2orc.jsonl gsm8k /mnt/shared-storage-user/p1-shared/fanyuchen/pretrain/pretrain/eval_data/gsm8k.jsonl code /mnt/shared-storage-user/p1-shared/fanyuchen/pretrain/pretrain/eval_data/code.jsonl mmlu /mnt/shared-storage-user/p1-shared/fanyuchen/pretrain/pretrain/eval_data/mmlu-pro.jsonl super-gpqa /mnt/shared-storage-user/p1-shared/fanyuchen/pretrain/pretrain/eval_data/super-gpqa.jsonl bbh /mnt/shared-storage-user/p1-shared/fanyuchen/pretrain/pretrain/eval_data/bbh.jsonl
)

SFT_ARGS=(
   --data-source-path slime.ray.rollout_data_source.RolloutDataSourceMultiFileWithBuffer
   --rollout-function-path slime.rollout.sft_rollout.generate_rollout
   --prompt-data /mnt/shared-storage-user/p1-shared/fanyuchen/pretrain/decay-data/
   --input-key text
   --rollout-shuffle
   --rollout-num-gpus 8
   --num-rollout 100000
   --rollout-batch-size 1024
   --global-batch-size 1024
   --eval-batch-size 512
   --loss-type sft_loss
   --calculate-per-token-loss
   --disable-compute-advantages-and-returns
   --debug-train-only
   --use-moe-router-tracker
   --moe-router-tracker-interval 128
   # --log-file-path logs/train_$(date +%Y%m%d_%H%M%S)
   # --save-debug-train-data ./debug_data/{rollout_id}.pt
)

PERF_ARGS=(
   --tensor-model-parallel-size 1
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1

   # --recompute-granularity full
   # --recompute-method uniform
   # --recompute-num-layers 1
   --balance-data
   --use-dynamic-batch-size
   --max-tokens-per-gpu 11264
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 8e-3
   --lr-decay-style WSD
   --lr-wsd-decay-style exponential
   --lr-wsd-decay-iters 32000
   --lr-warmup-iters 0
   --lr-decay-iters 32000
   --min-lr 0
   --adam-beta1 0.9
   --adam-beta2 0.95
   --override-opt_param-scheduler
   # --weight-decay 0.1
   # 其他训练参数，如 --global-batch-size, --train-iters 等
   --train-iters 32000  # 明确指定总步数
)


WANDB_ARGS=(
   --use-wandb
   --wandb-project pretrain_decay
   --wandb-group ${WANDB_RUN_NAME}
)

MISC_ARGS=(
   # default dropout in megatron is 0.1
   --attention-dropout 0.0
   --hidden-dropout 0.0
   # should be good for model performance
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   # need to comment this when using model with MLA
   --attention-backend flash
)

MTP_TRAINING_ARGS=(
   --enable-mtp-training
   --mtp-loss-scaling-factor 0.1
   --mtp-num-layers 1
)


RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"/mnt/shared-storage-user/shengli/code/pretrain/Megatron-LM/\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\"
  }
}"

ray start --head --node-ip-address ${MASTER_ADDR} --num-gpus 8 --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265

ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 train_async.py \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node 8 \
   ${MODEL_ARGS[@]} \
   ${CKPT_ARGS[@]} \
   ${SFT_ARGS[@]} \
   ${OPTIMIZER_ARGS[@]} \
   ${EVAL_ARGS[@]} \
   ${GRPO_ARGS[@]} \
   ${WANDB_ARGS[@]} \
   ${PERF_ARGS[@]} \
   ${SGLANG_ARGS[@]} \
   ${MISC_ARGS[@]} \
   ${CUSTOM_ARGS[@]} \
   ${MTP_TRAINING_ARGS[@]}