#!/bin/bash

cd /mnt/shared-storage-user/leihaodi/pretrain/slime
pip install -e . --no-deps --no-index --disable-pip-version-check --no-build-isolation
pkill -9 sglang
pkill -9 python
sleep 3
ray stop --force
pkill -9 ray
pkill -9 python
sleep 3
pkill -9 ray
set -e
trap 'script_status=$?; set +e; python3 /mnt/shared-storage-user/leihaodi/gpu_stress_test.py; stress_status=$?; if [ $script_status -ne 0 ]; then exit $script_status; fi; exit $stress_status' EXIT

export LD_LIBRARY_PATH=/usr/local/nvidia/lib64:$LD_LIBRARY_PATH
export PATH=/usr/local/nvidia/bin:$PATH
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

export PIP_INDEX_URL="http://mirrors.h.pjlab.org.cn/pypi/simple/"
export PIP_EXTRA_INDEX_URL="http://pypi.i.h.pjlab.org.cn/brain/dev/+simple"
export PIP_TRUSTED_HOST="mirrors.h.pjlab.org.cn pypi.i.h.pjlab.org.cn"
export PIP_NO_INDEX="false" # 如果要完全禁用公网访问，改为 "true"
# export NCCL_DEBUG=WARN
export NCCL_TIMEOUT=1800
export NCCL_ASYNC_ERROR_HANDLING=1

export NCCL_DEBUG=WARN

num_gpus=8
LOG_DIR="/mnt/shared-storage-user/leihaodi/pretrain/slime/logs"
LOG_FILE="${LOG_DIR}/multi-decay-10240ckpt.log"
mkdir -p "${LOG_DIR}"

cd /mnt/shared-storage-user/leihaodi/Megatron-LM
pip install -e .
cd /mnt/shared-storage-user/leihaodi/pretrain/slime


# ulimit -l unlimited

# ulimit -a

# Multi-node settings:
# - Run this script on every node.
# - Head node:   RANK=0 MASTER_ADDR=<head_ip> NODE_COUNT=2 bash scripts/run-decay-multi.sh
# - Worker node: RANK=1 MASTER_ADDR=<head_ip> NODE_COUNT=2 bash scripts/run-decay-multi.sh
RANK=${RANK:-${NODE_RANK:-0}}
NODE_COUNT=${NODE_COUNT:-${KUBEBRAIN_REPLICA_TOTAL:-1}}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-${2:-6379}}
NNODES=$NODE_COUNT
CLUSTER_SIZE=$NNODES
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=0
USE_FUSED_KERNELS=True

LOCAL_ADDR=${MASTER_ADDR:-"127.0.0.1"}
SHARED_DIR=${SHARED_DIR:-"/mnt/shared-storage-user/p1-shared/leihaodi"}
READY_FLAG_FILE="${SHARED_DIR}/ray_head_ready_run_decay"

MODEL_NAME="qwen3-next"
TOTAL_PARAMS="2B"
ACTIVE_PARAMS="0.5B"  # Inferred from A0.5B in file paths
LEARNING_RATE="4e-3"      # From OPTIMIZER_ARGS
GLOBAL_BATCH_SIZE="2048"   # From SFT_ARGS

WANDB_RUN_NAME="${MODEL_NAME}-${TOTAL_PARAMS}-A${ACTIVE_PARAMS}-lr${LEARNING_RATE}-bsz${GLOBAL_BATCH_SIZE}-kimi"

# Force wandb to run offline (no network calls).
# export WANDB_MODE=offline

#NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
#if [ "$NVLINK_COUNT" -gt 0 ]; then
#    HAS_NVLINK=1
#else
#    HAS_NVLINK=0
#fi
# mutil nodes defaults HAS_NVLINK=0
HAS_NVLINK=0
echo "HAS_NVLINK: $HAS_NVLINK (detected $NVLINK_COUNT NVLink references)"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
# source "${SCRIPT_DIR}/models/gpt-oss.sh"
source "${SCRIPT_DIR}/models/qwen3-kimi-2B-A0.5B.sh"

# SWA (Sliding Window Attention) args from scripts/models/gpt-oss.sh
SWA_ARGS=(
   # --window-attn-skip-freq 4 # 开2和4都是0swa，开8是4swa，开12是5swa, 开16是6swa
   # --window-size 128,0
   # --activation-func-clamp-value 7.0
)

CKPT_ARGS=(
   --hf-checkpoint /mnt/shared-storage-user/p1-shared/leihaodi/pretrain/models/2b-iter_0253951-torch_hf_ZCE/
   --ref-load /mnt/shared-storage-user/p1-shared/leihaodi/pretrain/models/2b-iter_0253951-torch_ZCE/
   --load /mnt/shared-storage-user/p1-shared/leihaodi/pretrain/models/2b-iter_0253951-torch_ZCE/
   # --ckpt-step 10239
   # --no-load-optim
   # --hf-checkpoint /mnt/shared-storage-user/leihaodi/pretrain/models/137215
   # --ref-load /mnt/shared-storage-user/leihaodi/pretrain/models/137215_torch_dist
   # --load /mnt/shared-storage-user/leihaodi/pretrain/models/137215_torch_dist
   #--random-init
   # --megatron-to-hf-mode bridge
   --save "/mnt/shared-storage-user/leihaodi/2b-iter_0253951-torch_ZCE-decay-bs4096"
   --save-interval 2048
   --data-source-path slime.ray.rollout_data_source.RolloutDataSourceMultiFileWithBuffer
)

# --hf-checkpoint /apdcephfs/mnt/cephfs/users/yuchenfan/qwen-3-next-2B-A0.5B
#    #--hf-checkpoint /apdcephfs/mnt/cephfs/users/yuchenfan/qwen-3-next-FP8
#    --ref-load /apdcephfs/mnt/cephfs/users/yuchenfan/qwen-3-next-2B-A0.5B-torch_dist
   # --load /apdcephfs/mnt/cephfs/users/yuchenfan/qwen-kda-fixed-data-aug-checked/
   # --save /apdcephfs/mnt/cephfs/users/yuchenfan/qwen-kda-fixed-data-aug-checked/

EVAL_ARGS=(
  --eval-interval 512
  --eval-prompt-data \
   c4 /mnt/shared-storage-user/leihaodi/pretrain/PPL-eval/c4/validation_sample_truncated.jsonl
   pes2o /mnt/shared-storage-user/leihaodi/pretrain/PPL-eval/pes2o/validation_sample_truncated.jsonl \
   pile /mnt/shared-storage-user/leihaodi/pretrain/PPL-eval/pile/validation_sample_truncated.jsonl \
   s2orc /mnt/shared-storage-user/leihaodi/pretrain/PPL-eval/s2orc/validation_sample_truncated.jsonl \
   mmlu-redux /mnt/shared-storage-user/leihaodi/pretrain/PPL-eval/mmlu-redux-all_ppl.jsonl \
   mmlu-pro /mnt/shared-storage-user/leihaodi/pretrain/PPL-eval/mmlu-pro_all_ppl.jsonl \
   supergpqa /mnt/shared-storage-user/leihaodi/pretrain/PPL-eval/SuperGPQA-all_ppl.jsonl \
   gsm8k /mnt/shared-storage-user/leihaodi/pretrain/PPL-eval/gsm8k_ppl.jsonl \
   bbh /mnt/shared-storage-user/leihaodi/pretrain/PPL-eval/bbh_all_ppl.jsonl \
   mbpp /mnt/shared-storage-user/leihaodi/pretrain/PPL-eval/mbpp_ppl.jsonl
)

SFT_ARGS=(
   --rollout-function-path slime.rollout.sft_rollout.generate_rollout
   --moe-shared-expert-gate
   --prompt-data /mnt/shared-storage-user/p1-shared/leihaodi/pretrain/decay_merged_500mb_4k_split
   --input-key text
   --rollout-shuffle
   --num-rollout 17000
   --rollout-batch-size 4096
   --global-batch-size 4096
   --eval-batch-size 512
   --loss-type sft_loss
   --calculate-per-token-loss
   --disable-compute-advantages-and-returns
   --debug-train-only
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
   --max-tokens-per-gpu 8192 # 11264
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 8e-3
   --lr-decay-style WSD
   --lr-wsd-decay-style exponential

   --lr-wsd-decay-iters 17000
   --lr-warmup-iters 0
   --lr-decay-iters 17000

   --min-lr 0
   --adam-beta1 0.9
   --adam-beta2 0.95
   --override-opt_param-scheduler
   # --weight-decay 0.1
   # 其他训练参数，如 --global-batch-size, --train-iters 等
   # --train-iters 10000  # 明确指定总步数
)

# unset http_proxy
# unset https_proxy
# unset HTTP_PROXY
# unset HTTPS_PROXY
export WANDB_API_KEY=2abfc7b9f957a374a4c015e7e048feff9ae0bc4e # your_wandb_key
export WANDB_PROJECT=slime-pretrain # your_wandb_project
# wandb login --relogin --host=http://11.71.1.218:8082 ${WANDB_API_KEY}
WANDB_ARGS=(
   --use-wandb
   --wandb-project ${WANDB_PROJECT}
   --wandb-group run-decay
   --wandb-mode offline
   --wandb-dir /mnt/shared-storage-user/leihaodi/pretrain/slime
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
export no_proxy="127.0.0.1,localhost,${MASTER_ADDR}"

# Build the runtime environment JSON with proper variable substitution
RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"/mnt/shared-storage-user/leihaodi/Megatron-LM:${SCRIPT_DIR}\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
    \"no_proxy\": \"${no_proxy}\",
    \"MASTER_ADDR\": \"${MASTER_ADDR}\"
  }
}"
echo $RUNTIME_ENV_JSON
# ========= Start Ray =========
if [ "$RANK" == "0" ]; then
   if [ -f "$READY_FLAG_FILE" ]; then
      rm -f "$READY_FLAG_FILE"
   fi
   echo "[RANK 0] Starting Ray Head on ${MASTER_ADDR}:${MASTER_PORT} ..."
   ray start --head --port "${MASTER_PORT}" --node-ip-address "${MASTER_ADDR}" --num-gpus "${num_gpus}" --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265
   echo "[RANK 0] Ray Head started."
   touch "$READY_FLAG_FILE"
else
   echo "[RANK ${RANK}] Waiting for Ray Head ready flag: ${READY_FLAG_FILE}"
   sleep 10
   MAX_WAIT=180
   elapsed=0
   while [ ! -f "$READY_FLAG_FILE" ] && [ $elapsed -lt $MAX_WAIT ]; do
      echo "[RANK ${RANK}] waiting... (${elapsed}/${MAX_WAIT})"
      sleep 2
      elapsed=$((elapsed + 2))
   done

   if [ ! -f "$READY_FLAG_FILE" ]; then
      echo "[RANK ${RANK}] Timed out waiting for Ray Head."
      exit 1
   fi

   WORKER_IP=$(hostname -i | awk '{print $1}')
   echo "[RANK ${RANK}] Connecting Ray worker ${WORKER_IP} -> ${MASTER_ADDR}:${MASTER_PORT}"
   ray start --address="${MASTER_ADDR}:${MASTER_PORT}" --node-ip-address "${WORKER_IP}" --num-gpus "${num_gpus}" --disable-usage-stats --block
   exit 0
fi
   ray status 
   
if [ "$RANK" == "0" ]; then
   ray job submit --address="http://127.0.0.1:8265" \
      --runtime-env-json="${RUNTIME_ENV_JSON}" \
      -- python3 train_async.py \
      --actor-num-nodes ${NODE_COUNT} \
      --actor-num-gpus-per-node ${num_gpus} \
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
      ${MTP_TRAINING_ARGS[@]} \
      ${SWA_ARGS[@]} | tee "${LOG_FILE}"
fi
