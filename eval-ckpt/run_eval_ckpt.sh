#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash eval-ckpt/run_eval_ckpt.sh /path/to/iter_0004095 [master_port]
#
# This script follows run-decay.sh logic and runs eval-only on one Megatron ckpt.

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <ckpt_dir> [master_port]"
  exit 1
fi

CKPT_DIR="$1"
MASTER_PORT="${2:-4265}"

ROOT_DIR="/mnt/shared-storage-user/leihaodi/pretrain/slime"
SCRIPT_DIR="${ROOT_DIR}/scripts"
OUT_DIR="${ROOT_DIR}/eval-ckpt/results"
mkdir -p "${OUT_DIR}"

STAMP="$(date +%Y%m%d_%H%M%S)"
CKPT_TAG="$(basename "${CKPT_DIR}")"
LOG_PATH="${OUT_DIR}/eval_${CKPT_TAG}_${STAMP}.log"
JSON_PATH="${OUT_DIR}/eval_${CKPT_TAG}_${STAMP}.json"

echo "[INFO] CKPT_DIR=${CKPT_DIR}"
echo "[INFO] LOG_PATH=${LOG_PATH}"
echo "[INFO] JSON_PATH=${JSON_PATH}"

cd "${ROOT_DIR}"

# Reuse model architecture args from run-decay.sh
source "${SCRIPT_DIR}/models/qwen3-kimi-2B-A0.5B.sh"

EVAL_PROMPT_ARGS=(
  --eval-prompt-data
  c4 /mnt/shared-storage-user/leihaodi/pretrain/PPL-eval/c4/validation_sample_truncated.jsonl
  pes2o /mnt/shared-storage-user/leihaodi/pretrain/PPL-eval/pes2o/validation_sample_truncated.jsonl
  pile /mnt/shared-storage-user/leihaodi/pretrain/PPL-eval/pile/validation_sample_truncated.jsonl
  s2orc /mnt/shared-storage-user/leihaodi/pretrain/PPL-eval/s2orc/validation_sample_truncated.jsonl
  mmlu-redux /mnt/shared-storage-user/leihaodi/pretrain/PPL-eval/mmlu-redux-all_ppl.jsonl
  mmlu-pro /mnt/shared-storage-user/leihaodi/pretrain/PPL-eval/mmlu-pro_all_ppl.jsonl
  supergpqa /mnt/shared-storage-user/leihaodi/pretrain/PPL-eval/SuperGPQA-all_ppl.jsonl
  gsm8k /mnt/shared-storage-user/leihaodi/pretrain/PPL-eval/gsm8k_ppl.jsonl
  bbh /mnt/shared-storage-user/leihaodi/pretrain/PPL-eval/bbh_all_ppl.jsonl
  mbpp /mnt/shared-storage-user/leihaodi/pretrain/PPL-eval/mbpp_ppl.jsonl
)

# Keep close to run-decay defaults for tokenizer/model loading.
CKPT_ARGS=(
  --hf-checkpoint /mnt/shared-storage-user/p1-shared/shengli/llms/pretrain/137215_ZCE/
  --load "${CKPT_DIR}"
  --ref-load "${CKPT_DIR}"
  --save "${OUT_DIR}/unused_save_${CKPT_TAG}"
  --save-interval 100000000
)

# Eval-only: use train_async.py special case (num_rollout == 0 and eval_interval set).
EVAL_ONLY_ARGS=(
  --rollout-function-path slime.rollout.sft_rollout.generate_rollout
  --prompt-data /mnt/shared-storage-user/p1-shared/fanyuchen/pretrain/decay-data
  --input-key text
  --num-rollout 0
  --rollout-batch-size 4096
  --global-batch-size 4096
  --eval-batch-size 512
  --eval-interval 1
)

# train_async initializes optimizer scheduler even in eval-only mode.
# Provide valid scheduler args to avoid lr_decay_steps assertion.
OPTIMIZER_ARGS=(
  --optimizer adam
  --lr 1e-6
  --lr-decay-style WSD
  --lr-wsd-decay-style exponential
  --lr-wsd-decay-iters 1
  --lr-warmup-iters 0
  --lr-decay-iters 1
  --min-lr 0
  --adam-beta1 0.9
  --adam-beta2 0.95
  --override-opt_param-scheduler
)

PERF_ARGS=(
  --tensor-model-parallel-size 1
  --pipeline-model-parallel-size 1
  --context-parallel-size 1
  --expert-model-parallel-size 1
  --expert-tensor-parallel-size 1
  --sequence-parallel
  --balance-data
  --use-dynamic-batch-size
  --max-tokens-per-gpu 11264
)

MISC_ARGS=(
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32
  --attention-backend flash
)

SWA_ARGS=(
  --window-attn-skip-freq 4
  --window-size 128,0
  --activation-func-clamp-value 7.0
)

export PYTHONPATH="/mnt/shared-storage-user/leihaodi/Megatron-LM:${ROOT_DIR}:${PYTHONPATH:-}"
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=0
export WANDB_DISABLED=true
export no_proxy="127.0.0.1"

ray stop --force >/dev/null 2>&1 || true
ray start --head --node-ip-address 127.0.0.1 --num-gpus 4 --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port="${MASTER_PORT}" >/dev/null

set -x
python3 train-eval-ckpy.py \
  --actor-num-nodes 1 \
  --actor-num-gpus-per-node 4 \
  --rollout-num-gpus 4 \
  "${MODEL_ARGS[@]}" \
  "${CKPT_ARGS[@]}" \
  "${EVAL_ONLY_ARGS[@]}" \
  "${OPTIMIZER_ARGS[@]}" \
  "${EVAL_PROMPT_ARGS[@]}" \
  "${PERF_ARGS[@]}" \
  "${MISC_ARGS[@]}" \
  "${SWA_ARGS[@]}" 2>&1 | tee "${LOG_PATH}"
set +x

python3 "${ROOT_DIR}/eval-ckpt/parse_eval_from_log.py" \
  --log-path "${LOG_PATH}" \
  --out-json "${JSON_PATH}"

echo "[DONE] Eval log  : ${LOG_PATH}"
echo "[DONE] Eval json : ${JSON_PATH}"
