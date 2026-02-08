source /mnt/shared-storage-user/leihaodi/pretrain/slime/scripts/models/qwen3-kimi-2B-A0.5B.sh
cd /mnt/shared-storage-user/leihaodi/pretrain/slime
PYTHONPATH=/mnt/shared-storage-user/leihaodi/Megatron-LM:$PYTHONPATH python tools/convert_hf_to_torch_dist.py \
    ${MODEL_ARGS[@]} \
    --hf-checkpoint /mnt/shared-storage-user/leihaodi/pretrain/models/test_decay \
    --save /mnt/shared-storage-user/leihaodi/pretrain/models/test_decay_torch_dist   