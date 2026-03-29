source /mnt/shared-storage-user/leihaodi/pretrain/slime/scripts/models/qwen3-kimi-2B-A0.5B.sh
cd /mnt/shared-storage-user/leihaodi/pretrain/slime
PYTHONPATH=/mnt/shared-storage-user/leihaodi/Megatron-LM:$PYTHONPATH python tools/convert_hf_to_torch_dist.py \
    ${MODEL_ARGS[@]} \
    --hf-checkpoint /mnt/shared-storage-user/p1-shared/leihaodi/pretrain/models/2b-iter_0253951-torch_hf_ZCE \
    --save /mnt/shared-storage-user/p1-shared/leihaodi/pretrain/models/2b-iter_0253951-torch_ZCE 