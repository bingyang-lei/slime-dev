# source /mnt/shared-storage-user/leihaodi/pretrain/slime/scripts/models/qwen3-kimi-2B-A0.5B.sh
cd /mnt/shared-storage-user/leihaodi/pretrain/slime
PYTHONPATH=/mnt/shared-storage-user/leihaodi/Megatron-LM:$PYTHONPATH python tools/convert_torch_dist_to_hf.py \
  --input-dir /mnt/shared-storage-user/leihaodi/2b-iter_0253951-torch_ZCE-decay-10240ckpt/iter_0012287 \
  --output-dir /mnt/shared-storage-user/leihaodi/pretrain/models/2b-0253951-ZCE_decay-12287ckpt \
  --origin-hf-dir /mnt/shared-storage-user/p1-shared/leihaodi/pretrain/models/2b-iter_0253951-torch_hf_ZCE/ \
  --model-name qwen3kimi \
  --vocab-size 151936

#   --model-name qwen3kimi \

# /mnt/shared-storage-user/leihaodi/pretrain/models/137215
# /mnt/shared-storage-user/p1-shared/shengli/llms/pretrain/137215_ZCE/