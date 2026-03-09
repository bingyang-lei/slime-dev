# source /mnt/shared-storage-user/leihaodi/pretrain/slime/scripts/models/qwen3-kimi-2B-A0.5B.sh
cd /mnt/shared-storage-user/leihaodi/pretrain/slime
PYTHONPATH=/mnt/shared-storage-user/leihaodi/Megatron-LM:$PYTHONPATH python tools/convert_torch_dist_to_hf.py \
  --input-dir /mnt/shared-storage-user/leihaodi/qwen-kimi-swa3_1-olmo3-mgt_main-decay8200-137215/iter_0008191 \
  --output-dir /mnt/shared-storage-user/leihaodi/pretrain/models/swa3_1-137215-save-iter_0008191-mgt_main-2 \
  --model-name qwen3kimi \
  --origin-hf-dir /mnt/shared-storage-user/leihaodi/pretrain/models/137215 \
  --vocab-size 151936