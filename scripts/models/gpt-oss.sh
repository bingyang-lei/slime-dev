NLAYERS=28
FIRST_K_DENSE_REPLACE=0

arr=()
for ((i=0; i<NLAYERS; i++)); do
  if (( i < FIRST_K_DENSE_REPLACE )); then
  
    arr+=(0)
  else
    arr+=(1)
  fi
done

printf -v MOE_LAYER_FREQ "[%s]" "$(IFS=', '; echo "${arr[*]}")"

# 基础模型参数 (以 GPT-small 为例，请根据实际模型调整)
MODEL_ARGS=(
    --no-masked-softmax-fusion 
    --transformer-impl transformer_engine 
    --disable-bias-linear 
    --untie-embeddings-and-output-weights 
    --no-rope-fusion 
    --normalization RMSNorm 
    --num-layers 28
    --hidden-size 1024
    --ffn-hidden-size 3072
    --num-attention-heads 16
    --group-query-attention 
    --num-query-groups 2
    --kv-channels 128
    --seq-length 4096 
    --max-position-embeddings 4096 
    --make-vocab-size-divisible-by 128 
    --use-mcore-models 
    --rotary-percent 0.25 # original 1.0 
    --rotary-base 10000000 # original 150000 
    --no-bias-gelu-fusion 
    #  --export-force-local-attention 
    --no-bias-dropout-fusion 
    --padded-vocab-size 201088 
    --quick-geglu 
    --glu-linear-offset 1.0 
    #  --softmax-type learnable 
    --window-attn-skip-freq 2 
    --activation-func-clamp-value 7.0 
    --window-size 128,0
    --enable-gpt-oss
    # moe
    --moe-ffn-hidden-size 512
    --moe-shared-expert-intermediate-size 512
    --moe-router-score-function softmax
    --moe-token-dispatcher-type alltoall
    --moe-router-topk 2
    --moe-layer-freq $MOE_LAYER_FREQ
    --num-experts 32
    --moe-grouped-gemm
    --moe-token-drop-policy probs
    --moe-router-dtype fp32
    --moe-permute-fusion
    --moe-aux-loss-coeff 0.001
    --post-self-attn-layernorm
    --post-mlp-layernorm

    --position-embedding-type rope
    --norm-epsilon 1e-06
)