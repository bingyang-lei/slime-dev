import torch
args = torch.load("/mnt/shared-storage-user/leihaodi/qwen-kimi-olmo3-0113-v2-decay/common.pt", weights_only=False)["args"]
print(type(args))
def safe_repr(x):
    try:
        return repr(x)
    except Exception as e:
        return f"<unreprable {type(x).__name__}: {e}>"

for k, v in vars(args).items():
    print(f"{k} = {safe_repr(v)}")

# print("model_type:", getattr(args, "model_type", None))
# print("num_layers:", getattr(args, "num_layers", None))
# print("hidden_size:", getattr(args, "hidden_size", None))
# print("num_attention_heads:", getattr(args, "num_attention_heads", None))
# print("ffn_hidden_size:", getattr(args, "ffn_hidden_size", None))
# print("seq_length:", getattr(args, "seq_length", None))
# print("vocab_size:", getattr(args, "vocab_size", None))
# print("num_experts:", getattr(args, "num_experts", None))
# print("num_experts_per_tok:", getattr(args, "num_experts_per_tok", None))
# print("num_hidden_layers:", getattr(args, "num_hidden_layers", None))
# print("num_key_value_heads:", getattr(args, "num_key_value_heads", None))
# print("rms_norm_eps:", getattr(args, "rms_norm_eps", None))
# print("rope_scaling:", getattr(args, "rope_scaling", None))
# print("rope_theta:", getattr(args, "rope_theta", None))
# print("router_aux_loss_coef:", getattr(args, "router_aux_loss_coef", None))
# print("shared_expert_intermediate_size:", getattr(args, "shared_expert_intermediate_size", None))
# print("tie_word_embeddings:", getattr(args, "tie_word_embeddings", None))
# print("torch_dtype:", getattr(args, "torch_dtype", None))