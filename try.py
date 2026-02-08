from pathlib import Path

def infer_start_rollout_id(
    load_path: str,
    start_rollout_id_arg=None,
    megatron_to_hf_mode="raw",
):
    # 1) 用户显式传了 --start-rollout-id
    if start_rollout_id_arg is not None:
        return int(start_rollout_id_arg)

    # 2) bridge 模式直接置 0
    if megatron_to_hf_mode == "bridge":
        return 0

    # 3) 走 Megatron ckpt 逻辑：必须有 latest_checkpointed_iteration.txt
    load_dir = Path(load_path)
    latest_iter_file = load_dir / "latest_checkpointed_iteration.txt"
    if not load_dir.exists() or not latest_iter_file.exists():
        return 0

    # 4) 从 latest_checkpointed_iteration.txt 读 iteration
    #    start_rollout_id = iteration + 1 (与 actor.py 保持一致)
    with latest_iter_file.open() as f:
        iteration = int(f.read().strip())
    return iteration + 1

print(infer_start_rollout_id("/mnt/shared-storage-user/leihaodi/qwen-kimi-olmo3-0113-v2-decay-save"))