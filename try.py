# from pathlib import Path

# def infer_start_rollout_id(
#     load_path: str,
#     start_rollout_id_arg=None,
#     megatron_to_hf_mode="raw",
# ):
#     # 1) 用户显式传了 --start-rollout-id
#     if start_rollout_id_arg is not None:
#         return int(start_rollout_id_arg)

#     # 2) bridge 模式直接置 0
#     if megatron_to_hf_mode == "bridge":
#         return 0

#     # 3) 走 Megatron ckpt 逻辑：必须有 latest_checkpointed_iteration.txt
#     load_dir = Path(load_path)
#     latest_iter_file = load_dir / "latest_checkpointed_iteration.txt"
#     if not load_dir.exists() or not latest_iter_file.exists():
#         return 0

#     # 4) 从 latest_checkpointed_iteration.txt 读 iteration
#     #    start_rollout_id = iteration + 1 (与 actor.py 保持一致)
#     with latest_iter_file.open() as f:
#         iteration = int(f.read().strip())
#     return iteration + 1

# print(infer_start_rollout_id("/mnt/shared-storage-user/leihaodi/qwen-kimi-olmo3-0113-v2-decay-save"))

import re
import matplotlib.pyplot as plt

log_path = "/mnt/shared-storage-user/leihaodi/pretrain/slime/logs/run-decay.log"
log_path = "/mnt/shared-storage-user/leihaodi/pretrain/slime/logs/run-decay-wo-swa-137215"

# 去掉 ANSI 颜色控制码
ansi_escape = re.compile(r"\x1B\[[0-?]*[ -/]*[@-~]")

# 匹配类似: 'train/loss': 1.7218, 'train/mtp_loss': 2.1896
pattern = re.compile(
    r"'train/loss':\s*([0-9.eE+-]+).*?'train/mtp_loss':\s*([0-9.eE+-]+)"
)

loss_vals = []
mtp_loss_vals = []

with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        line = ansi_escape.sub("", line)
        m = pattern.search(line)
        if m:
            loss_vals.append(float(m.group(1)))
            mtp_loss_vals.append(float(m.group(2)))

print(f"found {len(loss_vals)} points")

plt.figure(figsize=(10, 5))
plt.plot(loss_vals, label="train/loss")
plt.plot(mtp_loss_vals, label="train/mtp_loss")
plt.xlabel("step index")
plt.ylabel("value")
plt.title("Train Loss and MTP Loss")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()