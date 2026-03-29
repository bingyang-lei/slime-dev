WORKER_IP=$(hostname -I | awk '{print $1}')
MASTER_ADDR="127.0.0.1"
echo "[RANK ${RANK}] Connecting Ray worker ${WORKER_IP} -> ${MASTER_ADDR}"
ray start --address=${MASTER_ADDR}:6379 --num-gpus 8 --node-ip-address ${WORKER_IP} --disable-usage-stats