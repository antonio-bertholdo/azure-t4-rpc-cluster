#!/bin/bash
# Run on llama-node-0 after /tmp/cluster_ready exists.
# Expects the cluster SSH private key at ${SSH_KEY:-~/.ssh/id_azure_llama}.
set -euo pipefail

SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_azure_llama}"
WORKERS="${WORKERS:-11 12 13 14 15 16 17}"

tar -czf /tmp/llama_bin.tar.gz -C /opt/llama.cpp/build bin

cat << 'SVC' > /tmp/llama-rpc.service
[Unit]
Description=llama.cpp RPC Worker
After=network-online.target

[Service]
Type=simple
Environment="PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
Environment="LD_LIBRARY_PATH=/opt/llama.cpp/build/bin:/usr/local/cuda/lib64"
ExecStart=/opt/llama.cpp/build/bin/ggml-rpc-server -H 0.0.0.0 -p 50052
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
SVC

for n in $WORKERS; do
  (
    scp -i "$SSH_KEY" -o StrictHostKeyChecking=no /tmp/llama_bin.tar.gz /tmp/llama-rpc.service "azureuser@10.0.0.$n:/tmp/"
    ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no "azureuser@10.0.0.$n" \
      "sudo mkdir -p /opt/llama.cpp/build && sudo tar -xzf /tmp/llama_bin.tar.gz -C /opt/llama.cpp/build && sudo mv /tmp/llama-rpc.service /etc/systemd/system/llama-rpc.service && sudo systemctl daemon-reload && sudo systemctl enable --now llama-rpc.service && sudo systemctl restart llama-rpc.service && sudo systemctl is-active llama-rpc.service && echo WORKER_${n}_OK"
  ) &
done
wait

rm -f /tmp/llama_bin.tar.gz /tmp/llama-rpc.service
echo "All RPC workers deployed and active."
