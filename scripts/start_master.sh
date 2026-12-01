#!/bin/bash
# Run on llama-node-0 after GGUF shards are placed in /mnt/models.
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/mnt/models/model-00001-of-00003.gguf}"
RPC_ENDPOINTS="${RPC_ENDPOINTS:-10.0.0.11:50052,10.0.0.12:50052,10.0.0.13:50052,10.0.0.14:50052,10.0.0.15:50052,10.0.0.16:50052,10.0.0.17:50052}"
CTX_SIZE="${CTX_SIZE:-131072}"
API_KEY="${API_KEY:-REPLACE_WITH_YOUR_API_KEY}"
MODEL_ALIAS="${MODEL_ALIAS:-qwen3.8-flash-next}"

sudo tee /etc/systemd/system/llama-master.service > /dev/null << SVC
[Unit]
Description=llama.cpp Distributed Master (8x T4 128GB)
After=network-online.target

[Service]
Type=simple
Environment="PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
ExecStart=/opt/llama.cpp/build/bin/llama-server \\
  -m ${MODEL_PATH} \\
  --rpc ${RPC_ENDPOINTS} \\
  -ngl 999 \\
  -c ${CTX_SIZE} \\
  -fa on \\
  -ctk q8_0 -ctv q8_0 \\
  --host 0.0.0.0 --port 8080 \\
  --api-key ${API_KEY} \\
  --alias ${MODEL_ALIAS}
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
SVC

sudo systemctl daemon-reload
sudo systemctl enable --now llama-master.service
sudo systemctl restart llama-master.service
echo "llama-master.service started. Monitor loading with: journalctl -u llama-master.service -f"
