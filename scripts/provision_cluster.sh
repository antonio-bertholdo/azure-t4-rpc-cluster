#!/usr/bin/env bash
# End-to-end Azure VNet, NSG, and 8-VM provisioning (Bash equivalent of provision_cluster.ps1).
set -euo pipefail

RESOURCE_GROUP="${RESOURCE_GROUP:-rg-llama-cluster}"
LOCATION="${LOCATION:-centralus}"
IMAGE="${IMAGE:-microsoft-dsvm:ubuntu-hpc:2404:latest}"
VM_SIZE="${VM_SIZE:-Standard_NC4as_T4_v3}"
WORKER_COUNT="${WORKER_COUNT:-7}"
SSH_PUB_KEY="${1:-${SSH_PUB_KEY:-$HOME/.ssh/id_azure_llama.pub}}"

if [[ ! -f "$SSH_PUB_KEY" ]]; then
  echo "Error: SSH public key not found at $SSH_PUB_KEY" >&2
  echo "Usage: $0 /path/to/ssh_key.pub" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "Creating resource group, NSG, and VNet in ${LOCATION}..."
az group create -n "$RESOURCE_GROUP" -l "$LOCATION" -o none
az network nsg create -g "$RESOURCE_GROUP" -n nsg-llama -l "$LOCATION" -o none
az network nsg rule create -g "$RESOURCE_GROUP" --nsg-name nsg-llama -n AllowSSH --priority 100 --destination-port-ranges 22 --protocol Tcp --access Allow -o none
az network nsg rule create -g "$RESOURCE_GROUP" --nsg-name nsg-llama -n AllowAPI --priority 110 --destination-port-ranges 8080 --protocol Tcp --access Allow -o none
az network nsg rule create -g "$RESOURCE_GROUP" --nsg-name nsg-llama -n AllowRPCInternal --priority 120 --source-address-prefixes 10.0.0.0/24 --destination-port-ranges 50052 --protocol Tcp --access Allow -o none
az network vnet create -g "$RESOURCE_GROUP" -n vnet-llama -l "$LOCATION" --address-prefix 10.0.0.0/16 --subnet-name sub-llama --subnet-prefix 10.0.0.0/24 --network-security-group nsg-llama -o none

echo "Provisioning coordinator llama-node-0 (10.0.0.10)..."
az vm create \
  -g "$RESOURCE_GROUP" -n "llama-node-0" -l "$LOCATION" \
  --size "$VM_SIZE" \
  --image "$IMAGE" \
  --admin-username azureuser \
  --ssh-key-values "$SSH_PUB_KEY" \
  --vnet-name vnet-llama --subnet sub-llama \
  --nsg nsg-llama \
  --private-ip-address 10.0.0.10 \
  --public-ip-sku Standard \
  --public-ip-address pip-llama-master \
  --accelerated-networking true \
  --custom-data "${SCRIPT_DIR}/cloud_init_master.sh" \
  --no-wait -o none

for i in $(seq 1 "$WORKER_COUNT"); do
  ip="10.0.0.$((10 + i))"
  echo "Provisioning RPC worker llama-node-${i} (${ip})..."
  az vm create \
    -g "$RESOURCE_GROUP" -n "llama-node-${i}" -l "$LOCATION" \
    --size "$VM_SIZE" \
    --image "$IMAGE" \
    --admin-username azureuser \
    --ssh-key-values "$SSH_PUB_KEY" \
    --vnet-name vnet-llama --subnet sub-llama \
    --nsg nsg-llama \
    --private-ip-address "$ip" \
    --public-ip-sku Standard \
    --accelerated-networking true \
    --no-wait -o none
done

echo "All $((WORKER_COUNT + 1)) VM creation requests submitted."
