param(
    [string]$ResourceGroup = "rg-llama-cluster",
    [string]$Location = "centralus",
    [string]$Image = "microsoft-dsvm:ubuntu-hpc:2404:latest",
    [string]$VmSize = "Standard_NC4as_T4_v3",
    [int]$WorkerCount = 7,
    [Parameter(Mandatory=$true)]
    [string]$SshPubKey
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Creating resource group, NSG, and VNet in $Location..." -ForegroundColor Cyan
az group create -n $ResourceGroup -l $Location -o none
az network nsg create -g $ResourceGroup -n nsg-llama -l $Location -o none
az network nsg rule create -g $ResourceGroup --nsg-name nsg-llama -n AllowSSH --priority 100 --destination-port-ranges 22 --protocol Tcp --access Allow -o none
az network nsg rule create -g $ResourceGroup --nsg-name nsg-llama -n AllowAPI --priority 110 --destination-port-ranges 8080 --protocol Tcp --access Allow -o none
az network nsg rule create -g $ResourceGroup --nsg-name nsg-llama -n AllowRPCInternal --priority 120 --source-address-prefixes 10.0.0.0/24 --destination-port-ranges 50052 --protocol Tcp --access Allow -o none
az network vnet create -g $ResourceGroup -n vnet-llama -l $Location --address-prefix 10.0.0.0/16 --subnet-name sub-llama --subnet-prefix 10.0.0.0/24 --network-security-group nsg-llama -o none

Write-Host "Provisioning coordinator llama-node-0 (10.0.0.10)..." -ForegroundColor Cyan
az vm create `
  -g $ResourceGroup -n "llama-node-0" -l $Location `
  --size $VmSize `
  --image $Image `
  --admin-username azureuser `
  --ssh-key-values $SshPubKey `
  --vnet-name vnet-llama --subnet sub-llama `
  --nsg nsg-llama `
  --private-ip-address 10.0.0.10 `
  --public-ip-sku Standard `
  --public-ip-address pip-llama-master `
  --accelerated-networking true `
  --custom-data "$ScriptDir\cloud_init_master.sh" `
  --no-wait -o none

for ($i = 1; $i -le $WorkerCount; $i++) {
    $ip = "10.0.0.$(10 + $i)"
    Write-Host "Provisioning RPC worker llama-node-$i ($ip)..."
    az vm create `
      -g $ResourceGroup -n "llama-node-$i" -l $Location `
      --size $VmSize `
      --image $Image `
      --admin-username azureuser `
      --ssh-key-values $SshPubKey `
      --vnet-name vnet-llama --subnet sub-llama `
      --nsg nsg-llama `
      --private-ip-address $ip `
      --public-ip-sku Standard `
      --accelerated-networking true `
      --no-wait -o none
}

Write-Host "All $($WorkerCount + 1) VM creation requests submitted." -ForegroundColor Green
