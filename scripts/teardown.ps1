param(
    [string]$ResourceGroup = "rg-llama-cluster",
    [ValidateSet("deallocate", "delete")]
    [string]$Mode = "delete"
)

if ($Mode -eq "deallocate") {
    Write-Host "Deallocating all VMs in $ResourceGroup (stops GPU compute billing)..." -ForegroundColor Yellow
    $ids = az vm list -g $ResourceGroup --query "[].id" -o tsv
    if ($ids) {
        az vm deallocate --ids $ids --no-wait
    }
} else {
    Write-Host "Deleting resource group $ResourceGroup and all associated resources..." -ForegroundColor Red
    az group delete -n $ResourceGroup --yes --no-wait
}
