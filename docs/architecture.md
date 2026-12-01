# Cluster Architecture and Network Isolation

## 1. Motivation: Fragmented Regional vCPU Quotas

On Microsoft Azure, the `NCasT4_v3` series exposes four VM sizes:

| SKU | vCPUs | RAM | GPUs | VRAM |
| :--- | :---: | :---: | :---: | :---: |
| `Standard_NC4as_T4_v3` | 4 | 28 GiB | 1 × Tesla T4 | 16 GiB |
| `Standard_NC8as_T4_v3` | 8 | 56 GiB | 1 × Tesla T4 | 16 GiB |
| `Standard_NC16as_T4_v3` | 16 | 110 GiB | 1 × Tesla T4 | 16 GiB |
| `Standard_NC64as_T4_v3` | 64 | 440 GiB | 4 × Tesla T4 | 64 GiB |

Because there is no 32-vCPU multi-GPU SKU in this family, a subscription capped at 32 vCPUs can only allocate single-GPU VMs. Pooling eight `Standard_NC4as_T4_v3` nodes recovers 128 GiB of aggregate VRAM—twice the VRAM of a single `NC64as_T4_v3`—at the cost of inter-node Ethernet RPC overhead.

## 2. Network Security & Topology

* **Private Subnet:** All eight nodes are attached to `10.0.0.0/24` with static private IPs (`10.0.0.10` for the coordinator, `10.0.0.11`–`10.0.0.17` for the seven RPC workers).
* **Accelerated Networking:** Enabled (`--accelerated-networking true`) on every NIC to bypass host virtual switching via SR-IOV.
* **RPC Isolation:** `ggml-rpc-server` does not implement built-in authentication. Port `50052/tcp` is allowed exclusively from source CIDR `10.0.0.0/24` in the Azure NSG and blocked from the public internet.
* **Public API Protection:** `llama-server` binds to port `8080/tcp` on `llama-node-0` with `--api-key` bearer authentication enabled. For production or extended sessions, placing an SSH tunnel or reverse proxy with TLS in front of port `8080` is recommended.

## 3. Binary Distribution Strategy

Each `Standard_NC4as_T4_v3` node has only 4 vCPUs, so compiling `llama.cpp` with CUDA kernels (`-DGGML_CUDA=ON -DGGML_RPC=ON -DCMAKE_CUDA_ARCHITECTURES=75`) takes roughly 15–18 minutes per VM. Since all eight VMs use the identical `microsoft-dsvm:ubuntu-hpc:2404:latest` image and identical Turing GPUs (`sm_75`), compiling both `llama-server` and `ggml-rpc-server` once on `llama-node-0` and distributing `/opt/llama.cpp/build/bin` via `scp` over the internal VNet brings all seven workers online in under 30 seconds.
