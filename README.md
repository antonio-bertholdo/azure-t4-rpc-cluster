# Distributed LLM Inference Over Commodity Cloud GPUs via `llama.cpp` RPC

An empirical systems study and reproducible deployment artifact for pooling **8 × NVIDIA Tesla T4 (128 GiB aggregate VRAM)** across eight single-GPU Azure VMs (`Standard_NC4as_T4_v3`) using `llama.cpp` RPC over Accelerated Networking.

---

## Abstract

Cloud accounts with regional vCPU quotas below multi-GPU VM thresholds often cannot provision single-node multi-GPU instances (for example, Azure `Standard_NC64as_T4_v3` requires 64 vCPUs, whereas `Standard_NC4as_T4_v3` requires 4 vCPUs). Under a 32-vCPU regional quota, compute is fragmented into eight independent single-GPU nodes of 16 GiB VRAM each—individually insufficient to host ~100 GB quantized weights of 100B+ parameter sparse Mixture-of-Experts (MoE) models.

This repository documents a reproducible method to aggregate those eight isolated GPUs into a single 128 GiB inference pool using `ggml-rpc-server` and `llama-server` over an internal Azure VNet. On a 97.5 GB (`IQ4_XS`) quantization of a 125B-total / 6B-active sparse MoE model (`Qwen3.8-Flash-Next`) with a 131,072-token context window (Flash Attention and `Q8_0` KV cache quantization), the cluster achieves **302.02 tokens/s** prompt evaluation (8,801-token prompt) and **15.17–15.75 tokens/s** single-stream generation, while consuming **8.99 GiB** on the coordinator GPU.

---

## 1. System Architecture

All eight instances run in the same Azure region (`centralus`) on a shared private subnet (`10.0.0.0/24`) with SR-IOV Accelerated Networking enabled. Only the coordinator (`llama-node-0`) exposes the OpenAI-compatible HTTP endpoint (port `8080`, bearer-token protected). The RPC transport port (`50052`) is restricted by Network Security Group (NSG) rules strictly to `10.0.0.0/24`.

```mermaid
flowchart LR
    Client["Client (OpenAI API / Web UI)"] -->|"HTTPS / Bearer Auth (:8080)"| Master["llama-node-0 (Coordinator)<br/>10.0.0.10 · T4 16 GiB · 176 GiB NVMe"]
    subgraph VNet["Azure Private VNet (10.0.0.0/24 · Accelerated Networking)"]
        Master -->|"ggml-rpc (:50052)"| W1["llama-node-1<br/>10.0.0.11 · T4 16 GiB"]
        Master -->|"ggml-rpc (:50052)"| W2["llama-node-2<br/>10.0.0.12 · T4 16 GiB"]
        Master -->|"ggml-rpc (:50052)"| W3["llama-node-3<br/>10.0.0.13 · T4 16 GiB"]
        Master -->|"ggml-rpc (:50052)"| W4["llama-node-4..7<br/>10.0.0.14–17 · 4× T4 16 GiB"]
    end
```

### Hardware & Software Specification

| Component | Specification |
| :--- | :--- |
| Cloud Instance | 8 × Azure `Standard_NC4as_T4_v3` (32 vCPUs total) |
| Per-Node Hardware | 4 vCPUs (AMD EPYC 7V12), 28 GiB RAM, 1 × NVIDIA Tesla T4 (16 GiB GDDR6, `sm_75`), 176 GiB local NVMe (`/mnt`) |
| Aggregate Cluster Pool | 32 vCPUs, 224 GiB RAM, **128 GiB VRAM** |
| OS & Drivers | `microsoft-dsvm:ubuntu-hpc:2404:latest` (Ubuntu 24.04 LTS, CUDA 12.x, NVIDIA drivers preinstalled) |
| Inference Engine | `llama.cpp` (`ggml` v1.1.1, commit `94be107`), built with `-DGGML_CUDA=ON -DGGML_RPC=ON -DCMAKE_CUDA_ARCHITECTURES=75` |
| Workload | `Qwen3.8-Flash-Next` (`IQ4_XS`, 3-shard GGUF, 97.48 GB on disk; ~125B total / 6B active parameters) |
| Serving Flags | `-ngl 999 -c 131072 -fa on -ctk q8_0 -ctv q8_0` |

### Build & Deployment Engineering Notes

1. **Architecture-Specific Compilation (`sm_75`):** Passing `-DCMAKE_CUDA_ARCHITECTURES=75` limits NVCC code generation to Turing (`Tesla T4`), avoiding compilation of unrelated architectures.
2. **Single-Build Binary Distribution:** Rather than compiling CUDA kernels independently on all eight 4-vCPU nodes, binaries (`llama-server` and `ggml-rpc-server`) and shared libraries (`libggml-cuda.so`, `libggml-rpc.so`) are compiled once on `llama-node-0` and distributed over the internal VNet to `llama-node-1..7` in ~25 seconds.
3. **Target Naming in Recent `llama.cpp`:** Current `llama.cpp` releases expose the RPC worker binary under CMake target `ggml-rpc-server` (replacing the legacy `rpc-server` target).
4. **Ephemeral NVMe Storage:** Model shards (97.5 GB) are stored on the local temporary NVMe mount (`/mnt`, 164 GiB usable), avoiding managed disk charges while providing fast sequential reads during model distribution.

---

## 2. Empirical Results

All measurements were recorded live on `centralus` across the 8-node cluster after full layer offload (`-ngl 999`). Detailed run logs are summarized in [`results/benchmark_summary.md`](results/benchmark_summary.md).

### Model Distribution & Memory Footprint

| Metric | Observed Value |
| :--- | :--- |
| Internal VNet weight streaming (`eth1`) | ~209 MB/s (~1.7 Gbps sustained) |
| Full 97.5 GB cluster load time | ~6–8 minutes |
| Coordinator GPU VRAM (`-c 32768`) | 8,049 MiB / 16,384 MiB (49.1%) |
| Coordinator GPU VRAM (`-c 131072`, `Q8_0` KV + Flash Attention) | **8,987 MiB / 16,384 MiB (54.9%)** |
| Worker GPU VRAM (sampled `node-1` / `node-7` during load) | 8,189–9,553 MiB / 16,384 MiB |

Quadrupling the context window from 32,768 to 131,072 tokens increased coordinator VRAM usage by only **938 MiB**, reflecting the small KV cache footprint of sparse attention combined with `Q8_0` KV quantization and Flash Attention.

### Inference Throughput

| Workload | Context / Prompt | Prompt Eval (tok/s) | Generation (tok/s) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Short prompt (single slot, warm-up) | 72 prompt / 180 gen | 6.01 | **15.75** | First request after 32K boot |
| Long prompt (single slot, 128K server) | 8,801 prompt / 63 gen | **302.02** | **15.17** | 28.72 s prefill; 0 graph reallocs |
| Concurrent 2-slot contention (`slot 0` + `slot 1`) | 1,908 prompt / 248 gen | 39.48 | 5.79 | Bandwidth/RPC contention across parallel slots |

Additionally, `llama-server` slot matching achieved **96.9% LCP prefix-cache similarity (`f_sim_best = 0.969`, `f_keep = 1.000`)** on multi-turn agentic sessions, eliminating redundant prompt re-evaluation across consecutive turns.

---

## 3. Trade-Offs and Limitations

* **Inter-Node RPC Overhead vs. Single-Node Multi-GPU:** Pipeline-parallel execution over Ethernet introduces per-layer network round-trips. While sparse MoE models (6B active parameters) remain interactive (~15 tok/s) because compute and activation payloads per token are small, dense 70B+ models incur higher latency penalties compared to NVLink or PCIe multi-GPU hosts.
* **Slot Contention:** Running multiple concurrent requests degrades per-slot generation throughput significantly (from ~15.2 tok/s down to ~5.8 tok/s under 2-slot contention). For single-user interactive workloads, keeping concurrency at 1 slot yields the best latency.
* **Cost Efficiency:** At roughly \$0.52/hour per `Standard_NC4as_T4_v3` in `centralus`, an 8-node cluster costs approximately **\$4.16/hour** on-demand. This topology is primarily justified when utilizing cloud credits or working within strict per-family quota caps rather than out-of-pocket hourly billing.
* **Ephemeral `/mnt` Persistence:** Deallocating the VMs wipes `/mnt`; model shards must be re-downloaded upon restart (~4–5 minutes at ~200–330 MiB/s from CDN).

---

## 4. Reproducibility

### Prerequisites
* Azure CLI (`az`) authenticated to a subscription with `>= 32` vCPUs in `Standard NCASv3_T4 Family` (e.g., `centralus`).
* An SSH key pair (`~/.ssh/id_azure_llama` / `.pub`).

### Step-by-Step Deployment

```powershell
# 1. Provision VNet, NSG (port 50052 restricted to 10.0.0.0/24), and 8x NC4as_T4_v3
.\scripts\provision_cluster.ps1 -ResourceGroup rg-llama-cluster -Location centralus -SshPubKey ~/.ssh/id_azure_llama.pub

# 2. Once llama-node-0 completes compilation, distribute binaries and start all 7 RPC workers
scp -i ~/.ssh/id_azure_llama ./scripts/deploy_workers.sh azureuser@<MASTER_PUBLIC_IP>:/tmp/
ssh -i ~/.ssh/id_azure_llama azureuser@<MASTER_PUBLIC_IP> "chmod +x /tmp/deploy_workers.sh && /tmp/deploy_workers.sh"

# 3. Download GGUF shards to /mnt/models and start llama-master.service (-c 131072)
scp -i ~/.ssh/id_azure_llama ./scripts/start_master.sh azureuser@<MASTER_PUBLIC_IP>:/tmp/
ssh -i ~/.ssh/id_azure_llama azureuser@<MASTER_PUBLIC_IP> "API_KEY=REPLACE_WITH_YOUR_API_KEY bash /tmp/start_master.sh"

# 4. Run throughput benchmark
python .\scripts\benchmark.py --url http://<MASTER_PUBLIC_IP>:8080/v1/chat/completions --api-key REPLACE_WITH_YOUR_API_KEY
```

### Teardown (Cost Control)

```powershell
# Delete all cluster resources immediately
.\scripts\teardown.ps1 -ResourceGroup rg-llama-cluster -Mode delete
```

---

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── .gitignore
├── docs/
│   └── architecture.md        # Network isolation, RPC topology, and memory layout notes
├── results/
│   └── benchmark_summary.md   # Raw timing tables and VRAM measurements
└── scripts/
    ├── provision_cluster.ps1  # End-to-end Azure VNet, NSG, and 8-VM provisioning
    ├── cloud_init_master.sh   # Master node CUDA/RPC build bootstrap
    ├── deploy_workers.sh      # VNet binary distribution and systemd setup for 7 workers
    ├── start_master.sh        # llama-server systemd service launcher (128K context)
    ├── benchmark.py           # OpenAI-compatible latency and throughput benchmark
    └── teardown.ps1           # Safe deallocation or full resource-group deletion
```

---

## License

Released under the [MIT License](LICENSE).
