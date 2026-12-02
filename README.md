# Distributed LLM Inference Over Commodity Cloud GPUs via `llama.cpp` RPC

An empirical systems study and reproducible deployment artifact for pooling **8 × NVIDIA Tesla T4 (128 GiB aggregate VRAM)** across eight single-GPU Azure VMs (`Standard_NC4as_T4_v3`) using `llama.cpp` RPC over SR-IOV Accelerated Networking.

---

## Abstract

Cloud accounts with regional vCPU quotas below multi-GPU VM thresholds often cannot provision single-node multi-GPU instances (for example, Azure `Standard_NC64as_T4_v3` requires 64 vCPUs, whereas `Standard_NC4as_T4_v3` requires 4 vCPUs). Under a 32-vCPU regional quota, compute is fragmented into eight independent single-GPU nodes of 16 GiB VRAM each—individually insufficient to host ~100 GB quantized weights of 100B+ parameter sparse Mixture-of-Experts (MoE) models.

This repository documents a reproducible method to aggregate those eight isolated GPUs into a single 128 GiB inference pool using `ggml-rpc-server` and `llama-server` over an internal Azure VNet (`0.61–0.87 ms` mean inter-node RTT). Across **49 continuous single-slot runs** spanning **105 to 76,266 active context tokens** on a 97.5 GB (`IQ4_XS`) quantization of `Qwen3.8-Flash-Next` (~125B total / 6B active parameters, `-c 131072`, Flash Attention, `Q8_0` KV cache), the cluster achieves **302.02 tokens/s** prompt prefill and sustains **15.79 tokens/s** decode at short context down to **8.09 tokens/s** at **76.3K tokens** (`63.3 → 123.6 ms/token` linear scaling).

---

## 1. System Architecture

All eight instances run in the same Azure region (`centralus`) on a shared private subnet (`10.0.0.0/24`) with SR-IOV Accelerated Networking enabled. Only the coordinator (`llama-node-0`) exposes the OpenAI-compatible HTTP endpoint (port `8080`, bearer-token protected). The RPC transport port (`50052`) is restricted by Network Security Group (NSG) rules strictly to `10.0.0.0/24`.

```mermaid
flowchart LR
    Client["Client (OpenAI API / Web UI)"] -->|"HTTP / Bearer Auth (:8080)"| Master["llama-node-0 (Coordinator)<br/>10.0.0.10 · T4 16 GiB · 176 GiB NVMe"]
    subgraph VNet["Azure Private VNet (10.0.0.0/24 · SR-IOV Accelerated Networking · 0.61–0.87 ms RTT)"]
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

1. **Architecture-Specific Compilation (`sm_75`):** Passing `-DCMAKE_CUDA_ARCHITECTURES=75` restricts NVCC code generation to Turing (`Tesla T4`), skipping unused GPU generations.
2. **Single-Build Binary Distribution:** Rather than compiling CUDA kernels independently on all eight 4-vCPU nodes, binaries (`llama-server` and `ggml-rpc-server`) and shared libraries (`libggml-cuda.so`, `libggml-rpc.so`) are built once on `llama-node-0` and distributed over the internal VNet to `llama-node-1..7` in ~25 seconds.
3. **Target Naming in Recent `llama.cpp`:** Current `llama.cpp` releases build the RPC daemon under CMake target `ggml-rpc-server` (replacing the older `rpc-server` target name).
4. **Ephemeral NVMe Storage:** Model shards (97.5 GB) reside on the temporary local NVMe mount (`/mnt`, 164 GiB usable), avoiding managed disk charges while sustaining high sequential read throughput during weight distribution.

---

## 2. Empirical Results

All measurements were recorded live on `centralus` across the 8-node cluster (`-ngl 999 -c 131072 -fa on -ctk q8_0 -ctv q8_0`). Full raw tables are available in [`results/benchmark_summary.md`](results/benchmark_summary.md).

### Per-Node VRAM Balance & Sub-Millisecond VNet Latency

![Per-Node VRAM and VNet RTT](assets/cluster_vram_rtt.svg)

| Node | Private IP | Role | Allocated VRAM | Utilization | Temp / Power | Mean RTT from `node-0` (min / max) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `llama-node-0` | `10.0.0.10` | Coordinator | `9,017 MiB` (`8.81 GiB`) | 55.0% | 40 °C / 48.2 W | local (`0.000 ms`) |
| `llama-node-1` | `10.0.0.11` | RPC Worker | `11,077 MiB` (`10.82 GiB`) | 67.6% | 38 °C / 25.8 W | `0.866 ms` (`0.779 / 0.958 ms`) |
| `llama-node-2` | `10.0.0.12` | RPC Worker | `9,887 MiB` (`9.66 GiB`) | 60.3% | 45 °C / 28.3 W | `0.872 ms` (`0.773 / 1.003 ms`) |
| `llama-node-3` | `10.0.0.13` | RPC Worker | `9,733 MiB` (`9.50 GiB`) | 59.4% | 42 °C / 28.2 W | `0.723 ms` (`0.600 / 0.879 ms`) |
| `llama-node-4` | `10.0.0.14` | RPC Worker | `9,887 MiB` (`9.66 GiB`) | 60.3% | 42 °C / 27.3 W | `0.798 ms` (`0.671 / 0.987 ms`) |
| `llama-node-5` | `10.0.0.15` | RPC Worker | `9,733 MiB` (`9.50 GiB`) | 59.4% | 39 °C / 26.3 W | `0.607 ms` (`0.467 / 0.742 ms`) |
| `llama-node-6` | `10.0.0.16` | RPC Worker | `9,887 MiB` (`9.66 GiB`) | 60.3% | 39 °C / 42.0 W | `0.658 ms` (`0.480 / 0.841 ms`) |
| `llama-node-7` | `10.0.0.17` | RPC Worker | `9,733 MiB` (`9.50 GiB`) | 59.4% | 41 °C / 26.0 W | `0.840 ms` (`0.679 / 1.101 ms`) |
| **Cluster Total** | — | **8 × Tesla T4** | **`78,954 MiB` (`77.10 GiB`)** | **60.2%** | — | **`0.766 ms` mean inter-node RTT** |

*(Note: In `Qwen3.8-Flash-Next`, per-layer embedding tables remain memory-mapped on host RAM while transformer and MoE expert tensors occupy 77.10 GiB across the eight GPUs, leaving ~50.9 GiB of aggregate VRAM headroom).*

### Long-Context Scaling (`105` → `76,266` Tokens, $N = 49$ Runs)

![Context Scaling Curve](assets/context_scaling.svg)

| Active Context (`n_tokens`) | Decode Throughput (`tok/s`) | Inter-Token Latency (`ms/tok`) | Regime / Notes |
| :---: | :---: | :---: | :--- |
| `105` | **15.79** | `63.34` | Baseline RPC + compute floor |
| `8,863` | **15.17** | `65.91` | **302.02 tok/s** prompt prefill (`8,801` tokens in `29.14 s`) |
| `12,202` | **14.02** | `71.32` | Prefix cache active (`f_sim_best = 0.969`) |
| `25,247` | **11.95** | `83.66` | Quarter-window depth |
| `32,611` | **11.13** | `89.84` | 32K context mark |
| `47,404` | **9.79** | `102.11` | Mid-window depth |
| `64,461` | **8.66** | `115.45` | 64K context mark |
| `76,266` | **8.09** | `123.55` | 76.3K active context (`0` graph reallocations) |

Per-token decode latency grows linearly with context depth ($\approx 63.3\text{ ms} + 0.79\text{ ms/1K tokens}$): the constant $63.3\text{ ms}$ term reflects sequential pipeline-parallel RPC round-trips plus 6B active MoE compute, while the shallow $0.79\text{ ms/1K}$ slope reflects `Q8_0` Flash Attention KV reads distributed across the eight Turing GPUs.

### Optimization Study: Fewer Hops (`8× → 6× T4`) + Local MTP Speculative Decoding

Because inter-node Ethernet hops dominate single-slot latency, we benchmarked two targeted optimizations on the exact same `centralus` cluster (`temperature=0.0`, `seed=42`, full `-c 131072` preserved): **(1)** shrinking the pipeline from 8 to 6 T4s (96 GiB) to eliminate 25% of RPC hops and VM cost, and **(2)** pinning the `3.9 GiB` `Qwen3.8-Flash-Next-Uncensored-MTP-draft.gguf` drafter **100% locally on `CUDA0`** (`--spec-type draft-mtp --spec-draft-device CUDA0 --spec-draft-n-max 3 --tensor-split 9,14,14,14,14,14`).

![Before and After Optimization Study](assets/optimization_before_after.svg)

| Configuration | Active GPUs | Est. Cost/h | Short Decode (`51 → 256`) | Medium Prefill (`5.2K tok`) | Medium Decode (`5.2K → 256`) | End-to-End 5.2K Task |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`8× T4` Baseline** (no draft) | 8× T4 (128 GiB) | ~\$4.16 | `15.36 tok/s` | `225.25 tok/s` | `14.42 tok/s` | `40.91 s` |
| **`8× T4` + Local `MTP-draft`** | 8× T4 (128 GiB) | ~\$4.16 | **`19.46 tok/s`** (`+26.7%`) | `197.22 tok/s` | `17.25 tok/s` (`+19.6%`) | `41.36 s` |
| **`6× T4` No Draft** | 6× T4 (96 GiB) | ~\$3.12 (`-25%`) | `16.63 tok/s` (`+8.3%`) | **`305.88 tok/s`** (`+35.8%`) | `15.69 tok/s` (`+8.8%`) | `33.39 s` |
| **`6× T4` + Local `MTP-draft`** | **6× T4 (96 GiB)** | **~\$3.12 (`-25%`)** | **`18.67 tok/s`** (`+21.5%`) | **`287.02 tok/s`** (`+27.4%`) | **`21.55 tok/s` (`+49.4%`)** | **`30.13 s` (`-26.4%`)** |

Combining `6× T4` with a local `CUDA0` MTP drafter delivers **+49.4% higher decode throughput** (`14.42 → 21.55 tok/s`, peaking at **`25.60 tok/s`**), **+27.4% faster prefill**, and **25% lower hourly cloud cost** with zero reduction in the 128K context window.

---

## 3. Trade-Offs and Limitations

* **Inter-Node RPC Overhead vs. Single-Node Multi-GPU:** Pipeline-parallel execution over Ethernet introduces per-layer network round-trips (~`0.77 ms` ICMP RTT). Sparse MoE models (6B active parameters) remain interactive (`8–16 tok/s` up to 76K tokens) because per-token activation payloads and FLOPs are small; dense 70B+ models incur steeper latency penalties relative to NVLink or single-host PCIe topologies.
* **Multi-Slot Contention:** Concurrent requests serialize across RPC round-trips. Under simultaneous 2-slot execution, single-slot decode dropped from `15.17 tok/s` to `5.79 tok/s`. Single-slot execution (`-np 1` or sequential client queueing) is recommended for interactive agent loops.
* **Cost Efficiency:** At roughly \$0.52/hour per `Standard_NC4as_T4_v3` in `centralus`, an 8-node cluster costs approximately **\$4.16/hour** on-demand. This architecture makes sense primarily when utilizing cloud credits or operating under strict per-SKU vCPU quota caps.
* **Ephemeral `/mnt` Storage:** Deallocating the VMs clears `/mnt`; GGUF shards must be re-fetched upon restart (~4–5 minutes at `200–330 MiB/s`).

---

## 4. Reproducibility

### Prerequisites
* Azure CLI (`az`) authenticated to a subscription with `>= 32` vCPUs in `Standard NCASv3_T4 Family`.
* An SSH key pair (`~/.ssh/id_azure_llama` / `.pub`).

### Deployment (Linux / macOS / WSL Bash)

```bash
# 1. Provision VNet, NSG (port 50052 restricted to 10.0.0.0/24), and 8x NC4as_T4_v3
bash ./scripts/provision_cluster.sh ~/.ssh/id_azure_llama.pub

# 2. Once llama-node-0 completes compilation, distribute binaries and start all 7 RPC workers
scp -i ~/.ssh/id_azure_llama ./scripts/deploy_workers.sh azureuser@<MASTER_PUBLIC_IP>:/tmp/
ssh -i ~/.ssh/id_azure_llama azureuser@<MASTER_PUBLIC_IP> "chmod +x /tmp/deploy_workers.sh && /tmp/deploy_workers.sh"

# 3. Place GGUF shards in /mnt/models and start llama-master.service (-c 131072)
scp -i ~/.ssh/id_azure_llama ./scripts/start_master.sh azureuser@<MASTER_PUBLIC_IP>:/tmp/
ssh -i ~/.ssh/id_azure_llama azureuser@<MASTER_PUBLIC_IP> "API_KEY=REPLACE_WITH_YOUR_API_KEY bash /tmp/start_master.sh"

# 4. Run throughput benchmark
python3 ./scripts/benchmark.py --url http://<MASTER_PUBLIC_IP>:8080/v1/chat/completions --api-key REPLACE_WITH_YOUR_API_KEY
```

*(PowerShell equivalents for Windows are provided in `scripts/provision_cluster.ps1` and `scripts/teardown.ps1`.)*

### Teardown (Cost Control)

```bash
az group delete -n rg-llama-cluster --yes --no-wait
```

---

## Repository Structure

```text
.
├── README.md
├── CITATION.cff               # GitHub citation metadata (BibTeX / APA)
├── LICENSE
├── .gitignore
├── assets/
│   ├── cluster_vram_rtt.svg   # Per-node VRAM allocation & SR-IOV VNet RTT figure
│   └── context_scaling.svg    # 49-run decode throughput & latency curve (0.1K–76.3K tokens)
├── docs/
│   └── architecture.md        # Network isolation, RPC topology, and binary distribution notes
├── results/
│   └── benchmark_summary.md   # Full VRAM, RTT, prefill, and long-context scaling tables
└── scripts/
    ├── provision_cluster.sh   # Bash Azure VNet, NSG, and 8-VM provisioning
    ├── provision_cluster.ps1  # PowerShell Azure VNet, NSG, and 8-VM provisioning
    ├── cloud_init_master.sh   # Coordinator node CUDA sm_75 + RPC build bootstrap
    ├── deploy_workers.sh      # VNet binary distribution and systemd setup for 7 workers
    ├── start_master.sh        # llama-server systemd service launcher (128K context)
    ├── benchmark.py           # OpenAI-compatible latency and throughput benchmark
    └── teardown.ps1           # Safe deallocation or full resource-group deletion
```

---

## Attribution

This repository contains only deployment scripts and benchmark records; no model weights or upstream binaries are redistributed. The experiments reported here rely on:

* **Base model:** [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) by the Qwen Team (Alibaba Cloud), subject to its upstream model license.
* **Quantized GGUF artifact:** [orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF) (`IQ4_XS`, 3 shards), published under Apache-2.0.
* **Inference engine:** [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (`ggml` v1.1.1, commit `94be107`), licensed under MIT.

---

## Citation

```bibtex
@software{bertholdo2026azuret4rpc,
  author  = {antonio-bertholdo},
  title   = {Distributed LLM Inference Over Commodity Cloud GPUs via llama.cpp RPC},
  year    = {2026},
  url     = {https://github.com/antonio-bertholdo/azure-t4-rpc-cluster},
  license = {MIT}
}
```

---

## License

Released under the [MIT License](LICENSE).
