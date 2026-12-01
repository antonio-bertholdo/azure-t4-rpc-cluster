# Benchmark Summary

All measurements were collected on **8 × `Standard_NC4as_T4_v3`** in Azure `centralus` running `llama.cpp` (`ggml` v1.1.1, commit `94be107`) with `-DGGML_CUDA=ON -DGGML_RPC=ON -DCMAKE_CUDA_ARCHITECTURES=75`.

## Model & Runtime Configuration

* **Model:** `Qwen3.8-Flash-Next` (`IQ4_XS`, 3-shard GGUF, 97.48 GB total)
* **Offload:** `-ngl 999` (all layers distributed across local CUDA + 7 RPC workers)
* **Attention & KV Cache:** `-fa on -ctk q8_0 -ctv q8_0`
* **Context Tested:** `32,768` and `131,072` tokens

## 1. Weight Loading & VRAM Utilization

During startup, `llama-node-0` reads the three shards from its local ephemeral NVMe (`/mnt`, 164 GiB available) and streams tensor buffers to `10.0.0.11`–`10.0.0.17:50052`.

* **Sustained internal transmit throughput (`sar -n DEV` on `eth1`):** `209,370 kB/s` (~209 MB/s / 1.67 Gbps)
* **Total load duration (97.5 GB):** ~6–8 minutes
* **Coordinator (`llama-node-0`) VRAM:**
  * At `-c 32768`: `8,049 MiB / 16,384 MiB`
  * At `-c 131072`: `8,987 MiB / 16,384 MiB` (+938 MiB for 4× context expansion)
* **Worker VRAM samples during load:** `node-1: 9,553 MiB / 16,384 MiB`, `node-7: 8,189 MiB / 16,384 MiB`

## 2. Recorded Inference Timings

### Run A — Short Single-Slot Prompt (`-c 32768`, cold warm-up)
* **Prompt:** 72 tokens → `6.01 tok/s`
* **Generation:** 180 tokens → **`15.75 tok/s`**
* **Wall-clock time:** `23.67 s`

### Run B — Long Single-Slot Prompt (`-c 131072`, steady state)
* **Prompt:** 8,801 tokens in `29,140.19 ms` (`3.31 ms/tok`) → **`302.02 tok/s`**
  * Progressive prefill rate: `285.78 tok/s` (2,048 tok) → `295.51 tok/s` (4,096 tok) → `309.26 tok/s` (6,144 tok) → `306.33 tok/s` (8,797 tok)
* **Generation:** 63 tokens in `4,086.62 ms` (`65.91 ms/tok`) → **`15.17 tok/s`**
* **Graph reuse:** `300` graphs reused, `0` reallocations
* **Follow-up turn prefix cache:** `selected slot by LCP similarity, f_sim_best = 0.969, f_keep = 1.000`

### Run C — Two Concurrent Slots (`-c 131072`, `slot 0` + `slot 1` active simultaneously)
* **Prompt (`slot 0`):** 1,908 tokens in `48,323.53 ms` → `39.48 tok/s`
* **Generation (`slot 0`):** 248 tokens in `42,685.58 ms` → `5.79 tok/s`

**Observation:** Inter-node RPC synchronization scales cleanly for single-slot prefill (`302 tok/s`) and single-slot decode (`15+ tok/s`), but degrades sharply under multi-slot concurrency because network round-trips serialize across slots.
