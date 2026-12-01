# Benchmark Summary

All measurements were collected passively on **8 × `Standard_NC4as_T4_v3`** in Azure `centralus` running `llama.cpp` (`ggml` v1.1.1, commit `94be107`) built with `-DGGML_CUDA=ON -DGGML_RPC=ON -DCMAKE_CUDA_ARCHITECTURES=75`.

## Model & Runtime Configuration

* **Model:** `Qwen3.8-Flash-Next` (`IQ4_XS`, 3-shard GGUF, 97.48 GB total on `/mnt` NVMe)
* **Offload:** `-ngl 999` (all layers distributed across local CUDA + 7 RPC workers)
* **Attention & KV Cache:** `-fa on -ctk q8_0 -ctv q8_0`
* **Configured Context (`-c`):** `131,072` tokens

---

## 1. Per-Node VRAM Allocation & Inter-Node SR-IOV RTT

Measured during active 128K-configured serving (`ping -c 10 -i 0.1` from `10.0.0.10` to each worker over Accelerated Networking):

| Node | Private IP | VRAM Used / Total | Temp | Power Draw | RTT min / avg / max / mdev (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `llama-node-0` | `10.0.0.10` | `9,017 / 16,384 MiB` | 40 °C | 48.21 W | `0.000` (local coordinator) |
| `llama-node-1` | `10.0.0.11` | `11,077 / 16,384 MiB` | 38 °C | 25.77 W | `0.779 / 0.866 / 0.958 / 0.044` |
| `llama-node-2` | `10.0.0.12` | `9,887 / 16,384 MiB` | 45 °C | 28.25 W | `0.773 / 0.872 / 1.003 / 0.077` |
| `llama-node-3` | `10.0.0.13` | `9,733 / 16,384 MiB` | 42 °C | 28.17 W | `0.600 / 0.723 / 0.879 / 0.076` |
| `llama-node-4` | `10.0.0.14` | `9,887 / 16,384 MiB` | 42 °C | 27.31 W | `0.671 / 0.798 / 0.987 / 0.096` |
| `llama-node-5` | `10.0.0.15` | `9,733 / 16,384 MiB` | 39 °C | 26.27 W | `0.467 / 0.607 / 0.742 / 0.076` |
| `llama-node-6` | `10.0.0.16` | `9,887 / 16,384 MiB` | 39 °C | 42.04 W | `0.480 / 0.658 / 0.841 / 0.124` |
| `llama-node-7` | `10.0.0.17` | `9,733 / 16,384 MiB` | 41 °C | 25.97 W | `0.679 / 0.840 / 1.101 / 0.125` |

* **Aggregate Allocated VRAM:** `78,954 MiB` (`77.10 GiB` / `128.00 GiB` total = `60.2%`)
* **Mean Coordinator-to-Worker RTT:** `0.766 ms` (all seven links `< 1.11 ms` max)
* **Sustained Model-Load VNet Throughput (`eth1`):** `209,370 kB/s` (~209 MB/s)

---

## 2. Prefill & Prefix-Cache Performance

* **Cold large-prompt prefill (`8,801` tokens, single slot):** `29,140.19 ms` (`3.31 ms/tok` → **`302.02 tok/s`**)
  * Chunk progression: `285.78 tok/s` @ 2,048 → `295.51 tok/s` @ 4,096 → `309.26 tok/s` @ 6,144 → `306.33 tok/s` @ 8,797
* **10.4K prefill (`10,414` tokens, single slot):** `38,476.72 ms` (`3.69 ms/tok` → **`270.66 tok/s`**)
* **Incremental multi-turn prefill (`3,280` new tokens at `76.3K` total context):** `23,279.94 ms` (`7.10 ms/tok` → **`140.89 tok/s`**)
* **Slot LCP prefix-cache reuse:** `f_sim_best = 0.969 (> 0.100 thold), f_keep = 1.000`, `0` graph reallocations across turns.

---

## 3. Single-Slot Decode Scaling (`105` → `76,266` Tokens, Representative Checkpoints from $N = 49$ Runs)

| Active Context (`n_tokens`) | Generated Tokens | Decode Speed (`tok/s`) | Per-Token Latency (`ms/tok`) |
| :---: | :---: | :---: | :---: |
| `105` | `53` | `15.79` | `63.34` |
| `251` | `180` | `15.75` | `63.49` |
| `8,863` | `63` | `15.17` | `65.91` |
| `10,574` | `161` | `14.09` | `70.96` |
| `12,202` | `142` | `14.02` | `71.32` |
| `18,813` | `301` | `12.79` | `78.18` |
| `25,247` | `549` | `11.95` | `83.66` |
| `32,611` | `547` | `11.13` | `89.84` |
| `40,363` | `326` | `10.43` | `95.83` |
| `44,185` | `221` | `10.10` | `99.04` |
| `47,404` | `322` | `9.79` | `102.11` |
| `52,436` | `969` | `9.41` | `106.21` |
| `59,237` | `477` | `8.96` | `111.63` |
| `64,461` | `322` | `8.66` | `115.45` |
| `69,579` | `2,823` | `8.39` | `119.26` |
| `72,199` | `1,572` | `8.20` | `121.90` |
| `76,117` | `3,238` | `8.03` | `124.59` |
| `76,266` | `111` | `8.09` | `123.55` |

---

## 4. Multi-Slot Contention

* **Two concurrent active slots (`slot 0` + `slot 1`):**
  * `slot 0` (`1,908` prompt / `248` gen): `39.48 tok/s` prefill, **`5.79 tok/s`** decode (`172.82 ms/tok`)
  * `slot 1` (`8,143` prompt / `243` gen): `121.75 tok/s` prefill, `11.93 tok/s` decode (partially non-overlapping window)
