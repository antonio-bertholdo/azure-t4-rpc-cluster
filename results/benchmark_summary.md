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

---

## 5. Controlled Optimization Study: Pipeline Reduction (`8× → 6×`) & Local MTP Speculative Decoding

To evaluate whether reducing Ethernet pipeline hops and amortizing per-token network round-trips improves single-stream throughput **without reducing context (`-c 131072`)**, we ran a deterministic benchmark (`temperature=0.0`, `seed=42`, `max_tokens=256`, identical short `51`-token and medium `5,188`-token coding prompts) across four configurations on the same `centralus` cluster:

* **Draft model:** `Qwen3.8-Flash-Next-Uncensored-MTP-draft.gguf` (`3.9 GiB`), pinned **100% locally on `llama-node-0` (`CUDA0`)** via `--spec-type draft-mtp --spec-draft-device CUDA0 --spec-draft-ngl 999 --spec-draft-n-max 3` so draft generation incurs zero RPC hops.
* **VRAM balance for `6× T4 + MTP`:** Because `77.10 GiB` (target + 128K `Q8_0` KV) + `3.82 GiB` (draft) fits inside `6 × 15.55 GiB` (`93.3 GiB` usable), `--tensor-split 9,14,14,14,14,14` reserves headroom on `CUDA0` (`15,655 / 16,384 MiB` used, `0` graph reallocations).

| Configuration | Active GPUs | Est. Cost/h | Short Decode (`51 → 256`) | Medium Prefill (`5,188 tok`) | Medium Decode (`5,188 → 256`) | End-to-End 5.2K Task | Draft Acceptance (Short / Med) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. `8× T4` Baseline** (no draft) | 8× T4 (128 GiB) | ~\$4.16 | `15.36 tok/s` (`64.9 ms/tok`) | `225.25 tok/s` (`23.03 s`) | `14.42 tok/s` (`69.4 ms/tok`) | `40.91 s` | — |
| **2. `8× T4` + Local `MTP-draft`** | 8× T4 (128 GiB) | ~\$4.16 | **`19.46 tok/s`** (`+26.7%`) | `197.22 tok/s` (`26.31 s`) | `17.25 tok/s` (`+19.6%`) | `41.36 s` | `67.5%` / `56.4%` |
| **3. `6× T4` No Draft** | 6× T4 (96 GiB) | ~\$3.12 (`-25%`) | `16.63 tok/s` (`+8.3%`) | **`305.88 tok/s`** (`+35.8%`) | `15.69 tok/s` (`+8.8%`) | `33.39 s` (`-18.4%`) | — |
| **4. `6× T4` + Local `MTP-draft`** | **6× T4 (96 GiB)** | **~\$3.12 (`-25%`)** | **`18.67 tok/s`** (`+21.5%`) | **`287.02 tok/s`** (`+27.4%`) | **`21.55 tok/s` (`+49.4%`)** | **`30.13 s` (`-26.4%`)** | `54.5%` / **`66.3%`** (`mean len 2.99`) |

### Key Engineering Findings

1. **Fewer GPUs Can Be Faster Over Ethernet:** Dropping from 8× to 6× T4 removes 25% of sequential RPC pipeline hops, increasing 5.2K prompt prefill by **+35.8%** (`225.25 → 305.88 tok/s`) and decode by **+8.3–8.8%**, while cutting hourly cloud cost by **25%**.
2. **Local Speculative Decoding Directly Targets the Ethernet Bottleneck:** Running the 3.9 GiB MTP drafter locally on `CUDA0` costs zero network round-trips per draft token and verifies up to 3 candidate tokens in a single pipeline traversal (`mean len ≈ 2.99–3.02`), pushing peak sustained 3-second decode to **`25.60 tok/s`** and average 5.2K decode to **`21.55 tok/s`** (**+49.4%** over the 8-node baseline).
3. **Zero Context Compromise:** Full `131,072`-token `Q8_0` KV context is preserved on 6× T4 with `--tensor-split 9,14,14,14,14,14` and `--slot-save-path` enabled for warm KV persistence.
