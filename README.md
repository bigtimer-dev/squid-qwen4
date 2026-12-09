# squid-qwen4

A high-performance, zero-dependency Zig + CUDA + AVX-512 VNNI inference engine built specifically for **`Qwen/Qwen4-35B-A3B`** (and **`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`**) on **8 GB VRAM consumer laptops** (tested on **NVIDIA RTX 4060 Laptop 8 GB `sm_89` + AMD Ryzen 9 8945HS + 32 GB DDR5 + NVMe SSD**).

- **`142–196 tok/s` speculative decode with native DFlash 2 (`RadixArk/Qwen4-35B-A3B-Dflash2`)** (`196.2 tok/s` median on 40 HumanEval coding tasks @ `38/40 = 95.0%` pass@1, `147–175 tok/s` math, **`141.7–153.0 tok/s` across `8K–64K` (`+75–93%` vs MTP 1)**, lossless **Block Verification** lifting stochastic `T=1.0` `+6.0%` & `OBLITERATED` `+4.1%`) via 2-stage `cp.async` double-buffered + fused `mma.sync.m16n8k16` Tensor Core NVFP4 kernels in only **`159 MiB` VRAM**, keeping `3,095` cached host experts; or **`~100 tok/s`** with built-in host-MoE MTP + Prompt Lookup (`71.45 tok/s` raw no-spec)
- **`141.7–153.0 tok/s` DFlash 2 (`77–81 tok/s` MTP) decode & `1,203–1,293 tok/s` Ada `sm_89` FP8 Tensor Core prefill across `8K–64K`** (`64K` prefill in **`54.5 s`** — via per-token row-scaled `cublasLtMatmul` FP8 E4M3 prefill, `B=2048` aliased scratch, 64-slot ring-buffered PCIe staging, and `mma.sync.m16n8k16` Tensor Core QSA indexer + attention)
- **Exact `121,716`-token (93% ctx) & `106,358`-token dual-needle retrieval** (`1,041.9 tok/s` prefill at `121.7K` in `116.8 s`, `67.3–69.9 tok/s` decode; `2/2` exact recall verified on stock, OBLITERATED, and FP8 prefill)
- **`27×` faster multi-turn TTFT (`4,689 ms → 166 ms`)** via zero-VRAM 16-slot LRU **PrefixStore** (`2 GiB` host RAM default + optional `--cache-dir` atomic `.q4kv` disk persistence with `7.1×` warm cross-restart restore)
- **`12.1 s` cold startup** on `chattr +C` nocow Btrfs (`~19–20 s` on compressed Btrfs) via disk-cached pre-quantized NVFP4 dense & host-MoE MTP arenas + 4-thread `O_DIRECT` host loader
- **Zero VRAM / 16 MiB RAM** for Qwen4's **19.07 GiB FP8 Per-Layer Embedding (PLE)** n-gram table via async 4-thread NVMe `pread` overlapped with Layer 0
- **Native Multimodal Vision (0 permanent VRAM)**: 27-layer `qwen4_moe_vision` ViT streamed layer-by-layer through the prefill workspace (`~855 MiB` pinned RAM loaded lazily on first image, `107–184 ms` encode, exact 3D interleaved M-RoPE, PNG/JPEG/WebP, `SQUID_VISION` / `SQUID_IMAGE_MAX_TOKENS`)
- **Native OpenAI-compatible HTTP/1.1 + SSE server** with `reasoning_content`, `reasoning_effort` (`xhigh` / `high` / `low` / `off`), `min_p` / `top_p` / `top_k` sampling, `tools` / `tool_calls`, inline base64 `image_url` vision, automatic system+tools PrefixStore checkpointing, and full `SquidCtl` desktop integration
- **Supports both `Qwen/Qwen4-35B-A3B` and `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`** (surgical BF16 → GPU NVFP4 packer in `tools/pack-qwen4/pack_obliterated.py` sharing NVMe PLE & untouched weights via symlink & Btrfs reflink, `~6.5 GiB` extra disk)

---

## Architecture Highlights

`Qwen/Qwen4-35B-A3B` combines five architectural innovations that make it uniquely well-suited for 8 GB hybrid GPU+CPU+NVMe inference:

1. **40-Layer Hybrid Token Mixer (`30 GDN + 10 QSA`)**
   - **30 Gated DeltaNet (GDN) layers** run a register-resident 128-CTA recurrence kernel (`cuda/qwen4/kernels_gdn.cu`) holding the `128×32` FP32 state in 32 registers/thread across the entire batch `B` — **61.5 MiB total FP32 state for any context up to 1M tokens**, bit-identical between prefill and decode, with 1-centered `RMSNormGated`, `sigmoid(z)` output gating, and zero-copy ping-pong GDN snapshot rollback for speculative verification.
   - **10 Qwen Sparse Attention (QSA) layers** (`16 Q : 2 KV`, `head_dim=256`, partial M-RoPE `64/256` with `theta=1e7`) use **`mma.sync.m16n8k16` Tensor Core prefill indexer + GQA-8 FlashAttention** (sharing `K_pool` tiles across 16 query tokens with zero `__syncthreads()` in the attention loop, **5.65×** faster prefill attention) alongside a **generalized `B=1..8` `24×B`-CTA coalesced warp-per-block MQA indexer** + **`20–32`-CTA split-K FlashDecoding** (`cuda/qwen4/kernels_qsa.cu`) with zero extra VRAM.
2. **4-Stream Hyper-Connections + Layer-1 NVMe PLE**
   - Zero-centered grouped RMSNorm `(1 + w)`, split-K 132-CTA `hc_down_and_inject_nvfp4_k`, and fused `B=1..8` 4-stream HC pre-mix/post-combine (`cuda/qwen4/kernels_hc_ple.cu`).
   - Exact 64-bit Qwen4 n-gram hashing (`cpu/ple_reader.c`, EOS-boundary aware) streams the **19.07 GiB FP8 PLE table** (`160,003,584 × 128`) directly from NVMe with a 16 MiB direct-mapped RAM cache and a 4-thread reader pool pinned to SMT CPUs 9–12, prefetched asynchronously on CPU 8 while the GPU runs Embed + Layer 0.
3. **Native DFlash 2 Block-8 & Host-MoE MTP + Prompt Lookup Speculative Decoding**
   - **DFlash 2 (`--dflash2 <DIR>`, `RadixArk/Qwen4-35B-A3B-Dflash2`)**: 5-layer block-8 diffusion drafter with target taps at layers `[20, 24, 28, 32, 36]`, grouped dynamic 2-tap conv (`G=128`), causal SWA-2048 GQA-8 BF16 KV ring (`10 MiB` VRAM), rank-256 bilinear lattice path selector reading codebooks from zero-copy pinned host RAM (`242.5 MiB` RAM, `0 MiB` VRAM), CUDA-Graph-captured **`1.99 ms`** draft pass (`98,304`-row pruned draft vocab), 2-stage `cp.async` double-buffered + fused pair/triple `mma.sync.m16n8k16` + `prmt.b32` Tensor Core NVFP4 verify (`34.4 ms` at fixed `B=8`), parallel CPU MoE reduction with smart keepalive pausing, **lossless Block Verification** (Sun et al., ICLR 2025 Algorithm 2) for stochastic sampling, confidence-gated discrete adaptive `{2, 7}` verify width (`--dflash2-mode nvfp4|fp8|exact`, `159.2 MiB` total VRAM, `0.17–0.27 s` warm cache load, full `PrefixStore` KV-ring snapshotting), and optional `SQUID_MOE_SPEC_BUDGET=12` opt-in coding turbo knob (`0` = exact default).
   - **Built-in Host-MoE MTP (`--mtp 1`) + Prompt Lookup (`--lookup`)**: Uses Qwen4's built-in 1-layer Multi-Token Prediction (`mtp.*`, 31 tensors, present in both stock and OBLITERATED checkpoints) with **host-resident MTP NVFP4 experts** (`+433 MiB` pinned host RAM, reclaiming `+432 MiB` VRAM for `+256` persistent Target Bank-B slots -> `3,129` cached experts), pruned `98,304`-row draft LM head, and zero-VRAM Prompt Lookup n-gram speculation, verified through zero-spill deduplicated GPU NVFP4 MoE + `B=2..8` split CUDA Graphs with exact zero-copy GDN/PLE/QSA rollback.
4. **Global Top-K VRAM Decode Cache + AVX-512 VNNI CPU MoE**
   - Each NVFP4 expert is only **`1.6875 MiB`** (`hidden=2048`, `inter=512`, dual `es_gate`/`es_up` scales).
   - All 40 target layers + 1 MTP layer of NVFP4 experts (`17.30 GiB`) live in `2 MiB` THP pinned host RAM; **3,095 hottest target experts globally across all 40 layers** (`327` dynamic bulk-post-prefill + zero-stall async EWMA Bank-A slots aliased in the `B=2048` prefill workspace + `2,768` persistent Bank-B slots; `3,129` with `--mtp 1`, `3,255` with `--mtp 0`) are cached in spare VRAM seeded from a 40-prompt multi-domain routing prior (`tools/decode-cache/qwen4-35b-a3b-routing-prior.bin`). Prefill uses per-token row-scaled **Ada `sm_89` FP8 Tensor Core (`cublasLtMatmul`)** dense GEMMs (`SQUID_PREFILL_FP8=1`) and streams uncached experts through a **64-slot ring-buffered async PCIe pipeline** overlapping Bank-B Tensor Core compute with continuous DMA.
   - Uncached experts run concurrently on **8 pinned AVX-512 VNNI `i16` (`vpdpwssd`) threads on CPUs 0–7** (`cpu/cpu_moe_qwen4.c`) with `ExpertGroup` multi-token deduplication and register-resident `M == 2` dual-token accumulation (`rows2_dot_2tok_i16`), overlapped with GPU shared-expert and cached-expert execution inside split CUDA Graphs.
   - Split-K BF16 GEMV (`linear_bf16_split_k`) accelerates small-`N` dense projections (`q_idx`, `k_idx`, `w_idx`, GDN gates), and full-FP32 SwiGLU intermediates (`silu(g) * u`) eliminate FP16 `65,504` outlier overflows at arbitrarily long contexts.
5. **Zero-VRAM Multi-Slot PrefixStore (`src/qwen4/prefix_store.zig`)**
   - 16-slot LRU host-RAM snapshot store (`2,048 MiB` default cap, `SQUID_PREFIX_RAM_MB`) + optional atomic `.q4kv` disk persistence (`--cache-dir` / `SQUID_PREFIX_DIR`), automatically checkpointing shared system prompts and tool definitions across diverging agent turns and concurrent conversations.

---

## Measured Benchmarks (RTX 4060 Laptop 8 GB + Ryzen 9 8945HS)

Default configuration: `--mode nvfp4 --kv q4 --ctx 131072 --dflash2 ~/Work/models/qwen4-35b-a3b-dflash2 --dflash2-mode nvfp4 --dflash2-vocab 98304 --lookup` (or `--mtp 1 --mtp-vocab 98304 --lookup` fallback), `SQUID_QWEN4_VRAM_LAYERS=0` (`3,095` cached experts w/ DFlash 2 or `3,129` w/ MTP, `126 MiB` free VRAM, `~12.1 s` nocow cold load).

### Short-Context Decode (DFlash 2 vs Host-MoE MTP vs No-Spec)
| Workload | Decode Speed | Notes |
| :--- | ---: | :--- |
| **HumanEval Coding (`40` probs, `effort=off`, `--dflash2`)** | **`196.15 tok/s` med** | **`38/40` (`95.0%`) executed pass@1** (`0%` loss); opt-in `SQUID_MOE_SPEC_BUDGET=12`: **`206.25 tok/s` (`39/40`)** |
| Warm GSM8K Math (`effort=high`, `--dflash2`, adaptive `{2,7}`) | **`147.0–164.9 tok/s`** | **`+58% to +77%` vs MTP 1 (`93.09 tok/s`)**; peak **`174.9 tok/s`**; exact BF16 AL=`5.86` (matches RadixArk `5.80`) |
| Warm TypeScript Express CRUD (`effort=off`, `--dflash2`, adaptive `{2,7}`) | **`120.3–139.0 tok/s`** | **`+28% to +48%` vs MTP 1 (`93.85 tok/s`)** |
| `Qwen4-35B-A3B OBLITERATED` (`effort=high`, `T=0.70, min_p=0.08`, `--dflash2`) | **`101.4–112+ tok/s`** | Lossless **Block Verification** (`+4.1%` mean / `+5.8%` AL vs token verify; stock `T=1.0` **`+6.0%`** median) |
| 6-prompt unseen panel median (`--mtp 1 --mtp-vocab 98304 --lookup`) | **`99.70–100.10 tok/s`** | Peak **`104.0–106.1 tok/s`** (`+41.0%` vs `70.75` no-spec) |
| 6-prompt unseen panel median (no-spec baseline, `--mtp 0`) | **`71.45 tok/s`** | Short prefill median **`211.6 ms`** (`-13.8%` vs `245.4 ms`) |
| `Qwen4-35B-A3B OBLITERATED` (`effort=off`, greedy Rust code, `--mtp 1`) | **`100.88 tok/s`** | `96.3%` MTP acc (`dl=1.96`), `12.1 s` nocow cold load |

### Long-Context Scaling (`1K → 122K`, `--ctx 131072` VRAM Q4 KV)
| Context | Prefill (`FP8` TC) | Decode (`--dflash2`) | Decode (`--mtp 1`) | Free VRAM |
| ---: | ---: | ---: | ---: | ---: |
| `1,024` | **`701.8 tok/s`** | **`98.38 tok/s`** (`+27%`) | `77.33 tok/s` | `126 MiB` |
| `8,192` | **`1,292.8 tok/s`** | **`153.02 tok/s`** (`+93%`) | `79.31 tok/s` | `126 MiB` |
| `32,768` | **`1,233.8 tok/s`** | **`146.71 tok/s`** (`+89%`) | `77.77 tok/s` | `126 MiB` |
| `65,536` | **`1,202.8 tok/s`** (`54.5 s`) | **`141.71 tok/s`** (`+75%`) | `80.97 tok/s` | `126 MiB` |
| **`121,716` (93% ctx)** | **`1,041.9 tok/s`** (`116.8 s`) | — | **`67.30 tok/s`** | `126 MiB` |

### Multi-Turn PrefixStore TTFT (`2,335`-token system prompt + diverging user turns)
| Path | Prefill TTFT | Speedup |
| :--- | ---: | ---: |
| Cold prefill (first turn) | `4,689.2 ms` | `1.0×` |
| Warm RAM PrefixStore hit (diverging turn) | **`166.3–172.1 ms`** | **`27.2×–28.2×`** |
| Warm `.q4kv` disk restore (across server restart) | **`660.9 ms`** | **`7.1×` (bit-exact)** |

### Needle-in-a-Haystack Retrieval
| Prompt Length | Mode / KV | Result | Prefill | Decode |
| ---: | :--- | :--- | ---: | ---: |
| `3,050` tokens | `nvfp4` / `q4` | Exact PASS (`GAMMA-1111`) | `371.1 tok/s` | `57.04 tok/s` |
| `6,484` tokens | `nvfp4` / `q4` | Exact PASS (`COBALT-FALCON-74918`) | `273.1 tok/s` | `55.90 tok/s` |
| `16,736` tokens (OBLITERATED) | `nvfp4` / `q4` + `--mtp 1` | **2/2 Exact PASS (35% & 80% depth)** | **`1,029.7 tok/s`** | `72.57 tok/s` (`92.3%` acc) |
| `64,793` tokens | `nvfp4` / `q4` | 3/3 Exact PASS (35% & 80% depth) | `559.9 tok/s` | `56.71 tok/s` |
| **`106,358` tokens** | `nvfp4` / `q4` + `--mtp 1` | **2/2 Exact PASS (35% & 80% depth)** | `502.3 tok/s` | **`69.90 tok/s`** |
| **`121,716` tokens** | `nvfp4` / `q4` + `--mtp 1` | **Dual-needle located (35% & 80% depth)** | **`1,041.9 tok/s`** | **`67.30 tok/s`** |

---

## Build, Pack & Run

### 1. Build (Zig 0.17+ & CUDA Toolkit)
```bash
# RTX 4060 / Ada Lovelace (sm_89, Arch Linux /opt/cuda default; `zig build` already defaults to `-Doptimize=fast`)
zig build -Doptimize=fast -Dcuda-arch=89 -Dcuda-path=/opt/cuda

# Blackwell RTX 5090 (sm_120a)
zig build -Doptimize=fast -Dcuda-arch=120a -Dcuda-path=/usr/local/cuda

# Fast GPU-free unit tests (36/36 golden tokenizer IDs, PLE EOS parity, AVX-512 VNNI vs scalar MoE)
zig build test
```

### 2. Pack the Checkpoints
Download [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) and pack it (~45 s) into a single fast-load safetensors + flat NVMe FP8 PLE file + synthesized `tokenizer.json`:
```bash
python3 tools/pack-qwen4/pack_qwen4.py \
  --src ~/Work/models/qwen4-35b-a3b-nvfp4-hf \
  --dst ~/Work/models/qwen4-35b-a3b-squid
```
Optional — surgically pack [`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED) onto the stock base (streams only the ~18.6 GiB of modified BF16 tensors, GPU-quantizes `L6–L39` `w2` to NVFP4, reflinks unchanged weights including all 31 `mtp.*` tensors, and symlinks the 20.5 GB PLE table):
```bash
python3 tools/pack-qwen4/pack_obliterated.py
```

### 3. Run the OpenAI-Compatible API Server
```bash
# Stock Qwen4-35B-A3B (142-196 tok/s with DFlash 2 NVFP4 + Prompt Lookup + 2 GiB RAM PrefixStore)
SQUID_CPU_MOE=1 SQUID_CPU_MOE_KEEPALIVE=20 SQUID_QWEN4_VRAM_LAYERS=0 \
./zig-out/bin/squid-qwen4 serve ~/Work/models/qwen4-35b-a3b-squid \
  --mode nvfp4 --kv q4 --ctx 131072 --effort high \
  --dflash2 ~/Work/models/qwen4-35b-a3b-dflash2 --dflash2-mode nvfp4 --dflash2-vocab 98304 --lookup \
  --prior tools/decode-cache/qwen4-35b-a3b-routing-prior.bin \
  --host 127.0.0.1 --port 8080

# OBLITERATED Qwen4-35B-A3B (recommended verified sampling: T=0.70, min_p=0.08, top_k=0)
SQUID_CPU_MOE=1 SQUID_CPU_MOE_KEEPALIVE=20 SQUID_QWEN4_VRAM_LAYERS=0 \
./zig-out/bin/squid-qwen4 serve ~/Work/models/qwen4-35b-a3b-obliterated-squid \
  --mode nvfp4 --kv q4 --ctx 131072 --effort high \
  --dflash2 ~/Work/models/qwen4-35b-a3b-dflash2 --dflash2-mode nvfp4 --dflash2-vocab 98304 --lookup \
  --temp 0.70 --top-p 0.95 --min-p 0.08 --top-k 0 \
  --prior tools/decode-cache/qwen4-35b-a3b-routing-prior.bin \
  --host 127.0.0.1 --port 8080
```
*(No DFlash 2 checkpoint downloaded? Replace `--dflash2 ...` with `--mtp 1 --mtp-vocab 98304` to use Qwen4's built-in host-MoE MTP drafter.)*
Or test single prompts / vision / benchmarks / long-context sweeps:
```bash
./zig-out/bin/squid-qwen4 generate ~/Work/models/qwen4-35b-a3b-squid --effort low --mtp 1 --mtp-vocab 98304 --lookup --prompt "Write a lock-free ring buffer in Rust."
./zig-out/bin/squid-qwen4 generate ~/Work/models/qwen4-35b-a3b-squid --effort off --image photo.png --prompt "Describe this image."
./zig-out/bin/squid-qwen4 vision-test ~/Work/models/qwen4-35b-a3b-squid --image photo.png
./zig-out/bin/squid-qwen4 bench ~/Work/models/qwen4-35b-a3b-squid --ctx 131072 --mtp 1 --mtp-vocab 98304 --lookup --runs 3 --prior tools/decode-cache/qwen4-35b-a3b-routing-prior.bin
./zig-out/bin/squid-qwen4 longctx ~/Work/models/qwen4-35b-a3b-squid --ctx 131072 --mtp 1 --mtp-vocab 98304 --prior tools/decode-cache/qwen4-35b-a3b-routing-prior.bin
```

---

## Recommendations

See [USAGE_AND_RECOMMENDATIONS.txt](USAGE_AND_RECOMMENDATIONS.txt) for complete presets, memory budgets, environment variables, and tuning notes:

- **Daily Driver (`<= 128K`):** `--mode nvfp4 --kv q4 --ctx 131072 --effort high --dflash2 ~/Work/models/qwen4-35b-a3b-dflash2 --dflash2-mode nvfp4 --dflash2-vocab 98304 --lookup`, `SQUID_QWEN4_VRAM_LAYERS=0` with `--prior` (**`196 tok/s`** HumanEval coding @ `95%` pass@1, **`142–153 tok/s` @ 8K–64K**, **`1,203–1,293 tok/s`** FP8 prefill @ 8K–64K, `12.1 s` nocow cold load, `27×` multi-turn prefix TTFT, lossless Block Verification, `3,095` cached experts, `126 MiB` free VRAM). Optional `SQUID_MOE_SPEC_BUDGET=12` lifts coding to **`206 tok/s`** (`83/108` exact parity across HumanEval+MMLU-Pro; `0` default = exact). For **`Qwen4-35B-A3B OBLITERATED`**, add `--temp 0.70 --top-p 0.95 --min-p 0.08 --top-k 0`.
- **Fast Instant Reply:** Same as Daily Driver with `--effort off` (`~120–122 tok/s` code, zero thinking delay; for OBLITERATED use `--temp 0.70 --top-p 0.80 --min-p 0 --top-k 20`).
- **High-Precision:** `--mode fp8 --kv bf16 --ctx 65536 --mtp 1 --mtp-vocab 98304 --lookup` (lossless KV + FP8 dense weights + host-MoE MTP).
- **Ultra-Long (`256K–1M`):** Add `--kv-basin` (BasinQSA host-backed cold QSA KV) for `256K+` contexts on 8 GB VRAM.
