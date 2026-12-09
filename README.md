# squid-qwen4

A high-performance, zero-dependency Zig + CUDA + AVX-512 VNNI inference engine built specifically for **`Qwen/Qwen4-35B-A3B`** (and **`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`**) on **8 GB VRAM consumer laptops** (tested on **NVIDIA RTX 4060 Laptop 8 GB `sm_89` + AMD Ryzen 9 8945HS + 32 GB DDR5 + NVMe SSD**).

- **`170–196.7 tok/s` lossless speculative decode across `8K–64K` with native DFlash 2 (`RadixArk/Qwen4-35B-A3B-Dflash2`)** (`196.2 tok/s` median on 40 HumanEval coding tasks @ `38/40 = 95.0%` pass@1, **`188.4–188.9 tok/s`** greedy math, **`164–189 tok/s`** code-edit [`+34%` via 128K Suffix Automaton], **`149–159 tok/s`** repetitive JSONL [`+50%`], **`+13%`** medium-entropy via `B<=8` 1-fork lossless diffusion trees, **`170–196.7 tok/s` across `8K–64K`** [`64K` `+38.8%` vs `141.7`, completely flat!], and **`+16.7%` TVD=0 stochastic** [`122.4 tok/s` 6-prompt mean, `115–126 tok/s` at `T=0.70/min_p=0.08`] via `alpha=0.90` draft calibration + target-support alignment + Traversal Verification) in only **`159 MiB` VRAM**, keeping **`3,115`** cached VRAM experts (`92 MiB` init / `15 MiB` steady free VRAM @ 128K); or **`~100 tok/s`** with built-in host-MoE MTP + Prompt Lookup (`71.45 tok/s` raw no-spec)
- **`170–196.7 tok/s` DFlash 2 (`77–81 tok/s` MTP) decode & `1,263–1,523 tok/s` hybrid Ada `sm_89` FP8 TC + Fiddler CPU+PCIe prefill across `1K–64K`** (`64K` prefill in **`46.51 s`**, down from `54.5 s`; `1K` **`+80%`** to **`1,262.6 tok/s`** — via Fiddler CPU+PCIe hybrid prefill split, per-token row-scaled `cublasLtMatmul` FP8 E4M3 + direct-NVFP4 TC small-`cnt` MoE, window-matched `L+1` cross-layer PCIe prefetch, 64-slot ring-buffered PCIe staging, and lossless Tensor Core split-K QSA indexer + attention)
- **Exact `121,716`-token (93% ctx) & `106,358`-token dual-needle retrieval** (`1,041.9 tok/s` prefill at `121.7K` in `116.8 s`, `67.3–69.9 tok/s` decode; `2/2` exact recall verified on stock, OBLITERATED, and FP8/hybrid prefill)
- **`27×` faster multi-turn TTFT (`4,689 ms → 166 ms`) & `-65%` first-request TTFT (`559 ms → 188–196 ms`)** via zero-VRAM 16-slot LRU **PrefixStore** (`2 GiB` host RAM default + `16 MiB` pinned ping-pong bounce D2H/H2D + optional `--cache-dir` refcounted background `.q4kv` disk writer saving `-123 to -577 ms` Turn-1 wall with bit-exact `RAM==disk` restore) and post-init async Bank-B H2D
- **`12.1 s` cold startup** on `chattr +C` nocow Btrfs (`~17.5 s` warm / `~19–20 s` compressed Btrfs) via disk-cached pre-quantized NVFP4 dense & host-MoE MTP arenas + 2-stream dense/DFlash 2 cache H2D + 4K zero-copy `O_DIRECT` host loader
- **Zero VRAM / 16 MiB RAM** for Qwen4's **19.07 GiB FP8 Per-Layer Embedding (PLE)** n-gram table via async 4-thread NVMe `pread` overlapped with Layer 0
- **Native Multimodal Vision (0 permanent VRAM)**: 27-layer `qwen4_moe_vision` ViT streamed layer-by-layer through the prefill workspace (`~855 MiB` pinned RAM loaded lazily on first image, `107–184 ms` encode, exact 3D interleaved M-RoPE, PNG/JPEG/WebP, `SQUID_VISION` / `SQUID_IMAGE_MAX_TOKENS`)
- **Native OpenAI-compatible HTTP/1.1 + SSE server** with `reasoning_content`, `reasoning_effort` (`xhigh` / `high` / `low` / `off`), `min_p` / `top_p` / `top_k` sampling, `tools` / `tool_calls`, inline base64 `image_url` vision, automatic system+tools PrefixStore checkpointing, and full `SquidCtl` desktop integration
- **Supports both `Qwen/Qwen4-35B-A3B` and `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`** (surgical BF16 → GPU NVFP4 packer in `tools/pack-qwen4/pack_obliterated.py` sharing NVMe PLE & untouched weights via symlink & Btrfs reflink, `~6.5 GiB` extra disk)

---

## Architecture Highlights

`Qwen/Qwen4-35B-A3B` combines five architectural innovations that make it uniquely well-suited for 8 GB hybrid GPU+CPU+NVMe inference:

1. **40-Layer Hybrid Token Mixer (`30 GDN + 10 QSA`)**
   - **30 Gated DeltaNet (GDN) layers** run a register-resident 128-CTA recurrence kernel (`cuda/qwen4/kernels_gdn.cu`) with reduced `7→4` barriers holding the `128×32` FP32 state in 32 registers/thread across the entire batch `B` — **61.5 MiB total FP32 state for any context up to 1M tokens**, bit-identical between prefill and decode, with 1-centered `RMSNormGated`, `sigmoid(z)` output gating, and zero-copy ping-pong GDN + `TreeWY` fork checkpoint rollback for speculative verification.
   - **10 Qwen Sparse Attention (QSA) layers** (`16 Q : 2 KV`, `head_dim=256`, partial M-RoPE `64/256` with `theta=1e7`) use **`mma.sync.m16n8k16` Tensor Core prefill indexer + GQA-8 FlashAttention** (sharing `K_pool` tiles across 16 query tokens with zero `__syncthreads()` in the attention loop, **5.65×** faster prefill attention) alongside a **lossless `B=1..8` TC split-K QSA indexer & FlashDecoding** (`cuda/qwen4/kernels_qsa.cu`) with dense/sparse tree attention masking and zero-extra-VRAM KV compaction.
2. **4-Stream Hyper-Connections + Layer-1 NVMe PLE**
   - Zero-centered grouped RMSNorm `(1 + w)`, Tensor Core `hc_down`/`hc_up` (`B=3..8`), intra-CTA K-split NVFP4 TC GEMM (`K>=512`, zero memsets/atomics), bit-exact TF32 TC BF16 dense GEMM, and fused `B=1..8` 4-stream HC pre-mix/post-combine (`cuda/qwen4/kernels_hc_ple.cu`, `cuda/qwen4/kernels_linear.cu`).
   - Exact 64-bit Qwen4 n-gram hashing (`cpu/ple_reader.c`, EOS-boundary aware, `_mm_pause` + inline hit fastpath) streams the **19.07 GiB FP8 PLE table** (`160,003,584 × 128`) directly from NVMe with a 16 MiB direct-mapped RAM cache and a 4-thread reader pool pinned to SMT CPUs 9–12, prefetched asynchronously on CPU 8 while the GPU runs Embed + Layer 0.
3. **Native DFlash 2 Block-8 Lossless Trees, 128K Suffix Automaton & Host-MoE MTP**
   - **DFlash 2 (`--dflash2 <DIR>`, `RadixArk/Qwen4-35B-A3B-Dflash2`)**: 5-layer block-8 diffusion drafter with target taps at layers `[20, 24, 28, 32, 36]`, grouped dynamic 2-tap conv (`G=128`), causal BF16 TC SWA-2048 GQA-8 KV ring (`10 MiB` VRAM), rank-256 bilinear lattice path selector reading codebooks from zero-copy pinned host RAM (`242.5 MiB` RAM, `0 MiB` VRAM), exact **Expected-Prefix-Length Backward DP** over the `[7, 16, 16]` lattice, **fixed-budget `B<=8` 1-fork lossless diffusion trees** (`TreeWY` GDN/PLE fork checkpoint + exact greedy & TVD=0 **Traversal Verification**, `SQUID_DFLASH2_TREE=1`), **post-hoc draft calibration (`SQUID_DFLASH2_DRAFT_ALPHA=0.90`) + target-support alignment** (`min_p`/`top_p`/`top_k`/`presence_penalty`, TVD=0), online EWMA `T_hat[B]` + per-slot `p_hat[e]` **3-tier adaptive `{2, 4, 7}` verify width** (`6` verify graphs), overlapped DFlash 2 ingest/commit + batched `presence_penalty` verify, CUDA-Graph-captured draft pass (`98,304`-row pruned vocab), 2-stage `cp.async` double-buffered + fused `mma.sync.m16n8k16` Tensor Core NVFP4 verify (`159.2 MiB` total VRAM, `0.17–0.27 s` warm cache load, full `PrefixStore` KV-ring snapshotting), and optional `SQUID_MOE_SPEC_BUDGET=12` opt-in coding turbo knob (`0` = exact default).
   - **Full-128K `O(1)` Suffix Automaton (`--lookup`) & Built-in Host-MoE MTP (`--mtp 1`)**: A zero-VRAM, `14.5 MiB` host-RAM full-128K Suffix Automaton stacks with DFlash 2 via lossless hybrid agreement (lifting code-edit `+34%` and repetitive JSONL `+50%` bit-exactly) or with Qwen4's built-in 1-layer Multi-Token Prediction (`mtp.*`, 31 tensors, host-resident NVFP4 experts reclaiming `+432 MiB` VRAM), verified through zero-spill deduplicated GPU NVFP4 MoE + `B=2..8` split CUDA Graphs with exact zero-copy GDN/PLE/QSA rollback.
4. **Session-Adaptive VRAM Decode Cache, Fiddler Hybrid Prefill & Zen 4 AVX-512 CPU MoE**
   - Each NVFP4 expert is only **`1.6875 MiB`** (`hidden=2048`, `inter=512`, dual `es_gate`/`es_up` scales).
   - All 40 target layers + 1 MTP layer of NVFP4 experts (`17.30 GiB`) live in `2 MiB` THP pinned host RAM; **`3,115` hottest target experts globally across all 40 layers** (`327` dynamic Bank-A slots aliased in the `B=2048` prefill workspace + `2,788` Bank-B slots split into `1,024` pinned + `1,764` session-adaptive unique-step EWMA/Least-Stale slots with 16-slot async refill waves and 1-step pipelined draft-window warming, `SQUID_DCACHE_PIPELINE=1`; `92 MiB` init / `15 MiB` steady free VRAM @ 128K with `SQUID_DECODE_CACHE_KEEP_MB=94`) are seeded from a 40-prompt multi-domain routing prior (`tools/decode-cache/qwen4-35b-a3b-routing-prior.bin`) and loaded asynchronously post-init (`-65%` first-request TTFT).
   - **Hybrid Prefill**: Per-token row-scaled **Ada `sm_89` FP8 Tensor Core (`cublasLtMatmul`)** dense GEMMs (`SQUID_PREFILL_FP8=1`), direct-NVFP4 TC small-`cnt` MoE (`cnt<64`) + shared FP8 `x` & cached `cublasLt` descriptors, **Fiddler/HybriMoE CPU+PCIe hybrid prefill split** (`SQUID_PREFILL_CPU_CNT_MAX=36` routing small-`cnt` uncached experts to the 8 Zen 4 cores concurrently with PCIe DMA at `~70 GB/s` combined bandwidth), **window-matched `L+1` cross-layer PCIe prefetch** (`16` GDN / `24` QSA for `B>=1536`, `SQUID_PREFILL_XPF_MAX`), and a 64-slot ring-buffered async PCIe pipeline.
   - **Zen 4 AVX-512 VNNI CPU MoE (`cpu/cpu_moe_qwen4.c`)**: Uncached experts run concurrently on **8 pinned AVX-512 VNNI `i16` (`vpdpwssd`) threads on CPUs 0–7** with `vpshufb+vpmovsxbw` E2M1 unpack, 16-wide polynomial SiLU (`<1 ULP`), parallel `quant_x`, lazy touched-token reduction, zero-spill compile-time unrolled `M=3..8` kernels, `MONITORX`/`MWAITX` C1 wait (`SQUID_CPU_MWAITX=1`), and `-mtune=znver4`, cutting warm `cpu_moe_avg` to **`244.3 us`** (`-14.4%` vs `285.3 us`).
   - Full-FP32 SwiGLU intermediates (`silu(g) * u`) eliminate FP16 `65,504` outlier overflows at arbitrarily long contexts.
5. **Zero-VRAM Multi-Slot PrefixStore (`src/qwen4/prefix_store.zig`)**
   - 16-slot LRU host-RAM snapshot store (`2,048 MiB` default cap, `SQUID_PREFIX_RAM_MB`) using `16 MiB` (`2×8 MiB`) ping-pong pinned bounce D2H/H2D on `copy_stream` + optional `--cache-dir` refcounted background `.q4kv` disk writer (`SQUID_PREFIX_DIR`, clean SIGTERM drain, bit-exact `RAM==disk`), automatically checkpointing shared system prompts and tool definitions across diverging agent turns and concurrent conversations.

---

## Measured Benchmarks (RTX 4060 Laptop 8 GB + Ryzen 9 8945HS)

Default configuration: `--mode nvfp4 --kv q4 --ctx 131072 --dflash2 ~/Work/models/qwen4-35b-a3b-dflash2 --dflash2-mode nvfp4 --dflash2-vocab 98304 --lookup` (or `--mtp 1 --mtp-vocab 98304 --lookup` fallback), `SQUID_QWEN4_VRAM_LAYERS=0` (`3,115` cached VRAM experts w/ DFlash 2: `1,024` pinned + `1,764` dynamic Bank-B + `327` Bank-A, `92 MiB` init / `15 MiB` steady free VRAM @ 128K across `6` verify graphs `{2,4,7}`, `0%` quantization loss).

### Short-Context Decode (DFlash 2 Lossless Trees + 128K Suffix Automaton vs MTP vs No-Spec)
| Workload | Decode Speed | Notes |
| :--- | ---: | :--- |
| **HumanEval Coding (`40` probs, `effort=off`, `--dflash2`)** | **`196.15 tok/s` med** | **`38/40` (`95.0%`) executed pass@1** (`0%` loss); opt-in `SQUID_MOE_SPEC_BUDGET=12`: **`206.25 tok/s` (`39/40`)** |
| **Greedy `math_high` (`effort=high`, `--dflash2`, adaptive `{2,4,7}`)** | **`188.4–188.9 tok/s`** | Exact Expected-Prefix-Length Backward DP + `B<=8` 1-fork trees (`dl=5.93`, `+33%` vs `141.8` baseline) |
| **Code-Edit (`code_edit_go`, 8.7K ctx, `--dflash2 --lookup`)** | **`164.2–188.7 tok/s`** | **`+34.0%`** via full-128K `O(1)` Suffix Automaton + lossless DFlash 2 hybrid agreement (**BIT-EXACT**) |
| **Repetitive JSONL (`rep_jsonl`, 4.4K ctx, `--dflash2 --lookup`)** | **`149.2–159.0 tok/s`** | **`+49.6%`** via 128K Suffix Automaton hybrid agreement (**BIT-EXACT**) |
| **Medium-Entropy Prose (`noir_prose`, `--dflash2`)** | **`+12.9%` (`+7.6%` `dl`)** | Fixed-budget `B<=8` 1-fork lossless diffusion trees (`TreeWY` + `Traversal Verification`, `0` extra VRAM) |
| **Stochastic 6-Prompt Mean (`alpha=0.90`, TVD=0)** | **`122.4 tok/s`** | **`+16.7%`** vs baseline (`104.9 tok/s`); `T=0.70, min_p=0.08`: **`115–126 tok/s`** (draft calibration + target-support alignment + Traversal Verification) |
| 6-prompt unseen panel median (`--mtp 1 --mtp-vocab 98304 --lookup`) | **`99.70–100.10 tok/s`** | Peak **`104.0–106.1 tok/s`** (`+41.0%` vs `70.75` no-spec) |
| 6-prompt unseen panel median (no-spec baseline, `--mtp 0`) | **`71.45 tok/s`** | CPU MoE warm `cpu_moe_avg`: **`244.3 us`** (`-14.4%` via Zen 4 AVX-512 + `MONITORX`/`MWAITX`) |

### Long-Context Scaling (`1K → 122K`, `--ctx 131072` VRAM Q4 KV)
| Context | Prefill (Hybrid FP8 TC + Fiddler CPU) | Decode (`--dflash2`) | Decode (`--mtp 1`) | Free VRAM (`init / steady`) |
| ---: | ---: | ---: | ---: | ---: |
| `1,024` | **`1,262.6 tok/s`** (`+80%` vs `701.8`) | `98.4+ tok/s` | `77.33 tok/s` | `92 / 15 MiB` |
| `8,192` | **`1,522.7 tok/s`** (`+17.8%`) | **`~170 tok/s`** (`+114%` vs MTP) | `79.31 tok/s` | `92 / 15 MiB` |
| `32,768` | **`1,448.2 tok/s`** (`+17.4%`) | **`190.4 tok/s`** (`+145%` vs MTP) | `77.77 tok/s` | `92 / 15 MiB` |
| `65,536` | **`1,409.0 tok/s`** (`46.51 s`, down from `54.5 s`) | **`196.7 tok/s`** (`+38.8%` vs `141.7`, flat!) | `80.97 tok/s` | `92 / 15 MiB` |
| **`121,716` (93% ctx)** | **`1,041.9 tok/s`** (`116.8 s`) | — | **`67.30 tok/s`** | `126 MiB` (`--mtp 1`) |

### Startup & Multi-Turn PrefixStore TTFT
| Path | Prefill / Request TTFT | Improvement |
| :--- | ---: | :--- |
| First request post-startup (post-init async Bank-B H2D) | **`188–196 ms`** *(down from `559 ms`)* | **`-65%` TTFT** |
| Cold multi-turn prefill (`2,335`-tok system prompt) | `4,689.2 ms` | `1.0×` |
| Warm RAM PrefixStore hit (diverging turn) | **`166.3–172.1 ms`** | **`27.2×–28.2×`** |
| PrefixStore `--cache-dir` Turn-1 + warm `.q4kv` disk restore | **`627–661 ms` restore** | **`-123 to -577 ms` Turn-1 wall**, `7.0×–7.1×` restore (**bit-exact `RAM==disk`**) |

### Needle-in-a-Haystack Retrieval
| Prompt Length | Mode / KV | Result | Prefill | Decode |
| ---: | :--- | :--- | ---: | ---: |
| `3,050` tokens | `nvfp4` / `q4` | Exact PASS (`GAMMA-1111`) | `371.1 tok/s` | `57.04 tok/s` |
| `6,484` tokens | `nvfp4` / `q4` | Exact PASS (`COBALT-FALCON-74918`) | `273.1 tok/s` | `55.90 tok/s` |
| `12,369` tokens (Dual-Archive) | `nvfp4` / `q4` + `--dflash2` | **2/2 Exact PASS (BIT-EXACT)** | **`1,250.8 tok/s`** | **`73.6 tok/s`** (`127.9` @ 10.6K) |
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

# Fast GPU-free unit tests (tokenizer IDs, PLE EOS parity, AVX-512 VNNI vs scalar MoE, M4/M6 Suffix Automaton, R1 tree TVD=0)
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
# Stock Qwen4-35B-A3B (170-196.7 tok/s with DFlash 2 lossless trees + 128K Suffix Automaton + 2 GiB RAM PrefixStore)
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

- **Daily Driver (`<= 128K`):** `--mode nvfp4 --kv q4 --ctx 131072 --effort high --dflash2 ~/Work/models/qwen4-35b-a3b-dflash2 --dflash2-mode nvfp4 --dflash2-vocab 98304 --lookup`, `SQUID_QWEN4_VRAM_LAYERS=0` with `--prior` (**`188–196 tok/s`** greedy math & HumanEval coding, **`164–189 tok/s`** code-edit via 128K Suffix Automaton, **`170–196.7 tok/s` @ 8K–64K**, **`1,263–1,523 tok/s`** hybrid FP8 TC + Fiddler CPU prefill @ `1K–64K` [`64K` in `46.51 s`], `-65%` first-request TTFT, `27×` multi-turn prefix TTFT, `+16.7%` TVD=0 stochastic via `alpha=0.90` + `B<=8` 1-fork lossless trees, `3,115` cached VRAM experts, `92 MiB` init / `15 MiB` steady free VRAM). Optional `SQUID_MOE_SPEC_BUDGET=12` lifts coding to **`206 tok/s`** (`83/108` exact parity across HumanEval+MMLU-Pro; `0` default = exact). For **`Qwen4-35B-A3B OBLITERATED`**, add `--temp 0.70 --top-p 0.95 --min-p 0.08 --top-k 0`.
- **Fast Instant Reply:** Same as Daily Driver with `--effort off` (`~120–122 tok/s` code, zero thinking delay; for OBLITERATED use `--temp 0.70 --top-p 0.80 --min-p 0 --top-k 20`).
- **High-Precision:** `--mode fp8 --kv bf16 --ctx 65536 --mtp 1 --mtp-vocab 98304 --lookup` (lossless KV + FP8 dense weights + host-MoE MTP).
- **Ultra-Long (`256K–1M`):** Add `--kv-basin` (BasinQSA host-backed cold QSA KV) for `256K+` contexts on 8 GB VRAM.
