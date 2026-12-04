# squid-qwen4

A high-performance, zero-dependency Zig + CUDA + AVX-512 VNNI inference engine built specifically for **`Qwen/Qwen4-35B-A3B`** on **8 GB VRAM consumer laptops** (tested on **NVIDIA RTX 4060 Laptop 8 GB `sm_89` + AMD Ryzen 9 8945HS + 32 GB DDR5 + NVMe SSD**).

- **58–62 tok/s** unseen raw decode at **128K active context** on 8 GB VRAM (`60.06 tok/s` bench, `62.0 tok/s` live OpenAI HTTP API)
- **48.68 tok/s** decode & **343.5 tok/s** prefill at **65,536 tokens** (`-7.4%` decode drop across a 64× context increase)
- **Exact 45,323-token needle-in-a-haystack retrieval** (`53.92 tok/s` decode, 35% depth across 11,330 QSA blocks)
- **Zero VRAM / 16 MiB RAM** for Qwen4's **19.07 GiB FP8 Per-Layer Embedding (PLE)** n-gram table via async 4-thread NVMe `pread` overlapped with Layer 0
- **Native OpenAI-compatible HTTP/1.1 + SSE server** with `reasoning_content`, `reasoning_effort` (`xhigh` / `high` / `low` / `off`), and full `SquidCtl` desktop integration

---

## Architecture Highlights

`Qwen/Qwen4-35B-A3B` combines four architectural innovations that make it uniquely well-suited for 8 GB hybrid GPU+CPU+NVMe inference:

1. **40-Layer Hybrid Token Mixer (`30 GDN + 10 QSA`)**
   - **30 Gated DeltaNet (GDN) layers** run a register-resident 128-CTA recurrence kernel (`cuda/qwen4/kernels_gdn.cu`) holding the `128×32` FP32 state in 32 registers/thread across the entire batch `B` — **61.5 MiB total FP32 state for any context up to 1M tokens**, bit-identical between prefill and decode, with 1-centered `RMSNormGated` and `sigmoid(z)` output gating.
   - **10 Qwen Sparse Attention (QSA) layers** (`16 Q : 2 KV`, `head_dim=256`, partial M-RoPE `64/256` with `theta=1e7`) use a **24-CTA coalesced warp-per-block block-4 MQA indexer** with 256-bin histogram top-512 block selection (`2,048`-token sparse budget) + a **GQA-8 warp-cooperative FlashAttention / 16-way split-K FlashDecoding** kernel (`cuda/qwen4/kernels_qsa.cu`) that loads each K/V block once for all 8 query heads.
2. **4-Stream Hyper-Connections + Layer-1 NVMe PLE**
   - Zero-centered grouped RMSNorm `(1 + w)` and fused 4-stream HC pre-mix/post-combine (`cuda/qwen4/kernels_hc_ple.cu`).
   - Exact 64-bit Qwen4 n-gram hashing (`cpu/ple_reader.c`, EOS-boundary aware) streams the **19.07 GiB FP8 PLE table** (`160,003,584 × 128`) directly from NVMe with a 16 MiB direct-mapped RAM cache and a 4-thread reader pool pinned to SMT CPUs 9–12, prefetched asynchronously on CPU 8 while the GPU runs Embed + Layer 0.
3. **Global Top-K VRAM Decode Cache + AVX-512 VNNI CPU MoE**
   - Each NVFP4 expert is only **`1.6875 MiB`** (`hidden=2048`, `inter=512`, dual `es_gate`/`es_up` scales).
   - All 40 layers' NVFP4 experts (`16.88 GiB`) live in `2 MiB` THP pinned host RAM; **~3,077 hottest experts globally across all 40 layers** are cached in spare VRAM (Bank A + persistent Bank B) using a multi-domain routing prior (`tools/decode-cache/qwen4-35b-a3b-routing-prior.bin`).
   - Uncached experts run concurrently on **8 pinned AVX-512 VNNI `i16` (`vpdpwssd`) threads on CPUs 0–7** (`cpu/cpu_moe_qwen4.c`) overlapped with GPU shared-expert and cached-expert execution inside **split CUDA Graphs** (`Embed+L0 | PLE wait | L1..39+Sample+pos++`).
   - Full-FP32 SwiGLU intermediates (`silu(g) * u`) with vectorized `float4` loads + FP32 GEMV accumulation eliminate FP16 `65,504` outlier overflows at arbitrarily long contexts.

---

## Measured Benchmarks (RTX 4060 Laptop 8 GB + Ryzen 9 8945HS)

Default configuration: `--mode nvfp4 --kv q4 --ctx 131072`, `SQUID_QWEN4_VRAM_LAYERS=0` (`3,077` cached experts, `127 MiB` free VRAM).

### Short-Context Unseen Decode (`256` tokens, greedy)
| Workload | Decode Speed | Notes |
| :--- | ---: | :--- |
| Unseen Go LRU cache (`bench`, 3 runs) | **`58.4–60.1 tok/s`** | `cpu_moe_avg = 162.3 us` |
| Live OpenAI API (`effort=off`, CUDA) | **`62.0 tok/s`** | Zero thinking overhead |
| Live OpenAI API (`effort=low`, SSE stream) | **`59.4 tok/s`** | `reasoning_content` + `content` |
| Live OpenAI API (`effort=high`, Rust) | **`57.6 tok/s`** | Full reasoning chain |

### Long-Context Scaling (`1K → 64K`, `--ctx 131072` VRAM Q4 KV)
| Context | Prefill | Decode | Free VRAM |
| ---: | ---: | ---: | ---: |
| `1,024` | `331.4 tok/s` | **`52.57 tok/s`** | `127 MiB` |
| `8,192` | `376.3 tok/s` | **`51.57 tok/s`** | `127 MiB` |
| `32,768` | `353.7 tok/s` | **`50.15 tok/s`** | `127 MiB` |
| `65,536` | `343.5 tok/s` | **`48.68 tok/s`** | `127 MiB` |

### Needle-in-a-Haystack Retrieval
| Prompt Length | Mode / KV | Result | Prefill | Decode |
| ---: | :--- | :--- | ---: | ---: |
| `3,050` tokens | `nvfp4` / `q4` | Exact PASS (`GAMMA-1111`) | `371.1 tok/s` | `57.04 tok/s` |
| `6,484` tokens | `nvfp4` / `q4` | Exact PASS (`COBALT-FALCON-74918`) | `273.1 tok/s` | `55.90 tok/s` |
| `6,484` tokens | `fp8` / `q4` & `nvfp4` / `bf16` | Exact PASS (`COBALT-FALCON-74918`) | `173 tok/s` | `42–53 tok/s` |
| `12,050` tokens | `nvfp4` / `q4` | Exact PASS (`DELTA-2222`) | `412.0 tok/s` | `55.06 tok/s` |
| **`45,323` tokens** | `nvfp4` / `q4` | **Exact PASS (`COBALT-FALCON-74918`, 35% depth)** | `273 tok/s` | **`53.92 tok/s`** |

---

## Build, Pack & Run

### 1. Build (Zig 0.17+ & CUDA Toolkit)
```bash
# RTX 4060 / Ada Lovelace (sm_89, Arch Linux /opt/cuda default)
zig build -Doptimize=ReleaseFast -Dcuda-arch=89 -Dcuda-path=/opt/cuda

# Blackwell RTX 5090 (sm_120a)
zig build -Doptimize=ReleaseFast -Dcuda-arch=120a -Dcuda-path=/usr/local/cuda

# Fast GPU-free unit tests (36/36 golden tokenizer IDs, PLE EOS parity, AVX-512 VNNI vs scalar MoE)
zig build test
```

### 2. Pack the Checkpoint
Download [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) and pack it (~45 s) into a single fast-load safetensors + flat NVMe FP8 PLE file + synthesized `tokenizer.json`:
```bash
python3 tools/pack-qwen4/pack_qwen4.py \
  --src ~/Work/models/qwen4-35b-a3b-nvfp4-hf \
  --dst ~/Work/models/qwen4-35b-a3b-squid
```

### 3. Run the OpenAI-Compatible API Server
```bash
SQUID_CPU_MOE=1 SQUID_CPU_MOE_KEEPALIVE=20 SQUID_QWEN4_VRAM_LAYERS=0 \
./zig-out/bin/squid-qwen4 serve ~/Work/models/qwen4-35b-a3b-squid \
  --mode nvfp4 --kv q4 --ctx 131072 --effort high \
  --prior tools/decode-cache/qwen4-35b-a3b-routing-prior.bin \
  --host 127.0.0.1 --port 8080
```
Or test single prompts / benchmarks / long-context sweeps:
```bash
./zig-out/bin/squid-qwen4 generate ~/Work/models/qwen4-35b-a3b-squid --effort low --prompt "Write a lock-free ring buffer in Rust."
./zig-out/bin/squid-qwen4 bench ~/Work/models/qwen4-35b-a3b-squid --ctx 131072 --runs 3 --prior tools/decode-cache/qwen4-35b-a3b-routing-prior.bin
./zig-out/bin/squid-qwen4 longctx ~/Work/models/qwen4-35b-a3b-squid --ctx 131072 --prior tools/decode-cache/qwen4-35b-a3b-routing-prior.bin
```

---

## Recommendations

See [USAGE_AND_RECOMMENDATIONS.txt](USAGE_AND_RECOMMENDATIONS.txt) for complete presets, memory budgets, environment variables, and tuning notes:

- **Daily Driver (`<= 128K`):** `--mode nvfp4 --kv q4 --ctx 131072 --effort high`, `SQUID_QWEN4_VRAM_LAYERS=0` with `--prior` (`58–62 tok/s`, `127 MiB` free VRAM).
- **Fast Instant Reply:** Same as Daily Driver with `--effort off` (`60–62 tok/s`, zero thinking delay).
- **High-Precision:** `--mode fp8 --kv bf16 --ctx 65536` (lossless KV + FP8 dense weights).
- **Ultra-Long (`256K–1M`):** Add `--kv-basin` (BasinQSA host-backed cold QSA KV) for `256K+` contexts on 8 GB VRAM.
