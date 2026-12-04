// Async NVMe-backed Per-Layer n-gram Embedding (PLE) reader for Qwen4-35B-A3B.
//
// Qwen4's Layer-1 (1-indexed Layer 2) PLE table has 160,003,584 rows x 128 FP8 E4M3 elements (19.07 GiB).
// Each token hashes its bigram and trigram across 8 heads each (16 lookups x 128 B = 2 KiB/token).
// Keeping the table flat on NVMe (`qwen4-ple.fp8`) and reading via `pread` takes 0 MiB VRAM and
// 0 MiB pinned RAM while letting the Linux page cache keep hot n-grams in spare RAM.
//
// During decode (B=1..8), a background thread fetches the 16*B rows in parallel with Layer 0 so
// Layer 1 receives the FP16 [B, 2048] embeddings with zero stall.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QWEN4_PLE_NGRAM_SIZE 3
#define QWEN4_PLE_HEADS_PER_NGRAM 8
#define QWEN4_PLE_NUM_HEADS 16
#define QWEN4_PLE_HEAD_DIM 128
#define QWEN4_PLE_EMBED_DIM 2048
#define QWEN4_PLE_EOS_TOKEN 248044

typedef struct Qwen4PleConfig {
    int64_t layer_multipliers[QWEN4_PLE_NGRAM_SIZE];
    int64_t head_vocab_sizes[QWEN4_PLE_NUM_HEADS];
    int64_t head_offsets[QWEN4_PLE_NUM_HEADS];
    int64_t total_rows;
    float weight_scale;
    int32_t eos_token_id;
} Qwen4PleConfig;

// Open flat FP8 PLE table file and start background decode prefetch thread.
// Returns 0 on success, non-zero on failure.
int qwen4_ple_init(const char* ple_fp8_path, const Qwen4PleConfig* cfg, int n_prefill_threads);
void qwen4_ple_close(void);

// Compute 16 row indices for `n_tokens` tokens given `prev_ctx[2]` (oldest first: [t-2, t-1]).
// Matches Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos + XOR hashing bit-for-bit.
// Also updates `prev_ctx` to the last 2 tokens of the sequence (if `update_ctx != 0`).
void qwen4_ple_hash_tokens(
    const Qwen4PleConfig* cfg,
    const int32_t* tokens,
    int n_tokens,
    int32_t prev_ctx[2],
    int update_ctx,
    int64_t* out_rows // [n_tokens * 16]
);

// Synchronous batch gather for prefill (or B=1..8): reads `n_tokens * 16` FP8 rows from NVMe
// (sorted by file offset across worker threads for high NVMe queue depth) and writes
// FP16 [n_tokens, 2048] into `out_f16`.
void qwen4_ple_gather_f16(
    const int32_t* tokens,
    int n_tokens,
    int32_t prev_ctx[2],
    int update_ctx,
    uint16_t* out_f16
);

// Async decode prefetch: submits `tokens[0..n_tokens-1]` to the background thread (which writes
// FP16 [n_tokens, 2048] into `out_f16` — typically pinned host memory) so Layer 0 overlaps I/O.
void qwen4_ple_prefetch_start(
    const int32_t* tokens,
    int n_tokens,
    int32_t prev_ctx[2],
    int update_ctx,
    uint16_t* out_f16
);
void qwen4_ple_prefetch_wait(void);

// Diagnostics: total tokens gathered and cumulative I/O wait nanoseconds.
void qwen4_ple_stats(uint64_t* tokens_out, uint64_t* wait_ns_out);

#ifdef __cplusplus
}
#endif
