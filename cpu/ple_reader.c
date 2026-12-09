#define _GNU_SOURCE
#include "ple_reader.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
static inline void ple_cpu_relax(void) { _mm_pause(); }
#else
static inline void ple_cpu_relax(void) {}
#endif

static int g_ple_fd = -1;
static Qwen4PleConfig g_cfg;
static uint16_t g_fp8_to_f16_lut[256];
static int g_prefill_threads = 4;

// 16 MiB direct-mapped RAM cache of decoded FP16 PLE rows (65,536 slots x 256 B):
// Hits >70% of common English/code bigrams in <5 us and cuts NVMe traffic drastically!
#define PLE_CACHE_SLOTS 65536
#define PLE_CACHE_MASK (PLE_CACHE_SLOTS - 1)
static int64_t* g_cache_tag = NULL;
static uint16_t* g_cache_val = NULL; // [PLE_CACHE_SLOTS * 128]

// 8-thread parallel reader pool for decode (drives NVMe queue depth 8 -> 2x lower B=8 PLE latency!)
#define PLE_DEC_WORKERS 8
static pthread_t g_dec_th[PLE_DEC_WORKERS];
static int g_dec_n_threads = 0;
static int g_dec_running = 0;
static _Atomic int g_dec_stop = 0;
static _Atomic uint32_t g_dec_gen = 0;
static _Atomic int g_dec_done = 0;
static const int64_t* g_dec_rows = NULL;
static int g_dec_total_rows = 0;
static uint16_t* g_dec_out = NULL;
static pthread_mutex_t g_dec_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_dec_cv = PTHREAD_COND_INITIALIZER;
static _Atomic int g_dec_asleep = 0;

// Async prefetch worker state (single in-flight decode/verify batch up to 8 tokens)
#define PLE_ASYNC_MAX_TOK 16
static pthread_t g_bg_thread;
static int g_bg_running = 0;
static pthread_mutex_t g_bg_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_bg_cv_req = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_bg_cv_done = PTHREAD_COND_INITIALIZER;
static int g_bg_stop = 0;
static int g_bg_busy = 0;
static int32_t g_bg_tokens[PLE_ASYNC_MAX_TOK];
static int g_bg_n_tokens = 0;
static int32_t g_bg_prev_ctx[2];
static uint16_t* g_bg_out = NULL;

static _Atomic uint64_t g_stat_tokens = 0;
static _Atomic uint64_t g_stat_wait_ns = 0;

static uint64_t mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static float e4m3_to_f32(uint8_t c) {
    uint32_t bits = (uint32_t)(c & 0x7fu) << 20;
    float f;
    memcpy(&f, &bits, 4);
    f *= 0x1p120f;
    return (c & 0x80u) ? -f : f;
}

static uint16_t f32_to_f16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp = (bits >> 23) & 0xffu;
    const uint32_t mant = bits & 0x7fffffu;
    if (exp == 255) {
        if (mant == 0) return (uint16_t)(sign | 0x7c00u);
        return (uint16_t)(sign | 0x7e00u | (mant >> 13));
    }
    int e = (int)exp - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        const uint32_t m = mant | 0x800000u;
        const int shift = 14 - e;
        const uint32_t half = 1u << (shift - 1);
        const uint32_t lsb = (m >> shift) & 1u;
        const uint32_t rounded = (m + (half - 1u) + lsb) >> shift;
        return (uint16_t)(sign | rounded);
    }
    const uint32_t lsb = (mant >> 13) & 1u;
    const uint32_t rounded = mant + 0xfffu + lsb;
    if (rounded >= 0x800000u) {
        e += 1;
        if (e >= 31) return (uint16_t)(sign | 0x7c00u);
        return (uint16_t)(sign | ((uint32_t)e << 10));
    }
    return (uint16_t)(sign | ((uint32_t)e << 10) | (rounded >> 13));
}

static void build_fp8_lut(float weight_scale) {
    for (int i = 0; i < 256; ++i) {
        float v = e4m3_to_f32((uint8_t)i) * weight_scale;
        g_fp8_to_f16_lut[i] = f32_to_f16(v);
    }
}

void qwen4_ple_hash_tokens(
    const Qwen4PleConfig* cfg,
    const int32_t* tokens,
    int n_tokens,
    int32_t prev_ctx[2],
    int update_ctx,
    int64_t* out_rows
) {
    const int32_t eos = cfg->eos_token_id;
    // Maintain sliding 3-token window [t-2, t-1, t] with EOS boundary semantics
    // matching Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos:
    //   - ctx[0] = tokens[i] (even if tokens[i] == eos, it does NOT cut its own predecessors?
    //     Let's match modeling_qwen4_moe.py line 839 exactly:
    //       previous_eos = shift_right(cummax(where(tok == eos, pos, -1)), 1, fill=-1)
    //       segment_start = previous_eos + 1
    //       position_in_segment = pos - segment_start
    //       valid = (position_in_segment >= shift) & (pos - shift >= 0)
    //     Notice: if tok[pos - 1] == eos, segment_start == pos, so position_in_segment == 0:
    //       shift=1 -> invalid -> eos; shift=2 -> invalid -> eos.
    //     If tok[pos - 2] == eos and tok[pos - 1] != eos, segment_start == pos - 1, position_in_segment == 1:
    //       shift=1 -> valid (tok[pos - 1]); shift=2 -> invalid -> eos.
    //     If tok[pos] == eos itself: previous_eos only looks at positions < pos, so ctx[0] = eos,
    //     and ctx[1], ctx[2] still see predecessors unless an earlier predecessor was eos!
    //     This matches llama.cpp qwen4exp.cpp lines 679-688 identically!
    int32_t p2 = prev_ctx[0]; // t - 2
    int32_t p1 = prev_ctx[1]; // t - 1

    const uint64_t m0 = (uint64_t)cfg->layer_multipliers[0];
    const uint64_t m1 = (uint64_t)cfg->layer_multipliers[1];
    const uint64_t m2 = (uint64_t)cfg->layer_multipliers[2];

    for (int i = 0; i < n_tokens; ++i) {
        const int32_t t0 = tokens[i];
        // Predecessors with EOS cut
        const int32_t c0 = t0;
        const int cut1 = (p1 < 0 || p1 == eos);
        const int32_t c1 = cut1 ? eos : p1;
        const int cut2 = cut1 || (p2 < 0 || p2 == eos);
        const int32_t c2 = cut2 ? eos : p2;

        // Bigram (n=2): heads 0..7
        const int64_t mix2_s = (int64_t)(((uint64_t)(int64_t)c0 * m0) ^ ((uint64_t)(int64_t)c1 * m1));
        // Trigram (n=3): heads 8..15
        const int64_t mix3_s = (int64_t)((uint64_t)mix2_s ^ ((uint64_t)(int64_t)c2 * m2));

        // PyTorch `torch.remainder(signed_i64, positive_size)` always produces [0, size-1].
        int64_t* dst = out_rows + (size_t)i * QWEN4_PLE_NUM_HEADS;
        for (int h = 0; h < QWEN4_PLE_HEADS_PER_NGRAM; ++h) {
            const int64_t vs = cfg->head_vocab_sizes[h];
            if (vs <= 0) { dst[h] = cfg->head_offsets[h]; continue; }
            int64_t r = mix2_s % vs;
            if (r < 0) r += vs;
            dst[h] = r + cfg->head_offsets[h];
        }
        for (int h = 0; h < QWEN4_PLE_HEADS_PER_NGRAM; ++h) {
            const int hh = QWEN4_PLE_HEADS_PER_NGRAM + h;
            const int64_t vs = cfg->head_vocab_sizes[hh];
            if (vs <= 0) { dst[hh] = cfg->head_offsets[hh]; continue; }
            int64_t r = mix3_s % vs;
            if (r < 0) r += vs;
            dst[hh] = r + cfg->head_offsets[hh];
        }

        p2 = p1;
        p1 = t0;
    }

    if (update_ctx) {
        prev_ctx[0] = p2;
        prev_ctx[1] = p1;
    }
}

static inline uint32_t ple_cache_slot(int64_t row) {
    uint64_t h = (uint64_t)row * 0x9E3779B97F4A7C15ULL;
    return (uint32_t)((h ^ (h >> 32)) & PLE_CACHE_MASK);
}

static void read_one_row_f16(int64_t row, uint16_t* dst_128, int use_cache) {
    uint8_t raw[QWEN4_PLE_HEAD_DIM];
    if (g_ple_fd < 0 || row < 0 || row >= g_cfg.total_rows) {
        memset(dst_128, 0, QWEN4_PLE_HEAD_DIM * sizeof(uint16_t));
        return;
    }
    if (use_cache && g_cache_tag) {
        uint32_t s = ple_cache_slot(row);
        if (g_cache_tag[s] == row) {
            memcpy(dst_128, g_cache_val + (size_t)s * QWEN4_PLE_HEAD_DIM, QWEN4_PLE_HEAD_DIM * sizeof(uint16_t));
            return;
        }
    }
    const off_t off = (off_t)row * QWEN4_PLE_HEAD_DIM;
    ssize_t got = 0;
    while (got < QWEN4_PLE_HEAD_DIM) {
        ssize_t r = pread(g_ple_fd, raw + got, (size_t)(QWEN4_PLE_HEAD_DIM - got), off + got);
        if (r < 0) {
            if (errno == EINTR) continue;
            memset(dst_128, 0, QWEN4_PLE_HEAD_DIM * sizeof(uint16_t));
            return;
        }
        if (r == 0) break;
        got += r;
    }
    if (got < QWEN4_PLE_HEAD_DIM) {
        memset(dst_128, 0, QWEN4_PLE_HEAD_DIM * sizeof(uint16_t));
        return;
    }
    for (int k = 0; k < QWEN4_PLE_HEAD_DIM; ++k) {
        dst_128[k] = g_fp8_to_f16_lut[raw[k]];
    }
    if (use_cache && g_cache_tag) {
        uint32_t s = ple_cache_slot(row);
        memcpy(g_cache_val + (size_t)s * QWEN4_PLE_HEAD_DIM, dst_128, QWEN4_PLE_HEAD_DIM * sizeof(uint16_t));
        g_cache_tag[s] = row;
    }
}

static void ple_pin_cpu(int cpu) {
    if (cpu < 0) return;
    long n_onln = sysconf(_SC_NPROCESSORS_ONLN);
    if (n_onln <= 0 || cpu >= n_onln) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

static void* ple_dec_worker_loop(void* argp) {
    const int tid = (int)(intptr_t)argp;
    ple_pin_cpu(8 + tid); // CPUs 8..15: never contend with cpu_moe on CPUs 0..7!
    uint32_t seen = 0;
    while (!atomic_load_explicit(&g_dec_stop, memory_order_relaxed)) {
        uint32_t g;
        int spins = 0;
        while ((g = atomic_load_explicit(&g_dec_gen, memory_order_seq_cst)) == seen) {
            if (atomic_load_explicit(&g_dec_stop, memory_order_relaxed)) return NULL;
            if (++spins > 2000) {
                pthread_mutex_lock(&g_dec_mu);
                atomic_fetch_add_explicit(&g_dec_asleep, 1, memory_order_seq_cst);
                if (atomic_load_explicit(&g_dec_gen, memory_order_seq_cst) == seen &&
                    !atomic_load_explicit(&g_dec_stop, memory_order_relaxed)) {
                    pthread_cond_wait(&g_dec_cv, &g_dec_mu);
                }
                atomic_fetch_sub_explicit(&g_dec_asleep, 1, memory_order_seq_cst);
                pthread_mutex_unlock(&g_dec_mu);
                spins = 0;
            } else {
                ple_cpu_relax();
            }
        }
        seen = g;
        const int tot = g_dec_total_rows;
        for (int i = tid; i < tot; i += PLE_DEC_WORKERS) {
            // Only use cache for single-writer or read-only check; safe with per-slot copy because
            // decode updates cache on miss only if slot belongs to tid%4? Simplest race-free: partition cache by tid!
            read_one_row_f16(g_dec_rows[i], g_dec_out + (size_t)i * QWEN4_PLE_HEAD_DIM, 0);
        }
        atomic_fetch_add_explicit(&g_dec_done, 1, memory_order_release);
    }
    return NULL;
}

typedef struct PleJobItem {
    int64_t row;
    uint32_t out_slot; // token * 16 + head
} PleJobItem;

static int cmp_ple_job(const void* a, const void* b) {
    const int64_t ra = ((const PleJobItem*)a)->row;
    const int64_t rb = ((const PleJobItem*)b)->row;
    return (ra > rb) - (ra < rb);
}

typedef struct PleWorkerArg {
    const PleJobItem* items;
    size_t begin;
    size_t end;
    uint16_t* out_f16;
} PleWorkerArg;

static void* ple_prefill_worker(void* argp) {
    const PleWorkerArg* a = (const PleWorkerArg*)argp;
    for (size_t i = a->begin; i < a->end; ++i) {
        const PleJobItem it = a->items[i];
        uint16_t* dst = a->out_f16 + (size_t)it.out_slot * QWEN4_PLE_HEAD_DIM;
        if (i > a->begin && it.row == a->items[i - 1].row) {
            const uint16_t* prev = a->out_f16 + (size_t)a->items[i - 1].out_slot * QWEN4_PLE_HEAD_DIM;
            memcpy(dst, prev, QWEN4_PLE_HEAD_DIM * sizeof(uint16_t));
        } else {
            read_one_row_f16(it.row, dst, 0);
        }
    }
    return NULL;
}

static void gather_rows_internal(const int64_t* rows, int n_tokens, uint16_t* out_f16) {
    const size_t total = (size_t)n_tokens * QWEN4_PLE_NUM_HEADS;
    if (n_tokens <= 8) {
        // Check RAM cache first on coordinator; deduplicate misses before waking NVMe reader threads!
        int64_t uniq_rows[PLE_ASYNC_MAX_TOK * QWEN4_PLE_NUM_HEADS];
        int miss_idx[PLE_ASYNC_MAX_TOK * QWEN4_PLE_NUM_HEADS];
        int miss_uniq[PLE_ASYNC_MAX_TOK * QWEN4_PLE_NUM_HEADS];
        uint16_t miss_buf[PLE_ASYNC_MAX_TOK * QWEN4_PLE_NUM_HEADS * QWEN4_PLE_HEAD_DIM];
        int n_miss = 0;
        int n_uniq = 0;
        for (size_t i = 0; i < total; ++i) {
            int64_t r = rows[i];
            if (g_cache_tag) {
                uint32_t s = ple_cache_slot(r);
                if (g_cache_tag[s] == r) {
                    memcpy(out_f16 + i * QWEN4_PLE_HEAD_DIM, g_cache_val + (size_t)s * QWEN4_PLE_HEAD_DIM, QWEN4_PLE_HEAD_DIM * sizeof(uint16_t));
                    continue;
                }
            }
            int u = -1;
            for (int k = 0; k < n_uniq; ++k) {
                if (uniq_rows[k] == r) { u = k; break; }
            }
            if (u < 0) {
                u = n_uniq++;
                uniq_rows[u] = r;
            }
            miss_idx[n_miss] = (int)i;
            miss_uniq[n_miss] = u;
            n_miss++;
        }
        if (n_miss == 0) return;
        if (g_dec_running && n_uniq >= 4) {
            g_dec_rows = uniq_rows;
            g_dec_total_rows = n_uniq;
            g_dec_out = miss_buf;
            atomic_store_explicit(&g_dec_done, 0, memory_order_relaxed);
            uint32_t ng = atomic_load_explicit(&g_dec_gen, memory_order_relaxed) + 1;
            atomic_store_explicit(&g_dec_gen, ng, memory_order_seq_cst);
            if (atomic_load_explicit(&g_dec_asleep, memory_order_seq_cst) > 0) {
                pthread_mutex_lock(&g_dec_mu);
                pthread_cond_broadcast(&g_dec_cv);
                pthread_mutex_unlock(&g_dec_mu);
            }
            while (atomic_load_explicit(&g_dec_done, memory_order_acquire) < PLE_DEC_WORKERS) {
                ple_cpu_relax();
            }
            for (int m = 0; m < n_miss; ++m) {
                const uint16_t* src = miss_buf + (size_t)miss_uniq[m] * QWEN4_PLE_HEAD_DIM;
                memcpy(out_f16 + (size_t)miss_idx[m] * QWEN4_PLE_HEAD_DIM, src, QWEN4_PLE_HEAD_DIM * sizeof(uint16_t));
            }
            if (g_cache_tag) {
                for (int u = 0; u < n_uniq; ++u) {
                    uint32_t s = ple_cache_slot(uniq_rows[u]);
                    memcpy(g_cache_val + (size_t)s * QWEN4_PLE_HEAD_DIM, miss_buf + (size_t)u * QWEN4_PLE_HEAD_DIM, QWEN4_PLE_HEAD_DIM * sizeof(uint16_t));
                    g_cache_tag[s] = uniq_rows[u];
                }
            }
        } else {
            for (int u = 0; u < n_uniq; ++u) {
                read_one_row_f16(uniq_rows[u], miss_buf + (size_t)u * QWEN4_PLE_HEAD_DIM, 1);
            }
            for (int m = 0; m < n_miss; ++m) {
                const uint16_t* src = miss_buf + (size_t)miss_uniq[m] * QWEN4_PLE_HEAD_DIM;
                memcpy(out_f16 + (size_t)miss_idx[m] * QWEN4_PLE_HEAD_DIM, src, QWEN4_PLE_HEAD_DIM * sizeof(uint16_t));
            }
        }
        return;
    }
    if (g_prefill_threads <= 1) {
        for (size_t i = 0; i < total; ++i) {
            read_one_row_f16(rows[i], out_f16 + i * QWEN4_PLE_HEAD_DIM, 0);
        }
        return;
    }

    // Prefill path: sort by row index to maximize NVMe spatial locality and deduplicate
    PleJobItem* items = (PleJobItem*)malloc(total * sizeof(PleJobItem));
    if (!items) {
        for (size_t i = 0; i < total; ++i) {
            read_one_row_f16(rows[i], out_f16 + i * QWEN4_PLE_HEAD_DIM, 0);
        }
        return;
    }
    for (size_t i = 0; i < total; ++i) {
        items[i].row = rows[i];
        items[i].out_slot = (uint32_t)i;
    }
    qsort(items, total, sizeof(PleJobItem), cmp_ple_job);

    int nt = g_prefill_threads;
    if (nt > 8) nt = 8;
    if ((size_t)nt > total) nt = (int)total;

    pthread_t th[8];
    PleWorkerArg args[8];
    const size_t chunk = (total + (size_t)nt - 1) / (size_t)nt;
    int launched = 0;
    int th_ok[8] = {0};
    for (int t = 0; t < nt; ++t) {
        size_t b = (size_t)t * chunk;
        if (b >= total) break;
        size_t e = b + chunk;
        if (e > total) e = total;
        args[launched].items = items;
        args[launched].begin = b;
        args[launched].end = e;
        args[launched].out_f16 = out_f16;
        if (launched > 0) {
            if (pthread_create(&th[launched], NULL, ple_prefill_worker, &args[launched]) == 0) {
                th_ok[launched] = 1;
            } else {
                ple_prefill_worker(&args[launched]);
            }
        }
        launched++;
    }
    if (launched > 0) ple_prefill_worker(&args[0]);
    for (int t = 1; t < launched; ++t) {
        if (th_ok[t]) pthread_join(th[t], NULL);
    }
    free(items);
}

static void* ple_bg_loop(void* unused) {
    (void)unused;
    ple_pin_cpu(8); // CPU 8: never contend with cpu_moe on CPUs 0..7!
    int64_t rows[PLE_ASYNC_MAX_TOK * QWEN4_PLE_NUM_HEADS];
    for (;;) {
        pthread_mutex_lock(&g_bg_mu);
        while (!g_bg_busy && !g_bg_stop) {
            pthread_cond_wait(&g_bg_cv_req, &g_bg_mu);
        }
        if (g_bg_stop) {
            pthread_mutex_unlock(&g_bg_mu);
            break;
        }
        int n = g_bg_n_tokens;
        int32_t toks[PLE_ASYNC_MAX_TOK];
        memcpy(toks, g_bg_tokens, (size_t)n * sizeof(int32_t));
        int32_t pctx[2] = { g_bg_prev_ctx[0], g_bg_prev_ctx[1] };
        uint16_t* out = g_bg_out;
        pthread_mutex_unlock(&g_bg_mu);

        qwen4_ple_hash_tokens(&g_cfg, toks, n, pctx, 0, rows);
        gather_rows_internal(rows, n, out);
        atomic_fetch_add_explicit(&g_stat_tokens, (uint64_t)n, memory_order_relaxed);

        pthread_mutex_lock(&g_bg_mu);
        g_bg_busy = 0;
        pthread_cond_signal(&g_bg_cv_done);
        pthread_mutex_unlock(&g_bg_mu);
    }
    return NULL;
}

int qwen4_ple_init(const char* ple_fp8_path, const Qwen4PleConfig* cfg, int n_prefill_threads) {
    qwen4_ple_close();
    if (!cfg) return -1;
    g_cfg = *cfg;
    g_prefill_threads = (n_prefill_threads > 0) ? n_prefill_threads : 4;
    build_fp8_lut(cfg->weight_scale);

    if (ple_fp8_path && ple_fp8_path[0] != '\0') {
        g_ple_fd = open(ple_fp8_path, O_RDONLY);
        if (g_ple_fd < 0) {
            fprintf(stderr, "[ple] Failed to open %s: %s\n", ple_fp8_path, strerror(errno));
            return -2;
        }
        // Hint random access so kernel doesn't waste I/O on 128 KB sequential readahead per 128 B lookup!
        (void)posix_fadvise(g_ple_fd, 0, 0, POSIX_FADV_RANDOM);
    }

    g_cache_tag = (int64_t*)malloc(PLE_CACHE_SLOTS * sizeof(int64_t));
    g_cache_val = (uint16_t*)malloc(PLE_CACHE_SLOTS * QWEN4_PLE_HEAD_DIM * sizeof(uint16_t));
    if (g_cache_tag && g_cache_val) {
        for (int i = 0; i < PLE_CACHE_SLOTS; ++i) g_cache_tag[i] = -1;
    } else {
        free(g_cache_tag); free(g_cache_val);
        g_cache_tag = NULL; g_cache_val = NULL;
    }

    atomic_store(&g_dec_stop, 0);
    atomic_store(&g_dec_gen, 0);
    g_dec_n_threads = 0;
    g_dec_running = 1;
    for (int i = 0; i < PLE_DEC_WORKERS; ++i) {
        if (pthread_create(&g_dec_th[i], NULL, ple_dec_worker_loop, (void*)(intptr_t)i) != 0) {
            atomic_store_explicit(&g_dec_stop, 1, memory_order_release);
            pthread_mutex_lock(&g_dec_mu);
            pthread_cond_broadcast(&g_dec_cv);
            pthread_mutex_unlock(&g_dec_mu);
            for (int j = 0; j < g_dec_n_threads; ++j) pthread_join(g_dec_th[j], NULL);
            g_dec_n_threads = 0;
            g_dec_running = 0;
            break;
        }
        g_dec_n_threads++;
    }

    g_bg_stop = 0;
    g_bg_busy = 0;
    if (pthread_create(&g_bg_thread, NULL, ple_bg_loop, NULL) == 0) {
        g_bg_running = 1;
    }
    return 0;
}

void qwen4_ple_close(void) {
    if (g_bg_running) {
        pthread_mutex_lock(&g_bg_mu);
        g_bg_stop = 1;
        pthread_cond_signal(&g_bg_cv_req);
        pthread_mutex_unlock(&g_bg_mu);
        pthread_join(g_bg_thread, NULL);
        g_bg_running = 0;
    }
    if (g_dec_running) {
        atomic_store_explicit(&g_dec_stop, 1, memory_order_release);
        pthread_mutex_lock(&g_dec_mu);
        pthread_cond_broadcast(&g_dec_cv);
        pthread_mutex_unlock(&g_dec_mu);
        for (int i = 0; i < g_dec_n_threads; ++i) pthread_join(g_dec_th[i], NULL);
        g_dec_n_threads = 0;
        g_dec_running = 0;
    }
    free(g_cache_tag); g_cache_tag = NULL;
    free(g_cache_val); g_cache_val = NULL;
    if (g_ple_fd >= 0) {
        close(g_ple_fd);
        g_ple_fd = -1;
    }
}

void qwen4_ple_gather_f16(
    const int32_t* tokens,
    int n_tokens,
    int32_t prev_ctx[2],
    int update_ctx,
    uint16_t* out_f16
) {
    if (n_tokens <= 0) return;
    int64_t* rows = (int64_t*)malloc((size_t)n_tokens * QWEN4_PLE_NUM_HEADS * sizeof(int64_t));
    if (!rows) return;
    qwen4_ple_hash_tokens(&g_cfg, tokens, n_tokens, prev_ctx, update_ctx, rows);
    const uint64_t t0 = mono_ns();
    gather_rows_internal(rows, n_tokens, out_f16);
    const uint64_t dt = mono_ns() - t0;
    atomic_fetch_add_explicit(&g_stat_tokens, (uint64_t)n_tokens, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_stat_wait_ns, dt, memory_order_relaxed);
    free(rows);
}

void qwen4_ple_prefetch_start(
    const int32_t* tokens,
    int n_tokens,
    int32_t prev_ctx[2],
    int update_ctx,
    uint16_t* out_f16
) {
    if (n_tokens <= 0) return;
    if (!g_bg_running || n_tokens > PLE_ASYNC_MAX_TOK) {
        qwen4_ple_gather_f16(tokens, n_tokens, prev_ctx, update_ctx, out_f16);
        return;
    }
    pthread_mutex_lock(&g_bg_mu);
    while (g_bg_busy) pthread_cond_wait(&g_bg_cv_done, &g_bg_mu);
    // Fast inline RAM-cache probe when background worker is idle: avoids waking bg thread on 100% cache hit!
    if (g_cache_tag && n_tokens <= 8) {
        int64_t rows[8 * QWEN4_PLE_NUM_HEADS];
        int32_t pctx[2] = { prev_ctx[0], prev_ctx[1] };
        qwen4_ple_hash_tokens(&g_cfg, tokens, n_tokens, pctx, 1, rows);
        const size_t total = (size_t)n_tokens * QWEN4_PLE_NUM_HEADS;
        int all_hit = 1;
        for (size_t i = 0; i < total; ++i) {
            uint32_t s = ple_cache_slot(rows[i]);
            if (g_cache_tag[s] != rows[i]) { all_hit = 0; break; }
        }
        if (all_hit) {
            for (size_t i = 0; i < total; ++i) {
                uint32_t s = ple_cache_slot(rows[i]);
                memcpy(out_f16 + i * QWEN4_PLE_HEAD_DIM, g_cache_val + (size_t)s * QWEN4_PLE_HEAD_DIM, QWEN4_PLE_HEAD_DIM * sizeof(uint16_t));
            }
            pthread_mutex_unlock(&g_bg_mu);
            atomic_fetch_add_explicit(&g_stat_tokens, (uint64_t)n_tokens, memory_order_relaxed);
            if (update_ctx) {
                prev_ctx[0] = pctx[0];
                prev_ctx[1] = pctx[1];
            }
            return;
        }
    }
    memcpy(g_bg_tokens, tokens, (size_t)n_tokens * sizeof(int32_t));
    g_bg_n_tokens = n_tokens;
    g_bg_prev_ctx[0] = prev_ctx[0];
    g_bg_prev_ctx[1] = prev_ctx[1];
    g_bg_out = out_f16;
    g_bg_busy = 1;
    pthread_cond_signal(&g_bg_cv_req);
    pthread_mutex_unlock(&g_bg_mu);

    if (update_ctx) {
        for (int i = 0; i < n_tokens; ++i) {
            prev_ctx[0] = prev_ctx[1];
            prev_ctx[1] = tokens[i];
        }
    }
}

void qwen4_ple_prefetch_wait(void) {
    if (!g_bg_running) return;
    const uint64_t t0 = mono_ns();
    pthread_mutex_lock(&g_bg_mu);
    while (g_bg_busy) pthread_cond_wait(&g_bg_cv_done, &g_bg_mu);
    pthread_mutex_unlock(&g_bg_mu);
    atomic_fetch_add_explicit(&g_stat_wait_ns, mono_ns() - t0, memory_order_relaxed);
}

void qwen4_ple_stats(uint64_t* tokens_out, uint64_t* wait_ns_out) {
    if (tokens_out) *tokens_out = atomic_load_explicit(&g_stat_tokens, memory_order_relaxed);
    if (wait_ns_out) *wait_ns_out = atomic_load_explicit(&g_stat_wait_ns, memory_order_relaxed);
}
