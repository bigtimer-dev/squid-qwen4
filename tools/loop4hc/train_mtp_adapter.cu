// Standalone CUDA + cuBLAS AdamW trainer for Loop4-HC MTP Residual SwiGLU Adapter.
// Distills Loop4-HC T=3 top-64 target logits into a lightweight 10.5 MiB FP16 residual bridge:
//   x_out = mtp_x + W_down @ (SiLU(W_gate @ u) * (W_up @ u))
//   where u = [RMSNorm(mtp_x) * norm_m, RMSNorm(target_x) * norm_t]
//
// Build:
//   nvcc -O3 -std=c++20 -arch=sm_89 train_mtp_adapter.cu -lcublas -o train_mtp_adapter
// Run:
//   ./train_mtp_adapter --data /tmp/loop4hc_mtp_train.bin \
//     --model ~/Work/models/qwen4-35b-a3b-squid/qwen4-model.safetensors \
//     --out ~/Work/models/loop4hc/loop4hc_mtp_adapter.safetensors

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int D = 2048;
constexpr int IN_DIM = 4096;
constexpr int TOPK = 64;
constexpr float RMS_EPS = 1e-6f;

#define CHECK_CUDA(x) do { \
    cudaError_t e = (x); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", (int)e, cudaGetErrorString(e), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

#define CHECK_CUBLAS(x) do { \
    cublasStatus_t s = (x); \
    if (s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)s, __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

struct Record {
    uint16_t mtp_x[D];
    uint16_t tgt_x[D];
    int32_t top_ids[TOPK];
    float top_logits[TOPK];
};
static_assert(sizeof(Record) == D * 2 + D * 2 + TOPK * 4 + TOPK * 4, "Record packing");

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// ---- Forward Kernels ----

// Converts FP16 mtp_x, tgt_x -> FP32 m_f32 [B, D] and computes normalized u [B, 4096]
// Also caches unit_m [B, D] and unit_t [B, D] for norm_m/norm_t backward!
__global__ void prep_u_k(
    const __half* __restrict__ mtp_x_f16,  // [B, D]
    const __half* __restrict__ tgt_x_f16,  // [B, D]
    const float* __restrict__ norm_m,      // [D]
    const float* __restrict__ norm_t,      // [D]
    float* __restrict__ m_f32_out,         // [B, D]
    float* __restrict__ u_out,             // [B, 4096]
    float* __restrict__ unit_out,          // [B, 4096] (unscaled RMSNorm values for grad_norm)
    int B
) {
    const int half_idx = blockIdx.x; // 0 = mtp_x, 1 = tgt_x
    const int b = blockIdx.y;
    if (b >= B) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __half* src = ((half_idx == 0) ? mtp_x_f16 : tgt_x_f16) + (size_t)b * D;
    const float* nw = (half_idx == 0) ? norm_m : norm_t;

    float vals[8];
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int idx = tid * 8 + j;
        float v = __half2float(src[idx]);
        vals[j] = v;
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    __shared__ float sm[8], sm_ir;
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) sm_ir = rsqrtf(tot * (1.0f / (float)D) + RMS_EPS);
    }
    __syncthreads();
    const float ir = sm_ir;

    float* u_dst = u_out + (size_t)b * IN_DIM + half_idx * D;
    float* unit_dst = unit_out + (size_t)b * IN_DIM + half_idx * D;
    float* m_dst = m_f32_out + (size_t)b * D;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int idx = tid * 8 + j;
        if (half_idx == 0) m_dst[idx] = vals[j];
        float uv = vals[j] * ir;
        unit_dst[idx] = uv;
        u_dst[idx] = uv * nw[idx];
    }
}

__global__ void swiglu_fwd_k(const float* __restrict__ g, const float* __restrict__ p, float* __restrict__ h, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float gv = g[i];
        float sig = 1.0f / (1.0f + expf(-gv));
        h[i] = (gv * sig) * p[i];
    }
}

// Compute pred_logits[b, k] = dot(x_out[b], lm_head[top_ids[b, k]])
// Grid: (TOPK=64, B), Block: 128 threads (4 warps)
__global__ void topk_lm_head_fwd_k(
    const float* __restrict__ x_out,          // [B, D]
    const __nv_bfloat16* __restrict__ lm_head,// [V, D]
    const int32_t* __restrict__ top_ids,      // [B, TOPK]
    float* __restrict__ pred_logits,          // [B, TOPK]
    int B
) {
    const int k = blockIdx.x;
    const int b = blockIdx.y;
    if (k >= TOPK || b >= B) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tok = top_ids[(size_t)b * TOPK + k];

    const float4* x4 = reinterpret_cast<const float4*>(x_out + (size_t)b * D);
    const uint2* w4 = reinterpret_cast<const uint2*>(lm_head + (size_t)tok * D);
    float acc = 0.0f;
    for (int v = tid; v < (D >> 2); v += 128) {
        float4 xv = x4[v];
        uint2 wv = __ldg(w4 + v);
        const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 w01 = __bfloat1622float2(bw[0]);
        float2 w23 = __bfloat1622float2(bw[1]);
        acc = fmaf(xv.x, w01.x, fmaf(xv.y, w01.y, fmaf(xv.z, w23.x, fmaf(xv.w, w23.y, acc))));
    }
    acc = warp_sum(acc);
    __shared__ float sm[4];
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        pred_logits[(size_t)b * TOPK + k] = sm[0] + sm[1] + sm[2] + sm[3];
    }
}

// Compute KL(softmax(tgt) || softmax(pred)), top1 match, and d_logits = (p_pred - p_tgt) / B
// Grid: B, Block: 64 threads (1 thread per k in 0..63)
__global__ void kl_loss_and_grad_k(
    const float* __restrict__ pred_logits, // [B, 64]
    const float* __restrict__ tgt_logits,  // [B, 64]
    float* __restrict__ d_logits,          // [B, 64]
    float* __restrict__ loss_sum,          // [1] atomicAdd
    int32_t* __restrict__ top1_hits,       // [1] atomicAdd
    float inv_B,
    int B
) {
    const int b = blockIdx.x;
    const int k = threadIdx.x;
    if (b >= B || k >= TOPK) return;

    __shared__ float sm_p[TOPK], sm_t[TOPK];
    float pv = pred_logits[(size_t)b * TOPK + k];
    float tv = tgt_logits[(size_t)b * TOPK + k];
    sm_p[k] = pv;
    sm_t[k] = tv;
    __syncthreads();

    __shared__ float max_p, max_t, sum_ep, sum_et;
    __shared__ int best_k;
    if (k == 0) {
        float mp = sm_p[0], mt = sm_t[0];
        int bk = 0;
        for (int j = 1; j < TOPK; ++j) {
            if (sm_p[j] > mp) { mp = sm_p[j]; bk = j; }
            if (sm_t[j] > mt) mt = sm_t[j];
        }
        max_p = mp;
        max_t = mt;
        best_k = bk;
        float sep = 0.0f, set = 0.0f;
        for (int j = 0; j < TOPK; ++j) {
            sep += expf(sm_p[j] - mp);
            set += expf(sm_t[j] - mt);
        }
        sum_ep = sep;
        sum_et = set;
        if (bk == 0) atomicAdd(top1_hits, 1);
    }
    __syncthreads();

    float lp = (pv - max_p) - logf(sum_ep);
    float lt = (tv - max_t) - logf(sum_et);
    float pp = expf(lp);
    float pt = expf(lt);
    d_logits[(size_t)b * TOPK + k] = (pp - pt) * inv_B;

    float kl_k = pt * (lt - lp);
    sm_p[k] = kl_k;
    __syncthreads();
    if (k == 0) {
        float kl = 0.0f;
        for (int j = 0; j < TOPK; ++j) kl += sm_p[j];
        atomicAdd(loss_sum, kl);
    }
}

// Backward through top-64 lm_head: d_x_out[b, d] = sum_k d_logits[b, k] * lm_head[top_ids[b, k], d]
// Grid: (D/256 = 8, B), Block: 256 threads
__global__ void topk_lm_head_bwd_k(
    const float* __restrict__ d_logits,       // [B, 64]
    const __nv_bfloat16* __restrict__ lm_head,// [V, D]
    const int32_t* __restrict__ top_ids,      // [B, 64]
    float* __restrict__ d_x_out,              // [B, D]
    int B
) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    if (d >= D || b >= B) return;

    __shared__ float sm_dl[TOPK];
    __shared__ int32_t sm_id[TOPK];
    if (threadIdx.x < TOPK) {
        sm_dl[threadIdx.x] = d_logits[(size_t)b * TOPK + threadIdx.x];
        sm_id[threadIdx.x] = top_ids[(size_t)b * TOPK + threadIdx.x];
    }
    __syncthreads();

    float acc = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < TOPK; ++k) {
        float wv = __bfloat162float(__ldg(lm_head + (size_t)sm_id[k] * D + d));
        acc = fmaf(sm_dl[k], wv, acc);
    }
    d_x_out[(size_t)b * D + d] = acc;
}

__global__ void swiglu_bwd_k(
    const float* __restrict__ dh,
    const float* __restrict__ g,
    const float* __restrict__ p,
    float* __restrict__ dg,
    float* __restrict__ dp,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float gv = g[i];
        float pv = p[i];
        float dhv = dh[i];
        float sig = 1.0f / (1.0f + expf(-gv));
        float silu_g = gv * sig;
        float dsilu = sig * (1.0f + gv * (1.0f - sig));
        dp[i] = dhv * silu_g;
        dg[i] = dhv * pv * dsilu;
    }
}

__global__ void grad_norm_reduce_k(
    const float* __restrict__ du,   // [B, 4096]
    const float* __restrict__ unit, // [B, 4096]
    float* __restrict__ d_norm_m,   // [D]
    float* __restrict__ d_norm_t,   // [D]
    int B
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= IN_DIM) return;
    float acc = 0.0f;
    for (int b = 0; b < B; ++b) {
        size_t o = (size_t)b * IN_DIM + idx;
        acc = fmaf(du[o], unit[o], acc);
    }
    if (idx < D) d_norm_m[idx] = acc;
    else d_norm_t[idx - D] = acc;
}

__global__ void accum_sq_norm_k(const float* __restrict__ g, float* __restrict__ out_sq, int n) {
    float acc = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        float v = g[i];
        acc = fmaf(v, v, acc);
    }
    acc = warp_sum(acc);
    __shared__ float sm[8];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) atomicAdd(out_sq, tot);
    }
}

__global__ void adamw_step_k(
    float* __restrict__ w,
    const float* __restrict__ g,
    float* __restrict__ m1,
    float* __restrict__ m2,
    float lr, float wd, float beta1, float beta2,
    float bc1_inv, float bc2_inv, float grad_scale,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = g[i] * grad_scale;
    float m = beta1 * m1[i] + (1.0f - beta1) * gv;
    float v = beta2 * m2[i] + (1.0f - beta2) * gv * gv;
    m1[i] = m;
    m2[i] = v;
    float m_hat = m * bc1_inv;
    float v_hat = v * bc2_inv;
    float wv = w[i];
    wv -= lr * (wd * wv + m_hat / (sqrtf(v_hat) + 1e-8f));
    w[i] = wv;
}

void write_safetensors_f16(
    const std::string& path,
    int inter_dim,
    const std::vector<float>& norm_m,
    const std::vector<float>& norm_t,
    const std::vector<float>& w_gate,
    const std::vector<float>& w_up,
    const std::vector<float>& w_down
) {
    auto to_f16 = [](const std::vector<float>& src) {
        std::vector<uint16_t> out(src.size());
        for (size_t i = 0; i < src.size(); ++i) {
            __half h = __float2half_rn(src[i]);
            memcpy(&out[i], &h, 2);
        }
        return out;
    };
    auto nm16 = to_f16(norm_m);
    auto nt16 = to_f16(norm_t);
    auto wg16 = to_f16(w_gate);
    auto wu16 = to_f16(w_up);
    auto wd16 = to_f16(w_down);

    size_t o0 = 0;
    size_t o1 = o0 + nm16.size() * 2;
    size_t o2 = o1 + nt16.size() * 2;
    size_t o3 = o2 + wg16.size() * 2;
    size_t o4 = o3 + wu16.size() * 2;
    size_t o5 = o4 + wd16.size() * 2;

    char hdr[1024];
    int hlen = snprintf(
        hdr, sizeof(hdr),
        "{\"norm_m\":{\"dtype\":\"F16\",\"shape\":[%d],\"data_offsets\":[%zu,%zu]},"
        "\"norm_t\":{\"dtype\":\"F16\",\"shape\":[%d],\"data_offsets\":[%zu,%zu]},"
        "\"w_gate\":{\"dtype\":\"F16\",\"shape\":[%d,%d],\"data_offsets\":[%zu,%zu]},"
        "\"w_up\":{\"dtype\":\"F16\",\"shape\":[%d,%d],\"data_offsets\":[%zu,%zu]},"
        "\"w_down\":{\"dtype\":\"F16\",\"shape\":[%d,%d],\"data_offsets\":[%zu,%zu]}}",
        D, o0, o1,
        D, o1, o2,
        inter_dim, IN_DIM, o2, o3,
        inter_dim, IN_DIM, o3, o4,
        D, inter_dim, o4, o5
    );
    std::string hstr(hdr, (size_t)hlen);
    while (hstr.size() % 8 != 0) hstr.push_back(' ');

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        fprintf(stderr, "Failed to open output %s\n", path.c_str());
        exit(1);
    }
    uint64_t hl64 = (uint64_t)hstr.size();
    ofs.write(reinterpret_cast<const char*>(&hl64), 8);
    ofs.write(hstr.data(), hstr.size());
    ofs.write(reinterpret_cast<const char*>(nm16.data()), nm16.size() * 2);
    ofs.write(reinterpret_cast<const char*>(nt16.data()), nt16.size() * 2);
    ofs.write(reinterpret_cast<const char*>(wg16.data()), wg16.size() * 2);
    ofs.write(reinterpret_cast<const char*>(wu16.data()), wu16.size() * 2);
    ofs.write(reinterpret_cast<const char*>(wd16.data()), wd16.size() * 2);
    ofs.close();
}

} // namespace

int main(int argc, char** argv) {
    std::string data_path, model_path, out_path;
    int inter_dim = 512;
    int epochs = 25;
    int batch_size = 128;
    int vocab_rows = 98304;
    float lr_max = 3e-4f;
    float wd = 0.02f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--data" && i + 1 < argc) data_path = argv[++i];
        else if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--inter" && i + 1 < argc) inter_dim = atoi(argv[++i]);
        else if (a == "--epochs" && i + 1 < argc) epochs = atoi(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) batch_size = atoi(argv[++i]);
        else if (a == "--vocab" && i + 1 < argc) vocab_rows = atoi(argv[++i]);
        else if (a == "--lr" && i + 1 < argc) lr_max = (float)atof(argv[++i]);
        else if (a == "--wd" && i + 1 < argc) wd = (float)atof(argv[++i]);
    }
    if (data_path.empty() || model_path.empty() || out_path.empty()) {
        fprintf(stderr, "Usage: %s --data <bin> --model <qwen4-model.safetensors> --out <adapter.safetensors>\n", argv[0]);
        return 1;
    }

    // 1. Load trajectory records
    std::ifstream dfs(data_path, std::ios::binary | std::ios::ate);
    if (!dfs) { fprintf(stderr, "Cannot open %s\n", data_path.c_str()); return 1; }
    size_t fsz = (size_t)dfs.tellg();
    size_t N = fsz / sizeof(Record);
    if (N < 128) { fprintf(stderr, "Too few records (%zu)\n", N); return 1; }
    dfs.seekg(0);
    std::vector<Record> recs(N);
    dfs.read(reinterpret_cast<char*>(recs.data()), N * sizeof(Record));
    dfs.close();

    // Contiguous 85% / 15% split so validation prompts are strictly unseen!
    size_t n_train = (N * 85) / 100;
    size_t n_val = N - n_train;
    printf("[train-mtp] Loaded %zu records (%zu train, %zu held-out val) | inter=%d epochs=%d lr=%.1e wd=%.3f\n",
           N, n_train, n_val, inter_dim, epochs, lr_max, wd);

    // 2. Load frozen lm_head.weight [vocab_rows, D] BF16 from safetensors (offset 0 in qwen4-model.safetensors)
    std::ifstream mfs(model_path, std::ios::binary);
    if (!mfs) { fprintf(stderr, "Cannot open %s\n", model_path.c_str()); return 1; }
    uint64_t hdr_len = 0;
    mfs.read(reinterpret_cast<char*>(&hdr_len), 8);
    std::string hdr_json(hdr_len, '\0');
    mfs.read(hdr_json.data(), hdr_len);
    // Find lm_head.weight data_offsets[0]
    size_t pos = hdr_json.find("\"lm_head.weight\"");
    if (pos == std::string::npos) { fprintf(stderr, "lm_head.weight not found in %s\n", model_path.c_str()); return 1; }
    size_t off_pos = hdr_json.find("data_offsets", pos);
    size_t br_pos = hdr_json.find('[', off_pos);
    uint64_t lm_data_off = strtoull(hdr_json.c_str() + br_pos + 1, nullptr, 10);
    mfs.seekg((std::streamoff)(8 + hdr_len + lm_data_off));
    size_t lm_bytes = (size_t)vocab_rows * D * 2;
    std::vector<uint8_t> h_lm(lm_bytes);
    mfs.read(reinterpret_cast<char*>(h_lm.data()), lm_bytes);
    mfs.close();

    __nv_bfloat16* d_lm_head = nullptr;
    CHECK_CUDA(cudaMalloc(&d_lm_head, lm_bytes));
    CHECK_CUDA(cudaMemcpy(d_lm_head, h_lm.data(), lm_bytes, cudaMemcpyHostToDevice));
    h_lm.clear();
    h_lm.shrink_to_fit();
    printf("[train-mtp] Loaded frozen lm_head [%d, %d] BF16 (%.1f MiB VRAM)\n", vocab_rows, D, (double)lm_bytes / (1024.0 * 1024.0));

    // 3. Allocate & initialize adapter parameters (FP32) + AdamW moments
    const size_t n_nm = D;
    const size_t n_nt = D;
    const size_t n_wg = (size_t)inter_dim * IN_DIM;
    const size_t n_wu = (size_t)inter_dim * IN_DIM;
    const size_t n_wd = (size_t)D * inter_dim;

    std::mt19937 rng(20261206);
    std::normal_distribution<float> nd(0.0f, 0.02f);
    std::vector<float> h_nm(n_nm, 1.0f), h_nt(n_nt, 1.0f);
    std::vector<float> h_wg(n_wg), h_wu(n_wu), h_wd(n_wd, 0.0f); // ZERO-init w_down -> exact stock MTP at epoch 0!
    for (auto& v : h_wg) v = nd(rng);
    for (auto& v : h_wu) v = nd(rng);

    auto alloc_up = [](const std::vector<float>& h) {
        float* d = nullptr;
        CHECK_CUDA(cudaMalloc(&d, h.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
        return d;
    };
    auto alloc_z = [](size_t n) {
        float* d = nullptr;
        CHECK_CUDA(cudaMalloc(&d, n * sizeof(float)));
        CHECK_CUDA(cudaMemset(d, 0, n * sizeof(float)));
        return d;
    };

    float *d_nm = alloc_up(h_nm), *d_nt = alloc_up(h_nt), *d_wg = alloc_up(h_wg), *d_wu = alloc_up(h_wu), *d_wd = alloc_up(h_wd);
    float *g_nm = alloc_z(n_nm),  *g_nt = alloc_z(n_nt),  *g_wg = alloc_z(n_wg),  *g_wu = alloc_z(n_wu),  *g_wd = alloc_z(n_wd);
    float *m1_nm = alloc_z(n_nm), *m1_nt = alloc_z(n_nt), *m1_wg = alloc_z(n_wg), *m1_wu = alloc_z(n_wu), *m1_wd = alloc_z(n_wd);
    float *m2_nm = alloc_z(n_nm), *m2_nt = alloc_z(n_nt), *m2_wg = alloc_z(n_wg), *m2_wu = alloc_z(n_wu), *m2_wd = alloc_z(n_wd);

    // Minibatch buffers
    const int B = batch_size;
    __half *d_mx_f16 = nullptr, *d_tx_f16 = nullptr;
    int32_t *d_top_ids = nullptr, *d_hits = nullptr;
    float *d_tgt_logits = nullptr, *d_pred_logits = nullptr, *d_dlogits = nullptr, *d_loss = nullptr, *d_gnorm = nullptr;
    CHECK_CUDA(cudaMalloc(&d_mx_f16, (size_t)B * D * 2));
    CHECK_CUDA(cudaMalloc(&d_tx_f16, (size_t)B * D * 2));
    CHECK_CUDA(cudaMalloc(&d_top_ids, (size_t)B * TOPK * 4));
    CHECK_CUDA(cudaMalloc(&d_tgt_logits, (size_t)B * TOPK * 4));
    CHECK_CUDA(cudaMalloc(&d_pred_logits, (size_t)B * TOPK * 4));
    CHECK_CUDA(cudaMalloc(&d_dlogits, (size_t)B * TOPK * 4));
    CHECK_CUDA(cudaMalloc(&d_loss, 4));
    CHECK_CUDA(cudaMalloc(&d_hits, 4));
    CHECK_CUDA(cudaMalloc(&d_gnorm, 4));

    float *d_m_f32 = alloc_z((size_t)B * D);
    float *d_u = alloc_z((size_t)B * IN_DIM);
    float *d_unit = alloc_z((size_t)B * IN_DIM);
    float *d_g = alloc_z((size_t)B * inter_dim);
    float *d_p = alloc_z((size_t)B * inter_dim);
    float *d_h = alloc_z((size_t)B * inter_dim);
    float *d_xout = alloc_z((size_t)B * D);
    float *d_dxout = alloc_z((size_t)B * D);
    float *d_dh = alloc_z((size_t)B * inter_dim);
    float *d_dg = alloc_z((size_t)B * inter_dim);
    float *d_dp = alloc_z((size_t)B * inter_dim);
    float *d_du = alloc_z((size_t)B * IN_DIM);

    std::vector<uint16_t> b_mx((size_t)B * D), b_tx((size_t)B * D);
    std::vector<int32_t> b_ids((size_t)B * TOPK);
    std::vector<float> b_tlog((size_t)B * TOPK);

    cublasHandle_t cublas = nullptr;
    CHECK_CUBLAS(cublasCreate(&cublas));

    auto run_batch = [&](const std::vector<size_t>& idxs, size_t start, int cur_B, bool do_bwd, float& loss_acc, int& hits_acc) {
        for (int i = 0; i < cur_B; ++i) {
            const Record& r = recs[idxs[start + i]];
            memcpy(b_mx.data() + (size_t)i * D, r.mtp_x, D * 2);
            memcpy(b_tx.data() + (size_t)i * D, r.tgt_x, D * 2);
            memcpy(b_ids.data() + (size_t)i * TOPK, r.top_ids, TOPK * 4);
            memcpy(b_tlog.data() + (size_t)i * TOPK, r.top_logits, TOPK * 4);
        }
        CHECK_CUDA(cudaMemcpy(d_mx_f16, b_mx.data(), (size_t)cur_B * D * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tx_f16, b_tx.data(), (size_t)cur_B * D * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_top_ids, b_ids.data(), (size_t)cur_B * TOPK * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tgt_logits, b_tlog.data(), (size_t)cur_B * TOPK * 4, cudaMemcpyHostToDevice));

        const float one = 1.0f, zero = 0.0f;
        // 1. u = [RMSNorm(m)*norm_m, RMSNorm(t)*norm_t]
        prep_u_k<<<dim3(2, cur_B), 256>>>(d_mx_f16, d_tx_f16, d_nm, d_nt, d_m_f32, d_u, d_unit, cur_B);
        // 2. g = u @ W_gate^T, p = u @ W_up^T
        CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, inter_dim, cur_B, IN_DIM, &one, d_wg, IN_DIM, d_u, IN_DIM, &zero, d_g, inter_dim));
        CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, inter_dim, cur_B, IN_DIM, &one, d_wu, IN_DIM, d_u, IN_DIM, &zero, d_p, inter_dim));
        // 3. h = silu(g) * p
        int n_h = cur_B * inter_dim;
        swiglu_fwd_k<<<(n_h + 255) / 256, 256>>>(d_g, d_p, d_h, n_h);
        // 4. x_out = m_f32 + h @ W_down^T
        CHECK_CUDA(cudaMemcpy(d_xout, d_m_f32, (size_t)cur_B * D * 4, cudaMemcpyDeviceToDevice));
        CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, D, cur_B, inter_dim, &one, d_wd, inter_dim, d_h, inter_dim, &one, d_xout, D));
        // 5. pred_logits = top-64 lm_head dot
        topk_lm_head_fwd_k<<<dim3(TOPK, cur_B), 128>>>(d_xout, d_lm_head, d_top_ids, d_pred_logits, cur_B);
        // 6. KL loss + top1 + d_logits
        CHECK_CUDA(cudaMemset(d_loss, 0, 4));
        CHECK_CUDA(cudaMemset(d_hits, 0, 4));
        kl_loss_and_grad_k<<<cur_B, TOPK>>>(d_pred_logits, d_tgt_logits, d_dlogits, d_loss, d_hits, 1.0f / (float)cur_B, cur_B);

        float bl = 0.0f;
        int32_t bh = 0;
        CHECK_CUDA(cudaMemcpy(&bl, d_loss, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&bh, d_hits, 4, cudaMemcpyDeviceToHost));
        loss_acc += bl;
        hits_acc += bh;

        if (!do_bwd) return;

        // Backward:
        // d_xout [B, D]
        topk_lm_head_bwd_k<<<dim3(D / 256, cur_B), 256>>>(d_dlogits, d_lm_head, d_top_ids, d_dxout, cur_B);
        // dW_down [D, H] = d_xout^T @ h  -> col-major: [H, D] = h_cm [H, B] @ d_xout_cm^T [B, D]
        CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, inter_dim, D, cur_B, &one, d_h, inter_dim, d_dxout, D, &zero, g_wd, inter_dim));
        // dh [B, H] = d_xout @ W_down -> col-major: [H, B] = W_down_cm [H, D] @ d_xout_cm [D, B]
        CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, inter_dim, cur_B, D, &one, d_wd, inter_dim, d_dxout, D, &zero, d_dh, inter_dim));
        // SwiGLU bwd
        swiglu_bwd_k<<<(n_h + 255) / 256, 256>>>(d_dh, d_g, d_p, d_dg, d_dp, n_h);
        // dW_gate [H, 4096], dW_up [H, 4096]
        CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, IN_DIM, inter_dim, cur_B, &one, d_u, IN_DIM, d_dg, inter_dim, &zero, g_wg, IN_DIM));
        CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, IN_DIM, inter_dim, cur_B, &one, d_u, IN_DIM, d_dp, inter_dim, &zero, g_wu, IN_DIM));
        // du [B, 4096] = dg @ W_gate + dp @ W_up
        CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, IN_DIM, cur_B, inter_dim, &one, d_wg, IN_DIM, d_dg, inter_dim, &zero, d_du, IN_DIM));
        CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, IN_DIM, cur_B, inter_dim, &one, d_wu, IN_DIM, d_dp, inter_dim, &one, d_du, IN_DIM));
        // d_norm_m, d_norm_t
        grad_norm_reduce_k<<<(IN_DIM + 255) / 256, 256>>>(d_du, d_unit, g_nm, g_nt, cur_B);
    };

    std::vector<size_t> train_idx(n_train), val_idx(n_val);
    std::iota(train_idx.begin(), train_idx.end(), 0);
    std::iota(val_idx.begin(), val_idx.end(), n_train);

    auto eval_val = [&]() -> std::pair<float, float> {
        float vl = 0.0f;
        int vh = 0;
        for (size_t off = 0; off < n_val; off += (size_t)B) {
            int cb = (int)std::min((size_t)B, n_val - off);
            run_batch(val_idx, off, cb, false, vl, vh);
        }
        return { vl / (float)n_val, 100.0f * (float)vh / (float)n_val };
    };

    auto [e0_kl, e0_acc] = eval_val();
    printf("Epoch  0 (stock MTP baseline): val_KL=%.4f | val_top1=%.2f%%\n", e0_kl, e0_acc);
    fflush(stdout);

    float best_val_kl = e0_kl;
    float best_val_acc = e0_acc;
    std::vector<float> best_nm = h_nm, best_nt = h_nt, best_wg = h_wg, best_wu = h_wu, best_wd = h_wd;

    const int steps_per_epoch = (int)((n_train + (size_t)B - 1) / (size_t)B);
    const int total_steps = epochs * steps_per_epoch;
    int gstep = 0;

    for (int ep = 1; ep <= epochs; ++ep) {
        std::shuffle(train_idx.begin(), train_idx.end(), rng);
        float tl = 0.0f;
        int th = 0;
        for (size_t off = 0; off < n_train; off += (size_t)B) {
            int cb = (int)std::min((size_t)B, n_train - off);
            run_batch(train_idx, off, cb, true, tl, th);
            gstep++;

            // Global grad-norm clipping (max_norm = 1.0)
            CHECK_CUDA(cudaMemset(d_gnorm, 0, 4));
            accum_sq_norm_k<<<32, 256>>>(g_nm, d_gnorm, (int)n_nm);
            accum_sq_norm_k<<<32, 256>>>(g_nt, d_gnorm, (int)n_nt);
            accum_sq_norm_k<<<64, 256>>>(g_wg, d_gnorm, (int)n_wg);
            accum_sq_norm_k<<<64, 256>>>(g_wu, d_gnorm, (int)n_wu);
            accum_sq_norm_k<<<64, 256>>>(g_wd, d_gnorm, (int)n_wd);
            float gsq = 0.0f;
            CHECK_CUDA(cudaMemcpy(&gsq, d_gnorm, 4, cudaMemcpyDeviceToHost));
            float gnorm = sqrtf(gsq);
            float gscale = (gnorm > 1.0f) ? (1.0f / gnorm) : 1.0f;

            // Cosine LR with 5% linear warmup
            float prog = (float)gstep / (float)total_steps;
            float warmup = std::min(1.0f, (float)gstep / std::max(1.0f, 0.05f * (float)total_steps));
            float cos_f = 0.5f * (1.0f + cosf(3.14159265f * prog));
            float lr = lr_max * warmup * (0.05f + 0.95f * cos_f);

            const float b1 = 0.9f, b2 = 0.999f;
            float bc1_inv = 1.0f / (1.0f - powf(b1, (float)gstep));
            float bc2_inv = 1.0f / (1.0f - powf(b2, (float)gstep));

            adamw_step_k<<<(int)((n_nm + 255) / 256), 256>>>(d_nm, g_nm, m1_nm, m2_nm, lr, 0.0f, b1, b2, bc1_inv, bc2_inv, gscale, (int)n_nm);
            adamw_step_k<<<(int)((n_nt + 255) / 256), 256>>>(d_nt, g_nt, m1_nt, m2_nt, lr, 0.0f, b1, b2, bc1_inv, bc2_inv, gscale, (int)n_nt);
            adamw_step_k<<<(int)((n_wg + 255) / 256), 256>>>(d_wg, g_wg, m1_wg, m2_wg, lr, wd,   b1, b2, bc1_inv, bc2_inv, gscale, (int)n_wg);
            adamw_step_k<<<(int)((n_wu + 255) / 256), 256>>>(d_wu, g_wu, m1_wu, m2_wu, lr, wd,   b1, b2, bc1_inv, bc2_inv, gscale, (int)n_wu);
            adamw_step_k<<<(int)((n_wd + 255) / 256), 256>>>(d_wd, g_wd, m1_wd, m2_wd, lr, wd,   b1, b2, bc1_inv, bc2_inv, gscale, (int)n_wd);
        }

        auto [vkl, vacc] = eval_val();
        bool improved = (vkl < best_val_kl);
        if (improved) {
            best_val_kl = vkl;
            best_val_acc = vacc;
            CHECK_CUDA(cudaMemcpy(best_nm.data(), d_nm, n_nm * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(best_nt.data(), d_nt, n_nt * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(best_wg.data(), d_wg, n_wg * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(best_wu.data(), d_wu, n_wu * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(best_wd.data(), d_wd, n_wd * 4, cudaMemcpyDeviceToHost));
        }
        printf("Epoch %2d/%d | train_KL=%.4f top1=%.2f%% | val_KL=%.4f top1=%.2f%%%s\n",
               ep, epochs, tl / (float)n_train, 100.0f * (float)th / (float)n_train,
               vkl, vacc, improved ? "  *BEST*" : "");
        fflush(stdout);
    }

    write_safetensors_f16(out_path, inter_dim, best_nm, best_nt, best_wg, best_wu, best_wd);
    printf("[train-mtp] Saved best adapter (val_KL %.4f -> %.4f, val_top1 %.2f%% -> %.2f%%) -> %s\n",
           e0_kl, best_val_kl, e0_acc, best_val_acc, out_path.c_str());

    cublasDestroy(cublas);
    return 0;
}
