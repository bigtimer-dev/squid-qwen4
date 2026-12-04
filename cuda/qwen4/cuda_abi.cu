#include "kernels.hpp"
#include "kernels_common.cuh"

#include <cuda_runtime.h>
#include <sys/mman.h>
#include <cstdint>
#include <cstdio>

namespace {
__global__ void advance_pos_k(int32_t* pos, int delta) {
    if (threadIdx.x == 0) {
        pos[0] += delta; // kv_pos
        pos[1] += delta; // rope_pos (equals kv_pos - rope_delta after multimodal prompts)
    }
}
} // namespace

extern "C" {

int q4_cuda_set_device(int dev) { return (int)cudaSetDevice(dev); }

int q4_cuda_get_mem_info(uint64_t* free_bytes, uint64_t* total_bytes) {
    size_t f = 0, t = 0;
    cudaError_t err = cudaMemGetInfo(&f, &t);
    if (free_bytes) *free_bytes = (uint64_t)f;
    if (total_bytes) *total_bytes = (uint64_t)t;
    return (int)err;
}

int q4_cuda_malloc(void** ptr, size_t bytes) { return (int)cudaMalloc(ptr, bytes); }
int q4_cuda_free(void* ptr) { return (int)cudaFree(ptr); }

int q4_cuda_malloc_host_pinned(void** ptr, size_t bytes, unsigned int flags) {
    return (int)cudaHostAlloc(ptr, bytes, flags);
}
int q4_cuda_free_host(void* ptr) { return (int)cudaFreeHost(ptr); }

int q4_cuda_host_get_device_pointer(void** dev_ptr, void* host_ptr) {
    return (int)cudaHostGetDevicePointer(dev_ptr, host_ptr, 0);
}

int q4_cuda_malloc_host_thp(void** host_ptr, void** dev_ptr, size_t bytes) {
    const size_t align = 2u * 1024u * 1024u;
    size_t padded = (bytes + align - 1) & ~(align - 1);
    void* p = mmap(nullptr, padded, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return (int)cudaErrorMemoryAllocation;
    madvise(p, padded, MADV_HUGEPAGE);
    cudaError_t err = cudaHostRegister(p, padded, cudaHostRegisterMapped);
    if (err != cudaSuccess) {
        munmap(p, padded);
        return (int)err;
    }
    void* dp = nullptr;
    err = cudaHostGetDevicePointer(&dp, p, 0);
    if (err != cudaSuccess) {
        cudaHostUnregister(p);
        munmap(p, padded);
        return (int)err;
    }
    *host_ptr = p;
    *dev_ptr = dp;
    return (int)cudaSuccess;
}

int q4_cuda_free_host_thp(void* host_ptr, size_t bytes) {
    if (!host_ptr) return 0;
    const size_t align = 2u * 1024u * 1024u;
    size_t padded = (bytes + align - 1) & ~(align - 1);
    cudaHostUnregister(host_ptr);
    munmap(host_ptr, padded);
    return 0;
}

int q4_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes) {
    return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
}
int q4_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes) {
    return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
}
int q4_cuda_memcpy_h2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, (cudaStream_t)stream);
}
int q4_cuda_memcpy_d2h_async(void* dst, const void* src, size_t bytes, void* stream) {
    return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, (cudaStream_t)stream);
}
int q4_cuda_memcpy_d2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, (cudaStream_t)stream);
}
int q4_cuda_memset_async(void* dst, int val, size_t bytes, void* stream) {
    return (int)cudaMemsetAsync(dst, val, bytes, (cudaStream_t)stream);
}

int q4_cuda_stream_create(void** stream) {
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    *stream = s;
    return (int)err;
}
int q4_cuda_stream_destroy(void* stream) { return (int)cudaStreamDestroy((cudaStream_t)stream); }
int q4_cuda_stream_sync(void* stream) { return (int)cudaStreamSynchronize((cudaStream_t)stream); }
int q4_cuda_device_sync(void) { return (int)cudaDeviceSynchronize(); }

int q4_cuda_event_create(void** ev) {
    cudaEvent_t e = nullptr;
    cudaError_t err = cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
    *ev = e;
    return (int)err;
}
int q4_cuda_event_destroy(void* ev) { return (int)cudaEventDestroy((cudaEvent_t)ev); }
int q4_cuda_event_record(void* ev, void* stream) { return (int)cudaEventRecord((cudaEvent_t)ev, (cudaStream_t)stream); }
int q4_cuda_event_query(void* ev) { return (int)cudaEventQuery((cudaEvent_t)ev); }
int q4_cuda_stream_wait_event(void* stream, void* ev) {
    return (int)cudaStreamWaitEvent((cudaStream_t)stream, (cudaEvent_t)ev, 0);
}

int q4_cuda_graph_begin_capture(void* stream) {
    return (int)cudaStreamBeginCapture((cudaStream_t)stream, cudaStreamCaptureModeRelaxed);
}
int q4_cuda_graph_end_capture(void* stream, void** graph_out) {
    cudaGraph_t g = nullptr;
    cudaError_t err = cudaStreamEndCapture((cudaStream_t)stream, &g);
    *graph_out = g;
    return (int)err;
}
int q4_cuda_graph_instantiate(void** exec_out, void* graph) {
    cudaGraphExec_t ge = nullptr;
    cudaError_t err = cudaGraphInstantiate(&ge, (cudaGraph_t)graph, nullptr, nullptr, 0);
    *exec_out = ge;
    return (int)err;
}
int q4_cuda_graph_launch(void* exec, void* stream) {
    return (int)cudaGraphLaunch((cudaGraphExec_t)exec, (cudaStream_t)stream);
}
int q4_cuda_graph_destroy(void* graph) { return (int)cudaGraphDestroy((cudaGraph_t)graph); }
int q4_cuda_graph_exec_destroy(void* exec) { return (int)cudaGraphExecDestroy((cudaGraphExec_t)exec); }

void q4_advance_pos(int32_t* pos_dev, int delta, void* stream) {
    advance_pos_k<<<1, 1, 0, (cudaStream_t)stream>>>(pos_dev, delta);
}

} // extern "C"
