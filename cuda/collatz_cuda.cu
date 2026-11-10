/*
 * CUDA 版 C1–C4
 *
 *   --variant naive        C1：grid-stride。一個 warp 的 32 個 thread 處理 32 個連續起點，
 *                              每個 thread 算完自己的起點後，要等 warp 中步數最多的那個（SIMT 分歧）
 *   --variant persistent   C2：grid 剛好填滿 GPU；每個 thread 用 atomicAdd 從全域計數器一次拿 -c 個起點。
 *                              迴圈是「單層」的：一個起點算完，就在同一個迴圈裡換下一個起點，不用等其他 thread
 *   -M <m>                 C3：在 CPU 建好 [1, M) 的完整表，複製到 GPU，kernel 只讀
 *   --opt merge,ctz,ldg    C4：(3n+1)/2 合併步、__ffsll 版 ctz；ldg = 用 __ldg 讀表
 *
 * 歸約：sum 用 warp shuffle 加總後，每個 warp 一次 atomicAdd；
 *       (best_n, best_steps) 編成 key = (steps << 40) | (2^40 - 1 - n)：步數大的 key 大，同步數時 n 小的 key 大，
 *       warp 內取最大值後一次 atomicMax，就同時完成 argmax 與 tie-break。
 */
#include <cuda_runtime.h>
#include "../common/collatz_common.h"

#define CUDA_CHECK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #call); exit(1); } } while (0)

#define N_MASK ((1ull << 40) - 1)

struct Params {
    uint64_t lo, hi;          /* 這次 launch 處理 [lo, hi) */
    uint64_t batch;           /* persistent：每次拿幾個起點 */
    const uint16_t *memo;     /* 唯讀的記憶化表（可為 NULL） */
    uint64_t M;
    int merge, ctz, ldg;      /* 對整個 warp 都一樣的旗標，不會造成分歧 */
};

struct DevOut {
    unsigned long long sum, key;
    unsigned long long ovf_start;   /* 0 = 沒有溢位；否則是第一個溢位的起點 */
};

__device__ unsigned long long encode(uint32_t steps, uint64_t n)
{
    return ((unsigned long long)steps << 40) | (N_MASK - n);
}

/* 走一步。回傳 false 表示 3n+1 會超過 64 bits */
__device__ bool one_step(const Params &p, uint64_t &n, uint32_t &steps)
{
    if (n & 1) {
        if (n > CZ_OVF_LIMIT) return false;
        if (p.merge) { n = (3 * n + 1) >> 1; steps += 2; }   /* 奇數的下一步一定是偶數，合併成一步算 2 步 */
        else         { n = 3 * n + 1;        steps += 1; }
    } else if (p.ctz) {
        int z = __ffsll((long long)n) - 1;   /* 尾端有幾個 0 */
        n >>= z;
        steps += z;
    } else {
        n >>= 1;
        steps += 1;
    }
    return true;
}

/* 查表：表是完整的，[2, M) 都非 0 */
__device__ uint16_t lookup(const Params &p, uint64_t n)
{
    return p.ldg ? __ldg(p.memo + n) : p.memo[n];
}

/* warp 內歸約後，lane 0 做一次 atomic */
__device__ void warp_flush(unsigned long long sum, unsigned long long key, DevOut *out)
{
    __syncwarp();   /* persistent 版的 thread 會在不同時間離開迴圈，先在這裡會合 */
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, off);
        unsigned long long k = __shfl_down_sync(0xffffffffu, key, off);
        key = k > key ? k : key;
    }
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(&out->sum, sum);
        atomicMax(&out->key, key);
    }
}

/* C1：grid-stride，每個起點跑完內層迴圈才換下一個 */
__global__ void k_naive(Params p, DevOut *out)
{
    unsigned long long sum = 0, key = 0;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t s = p.lo + (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; s < p.hi; s += stride) {
        uint64_t n = s;
        uint32_t steps = 0;
        while (n != 1) {
            if (p.memo && n < p.M) {
                uint16_t v = lookup(p, n);
                if (v) { steps += v; break; }
            }
            if (!one_step(p, n, steps)) { atomicCAS(&out->ovf_start, 0ull, (unsigned long long)s); break; }
        }
        sum += steps;
        unsigned long long k = encode(steps, s);
        key = k > key ? k : key;
    }
    warp_flush(sum, key, out);
}

/* C2：persistent threads + 單層迴圈。每一圈不是「走一步」就是「記錄結果、換下一個起點」 */
__global__ void k_persistent(Params p, unsigned long long *ctr, DevOut *out)
{
    unsigned long long sum = 0, key = 0;
    uint64_t s = p.lo + atomicAdd(ctr, (unsigned long long)p.batch);   /* 目前的起點 */
    uint64_t e = s + p.batch < p.hi ? s + p.batch : p.hi;                /* 這一批的結尾 */
    uint64_t n = s;
    uint32_t steps = 0;
    while (s < p.hi) {
        bool done = (n == 1);
        if (!done && p.memo && n < p.M) {
            uint16_t v = lookup(p, n);
            if (v) { steps += v; done = true; }
        }
        if (done) {
            sum += steps;
            unsigned long long k = encode(steps, s);
            key = k > key ? k : key;
            if (++s >= e) {   /* 這一批做完，再拿一批 */
                s = p.lo + atomicAdd(ctr, (unsigned long long)p.batch);
                e = s + p.batch < p.hi ? s + p.batch : p.hi;
            }
            n = s;
            steps = 0;
        } else if (!one_step(p, n, steps)) {
            atomicCAS(&out->ovf_start, 0ull, (unsigned long long)s);
            break;
        }
    }
    warp_flush(sum, key, out);
}

int main(int argc, char **argv)
{
    cz_opts o;
    cz_parse(argc, argv, &o, "naive");
    int persistent = !strcmp(o.variant, "persistent");
    if (!persistent && strcmp(o.variant, "naive")) { fprintf(stderr, "cuda: --variant must be naive|persistent\n"); return 1; }
    if (o.kbits) { fprintf(stderr, "cuda: ktable is not implemented on the GPU\n"); return 1; }
    if (o.N > N_MASK) { fprintf(stderr, "cuda: key encoding needs N <= 2^40\n"); return 1; }

    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaFree(0));   /* 先建立 context，不算進計時 */
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    double t0 = cz_now();
    Params p;
    memset(&p, 0, sizeof p);
    p.merge = o.merge; p.ctz = o.ctz; p.ldg = o.ldg;
    p.batch = o.chunk;   /* -c，預設 1 */
    uint64_t M = cz_memo_size(&o, 0);
    uint16_t *memo_d = NULL;
    if (M > 1) {   /* C3：在 CPU 循序建好完整的表，再複製到 GPU */
        uint16_t *memo_h = (uint16_t *)calloc(M, sizeof(uint16_t));
        if (!memo_h) { fprintf(stderr, "calloc failed\n"); return 1; }
        cz_build_memo_serial(&o, memo_h, M);
        CUDA_CHECK(cudaMalloc(&memo_d, M * sizeof(uint16_t)));
        CUDA_CHECK(cudaMemcpy(memo_d, memo_h, M * sizeof(uint16_t), cudaMemcpyHostToDevice));
        free(memo_h);
        p.memo = memo_d;
        p.M = M;
    } else {
        M = 0;
    }
    DevOut *out_d;
    unsigned long long *ctr_d;
    CUDA_CHECK(cudaMalloc(&out_d, sizeof(DevOut)));
    CUDA_CHECK(cudaMalloc(&ctr_d, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(out_d, 0, sizeof(DevOut)));

    int grid = o.grid;
    if (grid == 0) {   /* 自動：剛好填滿 GPU。兩種 kernel 都用同一個 grid，比較才公平 */
        int per_sm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k_naive, o.block, 0));
        grid = per_sm * prop.multiProcessorCount;
    }
    double t1 = cz_now();

    /* -S：分段 launch，避免顯示用的 GPU 因為 kernel 太久被 watchdog 中止 */
    uint64_t seg = o.seg ? o.seg : o.N;
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    float kernel_ms = 0;
    for (uint64_t lo = 1; lo < o.N; lo += seg) {
        p.lo = lo;
        p.hi = o.N - lo > seg ? lo + seg : o.N;
        CUDA_CHECK(cudaMemset(ctr_d, 0, sizeof(unsigned long long)));
        CUDA_CHECK(cudaEventRecord(e0));
        if (persistent) k_persistent<<<grid, o.block>>>(p, ctr_d, out_d);
        else            k_naive<<<grid, o.block>>>(p, out_d);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        kernel_ms += ms;
    }
    DevOut out;
    CUDA_CHECK(cudaMemcpy(&out, out_d, sizeof out, cudaMemcpyDeviceToHost));
    double t2 = cz_now();
    if (out.ovf_start) {
        fprintf(stderr, "overflow: 3n+1 exceeds 64 bits in the trajectory of %llu\n", out.ovf_start);
        return 3;
    }

    cz_acc a;
    cz_acc_init(&a);
    a.sum = out.sum;
    a.best_steps = (uint32_t)(out.key >> 40);
    a.best_n = N_MASK - (out.key & N_MASK);

    cz_report r;
    cz_report_init(&r, "cuda", &o, M);
    r.variant = cz_label(&o, o.variant);
    r.block = o.block;
    r.grid = grid;
    r.sched = persistent ? "dynamic" : "cyclic";   /* grid-stride = 以 1 個數字為單位的 cyclic */
    r.chunk = persistent ? (long long)p.batch : 1;
    r.setup_s = t1 - t0;
    r.compute_s = kernel_ms / 1e3;
    r.total_s = t2 - t0;
    if (!o.quiet)
        printf("N=%llu %s on %s: best_n=%llu best_steps=%u sum_steps=%llu (kernel %.3f s, grid %d x %d)\n",
               (unsigned long long)o.N, r.variant, prop.name, (unsigned long long)a.best_n, a.best_steps,
               (unsigned long long)a.sum, r.compute_s, grid, o.block);
    cz_print_csv(&r, &a);
    CUDA_CHECK(cudaFree(out_d));
    CUDA_CHECK(cudaFree(ctr_d));
    if (memo_d) CUDA_CHECK(cudaFree(memo_d));
    return 0;
}
