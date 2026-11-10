/*
 * CUDA 版 C1–C4
 *
 *   --variant naive        C1：每個 thread 一個起點，grid-stride loop。一個 warp 的 32 個 lane 處理 32 個連續數字，
 *                              lane 算完後要等 warp 中步數最多的那個（SIMT 分歧）
 *   --variant persistent   C2：grid = SM 數 × 每 SM 可駐留的 block 數；每個 thread 用 atomicAdd 從全域計數器
 *                              一次拿 -c 個起點（batch）。迴圈「攤平」成單層：lane 一個數字算完就在同一個迴圈裡
 *                              拿下一個，不必在內層迴圈出口等其他 lane
 *   -M <m>                 C3：在 CPU 建好 [1, M) 的完整表，複製到 GPU global memory，kernel 只讀
 *   --opt merge,ctz,ldg    C4：(3n+1)/2 合併、__ffsll 版 ctz；ldg = 用 __ldg 讀表（否則用一般 const 指標）
 *
 * 歸約：sum_steps 用 warp shuffle 歸約後每個 warp 一次 atomicAdd；(best_n, best_steps) 編成一個 64-bit key
 *   key = (steps << 40) | ((2^40 - 1) - n) → 步數大的 key 大、同步數時 n 小的 key 大；warp 內取最大值後一次 atomicMax。
 * 溢位：device 端偵測到 3n+1 會溢位時記錄起點並設旗標，host 端檢查後以 exit code 3 結束。
 */
#include <cuda_runtime.h>
#include "../common/collatz_common.h"

#define CUDA_CHECK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #call); exit(1); } } while (0)

#define KEY_SHIFT 40
#define N_MASK ((1ull << KEY_SHIFT) - 1)

struct DevOut {
    unsigned long long sum;
    unsigned long long key;
    unsigned long long ovf_start;   /* 0 = 沒有溢位 */
};

__device__ __forceinline__ unsigned long long encode(uint32_t steps, uint64_t n)
{
    return ((unsigned long long)steps << KEY_SHIFT) | (N_MASK - n);
}

__device__ __forceinline__ void report_overflow(DevOut *out, uint64_t s)
{
    atomicCAS(&out->ovf_start, 0ull, (unsigned long long)s);
}

/* 單一步（不含查表）。回傳 false 表示 3n+1 會溢位 */
template <bool MERGE, bool CTZ>
__device__ __forceinline__ bool one_step(uint64_t &n, uint32_t &steps)
{
    if (n & 1) {
        if (n > CZ_OVF_LIMIT) return false;
        if (MERGE) { n = (3 * n + 1) >> 1; steps += 2; }
        else       { n = 3 * n + 1;        steps += 1; }
    } else if (CTZ) {
        int z = __ffsll((long long)n) - 1;   /* n 為偶數且非 0 → z >= 1 */
        n >>= z;
        steps += (uint32_t)z;
    } else {
        n >>= 1;
        steps += 1;
    }
    return true;
}

template <bool MEMO, bool LDG>
__device__ __forceinline__ uint16_t memo_read(const uint16_t *memo, uint64_t n)
{
    return LDG ? __ldg(memo + n) : memo[n];
}

/* warp 內歸約後，每個 warp 的 lane 0 做一次 atomic */
__device__ __forceinline__ void warp_flush(unsigned long long sum, unsigned long long key, DevOut *out)
{
    __syncwarp();   /* persistent 版的 lane 會在不同時間離開迴圈，先在這裡會合 */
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

/* ---- C1（＋C3／C4）：grid-stride ---- */
template <bool MERGE, bool CTZ, bool MEMO, bool LDG>
__global__ void k_gridstride(uint64_t lo, uint64_t hi, uint64_t /*batch*/, unsigned long long * /*ctr*/,
                             const uint16_t *memo, uint64_t M, DevOut *out)
{
    unsigned long long sum = 0, key = 0;
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t s = lo + (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; s < hi; s += stride) {
        uint64_t n = s;
        uint32_t steps = 0;
        while (n != 1) {
            if (MEMO && n < M) {
                uint16_t v = memo_read<MEMO, LDG>(memo, n);
                if (v) { steps += v; break; }   /* 表是完整的：[2, M) 都非 0 */
            }
            if (!one_step<MERGE, CTZ>(n, steps)) { report_overflow(out, s); break; }
        }
        sum += steps;
        unsigned long long k = encode(steps, s);
        key = k > key ? k : key;
    }
    warp_flush(sum, key, out);
}

/* ---- C2（＋C3／C4）：persistent threads，攤平成單層迴圈 ---- */
template <bool MERGE, bool CTZ, bool MEMO, bool LDG>
__global__ void k_persistent(uint64_t lo, uint64_t hi, uint64_t batch, unsigned long long *ctr,
                             const uint16_t *memo, uint64_t M, DevOut *out)
{
    unsigned long long sum = 0, key = 0;
    uint64_t s = lo + atomicAdd(ctr, (unsigned long long)batch);
    uint64_t e = s + batch < hi ? s + batch : hi;
    uint64_t n = s;
    uint32_t steps = 0;
    while (s < hi) {
        bool fin = (n == 1);
        if (!fin && MEMO && n < M) {
            uint16_t v = memo_read<MEMO, LDG>(memo, n);
            if (v) { steps += v; fin = true; }
        }
        if (fin) {   /* 這個起點完成：記錄，換下一個（同一批用完就再拿一批） */
            sum += steps;
            unsigned long long k = encode(steps, s);
            key = k > key ? k : key;
            if (++s >= e) {
                s = lo + atomicAdd(ctr, (unsigned long long)batch);
                e = s + batch < hi ? s + batch : hi;
            }
            n = s;
            steps = 0;
            continue;
        }
        if (!one_step<MERGE, CTZ>(n, steps)) { report_overflow(out, s); break; }
    }
    warp_flush(sum, key, out);
}

/* ---- host 端：依模板參數選 kernel ---- */
typedef void (*KernelFn)(uint64_t, uint64_t, uint64_t, unsigned long long *, const uint16_t *, uint64_t, DevOut *);

#define K4(K, a, b) {{K<a, b, false, false>, K<a, b, false, true>}, {K<a, b, true, false>, K<a, b, true, true>}}
#define K3(K, a) {K4(K, a, false), K4(K, a, true)}
#define K2(K) {K3(K, false), K3(K, true)}
static KernelFn kernels[2][2][2][2][2] = {K2(k_gridstride), K2(k_persistent)};

int main(int argc, char **argv)
{
    cz_opts o;
    cz_parse(argc, argv, &o, "naive");
    int persistent;
    if (!strcmp(o.variant, "naive")) persistent = 0;
    else if (!strcmp(o.variant, "persistent")) persistent = 1;
    else { fprintf(stderr, "cuda: --variant must be naive|persistent\n"); return 1; }
    if (o.kbits) { fprintf(stderr, "cuda: ktable is not implemented on the GPU\n"); return 1; }
    if (o.N > N_MASK) { fprintf(stderr, "cuda: key encoding needs N <= 2^40\n"); return 1; }
    uint64_t batch = o.chunk;   /* persistent：每次 atomicAdd 拿幾個起點（-c，預設 1） */

    int dev = 0;
    CUDA_CHECK(cudaSetDevice(dev));
    CUDA_CHECK(cudaFree(0));   /* 建立 context，不算進任何計時 */
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

    double t0 = cz_now();
    /* C3：在 CPU 上循序建好完整的 [1, M) 表（S2 等級的優化不影響表的內容） */
    uint64_t M = cz_memo_size(&o, 0);
    uint16_t *memo_d = NULL;
    if (M > 1) {
        uint16_t *memo_h = (uint16_t *)calloc(M, sizeof(uint16_t));
        if (!memo_h) { fprintf(stderr, "calloc failed\n"); return 1; }
        cz_build_memo_serial(&o, memo_h, M);
        CUDA_CHECK(cudaMalloc(&memo_d, M * sizeof(uint16_t)));
        CUDA_CHECK(cudaMemcpy(memo_d, memo_h, M * sizeof(uint16_t), cudaMemcpyHostToDevice));
        free(memo_h);
    } else {
        M = 0;
    }
    DevOut *out_d;
    unsigned long long *ctr_d;
    CUDA_CHECK(cudaMalloc(&out_d, sizeof(DevOut)));
    CUDA_CHECK(cudaMalloc(&ctr_d, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(out_d, 0, sizeof(DevOut)));

    KernelFn k = kernels[persistent][o.merge][o.ctz][M > 0][o.ldg];
    int grid = o.grid;
    if (grid == 0) {   /* 自動：剛好填滿 GPU（兩種 kernel 用相同的 grid，比較才公平） */
        int per_sm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k, o.block, 0));
        grid = per_sm * prop.multiProcessorCount;
    }
    double t1 = cz_now();

    /* 可分段 launch（-S），避免顯示用 GPU 的 watchdog 中止太長的 kernel */
    uint64_t seg = o.seg ? o.seg : o.N;
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    float kernel_ms = 0;
    for (uint64_t lo = 1; lo < o.N; lo += seg) {
        uint64_t hi = (o.N - lo > seg) ? lo + seg : o.N;
        CUDA_CHECK(cudaMemset(ctr_d, 0, sizeof(unsigned long long)));
        CUDA_CHECK(cudaEventRecord(e0));
        k<<<grid, o.block>>>(lo, hi, batch, ctr_d, memo_d, M, out_d);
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
    a.best_steps = (uint32_t)(out.key >> KEY_SHIFT);
    a.best_n = N_MASK - (out.key & N_MASK);

    cz_report r;
    cz_report_init(&r, "cuda", &o, M);
    r.variant = cz_label(&o, o.variant);
    r.block = o.block;
    r.grid = grid;
    if (persistent) { r.sched = "dynamic"; r.chunk = (long long)batch; }
    else r.sched = "cyclic";   /* grid-stride = 以 1 為單位的 cyclic */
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
