/*
 * kmeans_common.h —— 所有「我們自己寫的」K-means 版本共用的工具（header-only）
 *
 *   - 讀取 Rodinia 二進位格式：int N, int D, float[N*D]（row-major）
 *   - 統一命令列參數（見 km_usage）
 *   - 計時（CLOCK_MONOTONIC）
 *   - 收斂條件（與原版相同）與固定迭代模式（-I）
 *   - membership checksum、驗證用輸出檔、CSV 結果行
 *
 * 同時可被 C11（gcc / mpicc）與 C++17（nvcc）編譯，所以 malloc 都有明確轉型。
 */
#ifndef KMEANS_COMMON_H
#define KMEANS_COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <getopt.h>

/* 原版的迭代上限：do { ... } while (delta > threshold && loop++ < 500)，最多 501 輪 */
#define KM_MAX_LOOP 500

typedef struct {
    const char *input;      /* -i */
    int         k;          /* -k */
    float       threshold;  /* -t，語意同原版：本輪換群點數 > threshold 就繼續 */
    int         fixed_iters;/* -I，>0 時忽略收斂條件，正好跑這麼多輪 */
    int         threads;    /* -T */
    int         block;      /* -B */
    const char *output;     /* -o */
    const char *variant;    /* --variant */
    int         device;     /* -d，CUDA 裝置編號 */
    int         quiet;      /* -q，不印人類可讀的訊息，只印 CSV */
} km_opts;

typedef struct {
    const char *impl, *variant;
    long   N;
    int    D, K, threads, ranks, block, iters;
    double total_s, per_iter_ms, kernel_ms, h2d_ms, d2h_ms, cpu_reduce_ms, comm_ms, io_s;
    uint64_t checksum;
    double setup_s;         /* 規格外新增的最後一欄：一次性的設定成本（例如資料搬上 GPU），不算進 total_s */
} km_result;

static inline double km_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void *km_malloc(size_t bytes)
{
    void *p = malloc(bytes ? bytes : 1);
    if (!p) {
        fprintf(stderr, "malloc(%zu) failed\n", bytes);
        exit(1);
    }
    return p;
}

static void *km_calloc(size_t n, size_t size)
{
    void *p = calloc(n ? n : 1, size ? size : 1);
    if (!p) {
        fprintf(stderr, "calloc(%zu, %zu) failed\n", n, size);
        exit(1);
    }
    return p;
}

static void km_usage(const char *prog)
{
    fprintf(stderr,
        "usage: %s -i <file> -k <K> [options]\n"
        "  -i <file>        input (Rodinia binary: int N, int D, float[N*D])\n"
        "  -k <K>           number of clusters\n"
        "  -t <threshold>   convergence threshold on #points that changed cluster (default 0.001)\n"
        "  -I <iters>       fixed-iteration mode: run exactly <iters> iterations\n"
        "  -T <threads>     threads (pthread / hybrid)\n"
        "  -B <block>       CUDA block size\n"
        "  -d <device>      CUDA device id (default 0)\n"
        "  -o <file>        write membership + centers (for tools/verify.py)\n"
        "  -q               quiet: print only the CSV line\n"
        "  --variant <name> implementation variant\n", prog);
    exit(1);
}

static void km_parse(int argc, char **argv, km_opts *o, const char *default_variant)
{
    static struct option longopts[] = {
        {"variant", required_argument, 0, 'V'},
        {"help",    no_argument,       0, 'h'},
        {0, 0, 0, 0}
    };
    memset(o, 0, sizeof *o);
    o->k = 5;
    o->threshold = 0.001f;
    o->threads = 1;
    o->block = 256;
    o->variant = default_variant;

    int c;
    while ((c = getopt_long(argc, argv, "i:k:t:I:T:B:d:o:qh", longopts, NULL)) != -1) {
        switch (c) {
        case 'i': o->input = optarg; break;
        case 'k': o->k = atoi(optarg); break;
        case 't': o->threshold = (float)atof(optarg); break;
        case 'I': o->fixed_iters = atoi(optarg); break;
        case 'T': o->threads = atoi(optarg); break;
        case 'B': o->block = atoi(optarg); break;
        case 'd': o->device = atoi(optarg); break;
        case 'o': o->output = optarg; break;
        case 'q': o->quiet = 1; break;
        case 'V': o->variant = optarg; break;
        default:  km_usage(argv[0]);
        }
    }
    if (!o->input || o->k < 1 || o->threads < 1 || o->block < 1 || o->fixed_iters < 0)
        km_usage(argv[0]);
}

/* 讀整個 Rodinia 二進位檔。大檔（> 2 GB）要分段 fread，所以用迴圈。 */
static float *km_read(const char *path, int *N, int *D)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        exit(1);
    }
    int hdr[2];
    if (fread(hdr, sizeof(int), 2, f) != 2 || hdr[0] <= 0 || hdr[1] <= 0) {
        fprintf(stderr, "%s: bad header\n", path);
        exit(1);
    }
    *N = hdr[0];
    *D = hdr[1];
    size_t total = (size_t)hdr[0] * (size_t)hdr[1];
    float *x = (float *)km_malloc(total * sizeof(float));
    size_t got = 0;
    while (got < total) {
        size_t r = fread(x + got, sizeof(float), total - got, f);
        if (r == 0) {
            fprintf(stderr, "%s: truncated (%zu of %zu floats)\n", path, got, total);
            exit(1);
        }
        got += r;
    }
    fclose(f);
    return x;
}

/* 原版的終止條件，加上固定迭代模式。iters = 已完成的輪數，loop 是原版的計數器。 */
static inline int km_keep_going(const km_opts *o, int iters, double delta, int *loop)
{
    if (o->fixed_iters > 0)
        return iters < o->fixed_iters;
    return delta > o->threshold && (*loop)++ < KM_MAX_LOOP;
}

/* membership 的 64-bit 雜湊：sum(membership[i] * (i+1))，用 unsigned 讓溢位有定義 */
static uint64_t km_checksum(const int *m, long n)
{
    uint64_t s = 0;
    for (long i = 0; i < n; i++)
        s += (uint64_t)(int64_t)m[i] * (uint64_t)(i + 1);
    return s;
}

/*
 * 驗證用輸出格式（tools/verify.py 讀取）：
 *   int32 magic 'KMO1'、int32 N、D、K、iters、int32 membership[N]、float32 centers[K*D]
 */
#define KM_OUT_MAGIC 0x314F4D4B
static void km_write_output(const char *path, const int *membership, long N, int D, int K,
                            int iters, const float *centers)
{
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "cannot write %s\n", path);
        exit(1);
    }
    int hdr[5] = {KM_OUT_MAGIC, (int)N, D, K, iters};
    if (fwrite(hdr, sizeof(int), 5, f) != 5 ||
        fwrite(membership, sizeof(int), (size_t)N, f) != (size_t)N ||
        fwrite(centers, sizeof(float), (size_t)K * D, f) != (size_t)K * D) {
        fprintf(stderr, "write error on %s\n", path);
        exit(1);
    }
    fclose(f);
}

static void km_result_init(km_result *r, const char *impl, const km_opts *o, long N, int D)
{
    r->impl = impl;
    r->variant = o->variant;
    r->N = N;
    r->D = D;
    r->K = o->k;
    r->threads = r->ranks = r->block = r->iters = -1;
    r->total_s = r->per_iter_ms = r->kernel_ms = r->h2d_ms = r->d2h_ms = -1;
    r->cpu_reduce_ms = r->comm_ms = r->io_s = r->setup_s = -1;
    r->checksum = 0;
}

static void km_print_csv(const km_result *r)
{
    printf("CSV,%s,%s,%ld,%d,%d,%d,%d,%d,%d,%.6f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%llu,%.4f\n",
           r->impl, r->variant, r->N, r->D, r->K, r->threads, r->ranks, r->block, r->iters,
           r->total_s, r->per_iter_ms, r->kernel_ms, r->h2d_ms, r->d2h_ms, r->cpu_reduce_ms,
           r->comm_ms, r->io_s, (unsigned long long)r->checksum, r->setup_s);
    fflush(stdout);
}

#define KM_CSV_HEADER "impl,variant,N,D,K,threads,ranks,block,iters,total_s,per_iter_ms,kernel_ms,h2d_ms,d2h_ms,cpu_reduce_ms,comm_ms,io_s,checksum,setup_s"

#endif /* KMEANS_COMMON_H */
