/*
 * collatz_common.h —— 所有 CPU 版本（serial／pthread／MPI）共用的核心（header-only）
 *
 *   - 步數計算核心 cz_steps()：可選記憶化、(3n+1)/2 合併、ctz、k 步查表；一律回傳「標準步數」
 *   - argmax 合併規則 cz_better()：步數大者優先，同步數取較小的 n（所有版本唯一的定義處）
 *   - 參數解析、計時、expected.csv 比對、CSV 輸出
 *
 * CUDA 版的 device 端核心在 cuda/collatz_cuda.cu，規則與這裡相同（tests 會交叉驗證）。
 */
#ifndef COLLATZ_COMMON_H
#define COLLATZ_COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <getopt.h>

#ifndef CZ_EXPECTED_PATH
#define CZ_EXPECTED_PATH "tests/expected.csv"
#endif

/* ------------------------------------------------------------------ */
/* 參數                                                                 */
/* ------------------------------------------------------------------ */
enum { CZ_BLOCK = 0, CZ_CYCLIC = 1, CZ_DYNAMIC = 2 };
static const char *cz_sched_name[] __attribute__((unused)) = {"block", "cyclic", "dynamic"};

typedef struct {
    uint64_t N;          /* -N：搜尋 1 <= n < N */
    int64_t  M;          /* -M：記憶化表涵蓋 n < M；-1 = 依版本預設 */
    int      threads;    /* -T */
    int      sched;      /* -s */
    uint64_t chunk;      /* -c */
    int      block;      /* -B */
    int      grid;       /* -G */
    const char *variant; /* --variant */
    int      merge, ctz, kbits, ldg; /* --opt merge,ctz,ktable=K,ldg */
    int      opt_given;
    const char *detail;  /* -D：每個執行緒／rank 的明細 CSV（附加寫入） */
    int      quiet;      /* -q：只印 CSV */
    int      master_works; /* --master-works：MPI master-worker 時 master 也計算 */
    uint64_t seg;        /* -S：CUDA 每次 launch 的數字個數（0 = 一次做完） */
    int      have_single;
    uint64_t single;     /* --single n：只算 steps(n)（溢位單元測試用） */
} cz_opts;

static inline double cz_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static inline void *cz_malloc(size_t bytes)
{
    void *p = malloc(bytes ? bytes : 1);
    if (!p) { fprintf(stderr, "malloc(%zu) failed\n", bytes); exit(1); }
    return p;
}

/* "1000000"、"1e9"、"2.5e9"、"10^9" 都接受；必須是非負整數 */
static inline uint64_t cz_parse_count(const char *s)
{
    const char *caret = strchr(s, '^');
    long double v;
    if (caret) v = powl(strtold(s, NULL), strtold(caret + 1, NULL));
    else {
        char *end;
        v = strtold(s, &end);
        if (*end) { fprintf(stderr, "bad number: %s\n", s); exit(1); }
    }
    if (v < 0 || v > 9.2e18L || v != floorl(v)) { fprintf(stderr, "bad count: %s\n", s); exit(1); }
    return (uint64_t)v;
}

static inline void cz_usage(const char *prog)
{
    fprintf(stderr,
        "usage: %s -N <limit> [options]\n"
        "  -N <n>          search 1 <= n < N (accepts 1e9, 10^9)\n"
        "  -M <m>          memo table covers n < M (0 = no memoization)\n"
        "  -T <threads>    threads per process\n"
        "  -s <sched>      block | cyclic | dynamic\n"
        "  -c <chunk>      chunk size (numbers) for cyclic/dynamic; CUDA persistent: batch size\n"
        "  -B <block>      CUDA block size;  -G <grid> CUDA grid (0 = auto);  -S <n> CUDA numbers per launch\n"
        "  -D <file>       append per-thread / per-rank detail CSV\n"
        "  -q              print only the CSV line\n"
        "  --variant <v>   implementation variant (see README)\n"
        "  --opt <list>    merge,ctz,ktable=K,ldg | none\n"
        "  --master-works  MPI master-worker: master also computes\n"
        "  --single <n>    print steps(n) only (overflow unit test)\n", prog);
    exit(1);
}

static inline void cz_parse_opt_list(cz_opts *o, const char *list)
{
    char buf[256];
    snprintf(buf, sizeof buf, "%s", list);
    o->opt_given = 1;
    o->merge = o->ctz = o->kbits = o->ldg = 0;
    for (char *t = strtok(buf, ","); t; t = strtok(NULL, ",")) {
        if (!strcmp(t, "merge")) o->merge = 1;
        else if (!strcmp(t, "ctz")) o->ctz = 1;
        else if (!strcmp(t, "ldg")) o->ldg = 1;
        else if (!strncmp(t, "ktable=", 7)) o->kbits = atoi(t + 7);
        else if (!strcmp(t, "ktable")) o->kbits = 12;
        else if (!strcmp(t, "none")) ;
        else { fprintf(stderr, "unknown --opt item: %s\n", t); exit(1); }
    }
    if (o->kbits < 0 || o->kbits > 20) { fprintf(stderr, "ktable=K needs 1 <= K <= 20\n"); exit(1); }
}

static inline void cz_parse(int argc, char **argv, cz_opts *o, const char *default_variant)
{
    static struct option lo[] = {
        {"variant", required_argument, 0, 'V'},
        {"opt", required_argument, 0, 'O'},
        {"master-works", no_argument, 0, 'W'},
        {"single", required_argument, 0, 'X'},
        {"help", no_argument, 0, 'h'},
        {0, 0, 0, 0}};
    memset(o, 0, sizeof *o);
    o->M = -1;
    o->threads = 1;
    o->sched = CZ_BLOCK;
    o->chunk = 0;
    o->block = 256;
    o->variant = default_variant;
    int c;
    while ((c = getopt_long(argc, argv, "N:M:T:s:c:B:G:S:D:qh", lo, NULL)) != -1) {
        switch (c) {
        case 'N': o->N = cz_parse_count(optarg); break;
        case 'M': o->M = (int64_t)cz_parse_count(optarg); break;
        case 'T': o->threads = atoi(optarg); break;
        case 's':
            if (!strcmp(optarg, "block")) o->sched = CZ_BLOCK;
            else if (!strcmp(optarg, "cyclic")) o->sched = CZ_CYCLIC;
            else if (!strcmp(optarg, "dynamic")) o->sched = CZ_DYNAMIC;
            else cz_usage(argv[0]);
            break;
        case 'c': o->chunk = cz_parse_count(optarg); break;
        case 'B': o->block = atoi(optarg); break;
        case 'G': o->grid = atoi(optarg); break;
        case 'S': o->seg = cz_parse_count(optarg); break;
        case 'D': o->detail = optarg; break;
        case 'q': o->quiet = 1; break;
        case 'V': o->variant = optarg; break;
        case 'O': cz_parse_opt_list(o, optarg); break;
        case 'W': o->master_works = 1; break;
        case 'X': o->have_single = 1; o->single = strtoull(optarg, NULL, 10); break;
        default: cz_usage(argv[0]);
        }
    }
    if (!o->have_single && o->N < 2) {
        fprintf(stderr, "need -N >= 2\n");
        cz_usage(argv[0]);
    }
    if (o->threads < 1 || o->block < 1 || o->grid < 0) cz_usage(argv[0]);
    if (o->chunk == 0) o->chunk = (o->sched == CZ_BLOCK) ? 1 : 4096;
}

/* 記憶化表實際大小：只有 s < N 的起點會被寫入，所以超過 N 的部分永遠是 0，直接截到 N */
static inline uint64_t cz_memo_size(const cz_opts *o, int64_t default_M)
{
    int64_t M = (o->M < 0) ? default_M : o->M;
    if (M < 0) M = 0;
    return (uint64_t)M < o->N ? (uint64_t)M : o->N;
}

/* ------------------------------------------------------------------ */
/* 步數計算核心                                                          */
/* ------------------------------------------------------------------ */

/* 3n+1 會溢位的門檻：n > (2^64 - 1 - 1) / 3。
 * 注意：n = 8,528,817,511 (< 1e10) 的軌跡最高到 1.814e19 = 0.984 × 2^64，離溢位很近，檢查不能省。
 * 只有量測「檢查的成本」時才用 -DCOLLATZ_NO_OVERFLOW_CHECK 編譯另一個執行檔。 */
#define CZ_OVF_LIMIT ((UINT64_MAX - 1) / 3)

static inline void cz_overflow(uint64_t start, uint64_t n)
{
    fprintf(stderr, "overflow: 3n+1 for n=%llu (start %llu) exceeds 64 bits\n",
            (unsigned long long)n, (unsigned long long)start);
    exit(3);
}

#ifdef COLLATZ_NO_OVERFLOW_CHECK
#define CZ_CHECK(s, n) ((void)0)
#else
#define CZ_CHECK(s, n) do { if (__builtin_expect((n) > CZ_OVF_LIMIT, 0)) cz_overflow((s), (n)); } while (0)
#endif

typedef struct {
    uint64_t lookups, hits;
} cz_memo_stats;

typedef struct {
    uint16_t *memo;      /* 記憶化表（可為 NULL）；0 代表「未知」 */
    uint64_t  M;         /* 表涵蓋 n < M */
    int below_only;      /* 1：只在 n < s 時查表（S1 循序規則）；0：查到非 0 就用（T2／T3／T4／MPI） */
    int merge, ctz, kbits;
    const uint8_t  *kt_c;  /* k 步表：低 k bit 為 b 時，k 個 T 步中奇數步的個數 */
    const uint64_t *kt_d;  /* k 步表：T^k(b) */
    uint64_t pow3[24];
} cz_ctx;

/* 建 k 步查表。T(n) = n/2（偶）或 (3n+1)/2（奇）。
 * 若 n = 2^k·a + b，前 k 個 T 步的奇偶序列只由 b 決定，所以 T^k(n) = 3^c(b)·a + T^k(b)，
 * 對應的標準步數 = k + c(b)（每個奇數 T 步是「3n+1」與「/2」兩個標準步）。 */
static inline void cz_ktable_init(cz_ctx *c, int k)
{
    c->kbits = k;
    if (!k) return;
    uint64_t sz = 1ull << k;
    uint8_t *kc = (uint8_t *)cz_malloc(sz);
    uint64_t *kd = (uint64_t *)cz_malloc(sz * sizeof(uint64_t));
    for (uint64_t b = 0; b < sz; b++) {
        uint64_t x = b;
        int odd = 0;
        for (int i = 0; i < k; i++) {
            if (x & 1) { x = (3 * x + 1) >> 1; odd++; }
            else x >>= 1;
        }
        kc[b] = (uint8_t)odd;
        kd[b] = x;
    }
    c->pow3[0] = 1;
    for (int i = 1; i < 24; i++) c->pow3[i] = c->pow3[i - 1] * 3;
    c->kt_c = kc;
    c->kt_d = kd;
}

static inline void cz_ctx_init(cz_ctx *c, const cz_opts *o, uint16_t *memo, uint64_t M, int below_only)
{
    memset(c, 0, sizeof *c);
    c->memo = memo;
    c->M = memo ? M : 0;
    c->below_only = below_only;
    c->merge = o->merge || o->kbits;  /* k 步表本身就是合併步的推廣 */
    c->ctz = o->ctz;
    cz_ktable_init(c, o->kbits);
}

/*
 * 回傳 steps(s)（標準步數）。
 * 記憶化表的讀取一律用 relaxed atomic load：在共享表（T3）上與其他執行緒的寫入並行時才是良性 race
 * （C11 意義下沒有 data race）；在 x86 上 relaxed 的 16-bit load 就是一般的 mov，沒有額外成本。
 */
static inline uint32_t cz_steps(const cz_ctx *c, uint64_t s, cz_memo_stats *st)
{
    uint64_t n = s;
    uint32_t steps = 0;
    /* 先把設定讀進區域變數、統計也先記在區域變數，最後才寫回 *st。
     * 若在迴圈裡直接寫 st->lookups++，編譯器無法確定 st 不會指到 c 的欄位，每一步都得重新從記憶體讀 c->M 等設定；
     * 而且各個呼叫點（serial、block、cyclic、dynamic）被 inline 後產生的機器碼會不一樣，
     * 實測同一個演算法在不同呼叫點差了 27%（見 docs/design_decisions.md §11）。 */
    const uint16_t *memo = c->memo;
    const uint64_t M = c->M;
    const int below_only = c->below_only, merge = c->merge, ctz = c->ctz, kbits = c->kbits;
    uint64_t lookups = 0, hits = 0;
    while (n != 1) {
        if (n < M && (!below_only || n < s)) {
            lookups++;
            uint16_t v = __atomic_load_n(&memo[n], __ATOMIC_RELAXED);
            if (v) { hits++; steps += v; break; }
        }
        if (kbits && (n >> kbits)) {
            /* n >= 2^k：k 個 T 步內不可能到達 1（每步最多減半），可以安全地一次跳 k 步 */
            uint64_t b = n & ((1ull << kbits) - 1), a = n >> kbits, t;
            unsigned odd = c->kt_c[b];
#ifndef COLLATZ_NO_OVERFLOW_CHECK
            if (__builtin_mul_overflow(a, c->pow3[odd], &t) || __builtin_add_overflow(t, c->kt_d[b], &n))
                cz_overflow(s, n);
#else
            t = a * c->pow3[odd];
            n = t + c->kt_d[b];
#endif
            steps += (uint32_t)kbits + odd;
            continue;
        }
        if (n & 1) {
            CZ_CHECK(s, n);
            if (merge) { n = (3 * n + 1) >> 1; steps += 2; }   /* 奇數的下一步必為偶數，合併算 2 步 */
            else       { n = 3 * n + 1;        steps += 1; }
        } else if (ctz) {
            int z = __builtin_ctzll(n);                        /* 一次去掉 z 個 2，算 z 步 */
            n >>= z;
            steps += (uint32_t)z;
        } else {
            n >>= 1;
            steps += 1;
        }
    }
    st->lookups += lookups;
    st->hits += hits;
    return steps;
}

/* 起點 s 算完後寫回表。同一格不論誰寫、何時寫，值都是 steps(s)，所以並行寫入是良性的。 */
static inline void cz_memo_store(const cz_ctx *c, uint64_t s, uint32_t steps)
{
    if (s < c->M) {
        if (steps > 65535) { fprintf(stderr, "steps(%llu)=%u does not fit uint16\n", (unsigned long long)s, steps); exit(1); }
        __atomic_store_n(&c->memo[s], (uint16_t)steps, __ATOMIC_RELAXED);
    }
}

/* ------------------------------------------------------------------ */
/* 累加與 argmax 合併規則                                                */
/* ------------------------------------------------------------------ */
typedef struct {
    uint64_t best_n;      /* 初值 UINT64_MAX：任何真實的 (n, 0) 都會比它好 */
    uint32_t best_steps;
    uint64_t sum;         /* sum of steps */
    uint64_t count;       /* 處理了幾個數字 */
    cz_memo_stats st;
} cz_acc;

static inline void cz_acc_init(cz_acc *a)
{
    memset(a, 0, sizeof *a);
    a->best_n = UINT64_MAX;
}

/* (n1, s1) 是否優於 (n2, s2)：步數大者優先，同步數取較小的 n。全專案只在這裡定義。 */
static inline int cz_better(uint64_t n1, uint32_t s1, uint64_t n2, uint32_t s2)
{
    return s1 > s2 || (s1 == s2 && n1 < n2);
}

static inline void cz_acc_add(cz_acc *a, uint64_t n, uint32_t steps)
{
    a->sum += steps;
    a->count++;
    if (cz_better(n, steps, a->best_n, a->best_steps)) { a->best_n = n; a->best_steps = steps; }
}

static inline void cz_acc_merge(cz_acc *into, const cz_acc *from)
{
    into->sum += from->sum;
    into->count += from->count;
    into->st.lookups += from->st.lookups;
    into->st.hits += from->st.hits;
    if (cz_better(from->best_n, from->best_steps, into->best_n, into->best_steps)) {
        into->best_n = from->best_n;
        into->best_steps = from->best_steps;
    }
}

/* 處理 [lo, hi)。count=0 時只建表、不計入答案（MPI／hybrid 的建表階段用）
 * noinline：讓 block／cyclic／dynamic、serial、MPI 全部執行「同一份」熱迴圈機器碼。
 * 若讓編譯器在每個呼叫點各展開一份，cyclic 那一份約 1/4 的執行會慢 1.23 倍（同一個執行檔、
 * 關掉 ASLR 也一樣），比較分配方式時會混進與演算法無關的差異（見報告 §5.8）。 */
__attribute__((noinline)) static void cz_range(const cz_ctx *c, uint64_t lo, uint64_t hi, cz_acc *out, int count)
{
    cz_acc a = *out;   /* 在區域變數上累加，結束時再寫回（理由同 cz_steps） */
    for (uint64_t s = lo; s < hi; s++) {
        uint32_t st = cz_steps(c, s, &a.st);
        cz_memo_store(c, s, st);
        if (count) cz_acc_add(&a, s, st);
    }
    *out = a;
}

/* 循序建立 [1, M) 的完整記憶化表（MPI 各 rank 自建、rank 0 建後廣播、CUDA 在 CPU 端建表） */
static inline void cz_build_memo_serial(const cz_opts *o, uint16_t *memo, uint64_t M)
{
    cz_ctx c;
    cz_ctx_init(&c, o, memo, M, 1);
    cz_acc dummy;
    cz_acc_init(&dummy);
    cz_range(&c, 2, M, &dummy, 0);
}

/* ------------------------------------------------------------------ */
/* 結果輸出                                                              */
/* ------------------------------------------------------------------ */
/* 讀 tests/expected.csv（N,best_n,best_steps,sum_steps）比對；找不到該 N 時回傳 "N/A" */
static inline const char *cz_check_expected(uint64_t N, const cz_acc *a)
{
    const char *path = getenv("COLLATZ_EXPECTED");
    if (!path) path = CZ_EXPECTED_PATH;
    FILE *f = fopen(path, "r");
    if (!f) return "N/A";
    char line[256];
    const char *res = "N/A";
    while (fgets(line, sizeof line, f)) {
        unsigned long long n, bn, bs, sum;
        if (sscanf(line, "%llu,%llu,%llu,%llu", &n, &bn, &bs, &sum) == 4 && n == N) {
            res = (bn == a->best_n && bs == a->best_steps && sum == a->sum) ? "OK" : "WRONG";
            break;
        }
    }
    fclose(f);
    return res;
}

/* variant 欄位：版本名稱 + 演算法優化，例如 "shared+merge+ctz" */
static inline const char *cz_label(const cz_opts *o, const char *base)
{
    static char buf[128];
    snprintf(buf, sizeof buf, "%s%s%s%s", base, o->merge ? "+merge" : "", o->ctz ? "+ctz" : "", o->ldg ? "+ldg" : "");
    if (o->kbits) {
        size_t l = strlen(buf);
        snprintf(buf + l, sizeof buf - l, "+k%d", o->kbits);
    }
    return buf;
}

typedef struct {
    const char *impl, *variant, *sched;
    uint64_t N, M;
    int threads, ranks, block, grid;
    long long chunk;
    double total_s, compute_s, comm_s, setup_s, imbalance;
    long long lookups, hits;   /* -1 = 不適用 */
} cz_report;

#define CZ_CSV_HEADER "impl,variant,N,M,threads,ranks,block,grid,sched,chunk,total_s,compute_s,comm_s,setup_s,best_n,best_steps,sum_steps,memo_lookups,memo_hits,imbalance,correct"

static inline void cz_report_init(cz_report *r, const char *impl, const cz_opts *o, uint64_t M)
{
    memset(r, 0, sizeof *r);
    r->impl = impl;
    r->variant = "";
    r->sched = "-1";
    r->N = o->N;
    r->M = M;
    r->threads = r->ranks = r->block = r->grid = -1;
    r->chunk = -1;
    r->total_s = r->compute_s = r->comm_s = r->setup_s = r->imbalance = -1;
    r->lookups = r->hits = -1;
}

static inline void cz_print_csv(const cz_report *r, const cz_acc *a)
{
    printf("CSV,%s,%s,%llu,%llu,%d,%d,%d,%d,%s,%lld,%.6f,%.6f,%.6f,%.6f,%llu,%u,%llu,%lld,%lld,%.4f,%s\n",
           r->impl, r->variant, (unsigned long long)r->N, (unsigned long long)r->M,
           r->threads, r->ranks, r->block, r->grid, r->sched, r->chunk,
           r->total_s, r->compute_s, r->comm_s, r->setup_s,
           (unsigned long long)a->best_n, a->best_steps, (unsigned long long)a->sum,
           r->lookups, r->hits, r->imbalance, cz_check_expected(r->N, a));
    fflush(stdout);
}

/* 明細 CSV：每個執行緒／rank 一行（附加寫入，第一次寫入時加表頭） */
static inline FILE *cz_detail_open(const char *path)
{
    if (!path) return NULL;
    FILE *f = fopen(path, "a+");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0)
        fprintf(f, "impl,variant,N,M,threads,ranks,sched,chunk,id,numbers,steps,compute_s,memo_lookups,memo_hits\n");
    return f;
}

static inline void cz_detail_row(FILE *f, const cz_report *r, int id, const cz_acc *a, double t)
{
    if (!f) return;
    fprintf(f, "%s,%s,%llu,%llu,%d,%d,%s,%lld,%d,%llu,%llu,%.6f,%llu,%llu\n",
            r->impl, r->variant, (unsigned long long)r->N, (unsigned long long)r->M, r->threads, r->ranks,
            r->sched, r->chunk, id, (unsigned long long)a->count, (unsigned long long)a->sum, t,
            (unsigned long long)a->st.lookups, (unsigned long long)a->st.hits);
}

/* imbalance = max / avg（1.0 = 完全平衡） */
static inline double cz_imbalance(const double *t, int n)
{
    double mx = 0, sum = 0;
    for (int i = 0; i < n; i++) { sum += t[i]; if (t[i] > mx) mx = t[i]; }
    return sum > 0 ? mx / (sum / n) : 1.0;
}

#endif /* COLLATZ_COMMON_H */
