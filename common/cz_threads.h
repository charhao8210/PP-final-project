/*
 * cz_threads.h —— Pthreads 工作引擎（pthread 版與 MPI hybrid 共用）
 *
 * 「工作域」cz_domain 描述要處理的數字：[lo, hi) 切成大小 chunk 的區塊，第 g 塊是
 *   [lo + g*chunk, lo + (g+1)*chunk) ∩ [lo, hi)；本引擎只處理 g = first + j*stride（j = 0, 1, …）。
 *   - pthread 版：first = 0, stride = 1（整個範圍）
 *   - MPI cyclic + 執行緒：first = rank, stride = P（只處理屬於本 rank 的區塊）
 *
 * 執行緒之間的分配方式（作用在 j 上）：
 *   block   ：j 切成 T 段連續區間（chunk = 1 時就是規格的 [N·t/T, N·(t+1)/T)）
 *   cyclic  ：j = t, t+T, t+2T, …
 *   dynamic ：共享計數器 __atomic_fetch_add，誰做完誰拿下一塊
 *
 * 一次可以跑多個工作域，域與域之間用 pthread_barrier_wait 分隔（T4 兩階段：先建 [1,M)，再做 [M,N)）。
 */
#ifndef CZ_THREADS_H
#define CZ_THREADS_H

#include <pthread.h>
#include <sched.h>
#include "collatz_common.h"

typedef struct {
    uint64_t lo, hi, chunk, first, stride;
    int count;   /* 1：計入答案；0：只建表 */
} cz_domain;

static inline uint64_t cz_dom_nchunks(const cz_domain *d)
{
    if (d->hi <= d->lo) return 0;
    uint64_t G = (d->hi - d->lo + d->chunk - 1) / d->chunk;
    return d->first >= G ? 0 : (G - d->first + d->stride - 1) / d->stride;
}

/* 每個執行緒的結果放在對齊 64 bytes 的結構裡：各執行緒只寫自己的那一份，不會 false sharing */
typedef struct __attribute__((aligned(64))) {
    cz_acc acc;
    double t_compute;   /* 只算處理數字的時間，不含等 barrier */
    uint64_t chunks;
} cz_tres;

/* 動態分配的計數器各自佔一條 cache line，避免和其他資料共用 */
typedef struct __attribute__((aligned(64))) {
    uint64_t next;
} cz_counter;

#define CZ_MAX_DOM 2
typedef struct {
    int T, sched;
    cz_domain dom[CZ_MAX_DOM];
    int ndom;
    cz_counter ctr[CZ_MAX_DOM];
    pthread_barrier_t bar;
    const cz_opts *o;
    uint16_t *shared_memo;   /* T3／T4／MPI：共用一張表 */
    uint16_t **private_memo; /* T2：每個執行緒一張 */
    uint64_t M;
    const int *pin;          /* CZ_PIN 指定的 CPU 清單（可為 NULL） */
    int npin;
    cz_tres *res;
} cz_team;

typedef struct { cz_team *team; int tid; } cz_targ;

static inline void cz_process_chunks(const cz_ctx *c, const cz_domain *d, uint64_t j0, uint64_t j1, cz_acc *a)
{
    if (d->stride == 1) {   /* 連續的 j 對應連續的數字：一次處理整段，省掉逐塊的迴圈開銷 */
        uint64_t a0 = d->lo + (d->first + j0) * d->chunk;
        uint64_t a1 = d->lo + (d->first + j1) * d->chunk;
        cz_range(c, a0, a1 < d->hi ? a1 : d->hi, a, d->count);
        return;
    }
    for (uint64_t j = j0; j < j1; j++) {
        uint64_t g = d->first + j * d->stride;
        uint64_t a0 = d->lo + g * d->chunk, a1 = a0 + d->chunk;
        cz_range(c, a0, a1 < d->hi ? a1 : d->hi, a, d->count);
    }
}

static inline void *cz_worker(void *p)
{
    cz_targ *arg = (cz_targ *)p;
    cz_team *tm = arg->team;
    int t = arg->tid, T = tm->T;
    cz_tres *r = &tm->res[t];

    if (tm->npin) {   /* 綁核：本機每個節點有 4 個大核 + 4 個小核，綁核方式會影響負載平衡 */
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(tm->pin[t % tm->npin], &cs);
        pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    }

    uint16_t *memo = tm->private_memo ? tm->private_memo[t] : tm->shared_memo;
    cz_ctx c;
    /* 平行版一律「查到非 0 就用」：表不是依序填滿的，n < s 不保證已知 */
    cz_ctx_init(&c, tm->o, memo, tm->M, 0);
    cz_acc_init(&r->acc);

    for (int d = 0; d < tm->ndom; d++) {
        const cz_domain *dm = &tm->dom[d];
        uint64_t J = cz_dom_nchunks(dm);
        double t0 = cz_now();
        if (tm->sched == CZ_BLOCK) {
            uint64_t j0 = J * (uint64_t)t / T, j1 = J * (uint64_t)(t + 1) / T;
            cz_process_chunks(&c, dm, j0, j1, &r->acc);
            r->chunks += j1 - j0;
        } else if (tm->sched == CZ_CYCLIC) {
            for (uint64_t j = (uint64_t)t; j < J; j += (uint64_t)T) {
                cz_process_chunks(&c, dm, j, j + 1, &r->acc);
                r->chunks++;
            }
        } else {
            for (;;) {
                /* relaxed 就夠：計數器只用來保證每個 j 恰好被一個執行緒拿到（fetch_add 的原子性），
                   不用來發布其他資料 */
                uint64_t j = __atomic_fetch_add(&tm->ctr[d].next, 1, __ATOMIC_RELAXED);
                if (j >= J) break;
                cz_process_chunks(&c, dm, j, j + 1, &r->acc);
                r->chunks++;
            }
        }
        r->t_compute += cz_now() - t0;
        if (d + 1 < tm->ndom) pthread_barrier_wait(&tm->bar);   /* T4：表建完之後才進入唯讀階段 */
    }
    if (c.kt_c) { free((void *)c.kt_c); free((void *)c.kt_d); }
    return NULL;
}

/* CZ_PIN="0,2,4,6,1,3,5,7" → 第 t 個執行緒綁到清單第 t 個 CPU */
static inline int cz_parse_pin(int *out, int max)
{
    const char *s = getenv("CZ_PIN");
    int n = 0;
    while (s && *s && n < max) {
        out[n++] = atoi(s);
        s = strchr(s, ',');
        if (s) s++;
    }
    return n;
}

/* 執行整個團隊；呼叫前要設好 dom/ndom/sched/T/memo，回傳時 res[] 已填好 */
static inline void cz_team_run(cz_team *tm)
{
    static int pin[256];
    tm->npin = cz_parse_pin(pin, 256);
    tm->pin = pin;
    for (int d = 0; d < CZ_MAX_DOM; d++) tm->ctr[d].next = 0;
    if (pthread_barrier_init(&tm->bar, NULL, (unsigned)tm->T)) { fprintf(stderr, "barrier init failed\n"); exit(1); }
    pthread_t *th = (pthread_t *)cz_malloc(sizeof(pthread_t) * tm->T);
    cz_targ *args = (cz_targ *)cz_malloc(sizeof(cz_targ) * tm->T);
    for (int t = 0; t < tm->T; t++) {
        memset(&tm->res[t], 0, sizeof(cz_tres));
        args[t].team = tm;
        args[t].tid = t;
        if (pthread_create(&th[t], NULL, cz_worker, &args[t])) { fprintf(stderr, "pthread_create failed\n"); exit(1); }
    }
    for (int t = 0; t < tm->T; t++) pthread_join(th[t], NULL);
    pthread_barrier_destroy(&tm->bar);
    free(th);
    free(args);
}

static inline cz_tres *cz_tres_alloc(int T)
{
    cz_tres *r;
    if (posix_memalign((void **)&r, 64, sizeof(cz_tres) * T)) { fprintf(stderr, "posix_memalign failed\n"); exit(1); }
    return r;
}

static inline uint16_t *cz_memo_alloc(uint64_t M)
{
    if (!M) return NULL;
    uint16_t *m = (uint16_t *)cz_malloc(M * sizeof(uint16_t));
    memset(m, 0, M * sizeof(uint16_t));   /* 預先觸碰頁面：page fault 歸在 setup，不算進計算時間 */
    return m;
}

#endif /* CZ_THREADS_H */
