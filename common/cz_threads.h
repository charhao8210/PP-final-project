/*
 * cz_threads.h —— Pthreads 的執行緒團隊（pthread 版與 MPI hybrid 共用）
 *
 * 一個團隊要處理 1 或 2 個 phase，每個 phase 是一段連續的數字 [lo, hi)。
 * phase 之間用 pthread_barrier_wait 隔開（T4：先建好 [1, M) 的表，再處理 [M, N)）。
 *
 * 三種分配方式（把 [lo, hi) 分給 T 個執行緒）：
 *   block   ：執行緒 t 拿連續的一段 [lo + len·t/T, lo + len·(t+1)/T)
 *   cyclic  ：切成 chunk 個數字一塊，第 c 塊給執行緒 c mod T
 *   dynamic ：共享計數器記錄「下一塊」，誰做完誰用 atomic fetch_add 拿下一塊
 */
#ifndef CZ_THREADS_H
#define CZ_THREADS_H

#include <pthread.h>
#include <sched.h>
#include "collatz_common.h"

typedef struct {
    uint64_t lo, hi;
    int count;   /* 1：計入答案；0：只建表（MPI 的建表階段） */
} cz_phase;

/* 每個執行緒的結果放在對齊 64 bytes 的結構裡，各自只寫自己那一份，不會 false sharing */
typedef struct __attribute__((aligned(64))) {
    cz_acc acc;
    double t_compute;   /* 處理數字的時間，不含等 barrier */
} cz_tres;

/* 動態分配的計數器獨佔一條 cache line */
typedef struct __attribute__((aligned(64))) {
    uint64_t next;
} cz_counter;

typedef struct {
    int T, sched;
    uint64_t chunk;
    cz_phase phase[2];
    int nphase;
    cz_counter ctr[2];
    pthread_barrier_t bar;
    const cz_opts *o;
    uint64_t M;
    uint16_t *shared_memo;   /* T3／T4／MPI：所有執行緒共用一張表 */
    uint16_t **private_memo; /* T2：每個執行緒一張 */
    int pin[64], npin;       /* CZ_PIN：綁核清單 */
    cz_tres *res;
} cz_team;

typedef struct { cz_team *team; int tid; } cz_targ;

static void *cz_worker(void *p)
{
    cz_targ *arg = (cz_targ *)p;
    cz_team *tm = arg->team;
    int t = arg->tid, T = tm->T;
    cz_tres *r = &tm->res[t];

    if (tm->npin) {   /* 綁核：每個節點有 4 個大核 + 4 個小核，綁在哪裡會影響 load balancing */
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(tm->pin[t % tm->npin], &cs);
        pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    }

    cz_ctx c;   /* 平行版查表規則：查到非 0 就用（表不是依序填滿的，n < s 不保證已知） */
    cz_ctx_init(&c, tm->o, tm->private_memo ? tm->private_memo[t] : tm->shared_memo, tm->M, 0);
    cz_acc_init(&r->acc);

    for (int ph = 0; ph < tm->nphase; ph++) {
        uint64_t lo = tm->phase[ph].lo, hi = tm->phase[ph].hi, len = hi > lo ? hi - lo : 0, ch = tm->chunk;
        int count = tm->phase[ph].count;
        double t0 = cz_now();
        if (tm->sched == CZ_BLOCK) {
            cz_range(&c, lo + len * t / T, lo + len * (t + 1) / T, &r->acc, count);
        } else if (tm->sched == CZ_CYCLIC) {
            for (uint64_t a = lo + (uint64_t)t * ch; a < hi; a += (uint64_t)T * ch)
                cz_range(&c, a, a + ch < hi ? a + ch : hi, &r->acc, count);
        } else {
            for (;;) {
                /* relaxed 就夠：只需要「每一塊恰好被一個執行緒拿到」，這由 fetch_add 的原子性保證 */
                uint64_t k = __atomic_fetch_add(&tm->ctr[ph].next, 1, __ATOMIC_RELAXED);
                uint64_t a = lo + k * ch;
                if (a >= hi) break;
                cz_range(&c, a, a + ch < hi ? a + ch : hi, &r->acc, count);
            }
        }
        r->t_compute += cz_now() - t0;
        if (ph + 1 < tm->nphase) pthread_barrier_wait(&tm->bar);   /* T4：表建完才進入唯讀階段 */
    }
    if (c.kt_c) { free((void *)c.kt_c); free((void *)c.kt_d); }
    return NULL;
}

/* 執行整個團隊；呼叫前設好 T、sched、chunk、phase、memo；回傳時 res[] 已填好 */
static void cz_team_run(cz_team *tm)
{
    const char *s = getenv("CZ_PIN");   /* 例如 CZ_PIN=0,2,4,6,1,3,5,7 */
    tm->npin = 0;
    while (s && *s && tm->npin < 64) {
        tm->pin[tm->npin++] = atoi(s);
        s = strchr(s, ',');
        if (s) s++;
    }
    if (posix_memalign((void **)&tm->res, 64, sizeof(cz_tres) * tm->T)) { fprintf(stderr, "posix_memalign failed\n"); exit(1); }
    memset(tm->res, 0, sizeof(cz_tres) * tm->T);
    tm->ctr[0].next = tm->ctr[1].next = 0;
    pthread_barrier_init(&tm->bar, NULL, (unsigned)tm->T);
    pthread_t th[256];
    cz_targ args[256];
    if (tm->T > 256) { fprintf(stderr, "at most 256 threads\n"); exit(1); }
    for (int t = 0; t < tm->T; t++) {
        args[t].team = tm;
        args[t].tid = t;
        if (pthread_create(&th[t], NULL, cz_worker, &args[t])) { fprintf(stderr, "pthread_create failed\n"); exit(1); }
    }
    for (int t = 0; t < tm->T; t++) pthread_join(th[t], NULL);
    pthread_barrier_destroy(&tm->bar);
}

/* 配置記憶化表並預先觸碰每一頁：page fault 算在 setup，不混進計算時間 */
static uint16_t *cz_memo_alloc(uint64_t M)
{
    if (!M) return NULL;
    uint16_t *m = (uint16_t *)cz_malloc(M * sizeof(uint16_t));
    memset(m, 0, M * sizeof(uint16_t));
    return m;
}

#endif /* CZ_THREADS_H */
