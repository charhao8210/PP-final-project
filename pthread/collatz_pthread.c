/*
 * Pthreads 版 T1–T4
 *
 *   --variant none      T1：不記憶化
 *   --variant private   T2：每個執行緒一張私有表，只記錄自己算過的起點（記憶體 ×T）
 *   --variant shared    T3：所有執行緒共用一張表，讀寫都用 relaxed atomic（良性 race）
 *   --variant twophase  T4：階段一平行建立 [1, M)（同 T3）→ barrier → 階段二表唯讀，處理 [M, N)
 *
 * -s block|cyclic|dynamic、-c chunk；--opt 預設 merge,ctz（S2 等級）；-M 預設 min(N, 1e8)。
 */
#include "../common/cz_threads.h"

int main(int argc, char **argv)
{
    cz_opts o;
    cz_parse(argc, argv, &o, "shared");
    if (!o.opt_given) o.merge = o.ctz = 1;

    static const char *names[] = {"none", "private", "shared", "twophase"};
    int kind = -1;
    for (int i = 0; i < 4; i++) if (!strcmp(o.variant, names[i])) kind = i;
    if (kind < 0) { fprintf(stderr, "pthread: --variant must be none|private|shared|twophase\n"); return 1; }

    int T = o.threads;
    double t0 = cz_now();
    uint64_t M = kind ? cz_memo_size(&o, 100000000LL) : 0;

    cz_team tm;
    memset(&tm, 0, sizeof tm);
    tm.T = T;
    tm.sched = o.sched;
    tm.chunk = o.chunk;
    tm.o = &o;
    tm.M = M;
    if (kind == 1 && M) {
        tm.private_memo = (uint16_t **)cz_malloc(sizeof(uint16_t *) * T);
        for (int t = 0; t < T; t++) tm.private_memo[t] = cz_memo_alloc(M);
    } else {
        tm.shared_memo = cz_memo_alloc(M);
    }
    if (kind == 3 && M > 1) {
        tm.phase[0] = (cz_phase){1, M, 1};     /* 階段一：[1, M)，邊算邊填表 */
        tm.phase[1] = (cz_phase){M, o.N, 1};   /* 階段二：[M, N)，表唯讀（s >= M 不會寫入） */
        tm.nphase = 2;
    } else {
        tm.phase[0] = (cz_phase){1, o.N, 1};
        tm.nphase = 1;
    }
    double t1 = cz_now();
    cz_team_run(&tm);
    double t2 = cz_now();

    cz_acc a;
    cz_acc_init(&a);
    double tt[256];
    for (int t = 0; t < T; t++) {
        cz_acc_merge(&a, &tm.res[t].acc);   /* join 之後由主執行緒依 cz_better 合併 */
        tt[t] = tm.res[t].t_compute;
    }

    cz_report r;
    cz_report_init(&r, "pthread", &o, M);
    r.variant = cz_label(&o, names[kind]);
    r.threads = T;
    r.ranks = 1;
    r.sched = cz_sched_name[o.sched];
    r.chunk = o.sched == CZ_BLOCK ? -1 : (long long)o.chunk;
    r.setup_s = t1 - t0;
    r.compute_s = t2 - t1;
    r.total_s = t2 - t0;
    r.imbalance = cz_imbalance(tt, T);
    if (M) { r.lookups = (long long)a.st.lookups; r.hits = (long long)a.st.hits; }
    if (!o.quiet)
        printf("N=%llu T=%d best_n=%llu best_steps=%u sum_steps=%llu (%.3f s, imbalance %.3f)\n",
               (unsigned long long)o.N, T, (unsigned long long)a.best_n, a.best_steps,
               (unsigned long long)a.sum, r.compute_s, r.imbalance);
    FILE *df = cz_detail_open(o.detail);
    for (int t = 0; t < T; t++) cz_detail_row(df, &r, t, &tm.res[t].acc, tm.res[t].t_compute);
    if (df) fclose(df);
    cz_print_csv(&r, &a);
    return 0;
}
