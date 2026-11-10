/*
 * Pthreads 版 T1–T4
 *
 *   --variant none      T1：不記憶化（純 compute bound）
 *   --variant private   T2：每個執行緒一張私有表，只記錄自己算過的起點（記憶體 ×T）
 *   --variant shared    T3：所有執行緒共用一張表，讀寫都用 relaxed atomic（良性 race，見 docs/design_decisions.md）
 *   --variant twophase  T4：階段一平行建立 [1, M)（同 T3 的方式）→ barrier → 階段二表唯讀，平行處理 [M, N)
 *
 * 分配：-s block|cyclic|dynamic，-c chunk。演算法優化：--opt merge,ctz,ktable=K（預設 merge,ctz = S2 等級）。
 * -M 預設：none = 0，其他 = min(N, 1e8)。
 * 環境變數 CZ_PIN="0,2,4,6,..." 可把執行緒依序綁到指定 CPU。
 */
#include "../common/cz_threads.h"

int main(int argc, char **argv)
{
    cz_opts o;
    cz_parse(argc, argv, &o, "shared");
    if (!o.opt_given) o.merge = o.ctz = 1;

    int memo_kind;   /* 0 none, 1 private, 2 shared, 3 twophase */
    if (!strcmp(o.variant, "none")) memo_kind = 0;
    else if (!strcmp(o.variant, "private")) memo_kind = 1;
    else if (!strcmp(o.variant, "shared")) memo_kind = 2;
    else if (!strcmp(o.variant, "twophase")) memo_kind = 3;
    else { fprintf(stderr, "pthread: --variant must be none|private|shared|twophase\n"); return 1; }

    int T = o.threads;
    double t0 = cz_now();
    uint64_t M = memo_kind ? cz_memo_size(&o, 100000000LL) : 0;

    cz_team tm;
    memset(&tm, 0, sizeof tm);
    tm.T = T;
    tm.sched = o.sched;
    tm.o = &o;
    tm.M = M;
    tm.res = cz_tres_alloc(T);
    if (memo_kind == 1 && M) {
        tm.private_memo = (uint16_t **)cz_malloc(sizeof(uint16_t *) * T);
        for (int t = 0; t < T; t++) tm.private_memo[t] = cz_memo_alloc(M);
    } else {
        tm.shared_memo = cz_memo_alloc(M);
    }

    cz_domain all = {1, o.N, o.chunk, 0, 1, 1};
    if (o.sched == CZ_BLOCK) all.chunk = 1;   /* block：直接把數字切成 T 段 */
    if (memo_kind == 3 && M > 1) {
        tm.dom[0] = all; tm.dom[0].hi = M;    /* 階段一：[1, M)，邊算邊填表 */
        tm.dom[1] = all; tm.dom[1].lo = M;    /* 階段二：[M, N)，表唯讀（s >= M 不會寫入） */
        tm.ndom = 2;
    } else {
        tm.dom[0] = all;
        tm.ndom = 1;
    }
    double t1 = cz_now();
    cz_team_run(&tm);
    double t2 = cz_now();

    cz_acc a;
    cz_acc_init(&a);
    double *tt = (double *)cz_malloc(sizeof(double) * T);
    for (int t = 0; t < T; t++) {
        cz_acc_merge(&a, &tm.res[t].acc);   /* join 之後由主執行緒依 cz_better 合併 */
        tt[t] = tm.res[t].t_compute;
    }

    static const char *names[] = {"none", "private", "shared", "twophase"};
    cz_report r;
    cz_report_init(&r, "pthread", &o, M);
    r.variant = cz_label(&o, names[memo_kind]);
    r.threads = T;
    r.ranks = 1;
    r.sched = cz_sched_name[o.sched];
    r.chunk = (long long)all.chunk;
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
