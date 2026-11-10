/*
 * 循序版 S0–S3（baseline 與正確性標準）
 *
 *   --variant s0  每個起點從頭模擬到 1，不做任何優化
 *   --variant s1  + 記憶化：uint16_t memo[M]；途中遇到 n < s 且 n < M 就加上 memo[n] 結束
 *   --variant s2  + (3n+1)/2 合併步 + ctz 一次去掉所有尾端 0
 *   --variant s3  + k 步查表（預設 k=12，--opt ktable=K 可改）
 * --opt 會覆蓋版本預設的演算法優化（例如 --variant s1 --opt merge 只開合併步），方便做 ablation。
 * -M 預設：s0 = 0，其他 = min(N, 1e8)。
 */
#include "../common/collatz_common.h"

int main(int argc, char **argv)
{
    cz_opts o;
    cz_parse(argc, argv, &o, "s2");

    int level;
    if (!strcmp(o.variant, "s0")) level = 0;
    else if (!strcmp(o.variant, "s1")) level = 1;
    else if (!strcmp(o.variant, "s2")) level = 2;
    else if (!strcmp(o.variant, "s3")) level = 3;
    else { fprintf(stderr, "serial: --variant must be s0|s1|s2|s3\n"); return 1; }
    if (!o.opt_given) {
        o.merge = o.ctz = (level >= 2);
        o.kbits = (level >= 3) ? 12 : 0;
    }

    if (o.have_single) {   /* 溢位單元測試：直接算一個值 */
        cz_ctx c;
        cz_ctx_init(&c, &o, NULL, 0, 1);
        cz_memo_stats st = {0, 0};
        printf("steps(%llu) = %u\n", (unsigned long long)o.single, cz_steps(&c, o.single, &st));
        return 0;
    }

    double t0 = cz_now();
    uint64_t M = cz_memo_size(&o, level == 0 ? 0 : 100000000LL);
    uint16_t *memo = NULL;
    if (M) {
        memo = (uint16_t *)cz_malloc(M * sizeof(uint16_t));
        memset(memo, 0, M * sizeof(uint16_t));   /* 預先觸碰所有頁面，page fault 不算進計算時間 */
    }
    cz_ctx c;
    cz_ctx_init(&c, &o, memo, M, 1);
    double t1 = cz_now();

    cz_acc a;
    cz_acc_init(&a);
    cz_range(&c, 1, o.N, &a, 1);
    double t2 = cz_now();

    cz_report r;
    cz_report_init(&r, "serial", &o, M);
    r.variant = cz_label(&o, o.variant);
    r.threads = 1;
    r.ranks = 1;
    r.setup_s = t1 - t0;
    r.compute_s = t2 - t1;
    r.total_s = t2 - t0;
    r.imbalance = 1.0;
    if (M) { r.lookups = (long long)a.st.lookups; r.hits = (long long)a.st.hits; }
    if (!o.quiet)
        printf("N=%llu best_n=%llu best_steps=%u sum_steps=%llu (%.3f s)\n", (unsigned long long)o.N,
               (unsigned long long)a.best_n, a.best_steps, (unsigned long long)a.sum, r.compute_s);
    FILE *df = cz_detail_open(o.detail);
    cz_detail_row(df, &r, 0, &a, r.compute_s);
    if (df) fclose(df);
    cz_print_csv(&r, &a);
    free(memo);
    return 0;
}
