/*
 * 循序參考版（正確性的標準答案）
 *
 * 演算法刻意與 Rodinia 3.1 原版完全相同：
 *   - 初始群中心 = 前 K 個點（原版 rand() 被註解掉）
 *   - 收斂：do { ... } while (delta > threshold && loop++ < 500)
 *   - 距離用 float、與原版 euclid_dist_2 相同的運算順序；比較用 '<'，平手時取較小的群編號
 *   - 空群的中心維持原值
 * 唯一的差別：群中心的累加器預設用 double（--variant double），避免 N 很大時 float 累加的誤差。
 * --variant float 則用 float 累加器，與原版逐位元相同（編譯時關閉 FMA 收縮，見 Makefile）。
 */
#include <float.h>
#include "../common/kmeans_common.h"

static int nearest(const float *pt, const float *centers, int K, int D)
{
    int index = 0;
    float min_dist = FLT_MAX;
    for (int k = 0; k < K; k++) {
        const float *c = centers + (size_t)k * D;
        float ans = 0.0f;
        for (int j = 0; j < D; j++)
            ans += (pt[j] - c[j]) * (pt[j] - c[j]);
        if (ans < min_dist) {
            min_dist = ans;
            index = k;
        }
    }
    return index;
}

int main(int argc, char **argv)
{
    km_opts o;
    km_parse(argc, argv, &o, "double");
    int use_double = strcmp(o.variant, "double") == 0;
    if (!use_double && strcmp(o.variant, "float") != 0) {
        fprintf(stderr, "serial: --variant must be double or float\n");
        return 1;
    }

    int N, D;
    double t0 = km_now();
    float *x = km_read(o.input, &N, &D);
    double io_s = km_now() - t0;
    int K = o.k;
    if (K > N) {
        fprintf(stderr, "K (%d) > N (%d)\n", K, N);
        return 1;
    }

    float  *centers = (float *)km_malloc(sizeof(float) * K * D);
    double *sum_d   = (double *)km_calloc((size_t)K * D, sizeof(double));
    float  *sum_f   = (float *)km_calloc((size_t)K * D, sizeof(float));
    int    *count   = (int *)km_calloc(K, sizeof(int));
    int    *membership = (int *)km_malloc(sizeof(int) * N);
    memcpy(centers, x, sizeof(float) * K * D);
    for (int i = 0; i < N; i++) membership[i] = -1;

    double t_assign = 0, t_update = 0;
    int trace = getenv("KM_TRACE") != NULL;
    int iters = 0, loop = 0;
    double delta;
    double t_start = km_now();
    do {
        double ta = km_now();
        delta = 0;
        for (int i = 0; i < N; i++) {
            const float *pt = x + (size_t)i * D;
            int c = nearest(pt, centers, K, D);
            if (membership[i] != c) delta += 1.0;
            membership[i] = c;
            count[c]++;
            if (use_double)
                for (int j = 0; j < D; j++) sum_d[(size_t)c * D + j] += pt[j];
            else
                for (int j = 0; j < D; j++) sum_f[(size_t)c * D + j] += pt[j];
        }
        double tb = km_now();
        for (int k = 0; k < K; k++) {
            for (int j = 0; j < D; j++) {
                size_t idx = (size_t)k * D + j;
                if (count[k] > 0)
                    centers[idx] = use_double ? (float)(sum_d[idx] / count[k]) : sum_f[idx] / count[k];
                sum_d[idx] = 0;
                sum_f[idx] = 0;
            }
            count[k] = 0;
        }
        if (trace) fprintf(stderr, "TRACE,%d,%.0f\n", iters, delta);   /* KM_TRACE=1：每輪換群點數，畫收斂曲線用 */
        t_assign += tb - ta;
        t_update += km_now() - tb;
        iters++;
    } while (km_keep_going(&o, iters, delta, &loop));
    double total = km_now() - t_start;

    if (!o.quiet) printf("serial(%s): N=%d D=%d K=%d iterations=%d\n", o.variant, N, D, K, iters);
    if (o.output) km_write_output(o.output, membership, N, D, K, iters, centers);

    km_result r;
    km_result_init(&r, "serial", &o, N, D);
    r.threads = 1;
    r.ranks = 1;
    r.iters = iters;
    r.total_s = total;
    r.per_iter_ms = 1e3 * total / iters;
    r.kernel_ms = 1e3 * t_assign / iters;
    r.cpu_reduce_ms = 1e3 * t_update / iters;
    r.io_s = io_s;
    r.checksum = km_checksum(membership, N);
    km_print_csv(&r);

    free(x); free(centers); free(sum_d); free(sum_f); free(count); free(membership);
    return 0;
}
