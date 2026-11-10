/*
 * datagen —— 合成 K-means 資料產生器，輸出 Rodinia 二進位格式（int N, int D, float[N*D]）
 *
 *   用法：datagen N D Ktrue spread seed out.bin [distinct_first]
 *
 * distinct_first = 1 時，前 Ktrue 個點依序來自第 0..Ktrue-1 個真實群（其餘點照常隨機）。
 * 原版用「前 K 個點」當初始中心，所以這樣產生的資料會直接收斂到真實分群，答案不受浮點順序影響，
 * 適合做嚴格的正確性測試（見 docs/verification.md）。預設 0（完全隨機，規格 §6.2 的原始定義）。
 *
 * 在 [0,100]^D 均勻放 Ktrue 個真實中心；每個點均勻選一個中心，再加上 N(0, spread^2) 的雜訊。
 * 用自己寫的 PRNG（splitmix64 + xoshiro256**）而不是 rand()，確保不同機器、不同 libc 產生的檔案位元相同。
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

static uint64_t s[4];

static uint64_t splitmix64(uint64_t *x)
{
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static uint64_t next_u64(void)
{
    uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t; s[3] = rotl(s[3], 45);
    return r;
}

/* [0,1) 的 double，53 bits */
static double uniform(void) { return (double)(next_u64() >> 11) * 0x1.0p-53; }

/* Box-Muller；每次產生兩個，快取一個 */
static double gaussian(void)
{
    static int have = 0;
    static double cached;
    if (have) { have = 0; return cached; }
    double u1, u2;
    do { u1 = uniform(); } while (u1 <= 0.0);
    u2 = uniform();
    double r = sqrt(-2.0 * log(u1));
    cached = r * sin(2.0 * M_PI * u2);
    have = 1;
    return r * cos(2.0 * M_PI * u2);
}

int main(int argc, char **argv)
{
    if (argc != 7 && argc != 8) {
        fprintf(stderr, "usage: %s N D Ktrue spread seed out.bin [distinct_first]\n", argv[0]);
        return 1;
    }
    long N = atol(argv[1]);
    int D = atoi(argv[2]), Kt = atoi(argv[3]);
    double spread = atof(argv[4]);
    uint64_t seed = strtoull(argv[5], NULL, 10);
    int distinct_first = (argc == 8) ? atoi(argv[7]) : 0;
    if (N <= 0 || N > 2147483647L || D <= 0 || Kt <= 0) {
        fprintf(stderr, "bad arguments (N must fit in int, as in the Rodinia format)\n");
        return 1;
    }
    for (int i = 0; i < 4; i++) s[i] = splitmix64(&seed);

    double *centers = malloc(sizeof(double) * Kt * D);
    for (int k = 0; k < Kt * D; k++) centers[k] = 100.0 * uniform();

    FILE *f = fopen(argv[6], "wb");
    if (!f || !centers) { perror("datagen"); return 1; }
    int hdr[2] = {(int)N, D};
    fwrite(hdr, sizeof(int), 2, f);

    /* 分批寫出，避免一次配置 N*D 個 float（N=5e7、D=128 時有 25 GB） */
    const long chunk = 65536;
    float *buf = malloc(sizeof(float) * chunk * D);
    if (!buf) { perror("datagen"); return 1; }
    for (long base = 0; base < N; base += chunk) {
        long n = (N - base < chunk) ? N - base : chunk;
        for (long i = 0; i < n; i++) {
            int c = (int)(uniform() * Kt);   /* 一律消耗一次亂數，讓兩種模式其餘點的雜訊序列相同 */
            if (distinct_first && base + i < Kt) c = (int)(base + i);
            for (int d = 0; d < D; d++)
                buf[i * D + d] = (float)(centers[c * D + d] + spread * gaussian());
        }
        if (fwrite(buf, sizeof(float), (size_t)n * D, f) != (size_t)n * D) {
            perror("datagen: write");
            return 1;
        }
    }
    fclose(f);
    free(buf);
    free(centers);
    return 0;
}
