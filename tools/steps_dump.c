/*
 * steps_dump —— 輸出每個起點在 GPU kernel 迴圈中的「迭代次數」，給 tools/warp_efficiency.py 算理論 SIMT 效率
 *
 *   steps_dump -N <N> [-M <M>] [--opt merge,ctz] -D <out.bin>
 *
 * 模擬 cuda/collatz_cuda.cu 的 k_gridstride 內層迴圈：每次迭代 = 一次（可能的）查表 + 一步。
 * 表是完整的 [1, M) 表，所以 2 <= n < M 時查表必中，算 1 次迭代。
 * 不加任何選項時，迭代次數 = 標準步數 steps(n)。
 * 輸出：uint16 work[N-1]，對應 n = 1 .. N-1（little-endian）。
 */
#include "../common/collatz_common.h"

int main(int argc, char **argv)
{
    cz_opts o;
    cz_parse(argc, argv, &o, "gpu-loop");
    if (!o.detail) { fprintf(stderr, "steps_dump: need -D <output file>\n"); return 1; }
    uint64_t M = o.M > 0 ? (uint64_t)o.M : 0;
    FILE *f = fopen(o.detail, "wb");
    if (!f) { perror(o.detail); return 1; }
    enum { BUF = 1 << 20 };
    uint16_t *buf = (uint16_t *)cz_malloc(BUF * sizeof(uint16_t));
    size_t k = 0;
    for (uint64_t s = 1; s < o.N; s++) {
        uint64_t n = s;
        uint32_t it = 0;
        while (n != 1) {
            it++;
            if (n < M) break;   /* 查表命中 */
            if (n & 1) {
                if (n > CZ_OVF_LIMIT) cz_overflow(s, n);
                n = o.merge ? (3 * n + 1) >> 1 : 3 * n + 1;
            } else {
                n >>= o.ctz ? __builtin_ctzll(n) : 1;
            }
        }
        buf[k++] = (uint16_t)(it > 65535 ? 65535 : it);
        if (k == BUF) { fwrite(buf, sizeof(uint16_t), k, f); k = 0; }
    }
    fwrite(buf, sizeof(uint16_t), k, f);
    fclose(f);
    free(buf);
    return 0;
}
