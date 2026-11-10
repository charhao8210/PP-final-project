#!/usr/bin/env python3
"""
gen_expected.py —— 用「獨立於 C 程式」的 Python 實作計算小 N 的標準答案

與 C 版不共用任何程式碼：Python 大整數、最直接的定義（偶數 n/2、奇數 3n+1），
只加上「n < s 時用已算好的 steps[n]」的循序記憶化（與定義等價，因為 steps 是確定的函數）。
輸出 N,best_n,best_steps,sum_steps 到 stdout。

用法：tools/gen_expected.py 2 3 28 56 1e6 ...
"""
import sys


def table(limit):
    steps = [0] * max(limit, 2)
    for s in range(2, limit):
        n, k = s, 0
        while n >= s:          # n == s 一開始成立；降到 s 以下就查表
            n = n // 2 if n % 2 == 0 else 3 * n + 1
            k += 1
        steps[s] = k + steps[n]
    return steps


def answer(steps, N):
    best_n, best = 1, 0
    for n in range(1, N):
        if steps[n] > best:     # 嚴格大於：同步數時保留較小的 n
            best_n, best = n, steps[n]
    return best_n, best, sum(steps[1:N])


def main():
    Ns = [int(float(x)) for x in sys.argv[1:]]
    st = table(max(Ns))
    assert st[27] == 111, "steps(27) must be 111"
    for N in Ns:
        print("%d,%d,%d,%d" % ((N,) + answer(st, N)))


if __name__ == "__main__":
    main()
