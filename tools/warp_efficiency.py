#!/usr/bin/env python3
"""
warp_efficiency.py —— 由 steps_dump 的輸出計算 C1（grid-stride）的理論 SIMT 效率

C1 中一個 warp 的 32 個 lane 處理 32 個連續的起點 n = 1+32g .. 32+32g，整個 warp 要跑
max(work) 次迭代，其中只有 sum(work) 個 lane-迭代是有用的：
    效率(g) = sum(work) / (32 × max(work))
整體效率 = Σ sum(work) / Σ (32 × max(work))（以工作量加權，等於「有用的 lane-迭代比例」）

用法：
  bin/steps_dump -N 1e8 -D /tmp/w.bin [--opt merge,ctz] [-M 1e6]
  tools/warp_efficiency.py /tmp/w.bin [--warp 32] [--csv out.csv] [--label 名稱]
"""
import argparse
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--warp", type=int, default=32)
    ap.add_argument("--csv", help="把結果附加到這個 CSV")
    ap.add_argument("--label", default="")
    a = ap.parse_args()

    w = np.fromfile(a.dump, dtype="<u2").astype(np.int64)
    n = (w.size // a.warp) * a.warp          # 最後不滿一個 warp 的部分不計
    g = w[:n].reshape(-1, a.warp)
    useful = int(g.sum())
    issued = int(g.max(axis=1).sum()) * a.warp
    eff = useful / issued if issued else 1.0
    per = g.sum(axis=1) / np.maximum(g.max(axis=1) * a.warp, 1)
    q = np.percentile(per, [5, 25, 50, 75, 95])
    useful_pn = useful / g.size        # 每個數字平均有用的迭代數
    issued_pn = issued / g.size        # 每個數字平均實際發出的 lane-迭代（含陪跑）：與 C1 的 kernel 時間成正比
    print(f"numbers={w.size} warps={g.shape[0]} efficiency={eff:.4f} useful/number={useful_pn:.2f} issued/number={issued_pn:.2f} "
          f"per-warp p5/p25/p50/p75/p95 = " + "/".join(f"{x:.3f}" for x in q))
    if a.csv:
        import os
        new = not os.path.exists(a.csv)
        with open(a.csv, "a") as f:
            if new:
                f.write("label,numbers,warp,efficiency,p5,p25,p50,p75,p95,useful_per_number,issued_per_number\n")
            f.write(f"{a.label},{w.size},{a.warp},{eff:.6f}," + ",".join(f"{x:.6f}" for x in q) + f",{useful_pn:.4f},{issued_pn:.4f}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
