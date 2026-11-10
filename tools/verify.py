#!/usr/bin/env python3
"""
verify.py —— 比對兩個 K-means 輸出檔（-o / -O 產生的 KMO1 格式）

用法：
  verify.py REF TEST [--data input.bin] [--mode fixed|converge]
            [--max-mismatch 1e-4] [--max-relerr 1e-4] [--max-iter-diff 2] [--max-sse-relerr 1e-6]

檢查項目（全部通過才回傳 0）：
  1. N、D、K 相同
  2. membership 不一致的點比例 <= --max-mismatch（預設 0.01%）
  3. 群中心每個座標的相對誤差 <= --max-relerr（分母用 max(|ref|, 1)，避免座標接近 0 時爆掉）
  4. converge 模式：迭代次數差 <= --max-iter-diff
  5. 有 --data 時：兩邊各自的 SSE（目標函數，用 double 計算）相對差 <= --max-sse-relerr
     —— 收斂模式下 membership 可能因浮點順序合理地不同（見 docs/verification.md），
        SSE 是「分群品質是否一樣好」的指標。
  6. 有 --data 時：自我一致性。所有版本最後一步都是「用最後一輪的 membership 求平均」，
     所以 TEST 的每個非空群中心應等於 mean(x[mem==k])（用 double 重算）。
     相對誤差 <= --max-self-relerr。這直接檢查歸約算術，不受 membership 差異影響。
"""
import argparse
import struct
import sys

import numpy as np

MAGIC = 0x314F4D4B


def load_out(path):
    with open(path, "rb") as f:
        hdr = f.read(20)
        magic, n, d, k, iters = struct.unpack("<5i", hdr)
        if magic != MAGIC:
            sys.exit(f"{path}: not a KMO1 file")
        mem = np.fromfile(f, dtype="<i4", count=n)
        cen = np.fromfile(f, dtype="<f4", count=k * d).reshape(k, d)
    if mem.size != n or cen.size != k * d:
        sys.exit(f"{path}: truncated")
    return dict(N=n, D=d, K=k, iters=iters, mem=mem, cen=cen)


def load_data(path):
    with open(path, "rb") as f:
        n, d = struct.unpack("<2i", f.read(8))
    return np.memmap(path, dtype="<f4", mode="r", offset=8, shape=(n, d))


def sse(x, mem, cen):
    """sum over points of ||x_i - c_{mem_i}||^2，分塊以控制記憶體"""
    total = 0.0
    c = cen.astype(np.float64)
    for s in range(0, x.shape[0], 1 << 20):
        xs = np.asarray(x[s:s + (1 << 20)], dtype=np.float64)
        diff = xs - c[mem[s:s + xs.shape[0]]]
        total += float(np.einsum("ij,ij->", diff, diff))
    return total


def self_consistency(x, mem, cen):
    """回傳 max |cen_k - mean(x[mem==k])| / max(|mean|, 1)，只看非空群"""
    k, d = cen.shape
    sums = np.zeros((k, d))
    cnt = np.bincount(mem, minlength=k).astype(np.float64)
    for s in range(0, x.shape[0], 1 << 20):
        xs = np.asarray(x[s:s + (1 << 20)], dtype=np.float64)
        ms = mem[s:s + xs.shape[0]]
        for j in range(d):
            sums[:, j] += np.bincount(ms, weights=xs[:, j], minlength=k)
    nz = cnt > 0
    mean = sums[nz] / cnt[nz, None]
    rel = np.abs(cen[nz].astype(np.float64) - mean) / np.maximum(np.abs(mean), 1.0)
    return float(rel.max()) if rel.size else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("test")
    ap.add_argument("--data")
    ap.add_argument("--mode", choices=["fixed", "converge"], default="fixed")
    ap.add_argument("--max-mismatch", type=float, default=1e-4)
    ap.add_argument("--max-relerr", type=float, default=1e-4)
    ap.add_argument("--max-iter-diff", type=int, default=2)
    ap.add_argument("--max-sse-relerr", type=float, default=1e-6)
    ap.add_argument("--max-self-relerr", type=float, default=1e-4)
    ap.add_argument("--expect-fail", action="store_true",
                    help="反向測試：預期 TEST 是錯的（例如原版在 K*D > 1088 時）")
    a = ap.parse_args()

    r, t = load_out(a.ref), load_out(a.test)
    ok = True
    msgs = []
    if (r["N"], r["D"], r["K"]) != (t["N"], t["D"], t["K"]):
        print(f"FAIL shape: ref N,D,K={r['N']},{r['D']},{r['K']} test={t['N']},{t['D']},{t['K']}")
        return 0 if a.expect_fail else 1

    mism = int(np.count_nonzero(r["mem"] != t["mem"]))
    frac = mism / r["N"]
    bad_mem = (t["mem"] < 0) | (t["mem"] >= t["K"])
    if bad_mem.any():
        ok = False
        msgs.append(f"{int(bad_mem.sum())} invalid membership values")
    if frac > a.max_mismatch:
        ok = False
    msgs.append(f"mismatch={mism} ({frac:.3e})")

    with np.errstate(invalid="ignore"):
        rel = np.abs(t["cen"].astype(np.float64) - r["cen"]) / np.maximum(np.abs(r["cen"]), 1.0)
    maxrel = float(np.nanmax(rel)) if np.isfinite(rel).all() else float("inf")
    if not maxrel <= a.max_relerr:
        ok = False
    msgs.append(f"center_relerr={maxrel:.3e}")

    di = abs(r["iters"] - t["iters"])
    msgs.append(f"iters ref={r['iters']} test={t['iters']}")
    if a.mode == "converge" and di > a.max_iter_diff:
        ok = False

    if a.data:
        x = load_data(a.data)
        sr, st = sse(x, r["mem"], r["cen"]), sse(x, t["mem"], t["cen"])
        srel = abs(st - sr) / max(sr, 1e-300)
        msgs.append(f"sse_relerr={srel:.3e}")
        if srel > a.max_sse_relerr:
            ok = False
        if not bad_mem.any():
            selfrel = self_consistency(x, t["mem"], t["cen"])
            msgs.append(f"self_relerr={selfrel:.3e}")
            if selfrel > a.max_self_relerr:
                ok = False

    status = "PASS" if ok else "FAIL"
    if a.expect_fail:
        status = "PASS (expected failure observed)" if not ok else "FAIL (expected failure NOT observed)"
        ok = not ok
    print(f"{status} [{a.mode}] " + " ".join(msgs))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
