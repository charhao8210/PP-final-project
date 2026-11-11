#!/usr/bin/env python3
"""
plot_results.py —— 讀 results/raw/*.csv，畫 results/plots/*.png，並把報告用的表格寫到 results/summary.md

- 每組設定 5 次量測，取中位數，誤差線是標準差
- 只採用 correct == OK 的資料（答案錯的不拿來比時間）
- 缺資料的圖會跳過（例如 GPU 結果還沒帶回來）
用法：python3 tools/plot_results.py
"""
import csv
import glob
import os
import statistics as st
from collections import defaultdict

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RAW, PLOTS = os.path.join(ROOT, "results", "raw"), os.path.join(ROOT, "results", "plots")
os.makedirs(PLOTS, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": .3, "figure.dpi": 150})
C = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3"]
PLATFORM = "nova: Ryzen AI 7 350 (4 Zen5 + 4 Zen5c), gcc 13 -O3"
out = []   # summary.md 的內容


# ---------------- 讀資料 ----------------
def load(exp):
    """回傳 {config: [row, ...]}，row 是 dict；只保留 correct == OK"""
    runs = defaultdict(list)
    bad = 0
    for f in sorted(glob.glob(os.path.join(RAW, f"{exp}_*.csv"))):
        if "warp_model" in f:   # 理論模型，不是量測資料
            continue
        for r in csv.DictReader(open(f)):
            if r.get("correct") != "OK":
                bad += 1
                continue
            runs[r["config"]].append(r)
    if bad:
        print(f"[warn] {exp}: {bad} rows not OK were dropped")
    return runs


def load_perf(exp):
    """回傳 {config: {event: count}}（scripts/lib.sh 的 perfstat 產生）"""
    P = defaultdict(dict)
    for f in glob.glob(os.path.join(RAW, f"perf_{exp}_*.csv")):
        for r in csv.DictReader(open(f)):
            try:
                P[r["config"]][r["event"]] = float(r["count"])
            except ValueError:
                pass
    return P


def stat(rows, key):
    v = [float(r[key]) for r in rows]
    return (st.median(v), st.stdev(v) if len(v) > 1 else 0.0) if v else (float("nan"), 0.0)


def med(runs, cfg, key="total_s"):
    return stat(runs.get(cfg, []), key)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, name))
    plt.close(fig)
    print("wrote", name)


def table(title, header, rows):
    out.append(f"\n### {title}\n")
    out.append("| " + " | ".join(header) + " |")
    out.append("|" + "---|" * len(header))
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")


def f3(x):
    return f"{x:.3f}"


# ---------------- Figure 1：步數分布 ----------------
def fig_steps():
    """n 與 steps(n) 的散佈圖（用 tools/gen_expected.py 的同一套定義，Python 直接算 n < 1e5）"""
    N = 100000
    steps = [0] * N
    for s in range(2, N):
        n, k = s, 0
        while n >= s:
            n = n // 2 if n % 2 == 0 else 3 * n + 1
            k += 1
        steps[s] = k + steps[n]
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    ax[0].scatter(range(1, N), steps[1:], s=.2, alpha=.4, color=C[0])
    ax[0].set(xlabel="starting value n", ylabel="steps(n)", title=f"Steps for n < {N:,}")
    ax[1].plot(range(1, 201), steps[1:201], marker=".", lw=.8, color=C[1])
    ax[1].set(xlabel="starting value n", ylabel="steps(n)", title="Neighbours differ a lot (n <= 200)")
    save(fig, "fig01_steps.png")


# ---------------- E1：循序版演算法優化 ----------------
def fig_e1():
    R = load("E1")
    if not R:
        return
    order = [("s0", "S0"), ("s0_nocheck", "S0 no ovf check"), ("s0+merge", "S0+merge"), ("s0+ctz", "S0+ctz"),
             ("s0+merge+ctz", "S0+merge+ctz"), ("s1", "S1 (memo)"), ("s1+merge", "S1+merge"), ("s1+ctz", "S1+ctz"),
             ("s2", "S2 (memo+merge+ctz)"), ("s2_nocheck", "S2 no ovf check"),
             ("s3_k4", "S3 k=4"), ("s3_k8", "S3 k=8"), ("s3_k12", "S3 k=12"), ("s3_k16", "S3 k=16")]
    order = [(c, l) for c, l in order if c in R]
    base = med(R, "s0")[0]
    s2 = med(R, "s2")[0]
    rows = []
    for c, l in order:
        m, sd = med(R, c)
        r0 = R[c][0]
        hit = int(r0["memo_hits"]) / max(int(r0["memo_lookups"]), 1) if r0["memo_lookups"] not in ("-1", "0") else None
        rows.append((l, f3(m), f3(sd), f"{base / m:.1f}", f"{s2 / m:.2f}", "-" if hit is None else f"{hit:.3f}"))
    table("E1：循序版（N = 1e8，單執行緒、大核 CPU 0）", ["version", "time (s)", "std", "speedup vs S0", "vs S2", "hit rate"], rows)

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    labels = [l for _, l in order]
    ms = [med(R, c) for c, _ in order]
    ax[0].barh(range(len(order)), [m for m, _ in ms], xerr=[s for _, s in ms], color=[C[0] if c.startswith("s0") else C[2] if c.startswith("s3") else C[1] for c, _ in order])
    ax[0].set_yticks(range(len(order)), labels)
    ax[0].invert_yaxis()
    ax[0].set_xscale("log")
    ax[0].set(xlabel="time (s, log scale)", title="E1: serial versions, N = 1e8")
    for i, (m, _) in enumerate(ms):
        ax[0].text(m, i, f" {m:.2f}", va="center", fontsize=7)
    # 右圖：記憶化表大小（N = 1e9）
    Ms = [("1e6", 1e6), ("1e7", 1e7), ("1e8", 1e8)]
    pts = [(v, med(R, f"s2_N1e9_M{k}")) for k, v in Ms if f"s2_N1e9_M{k}" in R]
    if pts:
        ax[1].errorbar([p[0] for p in pts], [p[1][0] for p in pts], yerr=[p[1][1] for p in pts], marker="o", color=C[1], label="S2")
        if "s3_N1e9_M1e8" in R:
            m, sd = med(R, "s3_N1e9_M1e8")
            ax[1].errorbar([1e8], [m], yerr=[sd], marker="s", color=C[2], ls="", label="S3 (k=12)")
        ax[1].set_xscale("log")
        ax[1].set(xlabel="memo table size M (entries, 2 bytes each)", ylabel="time (s)", title="E1: memo size, N = 1e9")
        ax[1].axvline(16 * 2**20 / 2, color="gray", ls=":", lw=1)
        ax[1].text(16 * 2**20 / 2, ax[1].get_ylim()[1] * .95, " L3 = 16 MB", fontsize=7, color="gray", va="top")
        ax[1].legend()
        rows = []
        for k, v in Ms:
            c = f"s2_N1e9_M{k}"
            if c in R:
                m, sd = med(R, c)
                r0 = R[c][0]
                rows.append((k, f"{2 * v / 2**20:.0f} MB", f3(m), f3(sd), f"{int(r0['memo_hits']) / int(r0['memo_lookups']):.3f}"))
        table("E1：記憶化表大小（S2，N = 1e9）", ["M", "table size", "time (s)", "std", "hit rate"], rows)
    save(fig, "fig02_e1_serial.png")
    P = load_perf("E1")
    if P:
        rows = []
        for k in ["s0", "s0_nocheck", "s0+merge", "s0+ctz", "s0+merge+ctz", "s1", "s2", "s2_nocheck", "s3_k12"]:
            if k in P and "branch-misses" in P[k]:
                e = P[k]
                rows.append((k, f"{e['instructions'] / 1e9:.1f}", f"{e['cycles'] / 1e9:.1f}", f"{e['instructions'] / e['cycles']:.2f}",
                             f"{e['branches'] / 1e9:.1f}", f"{e['branch-misses'] / 1e6:.0f}", f"{100 * e['branch-misses'] / e['branches']:.2f}%"))
        table("E1：perf stat 分支預測（N = 1e8，大核 CPU 0）",
              ["version", "instructions (1e9)", "cycles (1e9)", "IPC", "branches (1e9)", "branch-misses (1e6)", "miss rate"], rows)


# ---------------- E2：load balancing ----------------
def big_little_ratio():
    """小核相對大核的速度（E2 biglittle：4 大核 vs 4 小核，dynamic）"""
    R = load("E2")
    b, l = med(R, "big4_dynamic")[0], med(R, "little4_dynamic")[0]
    return (b / l) if b == b and l == l else None


def ideal_bl(T, r):
    """依「先 4 大核、再 4 小核」綁核時的理想加速：大核數 + 小核數 × r"""
    return min(T, 4) + max(T - 4, 0) * r


def fig_e2():
    R = load("E2")
    if not R:
        return
    r = big_little_ratio()
    # (a) 8 執行緒下 chunk 的影響
    chunks = [1, 16, 256, 4096, 65536]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for i, s in enumerate(["cyclic", "dynamic"]):
        pts = [(c, med(R, f"T8_{s}_c{c}"), med(R, f"T8_{s}_c{c}", "imbalance")) for c in chunks if f"T8_{s}_c{c}" in R]
        ax[0].errorbar([p[0] for p in pts], [p[1][0] for p in pts], yerr=[p[1][1] for p in pts], marker="o", color=C[i + 1], label=s)
        ax[1].plot([p[0] for p in pts], [p[2][0] for p in pts], marker="o", color=C[i + 1], label=s)
    if "T8_block" in R:
        ax[0].axhline(med(R, "T8_block")[0], color=C[0], ls="--", label="block")
        ax[1].axhline(med(R, "T8_block", "imbalance")[0], color=C[0], ls="--", label="block")
    for a in ax:
        a.set_xscale("log")
        a.set_xlabel("chunk size (numbers)")
        a.legend()
    ax[0].set(ylabel="time (s)", title="E2: T1, 8 threads, N = 1e8")
    ax[1].set(ylabel="imbalance (max / avg thread time)", title="E2: load imbalance")
    save(fig, "fig03_e2_chunk.png")
    rows = [("block", "-", f3(med(R, "T8_block")[0]), f3(med(R, "T8_block")[1]), f3(med(R, "T8_block", "imbalance")[0]))]
    for s in ["cyclic", "dynamic"]:
        for c in chunks:
            k = f"T8_{s}_c{c}"
            if k in R:
                rows.append((s, c, f3(med(R, k)[0]), f3(med(R, k)[1]), f3(med(R, k, "imbalance")[0])))
    table("E2：8 執行緒、不同 chunk（T1，N = 1e8）", ["sched", "chunk", "time (s)", "std", "imbalance"], rows)

    # (b) 每個執行緒的計算時間與工作量（block、cyclic 4096、dynamic 4096）
    D = defaultdict(list)
    for f in glob.glob(os.path.join(RAW, "detail_E2_chunk.csv")):
        for row in csv.DictReader(open(f)):
            if row["threads"] == "8":
                D[(row["sched"], row["chunk"])].append(row)
    sel = [(("block", "-1"), "block"), (("cyclic", "4096"), "cyclic, chunk 4096"), (("dynamic", "4096"), "dynamic, chunk 4096")]
    sel = [(k, l) for k, l in sel if k in D]
    if sel:
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
        w = .8 / len(sel)
        for i, (k, l) in enumerate(sel):
            rows8 = sorted(D[k], key=lambda x: int(x["id"]))[:8]
            x = [int(q["id"]) + (i - 1) * w for q in rows8]
            ax[0].bar(x, [float(q["compute_s"]) for q in rows8], w, color=C[i], label=l)
            ax[1].bar(x, [int(q["steps"]) / 1e9 for q in rows8], w, color=C[i], label=l)
        for a in ax:
            a.set_xticks(range(8), [f"{t}\n{'big' if t < 4 else 'little'}" for t in range(8)])
            a.set_xlabel("thread (core type)")
            a.legend(fontsize=7)
        ax[0].set(ylabel="compute time (s)", title="E2: per-thread time, 8 threads")
        ax[1].set(ylabel="total steps (1e9)", title="E2: per-thread work")
        save(fig, "fig04_e2_threads.png")
        rows = []
        for k, l in sel:
            rows8 = sorted(D[k], key=lambda x: int(x["id"]))[:8]
            rows.append((l, " / ".join(f"{float(q['compute_s']):.2f}" for q in rows8), " / ".join(f"{int(q['steps']) / 1e9:.2f}" for q in rows8)))
        table("E2：每個執行緒的計算時間（s）與總步數（1e9），thread 0–3 大核、4–7 小核", ["sched", "time per thread", "steps per thread"], rows)

    # (c) strong scaling
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    Ts = range(1, 9)
    rows = []
    for i, s in enumerate(["block", "cyclic", "dynamic"]):
        pts = [(T, med(R, f"scale_{s}_T{T}")) for T in Ts if f"scale_{s}_T{T}" in R]
        if not pts:
            continue
        t1 = pts[0][1][0]
        ax[0].errorbar([p[0] for p in pts], [p[1][0] for p in pts], yerr=[p[1][1] for p in pts], marker="o", color=C[i], label=s)
        ax[1].plot([p[0] for p in pts], [t1 / p[1][0] for p in pts], marker="o", color=C[i], label=s)
        rows.append((s, " / ".join(f"{p[1][0]:.2f}" for p in pts), " / ".join(f"{t1 / p[1][0]:.2f}" for p in pts)))
    ax[1].plot(Ts, Ts, color="gray", ls="--", lw=1, label="ideal")
    if r:
        ax[1].plot(Ts, [ideal_bl(T, r) for T in Ts], color="k", ls=":", lw=1, label=f"ideal (big + {r:.2f} x little)")
    ax[0].set(xlabel="threads (1-4 big cores, 5-8 add little cores)", ylabel="time (s)", title="E2: T1 strong scaling, N = 1e8")
    ax[1].set(xlabel="threads", ylabel="speedup", title="E2: speedup")
    for a in ax:
        a.legend(fontsize=7)
    save(fig, "fig05_e2_scaling.png")
    table("E2：strong scaling（T1，N = 1e8，chunk 4096）時間（s）與加速比，threads = 1…8", ["sched", "time", "speedup"], rows)
    P = load_perf("E2")
    if P:
        rows = []
        for cfg in ["T8_block", "T8_cyclic_c4096", "T8_cyclic_c1", "T8_dynamic_c4096", "T8_dynamic_c1"]:
            e = P.get(cfg)
            if e:
                rows.append((cfg, f"{e.get('instructions', 0) / 1e9:.1f}", f"{e.get('cycles', 0) / 1e9:.1f}",
                             f"{e.get('instructions', 0) / max(e.get('cycles', 1), 1):.2f}", f"{e.get('cache-misses', 0) / 1e6:.1f}"))
        table("E2：perf stat（T1，8 執行緒，N = 1e8）", ["config", "instructions (1e9)", "cycles (1e9)", "IPC", "cache-misses (1e6)"], rows)
    if r:
        rows = [(p, s, f3(med(R, f"{p}4_{s}")[0]), f3(med(R, f"{p}4_{s}", "imbalance")[0])) for p in ["big", "little"] for s in ["block", "dynamic"] if f"{p}4_{s}" in R]
        table(f"E2：只用 4 顆大核或 4 顆小核（T1，N = 1e8）；小核速度 = 大核的 {r:.2f} 倍", ["cores", "sched", "time (s)", "imbalance"], rows)


# ---------------- E3：記憶化設計 ----------------
def fig_e3():
    R = load("E3")
    if not R:
        return
    Ts = [1, 2, 4, 6, 8]
    V = [("none", "T1 none"), ("private", "T2 private"), ("shared", "T3 shared"), ("twophase", "T4 two-phase")]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    rows = []
    ref = med(R, "shared_T1")[0]   # 單執行緒的共享表 = 循序 S2（相同規則）
    for i, (v, l) in enumerate(V):
        pts = [(T, med(R, f"{v}_T{T}"), R[f"{v}_T{T}"][0]) for T in Ts if f"{v}_T{T}" in R]
        if not pts:
            continue
        ax[0].errorbar([p[0] for p in pts], [p[1][0] for p in pts], yerr=[p[1][1] for p in pts], marker="o", color=C[i], label=l)
        ax[1].plot([p[0] for p in pts], [ref / p[1][0] for p in pts], marker="o", color=C[i], label=l)
        if v != "none":
            ax[2].plot([p[0] for p in pts], [int(p[2]["memo_hits"]) / int(p[2]["N"]) for p in pts], marker="o", color=C[i], label=l)
        rows.append((l, " / ".join(f"{p[1][0]:.2f}" for p in pts), " / ".join(f"{ref / p[1][0]:.2f}" for p in pts),
                     "-" if v == "none" else " / ".join(f"{int(p[2]['memo_hits']) / int(p[2]['N']):.3f}" for p in pts)))
    ax[0].set_yscale("log")
    ax[0].set(xlabel="threads", ylabel="time (s, log)", title="E3: N = 5e8, M = 1e8")
    ax[1].set(xlabel="threads", ylabel="speedup vs T3 with 1 thread", title="E3: speedup")
    ax[2].set(xlabel="threads", ylabel="memo hits per number", title="E3: hit rate")
    for a in ax:
        a.legend(fontsize=7)
    save(fig, "fig06_e3_memo.png")
    table("E3：記憶化設計（N = 5e8，M = 1e8，dynamic chunk 4096），threads = 1 / 2 / 4 / 6 / 8",
          ["design", "time (s)", "speedup vs T3 (1 thread)", "hits per number"], rows)
    # perf
    P = load_perf("E3")
    if P:
        rows = []
        for cfg in ["none_T1", "shared_T1", "none_T8", "private_T8", "shared_T8", "twophase_T8"]:
            e = P.get(cfg)
            if not e:
                continue
            ipc = e.get("instructions", 0) / max(e.get("cycles", 1), 1)
            rows.append((cfg, f"{e.get('instructions', 0) / 1e9:.1f}", f"{e.get('cycles', 0) / 1e9:.1f}", f"{ipc:.2f}",
                         f"{e.get('cache-misses', 0) / 1e6:.0f}", f"{e.get('L1-dcache-load-misses', 0) / 1e6:.0f}",
                         f"{e.get('cache-misses', 0) / max(e.get('cache-references', 1), 1):.2f}"))
        table("E3：perf stat（N = 5e8，M = 1e8）", ["config", "instructions (1e9)", "cycles (1e9)", "IPC", "cache-misses (1e6)", "L1D load misses (1e6)", "miss / reference"], rows)
        fig, ax = plt.subplots(1, 2, figsize=(8, 3))
        cfgs = [c for c in ["none_T1", "shared_T1", "none_T8", "private_T8", "shared_T8", "twophase_T8"] if c in P]
        ax[0].bar(range(len(cfgs)), [P[c]["instructions"] / P[c]["cycles"] for c in cfgs], color=C[0])
        ax[1].bar(range(len(cfgs)), [P[c].get("cache-misses", 0) / 1e6 for c in cfgs], color=C[3])
        for a in ax:
            a.set_xticks(range(len(cfgs)), cfgs, rotation=30, fontsize=7)
        ax[0].set(ylabel="IPC", title="E3: instructions per cycle")
        ax[1].set(ylabel="cache misses (millions)", title="E3: cache misses")
        save(fig, "fig07_e3_perf.png")


# ---------------- E4：分配 × 共享表 ----------------
def fig_e4():
    R = load("E4")
    if not R:
        return
    chunks = [1, 256, 4096, 65536, 1048576]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    rows = []
    for i, s in enumerate(["cyclic", "dynamic"]):
        pts = [(c, med(R, f"{s}_c{c}"), R[f"{s}_c{c}"][0]) for c in chunks if f"{s}_c{c}" in R]
        ax[0].plot([p[0] for p in pts], [int(p[2]["memo_lookups"]) / int(p[2]["N"]) for p in pts], marker="o", color=C[i + 1], label=s)
        ax[1].errorbar([p[0] for p in pts], [p[1][0] for p in pts], yerr=[p[1][1] for p in pts], marker="o", color=C[i + 1], label=s)
        for p in pts:
            rows.append((s, p[0], f3(p[1][0]), f3(p[1][1]), f"{int(p[2]['memo_hits']) / int(p[2]['N']):.4f}",
                         f"{int(p[2]['memo_lookups']) / int(p[2]['N']):.3f}", f3(float(p[2]["imbalance"]))))
    if "block" in R:
        b = R["block"][0]
        ax[0].axhline(int(b["memo_lookups"]) / int(b["N"]), color=C[0], ls="--", label="block")
        ax[1].axhline(med(R, "block")[0], color=C[0], ls="--", label="block")
        rows.insert(0, ("block", "-", f3(med(R, "block")[0]), f3(med(R, "block")[1]), f"{int(b['memo_hits']) / int(b['N']):.4f}",
                        f"{int(b['memo_lookups']) / int(b['N']):.3f}", f3(float(b["imbalance"]))))
    for a in ax:
        a.set_xscale("log")
        a.set_xlabel("chunk size (numbers)")
        a.legend(fontsize=7)
    ax[0].set(ylabel="table probes per number", title="E4: T3 shared, 8 threads, probes until hit")
    ax[1].set(ylabel="time (s)", title="E4: time (N = 5e8, M = 1e8)")
    save(fig, "fig08_e4_interaction.png")
    table("E4：分配方式 × 共享表（T3，8 執行緒，N = 5e8，M = 1e8）", ["sched", "chunk", "time (s)", "std", "hits per number", "lookups per number", "imbalance"], rows)


# ---------------- E5：MPI ----------------
def fig_e5():
    R = load("E5")
    if not R:
        return
    r = big_little_ratio()
    Ps = [1, 2, 4, 8, 16]
    names = [("strong_block", "M1 block"), ("strong_cyclic", "M2 cyclic (4096)"), ("strong_master", "M3 master-worker (1e5)")]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
    rows = []
    for i, (k, l) in enumerate(names):
        pts = [(P, med(R, f"{k}_P{P}"), R[f"{k}_P{P}"][0]) for P in Ps if f"{k}_P{P}" in R]
        if not pts:
            continue
        t1 = pts[0][1][0]
        ax[0].errorbar([p[0] for p in pts], [p[1][0] for p in pts], yerr=[p[1][1] for p in pts], marker="o", color=C[i], label=l)
        ax[1].plot([p[0] for p in pts], [t1 / p[1][0] for p in pts], marker="o", color=C[i], label=l)
        ax[2].plot([p[0] for p in pts], [float(p[2]["imbalance"]) for p in pts], marker="o", color=C[i], label=l)
        rows.append((l, " / ".join(f"{p[1][0]:.2f}" for p in pts), " / ".join(f"{t1 / p[1][0]:.2f}" for p in pts),
                     " / ".join(f"{float(p[2]['comm_s']):.3f}" for p in pts), " / ".join(f"{float(p[2]['imbalance']):.2f}" for p in pts)))
    ax[1].plot(Ps, Ps, color="gray", ls="--", lw=1, label="ideal")
    if r:
        ax[1].plot(Ps, [ideal_bl(P, r) if P <= 8 else 2 * ideal_bl(8, r) for P in Ps], color="k", ls=":", lw=1, label="ideal (big + little)")
    ax[0].set(xlabel="ranks (16 = 2 nodes)", ylabel="time (s)", title="E5: strong scaling, N = 2e8")
    ax[1].set(xlabel="ranks", ylabel="speedup", title="E5: speedup")
    ax[2].set(xlabel="ranks", ylabel="imbalance (max / avg)", title="E5: rank imbalance")
    for a in ax:
        a.set_xscale("log", base=2)
        a.legend(fontsize=7)
    save(fig, "fig09_e5_strong.png")
    table("E5：strong scaling（N = 2e8，不記憶化），ranks = 1 / 2 / 4 / 8 / 16", ["version", "time (s)", "speedup", "comm (s)", "imbalance"], rows)

    # weak
    fig, ax = plt.subplots(figsize=(4.5, 3))
    rows = []
    for i, (k, l) in enumerate([("weak_block", "M1 block"), ("weak_master", "M3 master-worker")]):
        pts = [(P, med(R, f"{k}_P{P}")) for P in Ps if f"{k}_P{P}" in R]
        if not pts:
            continue
        t1 = pts[0][1][0]
        ax.plot([p[0] for p in pts], [t1 / p[1][0] for p in pts], marker="o", color=C[i], label=l)
        rows.append((l, " / ".join(f"{p[1][0]:.2f}" for p in pts), " / ".join(f"{t1 / p[1][0]:.2f}" for p in pts)))
    ax.axhline(1, color="gray", ls="--", lw=1)
    ax.set_xscale("log", base=2)
    ax.set(xlabel="ranks (N = ranks x 5e7)", ylabel="weak-scaling efficiency T(1)/T(P)", title="E5: weak scaling")
    ax.legend(fontsize=7)
    save(fig, "fig10_e5_weak.png")
    table("E5：weak scaling（每個 rank 5e7 個數字），ranks = 1 / 2 / 4 / 8 / 16", ["version", "time (s)", "efficiency T(1)/T(P)"], rows)

    # master-worker chunk
    cs = [1000, 10000, 100000, 1000000, 10000000]
    fig, ax = plt.subplots(figsize=(4.5, 3))
    rows = []
    for i, (k, l) in enumerate([("work", "master also computes"), ("nowork", "master only schedules")]):
        pts = [(c, med(R, f"mw_c{c}_{k}"), R[f"mw_c{c}_{k}"][0]) for c in cs if f"mw_c{c}_{k}" in R]
        if not pts:
            continue
        ax.errorbar([p[0] for p in pts], [p[1][0] for p in pts], yerr=[p[1][1] for p in pts], marker="o", color=C[i], label=l)
        for p in pts:
            rows.append((l, p[0], f3(p[1][0]), f3(p[1][1]), f3(float(p[2]["comm_s"])), f3(float(p[2]["imbalance"]))))
    ax.set_xscale("log")
    ax.set(xlabel="chunk size (numbers)", ylabel="time (s)", title="E5: master-worker, 16 ranks, N = 1e9")
    ax.legend(fontsize=7)
    save(fig, "fig11_e5_mw.png")
    table("E5：master-worker 的 chunk 大小（16 ranks、2 台，N = 1e9）", ["master", "chunk", "time (s)", "std", "comm (s)", "imbalance"], rows)

    # 分散式記憶化
    fig, ax = plt.subplots(figsize=(6, 3))
    rows = []
    labels = []
    x = 0
    for P in [8, 16]:
        for v in ["none", "local", "bcast", "shared"]:
            k = f"memo_{v}_P{P}"
            if k not in R:
                continue
            rr = R[k]
            setup, comm, comp, tot = (stat(rr, q)[0] for q in ["setup_s", "comm_s", "compute_s", "total_s"])
            ax.bar(x, setup, color=C[0], label="setup (build table)" if x == 0 else None)
            ax.bar(x, comm, bottom=setup, color=C[3], label="communication" if x == 0 else None)
            ax.bar(x, comp, bottom=setup + comm, color=C[2], label="compute" if x == 0 else None)
            labels.append(f"{v}\nP={P}")
            rows.append((P, v, f3(tot), f3(setup), f3(comm), f3(comp), f"{int(rr[0]['memo_hits']) / int(rr[0]['N']):.3f}" if rr[0]["memo_hits"] != "-1" else "-"))
            x += 1
    ax.set_xticks(range(len(labels)), labels, fontsize=7)
    ax.set(ylabel="time (s)", title="E5: distributed memoization (M1, N = 1e9, M = 1e8)")
    ax.legend(fontsize=7)
    save(fig, "fig12_e5_memo.png")
    table("E5：分散式記憶化（M1 block，N = 1e9，M = 1e8）", ["ranks", "memo", "total (s)", "setup (s)", "comm (s)", "compute (s)", "hits per number"], rows)

    # hybrid
    rows = []
    for v in ["none", "shared", "local"]:
        for shape in ["16x1", "4x4", "2x8"]:
            k = f"hybrid_{v}_{shape}"
            if k in R:
                rows.append((v, shape, f3(med(R, k)[0]), f3(med(R, k)[1]), f3(stat(R[k], "setup_s")[0]), f3(stat(R[k], "comm_s")[0]), f3(stat(R[k], "imbalance")[0])))
    table("E5：hybrid（16 顆 CPU、2 台；ranks × threads，N = 1e9，M = 1e8）", ["memo", "ranks x threads", "time (s)", "std", "setup (s)", "comm (s)", "imbalance"], rows)


# ---------------- E8：最佳組合（N = 1e9，M = 1e8）----------------
def fig_e8():
    E1, E5, E8 = load("E1"), load("E5"), load("E8")
    if not E8:
        return
    items = [  # (資料, config, 標籤, 核心數)
        (E8, "serial_s2", "S2 serial", 1), (E8, "serial_s3_k16", "S3 serial (k=16)", 1),
        (E8, "T3_T8_merge_ctz", "T3 shared, 8 threads (merge+ctz)", 8), (E8, "T3_T8_merge", "T3 shared, 8 threads (merge)", 8),
        (E8, "T3_T8_ktable16", "T3 shared + k-table (k=16), 8 threads", 8),
        (E5, "memo_none_P16", "M1, 16 ranks, no memo", 16), (E5, "memo_local_P16", "M1, 16 ranks, local memo", 16),
        (E8, "hybrid_2x8", "hybrid 2x8, local memo", 16), (E8, "hybrid_2x8_k12", "hybrid 2x8 + k-table (k=12)", 16),
        (E8, "hybrid_2x8_k16", "hybrid 2x8 + k-table (k=16)", 16)]
    items = [(R, k, l, c) for R, k, l, c in items if k in R]
    base = med(E8, "serial_s2")[0] if "serial_s2" in E8 else None
    fig, ax = plt.subplots(figsize=(7, 3.4))
    y = np.arange(len(items))
    t = [med(R, k)[0] for R, k, _, _ in items]
    ax.barh(y, t, color=[C[0] if c == 1 else C[1] if c == 8 else C[2] for *_, c in items])
    for i, v in enumerate(t):
        ax.text(v, i, f" {v:.2f}", va="center", fontsize=7)
    ax.set_yticks(y, [l for _, _, l, _ in items], fontsize=7)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set(xlabel="time (s, log scale)", title="E8: best combinations, N = 1e9, M = 1e8")
    save(fig, "fig15_e8_best.png")
    table("E8：最佳組合（N = 1e9，M = 1e8）", ["config", "cores", "time (s)", "std", "speedup vs S2"],
          [(l, c, f3(med(R, k)[0]), f3(med(R, k)[1]), f"{base / med(R, k)[0]:.1f}" if base else "-") for R, k, l, c in items])


# ---------------- E6／E7：GPU ----------------
def fig_gpu():
    W = list(csv.DictReader(open(os.path.join(RAW, "E6_warp_model.csv")))) if os.path.exists(os.path.join(RAW, "E6_warp_model.csv")) else []
    if W:
        c1 = next((float(w["issued_per_number"]) for w in W if w["label"] == "C1" and w.get("issued_per_number")), None)
        table("E6：grid-stride 迴圈的理論 SIMT 效率（tools/warp_efficiency.py，N = 1e9，32 個連續起點一個 warp）",
              ["kernel loop", "efficiency", "p5", "median", "p95", "useful iters / number", "issued iters / number", "predicted speedup vs C1"],
              [(w["label"], w["efficiency"][:5], w["p5"][:5], w["p50"][:5], w["p95"][:5], w.get("useful_per_number", "-"),
                w.get("issued_per_number", "-"), f"{c1 / float(w['issued_per_number']):.2f}" if c1 and w.get("issued_per_number") else "-") for w in W])
        W = [w for w in W if w.get("issued_per_number")]
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
        x = np.arange(len(W))
        ax[0].bar(x - 0.2, [float(w["useful_per_number"]) for w in W], 0.4, color=C[2], label="useful (lane does real work)")
        ax[0].bar(x + 0.2, [float(w["issued_per_number"]) for w in W], 0.4, color=C[1], label="issued (incl. idle lanes)")
        ax[0].set_xticks(x, [w["label"] for w in W], fontsize=7)
        ax[0].set(ylabel="loop iterations per number", title="E6 model: work per number, N = 1e9")
        ax[0].legend(fontsize=7)
        ax[1].bar(x, [float(w["efficiency"]) for w in W], color=C[0])
        ax[1].set_xticks(x, [w["label"] for w in W], fontsize=7)
        ax[1].set(ylim=(0, 1), ylabel="share of threads doing work", title="E6 model: share of busy threads")
        save(fig, "fig14_e6_model.png")
    R6, R7 = load("E6"), load("E7")
    if R6:
        Bs = [64, 128, 256, 512, 1024]
        fig, ax = plt.subplots(figsize=(5, 3))
        rows = []
        for i, (k, l) in enumerate([("naive", "C1 naive")] + [(f"persistent_c{c}", f"C2 persistent, batch {c}") for c in [1, 4, 16, 64]]):
            pts = [(B, stat(R6[f"{k}_B{B}"], "compute_s")) for B in Bs if f"{k}_B{B}" in R6]
            if pts:
                ax.errorbar([p[0] for p in pts], [p[1][0] for p in pts], yerr=[p[1][1] for p in pts], marker="o", color=C[i], label=l)
                rows.append((l, " / ".join(f"{p[1][0]:.3f}" for p in pts)))
        ax.set_xscale("log", base=2)
        ax.set(xlabel="block size", ylabel="kernel time (s)", title="E6: C1 vs C2, N = 1e9")
        ax.legend(fontsize=7)
        save(fig, "fig13_e6_gpu.png")
        table("E6：kernel 時間（s，N = 1e9），block = 64 / 128 / 256 / 512 / 1024", ["kernel", "time"], rows)
    if R7:
        rows = []
        for k in sorted(R7):
            m, sd = stat(R7[k], "compute_s")
            rows.append((k, f"{m:.3f}", f"{sd:.3f}", f3(stat(R7[k], "setup_s")[0])))
        table("E7：GPU 記憶化與演算法優化（N = 1e9，block 256）", ["config", "kernel (s)", "std", "setup (s)"], rows)

        # 左：kernel 時間 vs 記憶化表大小；右：E6 理論模型預測的加速比 vs 實測（C1 = naive、不記憶化）
        Ms = ["0", "1e6", "1e7", "1e8"]
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
        lines = [("naive", "none", "C1 naive"), ("naive", "merge+ctz", "C1 + merge/ctz (C4)"),
                 ("persistent", "none", "C2 persistent"), ("persistent", "merge+ctz", "C2 + merge/ctz")]
        for i, (v, o, l) in enumerate(lines):
            pts = [(j, stat(R7[f"{v}_M{m}_{o}"], "compute_s")[0]) for j, m in enumerate(Ms) if f"{v}_M{m}_{o}" in R7]
            ax[0].plot([p[0] for p in pts], [p[1] for p in pts], marker="o", color=C[i], label=l)
        ax[0].set_xticks(range(len(Ms)), ["no memo", "M = 1e6", "M = 1e7", "M = 1e8"])
        ax[0].set_yscale("log")
        ax[0].set(ylabel="kernel time (s, log)", title="E7: GPU kernel time, N = 1e9, block 256")
        ax[0].legend(fontsize=7)
        if W and "naive_M0_none" in R7:
            base = stat(R7["naive_M0_none"], "compute_s")[0]
            pairs = [("C4", "naive_M0_merge+ctz"), ("C3_M1e6", "naive_M1e6_none"), ("C3_M1e7", "naive_M1e7_none"),
                     ("C3_M1e8", "naive_M1e8_none"), ("C3+C4_M1e8", "naive_M1e8_merge+ctz")]
            wm = {w["label"]: float(w["issued_per_number"]) for w in W}
            pairs = [(l, k) for l, k in pairs if k in R7 and l in wm and "C1" in wm]
            x = np.arange(len(pairs))
            ax[1].bar(x - 0.2, [wm["C1"] / wm[l] for l, _ in pairs], 0.4, color=C[4], label="model (issued iterations)")
            ax[1].bar(x + 0.2, [base / stat(R7[k], "compute_s")[0] for _, k in pairs], 0.4, color=C[2], label="measured (kernel time)")
            ax[1].set_xticks(x, [l for l, _ in pairs], fontsize=7)
            ax[1].set(ylabel="speedup vs C1", title="E6 model vs E7 measurement (naive kernel)")
            ax[1].legend(fontsize=7)
        save(fig, "fig16_e7_gpu.png")


if __name__ == "__main__":
    fig_steps()
    for f in (fig_e1, fig_e2, fig_e3, fig_e4, fig_e5, fig_e8, fig_gpu):
        try:
            f()
        except Exception as e:   # 某一組資料不完整時，其他圖照樣畫
            print(f"[warn] {f.__name__}: {e!r}")
    with open(os.path.join(ROOT, "results", "summary.md"), "w") as fh:
        fh.write("# 實驗結果摘要（由 tools/plot_results.py 產生，數字為 5 次量測的中位數）\n")
        fh.write(f"\n平台：{PLATFORM}\n")
        fh.write("\n".join(out) + "\n")
    print("wrote results/summary.md")
