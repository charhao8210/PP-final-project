#!/usr/bin/env python3
"""
verify.py —— 檢查程式輸出的 CSV 行與 tests/expected.csv 是否完全一致（整數，不允許誤差）

用法：
  some_program ... | tools/verify.py            # 從 stdin 讀
  tools/verify.py results/E2.csv ...            # 從檔案讀
每一行 'CSV,...'（或不含前綴的資料行）都會被檢查；N 不在 expected.csv 中的行回報 N/A。
全部 OK 時回傳 0；有任何 WRONG 回傳 1；只有 N/A 回傳 2。
"""
import csv
import os
import sys

HEADER = ("impl,variant,N,M,threads,ranks,block,grid,sched,chunk,total_s,compute_s,comm_s,setup_s,"
          "best_n,best_steps,sum_steps,memo_lookups,memo_hits,imbalance,correct").split(",")


def load_expected(path):
    exp = {}
    with open(path) as f:
        for row in csv.DictReader(line for line in f if not line.startswith("#")):
            exp[int(row["N"])] = (int(row["best_n"]), int(row["best_steps"]), int(row["sum_steps"]))
    return exp


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    exp = load_expected(os.environ.get("COLLATZ_EXPECTED", os.path.join(here, "..", "tests", "expected.csv")))
    files = sys.argv[1:] or ["-"]
    ok = wrong = na = 0
    for fn in files:
        fh = sys.stdin if fn == "-" else open(fn)
        for line in fh:
            line = line.strip()
            if line.startswith("CSV,"):
                line = line[4:]
            elif not line or line.startswith("impl,") or line.count(",") != len(HEADER) - 1:
                continue
            row = dict(zip(HEADER, line.split(",")))
            N = int(row["N"])
            got = (int(row["best_n"]), int(row["best_steps"]), int(row["sum_steps"]))
            tag = f'{row["impl"]}/{row["variant"]} N={N} T={row["threads"]} P={row["ranks"]} {row["sched"]}/{row["chunk"]}'
            if N not in exp:
                na += 1
                print(f"N/A    {tag}: {got}")
            elif got == exp[N]:
                ok += 1
            else:
                wrong += 1
                print(f"WRONG  {tag}: got {got}, expected {exp[N]}")
    print(f"verify: {ok} OK, {wrong} WRONG, {na} N/A")
    return 1 if wrong else (2 if na and not ok else 0)


if __name__ == "__main__":
    sys.exit(main())
