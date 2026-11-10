#!/usr/bin/env bash
# 正確性測試（make test）—— 不是效能實驗：所有輸出必須與 tests/expected.csv 完全一致
#   預設：邊界 N + 1e6 + 部分 1e7；FULL=1 另外跑 1e8
#   ONLY=serial|pthread|mpi|cuda 只測某一種實作
# MPI 測試在單機上以 --oversubscribe 起多個 process（只驗證正確性）。
set -uo pipefail
cd "$(dirname "$0")/.."
BIN=bin
OUT=$(mktemp -d "${TMPDIR:-/tmp}/cztest.XXXXXX")
trap 'rm -rf "$OUT"' EXIT
FAILS=0
RUNS=0
want() { [ -z "${ONLY:-}" ] || [ "$ONLY" = "$1" ]; }

run() {  # run <command...>：結束碼必須為 0，CSV 行收集起來給 verify.py
    RUNS=$((RUNS+1))
    if ! "$@" -q >"$OUT/one" 2>&1; then
        echo "FAIL (exit code): $*"; tail -3 "$OUT/one"; FAILS=$((FAILS+1)); return
    fi
    grep '^CSV,' "$OUT/one" | sed "s|\$|,CMD=$*|" >> "$OUT/all.csv"
}

SMALL="2 3 4 10 28 56 100 1001 4097 65536 1000003"
MID="1000000"

# ---------- serial ----------
if want serial; then
    echo "== serial"
    for N in $SMALL $MID 10000000; do
        for v in s0 s1 s2 s3; do run $BIN/collatz_serial -N $N --variant $v; done
    done
    for N in 56 1000003 $MID; do
        for opt in merge ctz ktable=8 ktable=16 merge,ctz,ktable=4; do run $BIN/collatz_serial -N $N --variant s1 --opt $opt; done
        run $BIN/collatz_serial -N $N --variant s1 -M 0          # M = 0
        run $BIN/collatz_serial -N $N --variant s2 -M 1e9        # M > N
        run $BIN/collatz_serial -N $N --variant s2 -M 1000       # 小表
        run $BIN/collatz_serial_nocheck -N $N --variant s2
    done
    if [ "${FULL:-0}" = 1 ]; then for v in s0 s2 s3; do run $BIN/collatz_serial -N 1e8 --variant $v; done; fi

    echo "== overflow unit tests"
    expect_ovf() {
        RUNS=$((RUNS+1))
        $BIN/collatz_serial --variant $2 --single $1 >"$OUT/o" 2>&1; rc=$?
        if [ $rc -ne 3 ] || ! grep -q overflow "$OUT/o"; then echo "FAIL: overflow not detected for $1 ($2, rc=$rc)"; FAILS=$((FAILS+1)); fi
    }
    for v in s0 s2 s3; do expect_ovf 18446744073709551615 $v; done
    # 12,327,829,503：軌跡最大值 2.07e19 > 2^64 → 逐步模擬（s0／s2）必須報錯；
    # s3 的 k 步查表直接算 T^k(n) = 3^c·a + d，不會產生中間的峰值，只要終點放得下就是精確的 → 必須算出 543（Python 大整數驗證）
    for v in s0 s2; do expect_ovf 12327829503 $v; done
    RUNS=$((RUNS+1))
    if ! $BIN/collatz_serial --variant s3 --single 12327829503 2>&1 | grep -q '= 543$'; then echo "FAIL: s3 steps(12327829503) != 543"; FAILS=$((FAILS+1)); fi
    RUNS=$((RUNS+1))   # 8,528,817,511 < 1e10：最大值 1.814e19 < 2^64，必須「不」報錯
    if ! $BIN/collatz_serial --variant s0 --single 8528817511 >"$OUT/o" 2>&1; then echo "FAIL: false overflow on 8528817511"; FAILS=$((FAILS+1)); fi
fi

# ---------- pthread ----------
if want pthread; then
    echo "== pthread"
    for v in none private shared twophase; do
        for s in block cyclic dynamic; do
            for T in 1 3 8; do
                for N in $SMALL $MID; do
                    for c in 1 7 4096; do
                        [ $s = block ] && [ $c != 1 ] && continue
                        run $BIN/collatz_pthread -N $N -T $T -s $s -c $c --variant $v
                    done
                done
            done
            run $BIN/collatz_pthread -N 10 -T 16 -s $s -c 1 --variant $v          # 執行緒比工作多
            run $BIN/collatz_pthread -N 56 -T 8 -s cyclic -c 1 --variant $v        # 54、55 同為 112 步，落在不同執行緒
            run $BIN/collatz_pthread -N 1e7 -T 8 -s $s -c 1000 --variant $v
        done
        run $BIN/collatz_pthread -N 1000003 -T 4 -s dynamic --variant $v -M 0      # M = 0
        run $BIN/collatz_pthread -N 1000003 -T 4 -s dynamic --variant $v -M 1e9    # M > N
        run $BIN/collatz_pthread -N 1000003 -T 4 -s dynamic --variant $v -M 999    # 小表
        run $BIN/collatz_pthread -N 1000003 -T 4 -s dynamic --variant $v --opt none
        run $BIN/collatz_pthread -N 1000003 -T 4 -s dynamic --variant $v --opt ktable=10
    done
    if [ "${FULL:-0}" = 1 ]; then for v in none shared twophase; do run $BIN/collatz_pthread -N 1e8 -T 8 -s dynamic --variant $v; done; fi
fi

# ---------- MPI ----------
if want mpi && [ -x $BIN/collatz_mpi ]; then
    echo "== mpi"
    source scripts/mpi_env.sh
    MPIRUN="mpirun --oversubscribe"
    for P in 1 2 3 4; do
        for v in none local bcast shared; do
            for N in 2 10 56 1000003 $MID; do
                run $MPIRUN -np $P $BIN/collatz_mpi -N $N -s block --variant $v
                run $MPIRUN -np $P $BIN/collatz_mpi -N $N -s cyclic -c 7 --variant $v
                run $MPIRUN -np $P $BIN/collatz_mpi -N $N -s dynamic -c 1000 --variant $v
                run $MPIRUN -np $P $BIN/collatz_mpi -N $N -s dynamic -c 1000 --variant $v --master-works
            done
            run $MPIRUN -np $P $BIN/collatz_mpi -N 1000003 -s block -T 2 --variant $v      # hybrid
            run $MPIRUN -np $P $BIN/collatz_mpi -N 1000003 -s block -T 3 --variant $v
        done
        run $MPIRUN -np $P $BIN/collatz_mpi -N 56 -s dynamic -c 1 --variant none          # tie-break 跨 rank
    done
fi

# ---------- CUDA（需要 GPU）----------
if want cuda && [ -x $BIN/collatz_cuda ]; then
    echo "== cuda"
    for v in naive persistent; do
        for N in $SMALL $MID 10000000; do
            run $BIN/collatz_cuda -N $N --variant $v
            run $BIN/collatz_cuda -N $N --variant $v -M 1e6 --opt merge,ctz,ldg
        done
        for c in 1 4 16; do run $BIN/collatz_cuda -N 1000003 --variant $v -c $c --opt merge,ctz; done
        for B in 32 64 1000; do run $BIN/collatz_cuda -N 1000003 --variant $v -B $B; done   # B=1000：非 32 倍數
        run $BIN/collatz_cuda -N 1000003 --variant $v -G 3 -S 77777 -M 999 --opt ctz       # 小 grid、分段 launch
        run $BIN/collatz_cuda -N 56 --variant $v -G 1 -B 64                                  # tie-break
        if [ "${FULL:-0}" = 1 ]; then run $BIN/collatz_cuda -N 1e8 --variant $v; fi
    done
fi

echo "----"
if [ -s "$OUT/all.csv" ]; then
    sed 's/,CMD=.*//' "$OUT/all.csv" | ${PY:-python3} tools/verify.py > "$OUT/v"; vrc=$?
    grep -v '^verify:' "$OUT/v" | head -20
    if [ $vrc -ne 0 ]; then
        # 印出出錯的指令
        grep -E 'WRONG|N/A' "$OUT/v" >/dev/null && awk -F',' '$NF ~ /CMD=/' "$OUT/all.csv" | grep -E ',(WRONG|N/A),CMD=' | sed 's/.*CMD=/  cmd: /' | head -10
        FAILS=$((FAILS+1))
    fi
    tail -1 "$OUT/v"
fi
echo "runs: $RUNS  failures: $FAILS"
[ $FAILS -eq 0 ]
