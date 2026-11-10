#!/usr/bin/env bash
# 正確性測試（make test）。驗證政策見 docs/verification.md：
#   A 級（嚴格，規格 §8 的容許誤差）：well-posed 資料（前 Ktrue 點來自不同真實群），收斂模式
#   B 級（寬鬆）：會進入「一個真實群被拆成兩半」局部解的隨機資料，固定少量迭代，主要看 SSE
# 所有實作都和 serial 參考版（double 累加）比較。
#
# 用法：scripts/test.sh [實作名稱 ...]   （預設跑 IMPLS 裡全部）
set -uo pipefail
cd "$(dirname "$0")/.."
BIN=bin
DATA_DIR=${DATA_DIR:-/srv/nova/scratch/users/pp26s116/kmeans_data}
T=$DATA_DIR/test
PY=${PY:-/srv/nova/scratch/users/pp26s116/venv/bin/python}
[ -x "$PY" ] || PY=python3
OUT=$(mktemp -d "${TMPDIR:-/tmp}/kmtest.XXXXXX")
trap 'rm -rf "$OUT"' EXIT
mkdir -p "$T"

# ---- 實作清單：名稱 → 指令（$IN、$K、$O、$EXTRA 由 run_impl 設定）----
IMPLS_CPU="ref_float baseline_serial baseline_omp_1 baseline_omp_4 baseline_omp_o3_4"
IMPLS_CUDA="baseline_cuda"
IMPLS=${IMPLS:-$IMPLS_CPU}

run_impl() {  # run_impl <name> <in> <K> <out> [extra args...]
    local name=$1 in=$2 k=$3 o=$4; shift 4
    case $name in
    ref_double)        $BIN/kmeans_serial -q -i "$in" -k "$k" -o "$o" "$@" ;;
    ref_float)         $BIN/kmeans_serial -q -i "$in" -k "$k" --variant float -o "$o" "$@" ;;
    baseline_serial)   $BIN/baseline_serial -i "$in" -b -k "$k" -O "$o" "$@" ;;
    baseline_omp_1)    $BIN/baseline_omp -i "$in" -b 1 -k "$k" -n 1 -O "$o" "$@" ;;
    baseline_omp_4)    $BIN/baseline_omp -i "$in" -b 1 -k "$k" -n 4 -O "$o" "$@" ;;
    baseline_omp_o3_4) $BIN/baseline_omp_o3 -i "$in" -b 1 -k "$k" -n 4 -O "$o" "$@" ;;
    baseline_cuda)     $BIN/baseline_cuda -i "$in" -b -n "$k" -m "$k" -O "$o" "$@" ;;
    *) echo "unknown impl $name" >&2; return 2 ;;
    esac
}

gen() {  # gen <file> <datagen args...>：不存在才產生
    local f=$T/$1; shift
    [ -f "$f" ] || "$@" "$f.tmp" && { [ -f "$f" ] || mv "$f.tmp" "$f"; }
}

gen_all() {
    [ -f $T/wp_1e5_d34.bin ]     || $BIN/datagen 100000  34 5 8 1 $T/wp_1e5_d34.bin 1
    [ -f $T/wp_1000003_d8.bin ]  || $BIN/datagen 1000003 8  5 8 2 $T/wp_1000003_d8.bin 1
    [ -f $T/wp_1e4_d1.bin ]      || $BIN/datagen 10000   1  5 1 3 $T/wp_1e4_d1.bin 1
    [ -f $T/rnd_1e5_d34.bin ]    || $BIN/datagen 100000  34 5 8 4 $T/rnd_1e5_d34.bin
    [ -f $T/dup_2000_d4.bin ]    || $PY tools/make_dup_data.py 2000 4 10 5 $T/dup_2000_d4.bin
    [ -f $T/wp_1e5_d34_k64.bin ] || $BIN/datagen 100000  34 64 8 6 $T/wp_1e5_d34_k64.bin 1
}

PASS=0; FAIL=0; FAILED=()
check() {  # check <test-name> <in> <K> <mode> <verify-args> -- [run args]
    # 環境變數 ONLY=impl 可把這個測試限定給單一實作
    local tname=$1 in=$T/$2 k=$3 mode=$4 vargs=$5; shift 6
    local ref=$OUT/${tname}_ref.out
    $BIN/kmeans_serial -q -i "$in" -k "$k" -o "$ref" "$@" >/dev/null || { echo "reference failed on $tname"; exit 1; }
    for impl in $IMPLS; do
        [ -n "${ONLY:-}" ] && [ "$impl" != "$ONLY" ] && continue
        local o=$OUT/${tname}_${impl}.out
        if ! run_impl "$impl" "$in" "$k" "$o" "$@" >"$OUT/log" 2>&1; then
            echo "FAIL  $tname  $impl  (exit code; see below)"; tail -3 "$OUT/log"
            FAIL=$((FAIL+1)); FAILED+=("$tname/$impl"); continue
        fi
        local msg
        # shellcheck disable=SC2086
        if msg=$($PY tools/verify.py "$ref" "$o" --mode "$mode" --data "$in" $vargs); then
            PASS=$((PASS+1)); printf "ok    %-22s %-18s %s\n" "$tname" "$impl" "${msg#PASS }"
        else
            FAIL=$((FAIL+1)); FAILED+=("$tname/$impl"); printf "FAIL  %-22s %-18s %s\n" "$tname" "$impl" "$msg"
        fi
    done
}

gen_all
STRICT=""                                                        # 規格 §8 預設容許誤差
# B 級不比較跨版本的群中心（membership 合理地不同時，小群的中心會跟著移動）；改用自我一致性 + SSE
LOOSE="--max-mismatch 1e-3 --max-relerr inf --max-sse-relerr 1e-5"

# A 級：well-posed，收斂模式
check A1_d34_k5          wp_1e5_d34.bin    5  converge "$STRICT" --
check A2_N1000003_d8     wp_1000003_d8.bin 5  converge "$STRICT" --
check A3_D1              wp_1e4_d1.bin     5  converge "$STRICT" --
check A4_K1              wp_1e5_d34.bin    1  converge "$STRICT" --
check A5_empty_clusters  dup_2000_d4.bin   10 converge "$STRICT" --
# A 級：固定迭代模式（-I）
check A6_fixed_I20       wp_1e5_d34.bin    5  fixed    "$STRICT" -- -I 20
# B 級：隨機資料（會落入對浮點順序敏感的局部解），只跑 3 輪
check B1_random_k5       rnd_1e5_d34.bin   5  fixed    "$LOOSE"  -- -I 3
check B2_random_k64      rnd_1e5_d34.bin   64 fixed    "$LOOSE"  -- -I 3

# A 級：K*D = 64*34 = 2176 > 1088（原版 CUDA constant memory 上限）。正確的版本必須通過；
#       原版 CUDA 預期會算錯 → 用 --expect-fail 反向檢查（證明 bug 存在）
for impl in $IMPLS; do
    if [ "$impl" = baseline_cuda ]; then
        ONLY=baseline_cuda check C1_KD2176_orig_wrong wp_1e5_d34_k64.bin 64 converge "--expect-fail" --
    else
        ONLY=$impl check A7_KD2176 wp_1e5_d34_k64.bin 64 converge "$STRICT" --
    fi
done

echo "----"
echo "passed: $PASS  failed: $FAIL"
[ $FAIL -eq 0 ] || { printf '  %s\n' "${FAILED[@]}"; exit 1; }
