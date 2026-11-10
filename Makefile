# make            → serial、pthread、tools（以及有 mpicc 時的 MPI）
# make mpi        → MPI 版（預設用 /opt/nova/openmpi/5.0.10-ucx）
# make cuda       → CUDA 版（CUDA_ARCH 預設 native；nova 沒有 GPU，可用 CUDA_ARCH=sm_80 只檢查編譯）
# make test       → 正確性測試（scripts/test.sh）；FULL=1 另外跑 N=1e8
CC        = gcc
MPI_HOME ?= /opt/nova/openmpi/5.0.10-ucx
MPICC    ?= $(MPI_HOME)/bin/mpicc   # UCX 版 Open MPI，跨節點才穩定（見 scripts/mpi_env.sh）
CUDA_HOME ?= $(firstword $(wildcard /usr/local/cuda /srv/nova/scratch/users/pp26s116/cuda-12.6))
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CUDA_ARCH ?= native

EXPECTED = -DCZ_EXPECTED_PATH='"$(CURDIR)/tests/expected.csv"'
CFLAGS   = -std=c11 -D_GNU_SOURCE -O3 -march=native -Wall -Wextra $(EXPECTED)
NVFLAGS  = -O3 -std=c++17 -arch=$(CUDA_ARCH) -Xcompiler -Wall $(EXPECTED)

BIN = bin
HDR = common/collatz_common.h
THR = common/cz_threads.h

CPU = $(BIN)/collatz_serial $(BIN)/collatz_serial_nocheck $(BIN)/collatz_pthread $(BIN)/steps_dump
HAVE_MPICC := $(shell command -v $(MPICC) 2>/dev/null)

.PHONY: all cpu mpi cuda cuda-check test clean
all: cpu $(if $(HAVE_MPICC),mpi)
cpu: $(CPU)
mpi: $(BIN)/collatz_mpi
cuda: $(BIN)/collatz_cuda

$(BIN):
	mkdir -p $@

$(BIN)/collatz_serial: serial/collatz_serial.c $(HDR) | $(BIN)
	$(CC) $(CFLAGS) $< -o $@ -lm

# 只用來量測「溢位檢查的成本」（規格 §3.3）；正式結果一律用有檢查的版本
$(BIN)/collatz_serial_nocheck: serial/collatz_serial.c $(HDR) | $(BIN)
	$(CC) $(CFLAGS) -DCOLLATZ_NO_OVERFLOW_CHECK $< -o $@ -lm

$(BIN)/collatz_pthread: pthread/collatz_pthread.c $(HDR) $(THR) | $(BIN)
	$(CC) $(CFLAGS) -pthread $< -o $@ -lm

$(BIN)/collatz_mpi: mpi/collatz_mpi.c $(HDR) $(THR) | $(BIN)
	$(MPICC) $(CFLAGS) -pthread $< -o $@ -lm

$(BIN)/collatz_cuda: cuda/collatz_cuda.cu $(HDR) | $(BIN)
	$(NVCC) $(NVFLAGS) $< -o $@

# 沒有 GPU／完整 CUDA 函式庫時（例如 nova），只檢查能否編譯
cuda-check:
	$(NVCC) $(NVFLAGS) -c cuda/collatz_cuda.cu -o /dev/null

$(BIN)/steps_dump: tools/steps_dump.c $(HDR) | $(BIN)
	$(CC) $(CFLAGS) $< -o $@ -lm

test: all
	FULL=$(FULL) scripts/test.sh

clean:
	rm -rf $(BIN)
