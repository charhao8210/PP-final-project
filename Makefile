# 頂層 Makefile
#   make            → CPU 版本（datagen、serial 參考版、原版 serial／OpenMP ported）
#   make cuda       → CUDA 版本（需要 nvcc；在 nova 上只做編譯檢查）
#   make test       → 正確性測試（scripts/test.sh）
#
# 可覆寫的變數：
#   DATA_DIR   資料集目錄（nova 家目錄配額只有 4 GB，預設放 BeeGFS scratch）
#   CUDA_HOME  CUDA 安裝路徑；CUDA_ARCH 目標架構（預設 native = 編譯機上的 GPU）

DATA_DIR  ?= /srv/nova/scratch/users/pp26s116/kmeans_data
CUDA_HOME ?= $(firstword $(wildcard /usr/local/cuda /srv/nova/scratch/users/pp26s116/cuda-12.6))
CUDA_ARCH ?= native
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CUDA_LIBS  = -L$(CUDA_HOME)/lib64 -L$(CUDA_HOME)/lib -lcudart -lstdc++ -lm

CC     = gcc
# 我們自己的版本一律用這組旗標（規格 §13-5：公平比較）
CFLAGS = -std=c11 -D_GNU_SOURCE -O3 -march=native -Wall -Wextra
# 原版 Makefile 的旗標
ORIG_CFLAGS = -g -fopenmp -O2 -w

BIN = bin
OBJ = $(BIN)/obj
P   = baseline/ported
COMMON = common/kmeans_common.h

CPU_TARGETS = $(BIN)/datagen $(BIN)/kmeans_serial \
              $(BIN)/baseline_serial $(BIN)/baseline_omp $(BIN)/baseline_omp_o3

.PHONY: all cuda test clean
all: $(CPU_TARGETS)
cuda: $(BIN)/baseline_cuda

$(BIN) $(OBJ):
	mkdir -p $@

$(BIN)/datagen: common/datagen.c | $(BIN)
	$(CC) $(CFLAGS) $< -o $@ -lm

# 參考版關閉 FMA 收縮，讓 --variant float 與原版 serial（-O2、無 -march → 不會產生 FMA）逐位元相同
$(BIN)/kmeans_serial: serial/kmeans_serial.c $(COMMON) | $(BIN)
	$(CC) $(CFLAGS) -ffp-contract=off $< -o $@

# ---- 原版 ported（只做移植與計時，見 docs/baseline_porting.md）----
SER_SRC = $(addprefix $(P)/serial/, cluster.c getopt.c kmeans.c kmeans_clustering.c)
OMP_SRC = $(addprefix $(P)/openmp/, cluster.c getopt.c kmeans.c kmeans_clustering.c)

$(BIN)/baseline_serial: $(SER_SRC) $(COMMON) | $(BIN)
	$(CC) $(ORIG_CFLAGS) -DKM_BUILD='"O2"' $(SER_SRC) -o $@

$(BIN)/baseline_omp: $(OMP_SRC) $(COMMON) | $(BIN)
	$(CC) $(ORIG_CFLAGS) -DKM_BUILD='"O2"' $(OMP_SRC) -o $@

# 同一份原版程式碼，改用我們的編譯旗標 → 把「編譯旗標的影響」和「程式碼改動的影響」分開
$(BIN)/baseline_omp_o3: $(OMP_SRC) $(COMMON) | $(BIN)
	$(CC) -g -fopenmp -O3 -march=native -w -DKM_BUILD='"O3native"' $(OMP_SRC) -o $@

CUDA_C_SRC = $(addprefix $(P)/cuda/, cluster.c getopt.c kmeans.c kmeans_clustering.c rmse.c)
$(BIN)/baseline_cuda: $(CUDA_C_SRC) $(P)/cuda/kmeans_cuda.cu $(P)/cuda/kmeans_cuda_kernel.cu $(COMMON) | $(OBJ)
	$(NVCC) -O2 -arch=$(CUDA_ARCH) -c $(P)/cuda/kmeans_cuda.cu -o $(OBJ)/baseline_kmeans_cuda.o
	$(CC) $(ORIG_CFLAGS) -DKM_BUILD='"O2"' $(CUDA_C_SRC) $(OBJ)/baseline_kmeans_cuda.o -o $@ $(CUDA_LIBS)

test: all
	DATA_DIR=$(DATA_DIR) scripts/test.sh

clean:
	rm -rf $(BIN)
