#!/usr/bin/env python3
"""
產生「保證有空群」的測試資料（Rodinia 二進位格式）：
前 DUP 個點完全相同 → 用前 K 個點初始化時，K<=DUP 的群中心全部重合；
最近中心比較用 '<'，平手取編號最小者 → 第 1..K-1 群永遠沒有點，中心必須維持原值。

用法：make_dup_data.py N D DUP seed out.bin
"""
import struct
import sys

import numpy as np

n, d, dup, seed, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
rng = np.random.default_rng(seed)
x = rng.uniform(0.0, 100.0, size=(n, d)).astype(np.float32)
x[:dup] = x[0]
with open(out, "wb") as f:
    f.write(struct.pack("<2i", n, d))
    x.tofile(f)
