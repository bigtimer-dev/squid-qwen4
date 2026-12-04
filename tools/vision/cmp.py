#!/usr/bin/env python3
"""cmp.py REF_PREFIX SQUID_PREFIX: compare Qwen4 ViT dumps stage by stage."""
import sys
import numpy as np

ref, sq = sys.argv[1:3]
for ext, cols in ((".embed", 1152), (".l0", 1152), (".enc", 1152), (".emb", 2048)):
    a = np.fromfile(ref + ext, dtype=np.float32).reshape(-1, cols).astype(np.float64)
    b = np.fromfile(sq + ext, dtype=np.float32).reshape(-1, cols).astype(np.float64)
    if a.shape != b.shape:
        print(ext, "shape mismatch", a.shape, b.shape)
        continue
    rel = np.linalg.norm(a - b) / np.linalg.norm(a)
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    print(
        f"{ext:7s} rows={a.shape[0]:5d} rel_l2={rel:.2e} max_abs={np.abs(a - b).max():.3e} "
        f"(|ref|max {np.abs(a).max():.2f}) min_row_cos={cos.min():.6f}"
    )
