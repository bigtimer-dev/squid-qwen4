#!/usr/bin/env python3
"""Float64 numpy reference of the Qwen4-35B-A3B vision encoder (qwen4_moe_vision / Qwen3-VL ViT).

usage: vit_ref.py qwen4-model.safetensors IMAGE OUT_PREFIX

Writes:
  OUT_PREFIX.json   dims {w, h, tw, th, gw, gh, mw, mh, tokens}
  OUT_PREFIX.embed  float32 [P, 1152]   patch_embed + pos_embed (2x2 block order)
  OUT_PREFIX.l0     float32 [P, 1152]   residual stream after block 0
  OUT_PREFIX.enc    float32 [P, 1152]   encoder output after block 26
  OUT_PREFIX.emb    float32 [T, 2048]   merger output = text-side vision embeddings
"""
import json
import math
import struct
import sys

import numpy as np
from PIL import Image

D, HEADS, HD, LAYERS, PATCH, MERGE, GRID = 1152, 16, 72, 27, 16, 2, 48
FACTOR = PATCH * MERGE  # 32
EPS = 1e-6


def open_st(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    base = 8 + n
    mm = np.memmap(path, dtype=np.uint8, mode="r")

    def get(name):
        info = hdr[name]
        a, b = info["data_offsets"]
        assert info["dtype"] == "BF16", (name, info["dtype"])
        raw = np.frombuffer(mm[base + a : base + b], dtype=np.uint16)
        return (raw.astype(np.uint32) << 16).view(np.float32).reshape(info["shape"]).astype(np.float64)

    return get


def smart_resize(w, h, max_tokens=1600):
    max_px = min(16777216, max_tokens * FACTOR * FACTOR)
    min_px = min(65536, max_px)
    h_bar = round(h / FACTOR) * FACTOR
    w_bar = round(w / FACTOR) * FACTOR
    if h_bar * w_bar > max_px:
        beta = math.sqrt((h * w) / max_px)
        h_bar = max(1, math.floor(h / beta / FACTOR)) * FACTOR
        w_bar = max(1, math.floor(w / beta / FACTOR)) * FACTOR
    elif h_bar * w_bar < min_px:
        beta = math.sqrt(min_px / (h * w))
        h_bar = max(1, math.ceil(h * beta / FACTOR)) * FACTOR
        w_bar = max(1, math.ceil(w * beta / FACTOR)) * FACTOR
    return max(FACTOR, w_bar), max(FACTOR, h_bar)


def layernorm(x, w, b, eps=EPS):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def gelu_pytorch_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x ** 3))))


_ERF = np.frompyfunc(math.erf, 1, 1)


def gelu_erf(x):
    return 0.5 * x * (1.0 + _ERF(x / math.sqrt(2.0)).astype(np.float64))


def fast_pos_embed_interpolate(pos, gw, gh):
    # Matches HuggingFace Qwen3VLVisionModel.fast_pos_embed_interpolate (align_corners=True bilinear)
    grid = pos.reshape(GRID, GRID, D)
    h_idxs = np.linspace(0.0, GRID - 1, gh) if gh > 1 else np.zeros(1)
    w_idxs = np.linspace(0.0, GRID - 1, gw) if gw > 1 else np.zeros(1)
    out = np.empty((gh, gw, D), dtype=np.float64)
    for oy, fy in enumerate(h_idxs):
        y0 = min(int(math.floor(fy)), GRID - 1)
        y1 = min(y0 + 1, GRID - 1)
        dy = fy - y0
        for ox, fx in enumerate(w_idxs):
            x0 = min(int(math.floor(fx)), GRID - 1)
            x1 = min(x0 + 1, GRID - 1)
            dx = fx - x0
            out[oy, ox] = (
                grid[y0, x0] * (1 - dx) * (1 - dy)
                + grid[y0, x1] * dx * (1 - dy)
                + grid[y1, x0] * (1 - dx) * dy
                + grid[y1, x1] * dx * dy
            )
    # Reorder into 2x2 spatial-merge block order (mh, mw, 2, 2, D) -> (P, D)
    mh, mw = gh // 2, gw // 2
    return out.reshape(mh, 2, mw, 2, D).transpose(0, 2, 1, 3, 4).reshape(gh * gw, D)


def rotate_half(x):
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def apply_rope_2d(q, k, gw, gh):
    # HF VisionRotaryEmbedding(dim=HD//2=36, theta=10000): 18 freqs each for h, w -> cat([h, w]) = 36 -> cat([f, f]) = 72
    inv = 1.0 / (10000.0 ** (np.arange(0, HD // 2, 2, dtype=np.float64) / (HD // 2)))
    mh, mw = gh // 2, gw // 2
    ys, xs = [], []
    for ty in range(mh):
        for tx in range(mw):
            for dy in range(2):
                for dx in range(2):
                    ys.append(ty * 2 + dy)
                    xs.append(tx * 2 + dx)
    ys = np.array(ys, dtype=np.float64)
    xs = np.array(xs, dtype=np.float64)
    freqs_h = ys[:, None] * inv[None, :]  # [P, 18]
    freqs_w = xs[:, None] * inv[None, :]  # [P, 18]
    freqs = np.concatenate([freqs_h, freqs_w], axis=-1)  # [P, 36]
    emb = np.concatenate([freqs, freqs], axis=-1)  # [P, 72]
    cos = np.cos(emb)[:, None, :]
    sin = np.sin(emb)[:, None, :]
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def main():
    st_path, img_path, prefix = sys.argv[1:4]
    get = open_st(st_path)
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    tw, th = smart_resize(w, h)
    if (tw, th) != (w, h):
        img = img.resize((tw, th), Image.BICUBIC)
    gw, gh = tw // PATCH, th // PATCH
    mw, mh = gw // MERGE, gh // MERGE
    P = gw * gh
    T = mw * mh

    arr = (np.asarray(img, dtype=np.float64) - 127.5) / 127.5  # [th, tw, 3]
    # Duplicate temporally to [2, th, tw, 3] -> patches in 2x2 block order [P, 3, 2, 16, 16]
    arr_chw = arr.transpose(2, 0, 1)  # [3, th, tw]
    patches = arr_chw.reshape(3, mh, 2, PATCH, mw, 2, PATCH)
    patches = patches.transpose(1, 4, 2, 5, 0, 3, 6).reshape(P, 3, 1, PATCH, PATCH)
    patches = np.repeat(patches, 2, axis=2).reshape(P, 3 * 2 * PATCH * PATCH)

    pw = get("model.visual.patch_embed.proj.weight").reshape(D, -1)
    pb = get("model.visual.patch_embed.proj.bias")
    x = patches @ pw.T + pb
    x = x + fast_pos_embed_interpolate(get("model.visual.pos_embed.weight"), gw, gh)
    x.astype(np.float32).tofile(prefix + ".embed")

    for l in range(LAYERS):
        p = f"model.visual.blocks.{l}."
        a = layernorm(x, get(p + "norm1.weight"), get(p + "norm1.bias"))
        qkv = a @ get(p + "attn.qkv.weight").T + get(p + "attn.qkv.bias")
        qkv = qkv.reshape(P, 3, HEADS, HD)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        q, k = apply_rope_2d(q, k, gw, gh)
        q = q.transpose(1, 0, 2)
        k = k.transpose(1, 0, 2)
        v = v.transpose(1, 0, 2)
        s = (q @ k.transpose(0, 2, 1)) / math.sqrt(HD)
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        o = (s @ v).transpose(1, 0, 2).reshape(P, D)
        o = o @ get(p + "attn.proj.weight").T + get(p + "attn.proj.bias")
        x = x + o

        a = layernorm(x, get(p + "norm2.weight"), get(p + "norm2.bias"))
        f = gelu_pytorch_tanh(a @ get(p + "mlp.linear_fc1.weight").T + get(p + "mlp.linear_fc1.bias"))
        f = f @ get(p + "mlp.linear_fc2.weight").T + get(p + "mlp.linear_fc2.bias")
        x = x + f
        if l == 0:
            x.astype(np.float32).tofile(prefix + ".l0")
    x.astype(np.float32).tofile(prefix + ".enc")

    # PatchMerger: norm(1152) -> reshape [T, 4608] -> fc1 -> GELU_erf -> fc2
    m = layernorm(x, get("model.visual.merger.norm.weight"), get("model.visual.merger.norm.bias"))
    m = m.reshape(T, 4 * D)
    y = gelu_erf(m @ get("model.visual.merger.linear_fc1.weight").T + get("model.visual.merger.linear_fc1.bias"))
    y = y @ get("model.visual.merger.linear_fc2.weight").T + get("model.visual.merger.linear_fc2.bias")
    y.astype(np.float32).tofile(prefix + ".emb")

    meta = {"w": w, "h": h, "tw": tw, "th": th, "gw": gw, "gh": gh, "mw": mw, "mh": mh, "tokens": T}
    with open(prefix + ".json", "w") as f:
        json.dump(meta, f)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
