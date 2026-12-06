#!/usr/bin/env python3
"""Surgically pack OBLITERATUS/Qwen4-35B-A3B-OBLITERATED (BF16 on Hugging Face)
into a squid-qwen4 NVFP4 checkpoint directory by grafting only the modified
tensors onto an existing packed qwen4-35b-a3b-squid base.

Modified tensors (verified directly against RadixArk/Qwen4-35B-A3B-NVFP4):
  - lm_head.weight (BF16 [248320, 2048])
  - Layers 6..39:
      * linear_attn.out_proj.weight (GDN layers, BF16 [2048, 4096])
      * self_attn.o_proj.weight     (QSA layers, BF16 [2048, 4096])
      * mlp.shared_expert.down_proj.weight (BF16 [2048, 512])
      * mlp.experts.down_proj       (BF16 [256, 2048, 512] -> GPU NVFP4 w2)

Untouched tensors (PLE 20.5 GB, Vision, MTP, embed_tokens, routers, w13, L0..L5)
are preserved via Btrfs reflink copy + symlinks.
"""

import argparse
import concurrent.futures
import ctypes
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HF_REPO = "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED"
BASE_URL = f"https://huggingface.co/{HF_REPO}/resolve/main/"
SHARDS = [f"model-0000{i}-of-00003.safetensors" for i in (1, 2, 3)]

NUM_EXPERTS = 256
HIDDEN = 2048
INTER = 512


def ensure_cuda_lib(script_dir: Path) -> ctypes.CDLL:
    cu_path = script_dir / "quant_nvfp4.cu"
    so_path = script_dir / "libquant_nvfp4.so"
    if not so_path.exists() or so_path.stat().st_mtime < cu_path.stat().st_mtime:
        nvcc = shutil.which("nvcc") or "/opt/cuda/bin/nvcc"
        cmd = [
            nvcc, "-O3", "-arch=sm_89", "--shared",
            "-Xcompiler", "-fPIC",
            str(cu_path), "-o", str(so_path),
        ]
        print(f"[build] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.quantize_experts_bf16_to_nvfp4.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.quantize_experts_bf16_to_nvfp4.restype = ctypes.c_int
    lib.dequant_single_nvfp4_to_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int,
    ]
    lib.dequant_single_nvfp4_to_f32.restype = ctypes.c_int
    return lib


def fetch_range(url: str, start: int, end_inclusive: int, retries: int = 8) -> bytes:
    expected = end_inclusive - start + 1
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Range": f"bytes={start}-{end_inclusive}",
                    "User-Agent": "squid-qwen4-packer/1.0",
                },
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            if len(data) != expected:
                raise IOError(f"Short HTTP range read: got {len(data)}, expected {expected}")
            return data
        except Exception as e:
            if attempt == retries - 1:
                raise
            wait = min(2.0 ** attempt, 20.0)
            print(f"  [retry {attempt+1}/{retries}] {e} (sleeping {wait:.1f}s)", flush=True)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def fetch_tensor_parallel(url: str, abs_start: int, nbytes: int, chunk_mb: int = 16, workers: int = 6) -> bytearray:
    buf = bytearray(nbytes)
    chunk = chunk_mb * 1024 * 1024
    ranges = []
    off = 0
    while off < nbytes:
        sz = min(chunk, nbytes - off)
        ranges.append((off, abs_start + off, abs_start + off + sz - 1))
        off += sz

    if len(ranges) == 1:
        _, s, e = ranges[0]
        buf[:] = fetch_range(url, s, e)
        return buf

    def _dl(item):
        lo, s, e = item
        data = fetch_range(url, s, e)
        return lo, data

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(ranges))) as ex:
        for lo, data in ex.map(_dl, ranges):
            buf[lo:lo + len(data)] = data
    return buf


def fetch_remote_headers() -> dict[str, tuple[str, int, dict]]:
    """Returns tensor_name -> (shard_url, data_base, tensor_meta)."""
    tmap: dict[str, tuple[str, int, dict]] = {}
    for sh in SHARDS:
        url = BASE_URL + sh
        head = fetch_range(url, 0, 262143)
        hlen = struct.unpack("<Q", head[:8])[0]
        if 8 + hlen > len(head):
            head = fetch_range(url, 0, 8 + hlen - 1)
        hdr = json.loads(head[8:8 + hlen])
        base = 8 + hlen
        for k, info in hdr.items():
            if k == "__metadata__":
                continue
            tmap[k] = (url, base, info)
        print(f"[hdr] {sh}: {len(hdr)-1} tensors", flush=True)
    return tmap


def verify_nvfp4_parity(lib: ctypes.CDLL, tmap: dict, base_sf: Path):
    """Sanity-check our NVFP4 quantizer on untouched L5 expert 0 vs RadixArk's L5.w2[0]."""
    print("[verify] Checking NVFP4 quantizer parity on untouched L5 expert 0 ...", flush=True)
    url, rbase, rinfo = tmap["model.language_model.layers.5.mlp.experts.down_proj"]
    e_bf16_bytes = HIDDEN * INTER * 2
    off0 = rinfo["data_offsets"][0]
    bf16_e0 = bytearray(fetch_range(url, rbase + off0, rbase + off0 + e_bf16_bytes - 1))

    w_q = bytearray(HIDDEN * (INTER // 2))
    s_q = bytearray(HIDDEN * (INTER // 16))
    s2_q = (ctypes.c_float * 1)()

    c_src = (ctypes.c_ubyte * len(bf16_e0)).from_buffer(bf16_e0)
    c_w = (ctypes.c_ubyte * len(w_q)).from_buffer(w_q)
    c_s = (ctypes.c_ubyte * len(s_q)).from_buffer(s_q)
    rc = lib.quantize_experts_bf16_to_nvfp4(c_src, c_w, c_s, s2_q, 1, HIDDEN, INTER)
    assert rc == 0, f"CUDA quantize failed: {rc}"

    # Read local RadixArk L5.w2[0]
    fd = os.open(str(base_sf), os.O_RDONLY)
    try:
        lhlen = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
        lhdr = json.loads(os.pread(fd, lhlen, 8))
        lbase = 8 + lhlen
        lw_off = lhdr["model.layers.5.w2.weight"]["data_offsets"][0]
        ls_off = lhdr["model.layers.5.w2.weight_scale"]["data_offsets"][0]
        ls2_off = lhdr["model.layers.5.w2.weight_scale_2"]["data_offsets"][0]
        lw_raw = bytearray(os.pread(fd, len(w_q), lbase + lw_off))
        ls_raw = bytearray(os.pread(fd, len(s_q), lbase + ls_off))
        ls2 = struct.unpack("<f", os.pread(fd, 4, lbase + ls2_off))[0]
    finally:
        os.close(fd)

    # Dequant both on GPU and compute cosine similarity
    f_ours = (ctypes.c_float * (HIDDEN * INTER))()
    f_ref = (ctypes.c_float * (HIDDEN * INTER))()
    assert lib.dequant_single_nvfp4_to_f32(c_w, c_s, s2_q[0], f_ours, HIDDEN, INTER) == 0
    assert lib.dequant_single_nvfp4_to_f32(
        (ctypes.c_ubyte * len(lw_raw)).from_buffer(lw_raw),
        (ctypes.c_ubyte * len(ls_raw)).from_buffer(ls_raw),
        ls2, f_ref, HIDDEN, INTER,
    ) == 0

    # Sample stride to compute cosine quickly in pure Python (every 4th element = 262,144 samples)
    dot = n1 = n2 = 0.0
    for i in range(0, HIDDEN * INTER, 4):
        a = f_ours[i]
        b = f_ref[i]
        dot += a * b
        n1 += a * a
        n2 += b * b
    cos = dot / math.sqrt(n1 * n2)
    print(f"[verify] L5.w2[0] scale2: ours={s2_q[0]:.8f} vs RadixArk={ls2:.8f} | dequant cosine={cos:.6f}", flush=True)
    if cos < 0.99:
        sys.exit(f"ERROR: NVFP4 parity check failed! cosine={cos:.6f} < 0.99")


def pwrite_all(fd: int, data: memoryview | bytearray | bytes, offset: int):
    mv = memoryview(data)
    total = len(mv)
    written = 0
    while written < total:
        w = os.pwrite(fd, mv[written:], offset + written)
        written += w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=Path.home() / "Work/models/qwen4-35b-a3b-squid")
    ap.add_argument("--dst", type=Path, default=Path.home() / "Work/models/qwen4-35b-a3b-obliterated-squid")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    script_dir = Path(__file__).resolve().parent
    lib = ensure_cuda_lib(script_dir)

    base_sf = args.base / "qwen4-model.safetensors"
    if not base_sf.exists():
        sys.exit(f"Missing base checkpoint: {base_sf}")

    tmap = fetch_remote_headers()
    if not args.skip_verify:
        verify_nvfp4_parity(lib, tmap, base_sf)

    args.dst.mkdir(parents=True, exist_ok=True)
    dst_sf = args.dst / "qwen4-model.safetensors"

    # Check progress checkpoint file so interrupted runs can resume cleanly
    done_file = args.dst / ".pack_done.json"
    done_keys: set[str] = set()
    if dst_sf.exists() and done_file.exists():
        with open(done_file) as f:
            done_keys = set(json.load(f))
        print(f"[resume] Found existing {dst_sf} with {len(done_keys)} completed items", flush=True)
    else:
        print(f"[copy] Reflink-copying {base_sf} -> {dst_sf} ...", flush=True)
        subprocess.run(["cp", "--reflink=auto", str(base_sf), str(dst_sf)], check=True)
        done_keys = set()

    # Load destination safetensors header
    fd = os.open(str(dst_sf), os.O_RDWR)
    try:
        hlen = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
        lhdr = json.loads(os.pread(fd, hlen, 8))
        lbase = 8 + hlen

        # 1. Dense BF16 tensors to graft verbatim
        dense_keys = ["lm_head.weight"]
        for l in range(6, 40):
            if (l + 1) % 4 == 0:
                dense_keys.append(f"model.language_model.layers.{l}.self_attn.o_proj.weight")
            else:
                dense_keys.append(f"model.language_model.layers.{l}.linear_attn.out_proj.weight")
            dense_keys.append(f"model.language_model.layers.{l}.mlp.shared_expert.down_proj.weight")

        total_dense_bytes = sum(
            lhdr[k]["data_offsets"][1] - lhdr[k]["data_offsets"][0]
            for k in dense_keys if k not in done_keys
        )
        print(f"[dense] Grafting {len(dense_keys)} BF16 tensors ({total_dense_bytes/1024**3:.2f} GiB remaining) ...", flush=True)

        for idx, k in enumerate(dense_keys):
            if k in done_keys:
                continue
            url, rbase, rinfo = tmap[k]
            linfo = lhdr[k]
            rnbytes = rinfo["data_offsets"][1] - rinfo["data_offsets"][0]
            lnbytes = linfo["data_offsets"][1] - linfo["data_offsets"][0]
            assert rnbytes == lnbytes and rinfo["dtype"] == linfo["dtype"] and rinfo["shape"] == linfo["shape"], (
                f"Shape/dtype mismatch for {k}: remote={rinfo} local={linfo}"
            )
            tk0 = time.monotonic()
            buf = fetch_tensor_parallel(url, rbase + rinfo["data_offsets"][0], rnbytes, chunk_mb=16, workers=args.workers)
            pwrite_all(fd, buf, lbase + linfo["data_offsets"][0])
            done_keys.add(k)
            with open(done_file, "w") as f:
                json.dump(sorted(done_keys), f)
            if k == "lm_head.weight" or (idx + 1) % 10 == 0 or idx == len(dense_keys) - 1:
                mb = rnbytes / (1024 * 1024)
                dt = time.monotonic() - tk0
                print(f"  [dense {idx+1}/{len(dense_keys)}] {k} ({mb:.1f} MiB in {dt:.1f}s)", flush=True)

        # 2. Expert w2 (down_proj) BF16 -> GPU NVFP4 for layers 6..39
        w_out = bytearray(NUM_EXPERTS * HIDDEN * (INTER // 2))
        s_out = bytearray(NUM_EXPERTS * HIDDEN * (INTER // 16))
        s2_out = (ctypes.c_float * NUM_EXPERTS)()
        c_w = (ctypes.c_ubyte * len(w_out)).from_buffer(w_out)
        c_s = (ctypes.c_ubyte * len(s_out)).from_buffer(s_out)

        rem_layers = [l for l in range(6, 40) if f"w2_layer_{l}" not in done_keys]
        print(f"[experts] Streaming + GPU NVFP4 quantizing {len(rem_layers)} layers of w2 ({len(rem_layers)*0.5:.1f} GiB BF16) ...", flush=True)

        for li, l in enumerate(rem_layers):
            rk = f"model.language_model.layers.{l}.mlp.experts.down_proj"
            url, rbase, rinfo = tmap[rk]
            assert rinfo["dtype"] == "BF16" and rinfo["shape"] == [NUM_EXPERTS, HIDDEN, INTER], f"Unexpected {rk}: {rinfo}"
            rnbytes = rinfo["data_offsets"][1] - rinfo["data_offsets"][0]
            assert rnbytes == NUM_EXPERTS * HIDDEN * INTER * 2

            tl0 = time.monotonic()
            bf16_buf = fetch_tensor_parallel(url, rbase + rinfo["data_offsets"][0], rnbytes, chunk_mb=16, workers=args.workers)
            tdl = time.monotonic() - tl0

            tq0 = time.monotonic()
            c_src = (ctypes.c_ubyte * len(bf16_buf)).from_buffer(bf16_buf)
            rc = lib.quantize_experts_bf16_to_nvfp4(c_src, c_w, c_s, s2_out, NUM_EXPERTS, HIDDEN, INTER)
            assert rc == 0, f"CUDA quantize failed on layer {l}: {rc}"
            tq = time.monotonic() - tq0

            lw = lhdr[f"model.layers.{l}.w2.weight"]
            ls = lhdr[f"model.layers.{l}.w2.weight_scale"]
            ls2 = lhdr[f"model.layers.{l}.w2.weight_scale_2"]
            assert lw["data_offsets"][1] - lw["data_offsets"][0] == len(w_out)
            assert ls["data_offsets"][1] - ls["data_offsets"][0] == len(s_out)
            assert ls2["data_offsets"][1] - ls2["data_offsets"][0] == NUM_EXPERTS * 4

            pwrite_all(fd, w_out, lbase + lw["data_offsets"][0])
            pwrite_all(fd, s_out, lbase + ls["data_offsets"][0])
            pwrite_all(fd, bytes(s2_out), lbase + ls2["data_offsets"][0])

            del bf16_buf
            done_keys.add(f"w2_layer_{l}")
            with open(done_file, "w") as f:
                json.dump(sorted(done_keys), f)

            mbps = (rnbytes / (1024 * 1024)) / max(tdl, 1e-6)
            print(f"  [w2 {li+1}/{len(rem_layers)}] L{l:02d}: dl={tdl:.1f}s ({mbps:.1f} MiB/s) quant={tq*1000:.0f}ms s2[0]={s2_out[0]:.6f}", flush=True)

        os.fsync(fd)
    finally:
        os.close(fd)

    # Remove resume marker once fully complete
    if done_file.exists():
        done_file.unlink()

    # Symlink untouched PLE & metadata/tokenizer files from base checkpoint
    symlinks = [
        "qwen4-ple.fp8",
        "qwen4-ple.json",
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "tiktoken.model",
    ]
    for name in symlinks:
        src_p = args.base / name
        dst_p = args.dst / name
        if src_p.exists() and not dst_p.exists():
            os.symlink(str(src_p.resolve()), str(dst_p))

    print(f"[pack] Done! {args.dst} packed cleanly in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
