#!/usr/bin/env python3
"""Stream-pack a ModelOpt NVFP4 Qwen4-35B-A3B Hugging Face checkpoint into:
  1. qwen4-model.safetensors  (~24.5 GiB, ~1,100 tensors):
       - Stacked per-layer NVFP4 expert banks:
           model.layers.{L}.w13.weight         U8      [256, 1024, 1024]  ([gate(512) | up(512)])
           model.layers.{L}.w13.weight_scale   F8_E4M3 [256, 1024, 128]
           model.layers.{L}.w13.weight_scale_2 F32     [256, 2]           ([es_gate, es_up])
           model.layers.{L}.w2.weight          U8      [256, 2048, 256]
           model.layers.{L}.w2.weight_scale    F8_E4M3 [256, 2048, 32]
           model.layers.{L}.w2.weight_scale_2  F32     [256]
       - All dense attention, GDN, QSA, indexer, HC, shared expert, router,
         PLE projection, embed_tokens, lm_head, MTP, and vision tensors preserved byte-for-byte.
  2. qwen4-ple.fp8            (~19.07 GiB flat contiguous [total_rows, 128] FP8 E4M3 table)
  3. qwen4-ple.json           (metadata: total_rows, head_dim, weight_scale, eos_token_id)
  4. Symlinks for config.json, tokenizer.json, chat_template.jinja, etc.

Usage:
  python3 tools/pack-qwen4/pack_qwen4.py SRC_HF_DIR DST_SQUID_DIR [--skip-vision]
"""

import argparse
import json
import os
import re
import struct
import sys
import time
from pathlib import Path

NUM_LAYERS = 40
NUM_EXPERTS = 256
HIDDEN = 2048
INTER = 512

DTYPE_ITEMSIZE = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
    "F32": 4, "I32": 4, "U32": 4,
    "F64": 8, "I64": 8, "U64": 8,
}

EXPERT_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale|weight_scale_2|input_scale)$"
)
PLE_SHARD_RE = re.compile(
    r"^model\.language_model\.layers\.1\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$"
)


class ShardReader:
    def __init__(self, src_dir: Path):
        self.src_dir = src_dir
        self.fds: dict[str, int] = {}
        self.headers: dict[str, tuple[int, dict]] = {}

    def _open(self, shard_name: str):
        if shard_name in self.fds:
            return
        p = self.src_dir / shard_name
        fd = os.open(str(p), os.O_RDONLY)
        raw_len = os.pread(fd, 8, 0)
        hlen = struct.unpack("<Q", raw_len)[0]
        hdr = json.loads(os.pread(fd, hlen, 8))
        self.fds[shard_name] = fd
        self.headers[shard_name] = (8 + hlen, hdr)

    def meta(self, shard_name: str, tensor_name: str) -> dict:
        self._open(shard_name)
        return self.headers[shard_name][1][tensor_name]

    def read_bytes(self, shard_name: str, tensor_name: str) -> bytes:
        self._open(shard_name)
        base, hdr = self.headers[shard_name]
        info = hdr[tensor_name]
        off0, off1 = info["data_offsets"]
        n = off1 - off0
        return os.pread(self.fds[shard_name], n, base + off0)

    def copy_to_fd(self, shard_name: str, tensor_name: str, dst_fd: int, chunk: int = 32 * 1024 * 1024) -> int:
        self._open(shard_name)
        base, hdr = self.headers[shard_name]
        info = hdr[tensor_name]
        off0, off1 = info["data_offsets"]
        total = off1 - off0
        pos = base + off0
        rem = total
        while rem > 0:
            n = min(rem, chunk)
            buf = os.pread(self.fds[shard_name], n, pos)
            if len(buf) != n:
                raise RuntimeError(f"Short read on {shard_name}:{tensor_name}")
            mv = memoryview(buf)
            written = 0
            while written < n:
                w = os.write(dst_fd, mv[written:])
                written += w
            pos += n
            rem -= n
        return total

    def close(self):
        for fd in self.fds.values():
            os.close(fd)
        self.fds.clear()


def write_all(fd: int, data: bytes | bytearray | memoryview):
    mv = memoryview(data)
    written = 0
    total = len(mv)
    while written < total:
        w = os.write(fd, mv[written:])
        written += w


def bf16_to_f32(raw: bytes) -> float:
    u16 = struct.unpack("<H", raw)[0]
    return struct.unpack("<f", struct.pack("<I", u16 << 16))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src_dir", type=Path)
    ap.add_argument("dst_dir", type=Path)
    ap.add_argument("--skip-vision", action="store_true")
    ap.add_argument("--skip-ple", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    idx_path = args.src_dir / "model.safetensors.index.json"
    if not idx_path.exists():
        sys.exit(f"Missing {idx_path}")

    with open(idx_path, "r") as f:
        wm: dict[str, str] = json.load(f)["weight_map"]

    args.dst_dir.mkdir(parents=True, exist_ok=True)
    reader = ShardReader(args.src_dir)

    try:
        # Categorize tensors
        ple_shards: dict[int, tuple[str, str]] = {}
        ple_scale_key = None
        passthrough: list[tuple[str, str]] = []
        # layer -> expert -> proj -> kind -> (shard, key)
        experts: dict[int, dict[int, dict[str, dict[str, tuple[str, str]]]]] = {
            l: {} for l in range(NUM_LAYERS)
        }

        for k, shard in wm.items():
            m = EXPERT_RE.match(k)
            if m:
                l = int(m.group(1))
                e = int(m.group(2))
                proj = m.group(3)
                kind = m.group(4)
                if kind == "input_scale":
                    continue
                experts[l].setdefault(e, {}).setdefault(proj, {})[kind] = (shard, k)
                continue
            pm = PLE_SHARD_RE.match(k)
            if pm:
                ple_shards[int(pm.group(1))] = (shard, k)
                continue
            if k == "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale":
                ple_scale_key = (shard, k)
                continue
            if args.skip_vision and k.startswith("model.visual."):
                continue
            passthrough.append((k, shard))

        passthrough.sort(key=lambda x: x[0])

        # Verify all 40x256 experts exist
        for l in range(NUM_LAYERS):
            if len(experts[l]) != NUM_EXPERTS:
                sys.exit(f"Layer {l} has {len(experts[l])} experts, expected {NUM_EXPERTS}")

        # ------------------------------------------------------------------
        # 1. Pack flat qwen4-ple.fp8 + qwen4-ple.json
        # ------------------------------------------------------------------
        if not args.skip_ple and ple_shards:
            ple_out = args.dst_dir / "qwen4-ple.fp8"
            ple_meta_out = args.dst_dir / "qwen4-ple.json"
            n_shards = len(ple_shards)
            print(f"[pack] Packing {n_shards} PLE FP8 shards -> {ple_out} ...", flush=True)
            total_rows = 0
            head_dim = None
            dtype_str = None
            ple_fd = os.open(str(ple_out), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            try:
                for si in range(n_shards):
                    if si not in ple_shards:
                        sys.exit(f"Missing PLE shard_{si}")
                    shard, k = ple_shards[si]
                    info = reader.meta(shard, k)
                    rows, hdim = info["shape"]
                    if head_dim is None:
                        head_dim = hdim
                        dtype_str = info["dtype"]
                    assert hdim == head_dim and info["dtype"] == dtype_str
                    reader.copy_to_fd(shard, k, ple_fd)
                    total_rows += rows
                    if (si + 1) % 32 == 0 or si == n_shards - 1:
                        print(f"  PLE shard {si+1}/{n_shards} ({total_rows:,} rows)", flush=True)
            finally:
                os.close(ple_fd)

            wscale = 1.0
            if ple_scale_key is not None:
                sc_shard, sc_k = ple_scale_key
                sc_info = reader.meta(sc_shard, sc_k)
                sc_raw = reader.read_bytes(sc_shard, sc_k)
                if sc_info["dtype"] == "BF16":
                    wscale = bf16_to_f32(sc_raw)
                elif sc_info["dtype"] == "F32":
                    wscale = struct.unpack("<f", sc_raw)[0]
                else:
                    sys.exit(f"Unexpected PLE scale dtype: {sc_info['dtype']}")

            with open(ple_meta_out, "w") as f:
                json.dump({
                    "total_rows": total_rows,
                    "head_dim": head_dim,
                    "dtype": dtype_str,
                    "weight_scale": wscale,
                    "eos_token_id": 248044,
                    "ngram_size": 3,
                    "heads_per_ngram": 8,
                }, f, indent=2)
            print(f"[pack] PLE packed: {total_rows:,} x {head_dim} ({dtype_str}), scale={wscale:.8g} in {time.monotonic()-t0:.1f}s", flush=True)

        # ------------------------------------------------------------------
        # 2. Plan qwen4-model.safetensors header (exact 256-byte aligned offsets)
        # ------------------------------------------------------------------
        t1 = time.monotonic()
        header: dict[str, dict] = {"__metadata__": {"format": "squid-qwen4-nvfp4-v1"}}
        offset = 0

        def align_off(o: int, a: int = 256) -> int:
            return (o + a - 1) & ~(a - 1)

        # First: all passthrough tensors
        passthrough_plan: list[tuple[str, str, int]] = []
        for k, shard in passthrough:
            info = reader.meta(shard, k)
            nbytes = info["data_offsets"][1] - info["data_offsets"][0]
            offset = align_off(offset)
            header[k] = {
                "dtype": info["dtype"],
                "shape": info["shape"],
                "data_offsets": [offset, offset + nbytes],
            }
            passthrough_plan.append((k, shard, offset))
            offset += nbytes

        # Next: 40 stacked expert layers
        #   w13.weight:         U8      [256, 1024, 1024]  (each expert: 512 gate rows + 512 up rows, K/2 = 1024)
        #   w13.weight_scale:   F8_E4M3 [256, 1024, 128]   (K/16 = 128)
        #   w13.weight_scale_2: F32     [256, 2]           ([es_gate, es_up])
        #   w2.weight:          U8      [256, 2048, 256]   (K/2 = 256)
        #   w2.weight_scale:    F8_E4M3 [256, 2048, 32]    (K/16 = 32)
        #   w2.weight_scale_2:  F32     [256]
        expert_offsets: list[dict[str, int]] = []
        for l in range(NUM_LAYERS):
            eo: dict[str, int] = {}
            specs = [
                (f"model.layers.{l}.w13.weight",         "U8",      [NUM_EXPERTS, 2 * INTER, HIDDEN // 2], NUM_EXPERTS * 2 * INTER * (HIDDEN // 2)),
                (f"model.layers.{l}.w13.weight_scale",   "F8_E4M3", [NUM_EXPERTS, 2 * INTER, HIDDEN // 16], NUM_EXPERTS * 2 * INTER * (HIDDEN // 16)),
                (f"model.layers.{l}.w13.weight_scale_2", "F32",     [NUM_EXPERTS, 2], NUM_EXPERTS * 2 * 4),
                (f"model.layers.{l}.w2.weight",          "U8",      [NUM_EXPERTS, HIDDEN, INTER // 2], NUM_EXPERTS * HIDDEN * (INTER // 2)),
                (f"model.layers.{l}.w2.weight_scale",    "F8_E4M3", [NUM_EXPERTS, HIDDEN, INTER // 16], NUM_EXPERTS * HIDDEN * (INTER // 16)),
                (f"model.layers.{l}.w2.weight_scale_2",  "F32",     [NUM_EXPERTS], NUM_EXPERTS * 4),
            ]
            for name, dt, shape, nb in specs:
                offset = align_off(offset)
                header[name] = {"dtype": dt, "shape": shape, "data_offsets": [offset, offset + nb]}
                eo[name] = offset
                offset += nb
            expert_offsets.append(eo)

        hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        # Pad header with spaces so data starts on a 4096-byte boundary (O_DIRECT friendly!)
        pad_rem = (8 + len(hdr_bytes)) % 4096
        if pad_rem != 0:
            hdr_bytes += b" " * (4096 - pad_rem)
        data_base = 8 + len(hdr_bytes)

        model_out = args.dst_dir / "qwen4-model.safetensors"
        print(f"[pack] Writing {model_out} ({len(header)-1} tensors, {(data_base+offset)/1024**3:.2f} GiB) ...", flush=True)
        out_fd = os.open(str(model_out), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        cur_off = 0

        def pad_to(target_off: int):
            nonlocal cur_off
            if target_off > cur_off:
                write_all(out_fd, b"\x00" * (target_off - cur_off))
                cur_off = target_off

        try:
            write_all(out_fd, struct.pack("<Q", len(hdr_bytes)))
            write_all(out_fd, hdr_bytes)

            # Write passthrough tensors
            for k, shard, off in passthrough_plan:
                pad_to(off)
                n = reader.copy_to_fd(shard, k, out_fd)
                cur_off += n
            print(f"  Dense/MTP/vision tensors written ({cur_off/1024**3:.2f} GiB) in {time.monotonic()-t1:.1f}s", flush=True)

            # Write stacked expert layers (one layer at a time: ~432 MiB in RAM)
            e_w13_w_half = INTER * (HIDDEN // 2)
            e_w13_s_half = INTER * (HIDDEN // 16)
            e_w2_w_sz = HIDDEN * (INTER // 2)
            e_w2_s_sz = HIDDEN * (INTER // 16)

            for l in range(NUM_LAYERS):
                eo = expert_offsets[l]
                ex = experts[l]

                # w13.weight
                pad_to(eo[f"model.layers.{l}.w13.weight"])
                w13_w = bytearray(NUM_EXPERTS * 2 * e_w13_w_half)
                for e in range(NUM_EXPERTS):
                    gw = reader.read_bytes(*ex[e]["gate_proj"]["weight"])
                    uw = reader.read_bytes(*ex[e]["up_proj"]["weight"])
                    assert len(gw) == e_w13_w_half and len(uw) == e_w13_w_half
                    base = e * 2 * e_w13_w_half
                    w13_w[base:base + e_w13_w_half] = gw
                    w13_w[base + e_w13_w_half:base + 2 * e_w13_w_half] = uw
                write_all(out_fd, w13_w)
                cur_off += len(w13_w)
                del w13_w

                # w13.weight_scale
                pad_to(eo[f"model.layers.{l}.w13.weight_scale"])
                w13_s = bytearray(NUM_EXPERTS * 2 * e_w13_s_half)
                for e in range(NUM_EXPERTS):
                    gs = reader.read_bytes(*ex[e]["gate_proj"]["weight_scale"])
                    us = reader.read_bytes(*ex[e]["up_proj"]["weight_scale"])
                    assert len(gs) == e_w13_s_half and len(us) == e_w13_s_half
                    base = e * 2 * e_w13_s_half
                    w13_s[base:base + e_w13_s_half] = gs
                    w13_s[base + e_w13_s_half:base + 2 * e_w13_s_half] = us
                write_all(out_fd, w13_s)
                cur_off += len(w13_s)
                del w13_s

                # w13.weight_scale_2 [256, 2]
                pad_to(eo[f"model.layers.{l}.w13.weight_scale_2"])
                w13_s2 = bytearray(NUM_EXPERTS * 8)
                for e in range(NUM_EXPERTS):
                    gs2 = reader.read_bytes(*ex[e]["gate_proj"]["weight_scale_2"])
                    us2 = reader.read_bytes(*ex[e]["up_proj"]["weight_scale_2"])
                    assert len(gs2) == 4 and len(us2) == 4
                    w13_s2[e * 8:e * 8 + 4] = gs2
                    w13_s2[e * 8 + 4:e * 8 + 8] = us2
                write_all(out_fd, w13_s2)
                cur_off += len(w13_s2)

                # w2.weight
                pad_to(eo[f"model.layers.{l}.w2.weight"])
                w2_w = bytearray(NUM_EXPERTS * e_w2_w_sz)
                for e in range(NUM_EXPERTS):
                    dw = reader.read_bytes(*ex[e]["down_proj"]["weight"])
                    assert len(dw) == e_w2_w_sz
                    w2_w[e * e_w2_w_sz:(e + 1) * e_w2_w_sz] = dw
                write_all(out_fd, w2_w)
                cur_off += len(w2_w)
                del w2_w

                # w2.weight_scale
                pad_to(eo[f"model.layers.{l}.w2.weight_scale"])
                w2_s = bytearray(NUM_EXPERTS * e_w2_s_sz)
                for e in range(NUM_EXPERTS):
                    ds = reader.read_bytes(*ex[e]["down_proj"]["weight_scale"])
                    assert len(ds) == e_w2_s_sz
                    w2_s[e * e_w2_s_sz:(e + 1) * e_w2_s_sz] = ds
                write_all(out_fd, w2_s)
                cur_off += len(w2_s)
                del w2_s

                # w2.weight_scale_2 [256]
                pad_to(eo[f"model.layers.{l}.w2.weight_scale_2"])
                w2_s2 = bytearray(NUM_EXPERTS * 4)
                for e in range(NUM_EXPERTS):
                    ds2 = reader.read_bytes(*ex[e]["down_proj"]["weight_scale_2"])
                    assert len(ds2) == 4
                    w2_s2[e * 4:(e + 1) * 4] = ds2
                write_all(out_fd, w2_s2)
                cur_off += len(w2_s2)

                if (l + 1) % 8 == 0 or l == NUM_LAYERS - 1:
                    print(f"  Packed expert layer {l+1}/{NUM_LAYERS} ({cur_off/1024**3:.2f} GiB)", flush=True)
        finally:
            os.close(out_fd)

        # Symlink metadata & tokenizer files (synthesize tokenizer.json from vocab.json+merges.txt if needed)
        links = [
            ("config.json", "config.json"),
            ("generation_config.json", "generation_config.json"),
            ("tokenizer_config.json", "tokenizer_config.json"),
            ("tokenizer-compat/tokenizer.json", "tokenizer.json"),
            ("tokenizer-compat/chat_template.jinja", "chat_template.jinja"),
            ("tiktoken.model", "tiktoken.model"),
        ]
        for src_rel, dst_rel in links:
            sp = args.src_dir / src_rel
            dp = args.dst_dir / dst_rel
            if sp.exists() and not dp.exists():
                os.symlink(str(sp.resolve()), str(dp))

        tok_dst = args.dst_dir / "tokenizer.json"
        if not tok_dst.exists():
            vocab_p = args.src_dir / "tokenizer-compat" / "vocab.json"
            merges_p = args.src_dir / "tokenizer-compat" / "merges.txt"
            tcfg_p = args.src_dir / "tokenizer-compat" / "tokenizer_config.json"
            if not tcfg_p.exists():
                tcfg_p = args.src_dir / "tokenizer_config.json"
            if vocab_p.exists() and merges_p.exists():
                print(f"[pack] Synthesizing {tok_dst} from vocab.json + merges.txt ...", flush=True)
                with open(vocab_p, "r", encoding="utf-8") as f:
                    vocab = json.load(f)
                merges = []
                with open(merges_p, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.rstrip("\r\n")
                        if not line or line.startswith("#version"):
                            continue
                        merges.append(line)
                added_tokens = []
                if tcfg_p.exists():
                    with open(tcfg_p, "r", encoding="utf-8") as f:
                        tcfg = json.load(f)
                    for tid_str, info in sorted(tcfg.get("added_tokens_decoder", {}).items(), key=lambda x: int(x[0])):
                        added_tokens.append({
                            "id": int(tid_str),
                            "content": info["content"],
                            "special": bool(info.get("special", False)),
                        })
                with open(tok_dst, "w", encoding="utf-8") as f:
                    json.dump({"added_tokens": added_tokens, "model": {"type": "BPE", "vocab": vocab, "merges": merges}}, f)

        print(f"[pack] Done in {time.monotonic()-t0:.1f}s -> {args.dst_dir}", flush=True)
    finally:
        reader.close()


if __name__ == "__main__":
    main()
