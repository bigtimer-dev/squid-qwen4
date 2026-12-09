#!/usr/bin/env python3
"""Evaluate MMLU-Pro 68 (14 domains) against an OpenAI-compatible squid-qwen4 server."""

import argparse
import json
import re
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

LETTERS = "ABCDEFGHIJ"

PATTERNS = [
    re.compile(r"\\boxed\{\s*\(?([A-J])\)?\s*\}", re.IGNORECASE),
    re.compile(r"(?:final\s+)?answer\s*(?:is|:)\s*\*?\*?\s*\(?([A-J])\)?\b", re.IGNORECASE),
    re.compile(r"(?:correct\s+(?:option|choice|answer)\s*(?:is|:))\s*\*?\*?\s*\(?([A-J])\)?\b", re.IGNORECASE),
    re.compile(r"\*\*([A-J])\*\*"),
    re.compile(r"(?:^|\n)\s*\(?([A-J])\)?\s*\.?\s*$"),
]


def extract_answer(text: str, n_opts: int, finish_reason: str = "") -> str | None:
    s = (text or "").strip()
    if not s:
        return None
    valid = set(LETTERS[:n_opts])
    for pat in PATTERNS:
        matches = pat.findall(s)
        if matches:
            cand = matches[-1].upper()
            if cand in valid:
                return cand
    # Do not run heuristic trailing-letter fallback when generation was length-clipped mid-derivation.
    if finish_reason == "length":
        return None
    # Last resort: standalone capital letter in final 120 chars
    tail = s[-120:]
    m = re.findall(r"\b([A-J])\b", tail)
    if m and m[-1] in valid:
        return m[-1]
    return None


def query_model(url: str, model: str, row: dict, temperature: float, top_p: float, min_p: float, top_k: int, max_tokens: int, effort: str, seed: int | None = None) -> dict:
    opts = "\n".join(f"({LETTERS[i]}) {opt}" for i, opt in enumerate(row["options"]))
    prompt = (
        f"Answer the following multiple-choice question ({row['category']}). "
        f"Think step by step, then end your final response with 'Answer: (X)' where X is the single letter of the correct option.\n\n"
        f"Question: {row['question']}\n\n"
        f"Options:\n{opts}"
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "top_p": top_p,
        "min_p": min_p,
        "top_k": top_k,
        "max_tokens": max_tokens,
        "reasoning_effort": effort,
    }
    if seed is not None:
        payload["seed"] = seed
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as resp:
        raw = json.loads(resp.read().decode("utf-8", errors="replace"))
    dt = time.monotonic() - t0
    msg = raw["choices"][0]["message"]
    usage = raw.get("usage", {})
    return {
        "content": msg.get("content", ""),
        "reasoning_content": msg.get("reasoning_content", ""),
        "finish_reason": raw["choices"][0].get("finish_reason", ""),
        "completion_tokens": usage.get("completion_tokens", 0),
        "elapsed_s": dt,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path(__file__).parent / "mmlu_pro_68.jsonl")
    ap.add_argument("--url", default="http://127.0.0.1:18080/v1/chat/completions")
    ap.add_argument("--model", default="qwen4-35b-a3b-obliterated")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results_mmlu_pro_68_obliterated.jsonl")
    ap.add_argument("--temperature", type=float, default=0.70)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--min-p", type=float, default=0.08)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    with open(args.data, "r", encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]

    print(f"[mmlu-pro-68] Loaded {len(rows)} questions across {len(set(r['category'] for r in rows))} categories", flush=True)

    row_ids = {r["question_id"] for r in rows}
    done: dict = {}
    if args.resume and args.out.exists():
        with open(args.out, "r", encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    rec = json.loads(l)
                    if rec.get("question_id") in row_ids:
                        done[rec["question_id"]] = rec
        print(f"[resume] Loaded {len(done)}/{len(rows)} completed questions from {args.out}", flush=True)

    correct = sum(1 for r in done.values() if r.get("correct"))
    reached = sum(1 for r in done.values() if r.get("reached"))
    total_toks = sum(r.get("completion_tokens", 0) for r in done.values())
    total_s = sum(r.get("elapsed_s", 0.0) for r in done.values())
    cat_ok: dict[str, int] = defaultdict(int)
    cat_tot: dict[str, int] = defaultdict(int)
    for r in done.values():
        cat_tot[r["category"]] += 1
        if r.get("correct"):
            cat_ok[r["category"]] += 1

    completed = len(done)
    mode = "a" if args.resume else "w"
    with open(args.out, mode, encoding="utf-8") as out_f:
        for idx, row in enumerate(rows, 1):
            if row["question_id"] in done:
                continue
            resp = query_model(
                args.url, args.model, row,
                args.temperature, args.top_p, args.min_p, args.top_k,
                args.max_tokens, args.effort, seed=args.seed,
            )
            pred = extract_answer(resp["content"], len(row["options"]), resp["finish_reason"])
            gold = row["answer"].strip().upper()
            ok = (pred == gold)
            is_reached = pred is not None
            rec = {
                "question_id": row["question_id"],
                "category": row["category"],
                "gold": gold,
                "pred": pred,
                "correct": ok,
                "reached": is_reached,
                "finish_reason": resp["finish_reason"],
                "completion_tokens": resp["completion_tokens"],
                "elapsed_s": round(resp["elapsed_s"], 3),
                "content": resp["content"],
            }
            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()

            completed += 1
            cat_tot[row["category"]] += 1
            if ok:
                correct += 1
                cat_ok[row["category"]] += 1
            if is_reached:
                reached += 1
            total_toks += resp["completion_tokens"]
            total_s += resp["elapsed_s"]

            tps = resp["completion_tokens"] / max(resp["elapsed_s"], 1e-6)
            eta_m = ((len(rows) - idx) * (total_s / max(completed, 1))) / 60.0
            status = "PASS" if ok else (f"CLIP({resp['completion_tokens']})" if not is_reached else f"WRONG({pred}!={gold})")
            if not ok or idx % 10 == 0 or idx == len(rows):
                prec = (100.0 * correct / reached) if reached else 0.0
                print(
                    f"  [{idx:2d}/{len(rows)}] {row['category']:16s} {status:12s} | "
                    f"raw={correct}/{idx} ({100.0*correct/idx:5.1f}%) prec={correct}/{reached} ({prec:5.1f}%) | "
                    f"tok={resp['completion_tokens']:4d} ({tps:4.1f} tok/s) | ETA {eta_m:4.1f}m",
                    flush=True,
                )

    prec = (100.0 * correct / reached) if reached else 0.0
    print("=" * 78, flush=True)
    print(
        f"FINAL MMLU-Pro 68: raw={correct}/{len(rows)} ({100.0*correct/len(rows):.2f}%) | "
        f"reached={reached}/{len(rows)} | precision={correct}/{reached} ({prec:.1f}%) | "
        f"avg_tok={total_toks/len(rows):.0f} | avg_speed={total_toks/max(total_s,1e-6):.1f} tok/s | wall={total_s/60.0:.1f}m",
        flush=True,
    )
    print("Per-category:", {c: f"{cat_ok[c]}/{cat_tot[c]}" for c in sorted(cat_tot)}, flush=True)
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
