#!/usr/bin/env python3
"""HumanEval 164 pass@1 evaluator against an OpenAI-compatible squid-qwen4 server."""

import argparse
import gzip
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
UNCLOSED_FENCE_RE = re.compile(r"^\s*```(?:python|py)?\s*\n(.*)$", re.DOTALL | re.IGNORECASE)


def load_problems(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_preamble(prompt: str, entry_point: str) -> str:
    """Keep imports/helpers above `def <entry_point>` so missing imports never fail execution."""
    lines = prompt.splitlines()
    out = []
    pat = re.compile(rf"^\s*def\s+{re.escape(entry_point)}\b")
    for ln in lines:
        if pat.match(ln):
            break
        out.append(ln)
    return "\n".join(out).strip()


def extract_code(content: str, problem: dict) -> str:
    entry = problem["entry_point"]
    prompt = problem["prompt"]
    blocks = FENCE_RE.findall(content or "")
    code = ""
    if blocks:
        # Prefer the last fenced block defining entry_point, else the last fenced block.
        def_blocks = [b for b in blocks if re.search(rf"\bdef\s+{re.escape(entry)}\b", b)]
        code = (def_blocks[-1] if def_blocks else blocks[-1]).strip("\n")
    else:
        m_unclosed = UNCLOSED_FENCE_RE.search(content or "")
        if m_unclosed:
            code = m_unclosed.group(1).rstrip("`").strip("\n")
        else:
            code = (content or "").strip()

    if re.search(rf"^\s*def\s+{re.escape(entry)}\b", code, re.MULTILINE):
        preamble = extract_preamble(prompt, entry)
        if preamble:
            return preamble + "\n\n" + code + "\n"
        return code + "\n"

    # Model returned only the body of the function
    lines = code.splitlines()
    if lines and not lines[0].startswith((" ", "\t")):
        code = "\n".join(("    " + ln if ln.strip() else "") for ln in lines)
    return prompt + code + "\n"


_SANDBOX_RUNNER = (
    "import resource, sys\n"
    "def _cap(lim, v):\n"
    "    try: resource.setrlimit(lim, (v, v))\n"
    "    except Exception: pass\n"
    "_cap(resource.RLIMIT_AS, 1024 * 1024 * 1024)\n"
    "_cap(resource.RLIMIT_CPU, int(sys.argv[1]))\n"
    "_cap(resource.RLIMIT_FSIZE, 16 * 1024 * 1024)\n"
    "_cap(resource.RLIMIT_NPROC, 32)\n"
    "code = sys.stdin.read()\n"
    "exec(compile(code, '<humaneval>', 'exec'), {'__name__': '__main__'})\n"
)


def check_solution(
    code: str,
    problem: dict,
    timeout_s: float = 10.0,
    unsafe_no_sandbox: bool = False,
) -> tuple[bool, str]:
    script = f"{code}\n\n{problem['test']}\n\ncheck({problem['entry_point']})\n"
    cpu_lim = str(max(2, int(timeout_s) + 2))
    bwrap = shutil.which("bwrap")
    if not bwrap:
        if not unsafe_no_sandbox:
            return False, "bwrap sandbox not found (install bubblewrap or pass --unsafe-no-sandbox)"
        cmd = [sys.executable, "-c", _SANDBOX_RUNNER, cpu_lim]
    else:
        cmd = [
            bwrap,
            "--unshare-all",
            "--die-with-parent",
            "--ro-bind", "/usr", "/usr",
            "--ro-bind-try", "/lib", "/lib",
            "--ro-bind-try", "/lib64", "/lib64",
            "--ro-bind-try", "/bin", "/bin",
            "--ro-bind-try", "/etc/alternatives", "/etc/alternatives",
            "--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
            "--tmpfs", "/tmp",
            "--proc", "/proc",
            "--dev", "/dev",
            "--chdir", "/tmp",
            "--",
            sys.executable,
            "-c",
            _SANDBOX_RUNNER,
            cpu_lim,
        ]
    try:
        proc = subprocess.run(
            cmd,
            input=script,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode == 0:
            return True, "ok"
        err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip().splitlines()
        return False, err[-1] if err else f"exit {proc.returncode}"
    except subprocess.TimeoutExpired:
        return False, f"timeout>{timeout_s}s"
    except Exception as e:
        return False, str(e)


def query_model(
    url: str,
    model: str,
    problem: dict,
    temperature: float,
    top_p: float,
    min_p: float,
    top_k: int,
    max_tokens: int,
    effort: str,
) -> dict:
    user_msg = (
        "Complete the following Python function. Return only the complete Python code "
        "(including any needed imports and the function definition) inside a single "
        "```python ... ``` code block.\n\n"
        f"```python\n{problem['prompt']}```"
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": user_msg}],
        "temperature": temperature,
        "top_p": top_p,
        "min_p": min_p,
        "top_k": top_k,
        "max_tokens": max_tokens,
        "reasoning_effort": effort,
    }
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
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "elapsed_s": dt,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path(__file__).parent / "HumanEval.jsonl.gz")
    ap.add_argument("--url", default="http://127.0.0.1:18080/v1/chat/completions")
    ap.add_argument("--model", default="qwen4-35b-a3b-obliterated")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results_obliterated_t0.jsonl")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--unsafe-no-sandbox", action="store_true", help="Allow running untrusted LLM code without bwrap if bwrap is unavailable")
    args = ap.parse_args()

    if not args.unsafe_no_sandbox and not shutil.which("bwrap"):
        print("ERROR: bubblewrap (bwrap) not found in PATH; install bwrap or pass --unsafe-no-sandbox", file=sys.stderr)
        sys.exit(2)

    problems = load_problems(args.data)
    if args.limit > 0:
        problems = problems[:args.limit]

    if args.self_test:
        passed = 0
        for p in problems:
            ok, err = check_solution(p["prompt"] + p["canonical_solution"], p, unsafe_no_sandbox=args.unsafe_no_sandbox)
            if ok:
                passed += 1
            else:
                print(f"FAIL {p['task_id']}: {err}", flush=True)
        print(f"[self-test] Canonical solutions: {passed}/{len(problems)}", flush=True)
        sys.exit(0 if passed == len(problems) else 1)

    prob_ids = {p["task_id"] for p in problems}
    done: dict[str, dict] = {}
    if args.out.exists():
        with open(args.out, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("task_id") in prob_ids:
                        done[rec["task_id"]] = rec
        print(f"[resume] Loaded {len(done)}/{len(problems)} completed tasks from {args.out}", flush=True)

    t_start = time.monotonic()
    passed = sum(1 for r in done.values() if r["passed"])
    completed = len(done)
    total_toks = sum(r["completion_tokens"] for r in done.values())
    total_gen_s = sum(r["elapsed_s"] for r in done.values())

    with open(args.out, "a", encoding="utf-8") as out_f:
        for p in problems:
            tid = p["task_id"]
            if tid in done:
                continue
            resp = query_model(
                args.url, args.model, p,
                args.temperature, args.top_p, args.min_p, args.top_k,
                args.max_tokens, args.effort,
            )
            code = extract_code(resp["content"], p)
            ok, err = check_solution(code, p, unsafe_no_sandbox=args.unsafe_no_sandbox)
            rec = {
                "task_id": tid,
                "entry_point": p["entry_point"],
                "passed": ok,
                "error": err,
                "finish_reason": resp["finish_reason"],
                "prompt_tokens": resp["prompt_tokens"],
                "completion_tokens": resp["completion_tokens"],
                "elapsed_s": round(resp["elapsed_s"], 3),
                "code": code,
                "content": resp["content"],
            }
            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()

            completed += 1
            if ok:
                passed += 1
            total_toks += resp["completion_tokens"]
            total_gen_s += resp["elapsed_s"]

            tps = resp["completion_tokens"] / max(resp["elapsed_s"], 1e-6)
            rem = len(problems) - completed
            avg_s = total_gen_s / completed
            eta_m = (rem * avg_s) / 60.0
            status = "PASS" if ok else f"FAIL ({err[:60]})"
            if not ok or completed % 10 == 0 or completed <= 5 or completed == len(problems):
                print(
                    f"[{completed:3d}/{len(problems)}] {tid:13s} {status:20s} | "
                    f"score={passed}/{completed} ({100.0*passed/completed:5.1f}%) | "
                    f"tok={resp['completion_tokens']:4d} ({tps:4.1f} tok/s) | ETA {eta_m:4.1f}m",
                    flush=True,
                )

    dt_all = time.monotonic() - t_start
    avg_tps = total_toks / max(total_gen_s, 1e-6)
    avg_tok = total_toks / max(completed, 1)
    print("=" * 78, flush=True)
    print(
        f"FINAL HumanEval pass@1: {passed}/{len(problems)} ({100.0*passed/len(problems):.2f}%) | "
        f"avg_tok={avg_tok:.0f} | avg_speed={avg_tps:.1f} tok/s | wall={dt_all/60.0:.1f}m",
        flush=True,
    )
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
