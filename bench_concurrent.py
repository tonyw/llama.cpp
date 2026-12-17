#!/usr/bin/env python3
"""Concurrent benchmark for llama-server."""
import json
import sys
import time
import threading
import urllib.request

BASE = "http://127.0.0.1:8082"
PROMPT = "Write a Python function to compute fibonacci numbers using dynamic programming. Only output the code."


def single_request(idx, results, max_tokens=128):
    body = json.dumps({
        "model": "qwen4",
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }).encode()
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read())
        elapsed = time.time() - t0
        t = data.get("timings", {})
        results[idx] = {
            "decode_tps": t.get("predicted_per_second", 0),
            "prefill_tps": t.get("prompt_per_second", 0),
            "tokens": t.get("predicted_n", 0),
            "elapsed_s": elapsed,
        }
    except Exception as e:
        results[idx] = {"error": str(e), "elapsed_s": time.time() - t0}


def run_concurrent(n_parallel, n_waves=2):
    print(f"\n=== Concurrency={n_parallel}, waves={n_waves} ===")
    for wave in range(n_waves):
        results = [None] * n_parallel
        threads = []
        t0 = time.time()
        for i in range(n_parallel):
            th = threading.Thread(target=single_request, args=(i, results))
            th.start()
            threads.append(th)
        for th in threads:
            th.join()
        total_elapsed = time.time() - t0

        total_tokens = 0
        decodes = []
        errors = 0
        for r in results:
            if r and "error" not in r:
                total_tokens += r["tokens"]
                decodes.append(r["decode_tps"])
            else:
                errors += 1

        agg_tps = total_tokens / total_elapsed if total_elapsed > 0 else 0
        avg_decode = sum(decodes) / len(decodes) if decodes else 0
        print(f"  wave {wave+1}: agg={agg_tps:.1f} tok/s, avg_per_stream={avg_decode:.1f} tok/s, "
              f"tokens={total_tokens}, wall={total_elapsed:.1f}s, errors={errors}")
    return agg_tps


def main():
    try:
        with urllib.request.urlopen(f"{BASE}/health", timeout=5) as resp:
            h = json.loads(resp.read())
            if h.get("status") != "ok":
                print(f"Server not ready: {h}")
                sys.exit(1)
    except Exception as e:
        print(f"Server not reachable: {e}")
        sys.exit(1)

    # warm-up
    print("Warming up...")
    single_request(0, [None])

    for n in [1, 2, 4]:
        run_concurrent(n, n_waves=2)
    print("\n=== Done ===")


if __name__ == "__main__":
    main()
