#!/usr/bin/env python3
"""Quick benchmark for llama-server on Qwen4-35B-A3B."""
import json
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8082"

PROMPTS = {
    "short": "Count from 1 to 50, separated by commas.",
    "code": "Write a Python function to compute fibonacci numbers using dynamic programming. Only output the code.",
    "digits": "Print the digits of pi from position 1 to 200, separated by spaces.",
}


def run_prompt(name: str, prompt: str, max_tokens: int, n_runs: int = 3):
    results = []
    for i in range(n_runs):
        body = json.dumps({
            "model": "qwen4",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
        }).encode()
        req = urllib.request.Request(
            f"{BASE}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
        t = data.get("timings", {})
        decode = t.get("predicted_per_second", 0)
        prefill = t.get("prompt_per_second", 0)
        results.append((decode, prefill))
        print(f"  [{name}] run {i+1}: decode={decode:.1f} tok/s, prefill={prefill:.1f} tok/s")
    decodes = sorted(r[0] for r in results)
    prefills = sorted(r[1] for r in results)
    mid = len(results) // 2
    print(f"  [{name}] MEDIAN: decode={decodes[mid]:.1f} tok/s, prefill={prefills[mid]:.1f} tok/s")
    return decodes[mid], prefills[mid]


def main():
    # health check
    try:
        with urllib.request.urlopen(f"{BASE}/health", timeout=5) as resp:
            h = json.loads(resp.read())
            if h.get("status") != "ok":
                print(f"Server not ready: {h}")
                sys.exit(1)
    except Exception as e:
        print(f"Server not reachable: {e}")
        sys.exit(1)

    print("=== Benchmark: Qwen4-35B-A3B UD-IQ4_XS ===")
    for name, prompt in PROMPTS.items():
        mt = 256 if name == "code" else 128
        run_prompt(name, prompt, mt, n_runs=3)
    print("=== Done ===")


if __name__ == "__main__":
    main()
