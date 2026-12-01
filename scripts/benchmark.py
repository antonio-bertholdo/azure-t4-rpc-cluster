#!/usr/bin/env python3
"""Minimal throughput and latency benchmark for an OpenAI-compatible llama-server endpoint."""
import argparse
import time
import requests


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark llama-server RPC cluster.")
    parser.add_argument("--url", required=True, help="Full chat completions endpoint URL")
    parser.add_argument("--api-key", required=True, help="Bearer API key")
    parser.add_argument("--model", default="qwen3.8-flash-next", help="Model alias")
    parser.add_argument("--max-tokens", type=int, default=180, help="Tokens to generate")
    parser.add_argument(
        "--prompt",
        default="Summarize in three concise sentences how pipeline-parallel RPC distributes transformer layers across nodes.",
    )
    args = parser.parse_args()

    headers = {
        "Authorization": f"Bearer {args.api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": args.prompt}],
        "max_tokens": args.max_tokens,
        "temperature": 0.7,
    }

    t0 = time.perf_counter()
    resp = requests.post(args.url, headers=headers, json=payload, timeout=180)
    wall = time.perf_counter() - t0
    resp.raise_for_status()
    data = resp.json()

    timings = data.get("timings") or {}
    print(f"HTTP {resp.status_code} | Wall time: {wall:.2f}s")
    print(
        f"Prompt eval : {timings.get('prompt_per_second', 0.0):.2f} tok/s "
        f"({timings.get('prompt_n', 0)} tokens)"
    )
    print(
        f"Generation  : {timings.get('predicted_per_second', 0.0):.2f} tok/s "
        f"({timings.get('predicted_n', 0)} tokens)"
    )


if __name__ == "__main__":
    main()
