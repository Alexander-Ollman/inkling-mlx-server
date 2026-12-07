"""Run a warmed, single-request benchmark against the local oMLX server."""
import argparse
import json
import statistics
import time
import urllib.error
import urllib.request
from serve import MODEL



def measure(base, prompt, limit):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": limit,
        "chat_template_kwargs": {"reasoning_effort": "none"},
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = urllib.request.Request(
        base + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    first = end = usage = finish_reason = None
    try:
        response = urllib.request.urlopen(request, timeout=180)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"HTTP {error.code}: {error.read(1000).decode(errors="replace")}") from error
    with response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            payload = line[6:].strip()
            if payload == b"[DONE]":
                break
            event = json.loads(payload)
            now = time.perf_counter()
            if event.get("model") not in (None, MODEL):
                raise RuntimeError("Different model served the benchmark")
            if event.get("error"):
                raise RuntimeError(str(event["error"]))
            if event.get("usage"):
                end, usage = now, event["usage"]
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                answer = delta.get("content")
                thought = delta.get("reasoning_content") or delta.get("reasoning")
                tool_calls = delta.get("tool_calls")
                if answer or thought or tool_calls:
                    first = now if first is None else first
                finish_reason = choice.get("finish_reason") or finish_reason
    if usage is None or end is None or first is None or end <= first:
        raise RuntimeError(f"Incomplete stream: {usage=}, {first=}, {finish_reason=}")
    count = usage["completion_tokens"]
    return {
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": count,
        "first_output_s": round(first - start, 4),
        "duration_s": round(end - start, 4),
        "decode_tps": round((count - 1) / (end - first), 2),
        "end_to_end_tps": round(count / (end - start), 2),
        "finish_reason": finish_reason,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8083)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("Provide at least one measured run.")
    base = f"http://127.0.0.1:{args.port}/v1"
    measure(base, "Count from 1 to 1000.", 48)
    prompt = ("Starting at 201, list 1000 consecutive integers in ascending order, one number per line. "
              "Begin with the first number and add no explanation.")
    rows = [measure(base, prompt, 512) for _ in range(args.runs)]
    print(json.dumps({"model": MODEL, "samples": rows,
                      "median_decode_tps": statistics.median(row["decode_tps"] for row in rows)}, indent=2))


if __name__ == "__main__":
    main()
