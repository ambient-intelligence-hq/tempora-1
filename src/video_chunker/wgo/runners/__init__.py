"""Runners turn (config, episodes) into <run_dir>/predictions.jsonl, one row per episode:

    {"id", "source", "duration", "prompt_kind", "prompt", "output", "model",
     "usage": {"input_tokens", "output_tokens", "reasoning_tokens"?, "cost"?}, ...runner-specific fields}

Runs resume: episodes already in predictions.jsonl are skipped.
"""
import json
import os
import threading

_LOCK = threading.Lock()


def read_jsonl(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def done_ids(run_dir):
    return {r["id"] for r in read_jsonl(f"{run_dir}/predictions.jsonl")}


def append(run_dir, row):
    with _LOCK, open(f"{run_dir}/predictions.jsonl", "a") as fo:
        fo.write(json.dumps(row, ensure_ascii=False) + "\n")


def base_row(ep, cfg, prompt_text):
    return {"id": ep["id"], "source": ep["source"], "duration": ep["duration"], "prompt_kind": cfg.prompt,
            "prompt": prompt_text, "model": cfg.model}


def usage_of(u) -> dict | None:
    """OpenAI-style usage -> {input_tokens, output_tokens, reasoning_tokens, cost} (cost when the gateway reports it)."""
    if not u:
        return None
    out = {"input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens")}
    rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
    if rt is not None:
        out["reasoning_tokens"] = rt
    if u.get("cost") is not None:
        out["cost"] = u["cost"]
    return out


def get_runner(name):
    from . import api_sheets, api_video, pegasus, server, vllm_local
    return {"vllm": vllm_local, "server": server, "api_video": api_video, "api_sheets": api_sheets,
            "pegasus": pegasus}[name]
