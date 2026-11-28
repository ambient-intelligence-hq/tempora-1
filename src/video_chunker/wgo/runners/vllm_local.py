"""Tempora-1 (or any Qwen3.8-VL-format model) on a local GPU with vLLM.

PARAMS: thinking (bool, default true), max_tokens, max_model_len, gpu_memory_utilization, tensor_parallel_size,
        batch_size (prompts per decode+generate batch, default 96).
Decoding is greedy. Repeated runs still differ slightly because vLLM batching is not bit-exact; we report the mean of 3.
"""
import os

from ..prompts import prompt
from . import append, base_row, done_ids


def run(cfg, episodes, run_dir, cache_dir, workers=None):
    from ...model import Request, VideoChunker
    p = dict(cfg.params)
    todo = [e for e in episodes if e["id"] not in done_ids(run_dir)]
    print(f"{cfg.name}: {len(todo)} of {len(episodes)} episodes to run", flush=True)
    if not todo:
        return
    vc = VideoChunker(cfg.model, thinking=p.get("thinking", True), max_tokens=p.get("max_tokens"),
                      max_model_len=p.get("max_model_len"),
                      gpu_memory_utilization=p.get("gpu_memory_utilization", 0.90),
                      tensor_parallel_size=p.get("tensor_parallel_size", 1))
    eps = {e["id"]: e for e in todo}
    reqs = [Request(e["video"], prompt(cfg.prompt, e["task"]), key=e["id"]) for e in todo]
    for res in vc.generate(reqs, batch_size=p.get("batch_size", 96)):
        row = base_row(eps[res.key], cfg, res.prompt) | {
            "model": os.path.basename(cfg.model.rstrip("/")), "output": res.text,
            "usage": {"input_tokens": res.input_tokens, "output_tokens": res.output_tokens},
            "finish_reason": res.finish_reason}
        if vc.thinking:
            row["reasoning"] = res.reasoning
        append(run_dir, row)
