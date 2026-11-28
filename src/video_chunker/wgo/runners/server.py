"""Tempora-1 behind a running OpenAI-compatible server (vLLM or SGLang), through video_chunker.client.

PARAMS: base_url (default http://localhost:8000/v1), server (vllm | sglang), thinking (true), workers (16 concurrent
        requests), video_via (base64 | file: send file:// URLs; vLLM needs --allowed-local-media-path covering the
        data folder), decoder (torchcodec; vLLM video backend, null for its default),
        processor_device (vLLM: where the HF processor resizes frames; cuda matches offline pixels).
The prompt-token count of each answer is recorded, so a server run can be compared episode by episode with an offline
run: identical inputs give identical counts.
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor

from ...client import ChunkerClient
from ..prompts import prompt
from . import append, base_row, done_ids


def run(cfg, episodes, run_dir, cache_dir, workers=None):
    p = dict(cfg.params)
    client = ChunkerClient(p.get("base_url", "http://localhost:8000/v1"), model=None, server=p.get("server", "vllm"),
                           thinking=p.get("thinking", True), max_tokens=p.get("max_tokens"),
                           decoder=p.get("decoder", "torchcodec"),
                           processor_device=p.get("processor_device"))
    todo = [e for e in episodes if e["id"] not in done_ids(run_dir)]
    print(f"{cfg.name}: {len(todo)} of {len(episodes)} episodes to run ({client.server} at {client.client.base_url})",
          flush=True)

    def one(ep):
        text = prompt(cfg.prompt, ep["task"])
        url = "file://" + os.path.abspath(ep["video"]) if p.get("video_via") == "file" else None
        t0, err = time.time(), ""
        try:
            res = client.chunk(ep["video"], prompt=text, video_url=url)
            out, reasoning, usage = res.text, res.reasoning, res.usage or {}
        except Exception as e:  # noqa: BLE001
            out, reasoning, usage, err = "", None, {}, repr(e)[:300]
        append(run_dir, base_row(ep, cfg, text) | {
            "model": client.model, "output": out, "reasoning": reasoning, "seconds": round(time.time() - t0, 1),
            "usage": {"input_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens")},
            **({"error": err} if err else {})})
        print(f"  {ep['id']}{'  ' + err if err else ''}", flush=True)

    with ThreadPoolExecutor(workers or p.get("workers", 16)) as ex:
        list(ex.map(one, todo))
