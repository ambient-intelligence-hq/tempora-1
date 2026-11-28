"""API model with the episode as native video, through an OpenAI-compatible gateway.

The video goes as one base64 `file` content part (data:video/mp4). Videos larger than 1280 px on the long side are
re-encoded to 1280 px (H.264 crf 23); all are re-encoded without audio. The model's own video sampling applies.
(With OpenRouter, a `video_url` data part made Gemini misread the video length and stretch late timestamps; the
`file` part gives correct times.)

PARAMS: reasoning (gateway reasoning effort: none | minimal | low | ...; omit for the model's default),
        temperature (default 0.1), workers (default 6).
"""
import base64
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

from ...apiclient import client as api_client
from ..prompts import prompt
from . import append, base_row, done_ids, usage_of


def prep_video(src, cache_dir):
    dst = os.path.join(cache_dir, os.path.basename(src).rsplit(".", 1)[0] + "_api.mp4")
    if not (os.path.exists(dst) and os.path.getsize(dst) > 0):
        tmp = f"{dst}.{os.getpid()}.tmp.mp4"
        vf = "scale='if(gt(iw,ih),min(1280,iw),-2)':'if(gt(iw,ih),-2,min(1280,ih))'"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-an", "-vf", vf, "-c:v", "libx264",
                        "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", tmp], check=True)
        os.replace(tmp, dst)
    return dst


def run(cfg, episodes, run_dir, cache_dir, workers=None):
    p = dict(cfg.params)
    reasoning, temperature = p.get("reasoning", ""), p.get("temperature", 0.1)
    client = api_client()
    vdir = os.path.join(cache_dir, "api_video")
    os.makedirs(vdir, exist_ok=True)
    todo = [e for e in episodes if e["id"] not in done_ids(run_dir)]
    print(f"{cfg.name}: {len(todo)} of {len(episodes)} episodes to run", flush=True)

    def one(ep):
        text = prompt(cfg.prompt, ep["task"])
        url = "data:video/mp4;base64," + base64.b64encode(open(prep_video(ep["video"], vdir), "rb").read()).decode()
        content = [{"type": "text", "text": text},
                   {"type": "file", "file": {"filename": "episode.mp4", "file_data": url}}]
        kw = {"extra_body": {"reasoning": {"effort": reasoning}}} if reasoning else {}
        out, usage, secs, err = "", None, None, ""
        for k in range(4):
            try:
                t0 = time.time()
                r = client.chat.completions.create(model=cfg.model, messages=[{"role": "user", "content": content}],
                                                   temperature=temperature, response_format={"type": "json_object"},
                                                   **kw)
                usage = usage_of(r.usage.model_dump() if getattr(r, "usage", None) else None)
                out, secs = r.choices[0].message.content or "", round(time.time() - t0, 1)
                if out.strip():
                    break
                err = f"empty response (finish_reason={r.choices[0].finish_reason})"
            except Exception as e:  # noqa: BLE001
                err = repr(e)[:300]
                time.sleep(5 * (k + 1))
        failed = not out.strip()
        if failed:
            out = json.dumps({"chunks": [], "error": err})
        append(run_dir, base_row(ep, cfg, text) | {"output": out, "usage": usage, "seconds": secs,
                                                   "reasoning_effort": reasoning or "default"})
        print(f"  {ep['id']}" + (f"  failed: {err}" if failed else ""), flush=True)

    with ThreadPoolExecutor(workers or p.get("workers", 6)) as ex:
        list(ex.map(one, todo))
