"""TwelveLabs Pegasus through its "Segment videos" API (async analyze, time_based_metadata). Needs TWELVELABS_API_KEY.

Pegasus takes no free-text prompt in this mode, so the segment definition's `description` carries the same
instruction text the other systems get, minus the metadata_fields and Return JSON lines (the schema replaces them).
One `label` string field per segment; temperature 0; unlimited tokens; no minimum segment length.

Videos are uploaded once as assets (ids cached in <cache>/pegasus/assets.json). Pegasus needs at least 360 x 360,
so smaller videos (WGO's DROID clips are 320 x 180) are upscaled to a 360 px short side (lanczos, H.264 crf 18).

PARAMS: temperature (0), workers (6).
"""
import json
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from ..prompts import prompt
from . import append, base_row, done_ids

API = "https://api.twelvelabs.io/v1.3"
_LOCK = threading.Lock()


def _call(method, path, **kw):
    import requests
    headers = {"x-api-key": os.environ["TWELVELABS_API_KEY"]}
    for k in range(8):
        r = requests.request(method, API + path, headers=headers, timeout=600, **kw)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(float(r.headers.get("Retry-After", 5 * (k + 1))))
            continue
        if r.status_code >= 400:
            raise RuntimeError(f"{method} {path} -> {r.status_code}: {r.text[:400]}")
        return r.json()
    raise RuntimeError(f"{method} {path}: retries exhausted ({r.status_code})")


def prep_video(src, cache_dir):
    dst = os.path.join(cache_dir, os.path.basename(src).rsplit(".", 1)[0] + "_tl.mp4")
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return dst
    wh = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                         "-of", "csv=p=0", src], capture_output=True, text=True).stdout.strip().split(",")
    w, h = int(wh[0]), int(wh[1])
    tmp = f"{dst}.{os.getpid()}.tmp.mp4"
    if min(w, h) < 360:
        vf = "scale=-2:360:flags=lanczos" if w >= h else "scale=360:-2:flags=lanczos"
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-an", "-vf", vf, "-c:v", "libx264",
               "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", tmp]
    else:
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-an", "-c:v", "copy", tmp]
    subprocess.run(cmd, check=True)
    os.replace(tmp, dst)
    return dst


def _asset(path, cache):
    key = os.path.basename(path)
    with _LOCK:
        if key in cache["ids"]:
            return cache["ids"][key]
    with open(path, "rb") as f:
        aid = _call("POST", "/assets", files={"file": (key, f, "video/mp4")},
                    data={"method": "direct", "enable_hls": "false", "enable_thumbnail": "false"})["_id"]
    while (s := _call("GET", f"/assets/{aid}"))["status"] != "ready":
        if s["status"] == "failed":
            raise RuntimeError(f"asset {key} failed: {s.get('error')}")
        time.sleep(3)
    with _LOCK:
        cache["ids"][key] = aid
        json.dump(cache["ids"], open(cache["file"], "w"), indent=1)
    return aid


def instruction_text(kind, task):
    return "\n".join(l for l in prompt(kind, task).splitlines()
                     if not l.startswith(("metadata_fields", "Return JSON")))


def run(cfg, episodes, run_dir, cache_dir, workers=None):
    if not os.environ.get("TWELVELABS_API_KEY"):
        raise SystemExit("set TWELVELABS_API_KEY")
    p = dict(cfg.params)
    vdir = os.path.join(cache_dir, "pegasus")
    os.makedirs(vdir, exist_ok=True)
    cfile = os.path.join(vdir, "assets.json")
    cache = {"file": cfile, "ids": json.load(open(cfile)) if os.path.exists(cfile) else {}}
    todo = [e for e in episodes if e["id"] not in done_ids(run_dir)]
    print(f"{cfg.name}: {len(todo)} of {len(episodes)} episodes to run", flush=True)

    def one(ep):
        desc = instruction_text(cfg.prompt, ep["task"])
        body = {"model_name": cfg.model, "analysis_mode": "time_based_metadata",
                "temperature": p.get("temperature", 0.0), "max_tokens": "unlimited",
                "response_format": {"type": "segment_definitions", "segment_time_format": "seconds",
                                    "segment_definitions": [{"id": "segments", "description": desc, "fields": [
                                        {"name": "label", "type": "string",
                                         "description": "Short label for the event in this segment"}]}]}}
        t0, err, data, usage = time.time(), "", None, None
        try:
            body["video"] = {"type": "asset_id", "asset_id": _asset(prep_video(ep["video"], vdir), cache)}
            tid = _call("POST", "/analyze/tasks", json=body)["task_id"]
            while (s := _call("GET", f"/analyze/tasks/{tid}"))["status"] not in ("ready", "failed", "canceled"):
                time.sleep(4)
            if s["status"] != "ready":
                err = f"task {s['status']}: {s.get('error')}"
            else:
                res = s.get("result") or {}
                data, usage = json.loads(res.get("data") or "{}"), res.get("usage")
        except Exception as e:  # noqa: BLE001
            err = repr(e)[:400]
        chunks = [{"start": float(x["start_time"]), "end": float(x["end_time"]),
                   "label": (x.get("metadata") or {}).get("label", "")} for x in (data or {}).get("segments", [])]
        append(run_dir, base_row(ep, cfg, desc) | {
            "output": json.dumps({"chunks": chunks} | ({"error": err} if err else {})),
            "usage": {"input_tokens": (usage or {}).get("input_tokens"),
                      "output_tokens": (usage or {}).get("output_tokens")} if usage else None,
            "seconds": round(time.time() - t0, 1)})
        print(f"  {ep['id']}: {len(chunks)} segments {err[:120]}", flush=True)

    with ThreadPoolExecutor(workers or p.get("workers", 6)) as ex:
        list(ex.map(one, todo))
