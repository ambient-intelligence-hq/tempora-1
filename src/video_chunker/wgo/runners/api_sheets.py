"""API model on timestamped contact sheets with the Refiner prompt: a replica of the WGO-Bench write-up's pipeline
(Macrodata Refiner, refiner/robotics/subtask_annotation, Apache-2.0).

Frames every 0.5 s, 224 px wide, each with a timestamp badge "{t:06.2f}s" (black box 0..72 x 0..26, white 17 pt text
at (7, 3)), tiled 4 x 5 per sheet (JPEG q95). Prompt: prompts.REFINER_PROMPT + "Episode instruction: <task>".
Answer format {"segments":[{start_sec, end_sec, subtask}]}.

PARAMS: json_mode (default true; false for models without it), temperature (0.1), reasoning, max_tokens,
        sample_sec (0.5), workers (8).
"""
import base64
import io
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

from ...apiclient import client as api_client
from ..prompts import prompt
from . import append, base_row, done_ids, usage_of

WIDTH, PER_SHEET, COLS = 224, 20, 5


def _font():
    from PIL import ImageFont
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/System/Library/Fonts/Helvetica.ttc"]:
        try:
            return ImageFont.truetype(p, 17)
        except OSError:
            pass
    return ImageFont.load_default()


def frames(path, sample_sec=0.5):
    import av
    from PIL import Image
    out, target = [], 0.0
    with av.open(path) as c:
        for fr in c.decode(video=0):
            if fr.time is None:
                continue
            t, img = float(fr.time), None
            while t + 1e-6 >= target:
                if img is None:
                    im = fr.to_image().convert("RGB")
                    img = im.resize((WIDTH, max(1, round(im.height * WIDTH / im.width))), Image.BICUBIC)
                out.append((target, img))
                target += sample_sec
    return out


def contact_sheets(path, sample_sec=0.5) -> list[str]:
    """Base64 JPEG contact sheets for one video."""
    from PIL import Image, ImageDraw
    font = _font()

    def badge(img, t):
        r = img.copy()
        d = ImageDraw.Draw(r)
        d.rectangle((0, 0, 72, 26), fill=(0, 0, 0))
        d.text((7, 3), f"{t:06.2f}s", fill=(255, 255, 255), font=font)
        return r
    fs = [(t, badge(im, t)) for t, im in frames(path, sample_sec)]
    rows, out = math.ceil(PER_SHEET / COLS), []
    for k in range(0, len(fs), PER_SHEET):
        batch = fs[k:k + PER_SHEET]
        w, h = batch[0][1].size
        sheet = Image.new("RGB", (w * COLS, h * rows), (0, 0, 0))
        for i, (_, im) in enumerate(batch):
            sheet.paste(im, ((i % COLS) * w, (i // COLS) * h))
        b = io.BytesIO()
        sheet.save(b, format="JPEG", quality=95, subsampling=2)
        out.append(base64.b64encode(b.getvalue()).decode())
    return out


def run(cfg, episodes, run_dir, cache_dir, workers=None):
    p = dict(cfg.params)
    client = api_client(timeout=600, max_retries=6)
    todo = [e for e in episodes if e["id"] not in done_ids(run_dir)]
    print(f"{cfg.name}: {len(todo)} of {len(episodes)} episodes to run", flush=True)
    kw = {}
    if p.get("json_mode", True):
        kw["response_format"] = {"type": "json_object"}
    if p.get("max_tokens"):
        kw["max_tokens"] = p["max_tokens"]
    if p.get("reasoning"):
        kw["extra_body"] = {"reasoning": {"effort": p["reasoning"]}}

    def one(ep):
        text = prompt(cfg.prompt, ep["task"])
        content = [{"type": "text", "text": text}] + [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{s}"}}
            for s in contact_sheets(ep["video"], p.get("sample_sec", 0.5))]
        out, usage, secs, err = "", None, None, ""
        for _ in range(4):
            try:
                t0 = time.time()
                r = client.chat.completions.create(model=cfg.model, messages=[{"role": "user", "content": content}],
                                                   temperature=p.get("temperature", 0.1), **kw)
                usage = usage_of(r.usage.model_dump() if getattr(r, "usage", None) else None)
                out, secs = r.choices[0].message.content or "", round(time.time() - t0, 1)
                if out.strip():
                    break
                err = f"empty response (finish_reason={r.choices[0].finish_reason})"
            except Exception as e:  # noqa: BLE001
                err = repr(e)[:300]
        if not out.strip():
            out = json.dumps({"segments": [], "error": err})
        append(run_dir, base_row(ep, cfg, text) | {"output": out, "usage": usage, "seconds": secs})
        print(f"  {ep['id']}", flush=True)

    with ThreadPoolExecutor(workers or p.get("workers", 8)) as ex:
        list(ex.map(one, todo))
