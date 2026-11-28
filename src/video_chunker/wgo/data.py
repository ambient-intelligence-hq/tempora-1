"""WGO-Bench (macrodata/WGO-Bench on Hugging Face, CC BY-NC-SA 4.0): 100 episodes from three sources.

`prepare` extracts the MP4s embedded in the dataset parquet and writes <root>/episodes.jsonl, one line per episode:
    {"id", "source": droid|galaxea|homer, "video": path, "task": episode instruction, "duration": s,
     "segments": [{"start", "end", "label"}]}
"""
import json
import os
import re
from collections import Counter

SOURCES = ("droid", "galaxea", "homer")
DATASET = "macrodata/WGO-Bench"


def source_of(row_id: str, meta: dict) -> str:
    s = json.dumps(meta).lower() + " " + row_id.lower()
    return next((k for k in SOURCES if k in s), "other")


def duration_of(path: str) -> float | None:
    import av
    with av.open(path) as c:
        st = c.streams.video[0]
        if st.duration and st.time_base:
            return float(st.duration * st.time_base)
        return float(c.duration / 1e6) if c.duration else None


def prepare(root: str) -> str:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    os.makedirs(f"{root}/videos", exist_ok=True)
    f = pq.ParquetFile(hf_hub_download(DATASET, "data/annotations.parquet", repo_type="dataset"))
    episodes = []
    for rg in range(f.num_row_groups):
        for r in f.read_row_group(rg, columns=["id", "video", "instruction", "segments", "metadata"]).to_pylist():
            meta = json.loads(r["metadata"]) if isinstance(r["metadata"], str) else (r["metadata"] or {})
            vp = os.path.join(root, "videos", re.sub(r"[^A-Za-z0-9_.-]+", "_", r["id"])[:120] + ".mp4")
            if not os.path.exists(vp):
                open(vp, "wb").write(r["video"])
            segs = sorted(r["segments"], key=lambda s: s["start_sec"])
            episodes.append({"id": r["id"], "source": source_of(r["id"], meta), "video": vp, "task": r["instruction"],
                             "duration": duration_of(vp) or segs[-1]["end_sec"],
                             "segments": [{"start": float(s["start_sec"]), "end": float(s["end_sec"]),
                                           "label": s["subtask"]} for s in segs]})
    out = os.path.join(root, "episodes.jsonl")
    with open(out, "w") as fo:
        for e in episodes:
            fo.write(json.dumps(e) + "\n")
    print(f"{len(episodes)} episodes {dict(Counter(e['source'] for e in episodes))}, "
          f"{sum(len(e['segments']) for e in episodes)} segments, "
          f"{sum(e['duration'] for e in episodes) / 3600:.3f} h of video -> {out}")
    return out


def load_episodes(root: str) -> list[dict]:
    path = os.path.join(root, "episodes.jsonl")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found; run `wgo prepare --data {root}` first")
    return [json.loads(l) for l in open(path)]
