"""Turn the model's text answer into chunks."""
import json
import re
from dataclasses import dataclass, field

_CORE = {"start", "end", "label", "metadata"}


@dataclass
class Chunk:
    start: float
    end: float
    label: str
    metadata: dict = field(default_factory=dict)

    def to_dict(self):
        return {"start": self.start, "end": self.end, "label": self.label,
                **({"metadata": self.metadata} if self.metadata else {})}


def extract_json_chunks(text: str):
    """The raw list of chunk dicts in an answer, or None if there is no parseable JSON.

    Accepts a bare object, a ```json fenced block, a top-level list of chunks, and the key "segments" in place of
    "chunks" (the format some baselines answer in)."""
    t = text.strip()
    m = re.search(r"```(?:json)?\s*([\[{].*[\]}])\s*```", t, re.S)
    if m:
        t = m.group(1)
    elif t.lstrip().startswith("["):
        t = t[t.find("["): t.rfind("]") + 1]
    else:
        t = t[t.find("{"): t.rfind("}") + 1] if "{" in t else ""
    try:
        d = json.loads(t)
    except Exception:  # noqa: BLE001
        return None
    if isinstance(d, list):
        return d if all(isinstance(c, dict) for c in d) else None
    return d.get("chunks", d.get("segments")) if isinstance(d, dict) else None


def parse_chunks(text: str) -> list[Chunk] | None:
    """Chunks sorted by start time; None when the answer is not valid JSON.

    Requested fields normally sit under "metadata"; a field the model wrote next to "label" is moved there too."""
    raw = extract_json_chunks(text)
    if raw is None:
        return None
    out = []
    for c in raw:
        try:
            s, e = float(c["start"]), float(c["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if e <= s:
            continue
        meta = dict(c.get("metadata") or {})
        meta.update({k: v for k, v in c.items() if k not in _CORE})
        out.append(Chunk(s, e, str(c.get("label", "")), meta))
    return sorted(out, key=lambda c: c.start)
