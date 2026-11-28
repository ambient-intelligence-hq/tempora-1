"""WGO-Bench metrics, implemented from the benchmark write-up (the official scorer is not public).

Segment F1: each predicted interval is a detection. It is a true positive if its temporal IoU with a gold segment is
at least 0.75 (one-to-one, greedy by IoU). Before matching, the first predicted start and the last predicted end are
snapped to the first gold start and last gold end. Unmatched predictions are false positives, unmatched gold segments
false negatives. Counts are pooled over all episodes (micro F1).

End-to-end F1: a true positive must also have its label accepted by the label judge (judge.py) against the gold label
of the segment it matched.
"""

IOU_THRESHOLD = 0.75


def iou(a, b):
    inter = max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))
    union = max(a["end"], b["end"]) - min(a["start"], b["start"])
    return inter / union if union > 0 else 0.0


def seconds(v):
    """A number or a clock string ("75.5", "01:15", "0:01:15.5"); some models answer in mm:ss."""
    if isinstance(v, str) and ":" in v:
        return sum(float(p) * 60 ** i for i, p in enumerate(reversed(v.strip().split(":"))))
    return float(v)


def normalize(chunks):
    """{start, end, label} or {start_sec, end_sec, subtask} -> sorted {start, end, label}; invalid entries dropped."""
    out = []
    for c in chunks or []:
        try:
            s = seconds(c.get("start", c.get("start_sec")))
            e = seconds(c.get("end", c.get("end_sec")))
        except (TypeError, ValueError, AttributeError):
            continue
        if e > s:
            out.append({"start": s, "end": e, "label": c.get("label", c.get("subtask", ""))})
    return sorted(out, key=lambda c: c["start"])


def snap(pred, gold):
    if not pred or not gold:
        return pred
    pred = [dict(p) for p in pred]
    pred[0]["start"] = gold[0]["start"]
    pred[-1]["end"] = gold[-1]["end"]
    return [p for p in pred if p["end"] > p["start"]]


def match(pred, gold, threshold=IOU_THRESHOLD):
    """One-to-one (pred_index, gold_index, iou) matches with iou >= threshold, greedy by iou."""
    cand = sorted(((iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gold)), reverse=True)
    used_p, used_g, out = set(), set(), []
    for v, i, j in cand:
        if v < threshold:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i); used_g.add(j); out.append((i, j, v))
    return out


def f1(tp, n_pred, n_gold):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return (2 * p * r / (p + r)) if p + r else 0.0, p, r
