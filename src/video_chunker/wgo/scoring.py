"""Score a run directory: predictions.jsonl -> scores.jsonl (per episode) + summary.json (pooled).

scores.jsonl rows: {"id", "source", "valid", "tp", "n_pred", "n_gold", "judge_tp", "judged_pairs"}
judged_pairs are the (predicted, gold) label pairs sent to the judge. When a run is re-scored and an episode's pairs are
unchanged, its earlier judgement is reused, so re-scoring released runs reproduces their end-to-end numbers exactly;
pass rejudge=True to call the judge again.
"""
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from ..parsing import extract_json_chunks
from .metrics import f1, match, normalize, snap
from .runners import read_jsonl


def episode_counts(pred_row: dict, episode: dict) -> dict:
    raw = extract_json_chunks(pred_row["output"])
    gold = normalize(episode["segments"])
    pred = snap(normalize(raw), gold)
    m = match(pred, gold)
    return {"id": episode["id"], "source": episode["source"], "valid": raw is not None, "tp": len(m),
            "n_pred": len(pred), "n_gold": len(gold),
            "judged_pairs": [[pred[i]["label"], gold[j]["label"]] for i, j, _ in m]}


def pool(rows) -> dict:
    """Pooled (micro) metrics for all episodes and per source."""
    agg = defaultdict(lambda: defaultdict(float))
    for r in rows:
        for g in ("all", r["source"]):
            d = agg[g]
            d["n"] += 1; d["valid"] += r["valid"]
            d["tp"] += r["tp"]; d["np"] += r["n_pred"]; d["ng"] += r["n_gold"]
            if r.get("judge_tp") is None:
                d["unjudged"] += 1
            else:
                d["jtp"] += r["judge_tp"]; d["jden"] += r["tp"]
    out = {}
    for g, d in sorted(agg.items(), key=lambda kv: (kv[0] != "all", kv[0])):
        seg, p, r = f1(d["tp"], d["np"], d["ng"])
        s = {"episodes": int(d["n"]), "valid_json": d["valid"] / d["n"], "seg_f1": seg, "seg_precision": p,
             "seg_recall": r, "pred_per_gold": d["np"] / max(1, d["ng"])}
        if d["unjudged"] < d["n"]:
            s |= {"e2e_f1": f1(d["jtp"], d["np"], d["ng"])[0], "label_acc": d["jtp"] / max(1, d["jden"])}
        if d["unjudged"]:
            s["unjudged_episodes"] = int(d["unjudged"])
        out[g] = {k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()}
    return out


def score_run(run_dir: str, episodes: list[dict], judge: bool = True, rejudge: bool = False, workers: int = 8) -> dict:
    preds = {r["id"]: r for r in read_jsonl(f"{run_dir}/predictions.jsonl")}
    eps = [e for e in episodes if e["id"] in preds]
    missing = len(episodes) - len(eps)
    prev = {r["id"]: r for r in read_jsonl(f"{run_dir}/scores.jsonl")} if os.path.exists(f"{run_dir}/scores.jsonl") else {}
    rows = [episode_counts(preds[e["id"]], e) for e in eps]
    for r in rows:
        old = prev.get(r["id"])
        r["judge_tp"] = old["judge_tp"] if old and not rejudge and old.get("judged_pairs") == r["judged_pairs"] else None
    todo = [r for r in rows if r["judge_tp"] is None]
    if judge and todo:
        from .judge import judge as call_judge, judge_client
        client = judge_client()

        def one(r):
            try:
                return sum(call_judge(client, [tuple(p) for p in r["judged_pairs"]]))
            except Exception as e:  # noqa: BLE001
                print(f"judge failed on {r['id']}: {e}", flush=True)
                return None
        with ThreadPoolExecutor(workers) as ex:
            for r, jtp in zip(todo, ex.map(one, todo)):
                r["judge_tp"] = jtp
        print(f"judged {len(todo)} episodes", flush=True)
    with open(f"{run_dir}/scores.jsonl", "w") as fo:
        for r in rows:
            fo.write(json.dumps({k: r[k] for k in ("id", "source", "valid", "tp", "n_pred", "n_gold", "judge_tp",
                                                    "judged_pairs")}) + "\n")
    summary = pool(rows)
    if missing:
        summary["_missing_episodes"] = missing
    json.dump(summary, open(f"{run_dir}/summary.json", "w"), indent=2)
    return summary


def print_summary(summary: dict, title: str = ""):
    if title:
        print(title)
    print(f"  {'group':8s} {'eps':>4s} {'json':>5s} {'segF1':>6s} {'P':>5s} {'R':>5s} {'pred/gold':>9s} "
          f"{'label':>6s} {'e2eF1':>6s}")
    for g, s in summary.items():
        if g.startswith("_"):
            continue
        print(f"  {g:8s} {s['episodes']:4d} {s['valid_json']:5.2f} {s['seg_f1']:6.3f} {s['seg_precision']:5.2f} "
              f"{s['seg_recall']:5.2f} {s['pred_per_gold']:9.2f} {s.get('label_acc', float('nan')):6.2f} "
              f"{s.get('e2e_f1', float('nan')):6.3f}")
