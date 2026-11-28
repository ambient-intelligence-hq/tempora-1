"""wgo: run and score WGO-Bench.

    wgo prepare [--data data/wgo]
    wgo run configs/wgo/tempora-1.yaml [--runs 3] [--limit 5]
    wgo score runs/wgo/tempora-1/run1 [--no-judge]
    wgo report [--results results/wgo] [--write]
"""
import argparse
import os
import random

from .config import load_config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="wgo", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="download WGO-Bench and extract the videos")
    p.add_argument("--data", default="data/wgo")

    p = sub.add_parser("run", help="produce predictions for one benchmark row")
    p.add_argument("config")
    p.add_argument("--data", default="data/wgo")
    p.add_argument("--out", default="runs/wgo", help="writes <out>/<config name>/run<k>/predictions.jsonl")
    p.add_argument("--runs", type=int, help="number of runs (default: the config's)")
    p.add_argument("--limit", type=int, default=0, help="first N episodes only (smoke test)")
    p.add_argument("--sample", type=int, default=0, help="N random episodes (seeded), for a quick look")
    p.add_argument("--workers", type=int)
    p.add_argument("--model", help="override the config's model (e.g. a local path to the weights)")
    p.add_argument("--score", action="store_true", help="score each run when it finishes")

    p = sub.add_parser("score", help="segment F1 and label judge for run directories")
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--data", default="data/wgo")
    p.add_argument("--no-judge", action="store_true", help="segment F1 only (no API calls)")
    p.add_argument("--rejudge", action="store_true", help="call the judge again even where pairs are unchanged")
    p.add_argument("--workers", type=int, default=8)

    p = sub.add_parser("report", help="results table over every row")
    p.add_argument("--configs", default="configs/wgo")
    p.add_argument("--results", default="results/wgo")
    p.add_argument("--write", action="store_true", help="write RESULTS.md and results.json into --results")

    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        from .data import prepare
        prepare(a.data)

    elif a.cmd == "run":
        from .data import load_episodes
        from .runners import get_runner
        from .scoring import print_summary, score_run
        cfg = load_config(a.config)
        if a.model:
            cfg.model = a.model
        episodes = load_episodes(a.data)
        if a.sample:
            episodes = random.Random(0).sample(episodes, a.sample)
        elif a.limit:
            episodes = episodes[: a.limit]
        runner = get_runner(cfg.runner)
        for k in range(1, (a.runs or cfg.runs) + 1):
            run_dir = os.path.join(a.out, cfg.slug, f"run{k}")
            os.makedirs(run_dir, exist_ok=True)
            runner.run(cfg, episodes, run_dir, cache_dir=os.path.join(a.data, "cache"), workers=a.workers)
            if a.score:
                print_summary(score_run(run_dir, episodes), f"{cfg.name}, run {k}")

    elif a.cmd == "score":
        from .data import load_episodes
        from .scoring import print_summary, score_run
        episodes = load_episodes(a.data)
        for d in a.run_dirs:
            print_summary(score_run(d, episodes, judge=not a.no_judge, rejudge=a.rejudge, workers=a.workers), d)

    elif a.cmd == "report":
        from .report import collect, markdown, write
        rows = collect(a.configs, a.results)
        print(markdown(rows))
        if a.write:
            print("wrote", write(rows, a.results))


if __name__ == "__main__":
    main()
