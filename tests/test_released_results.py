"""The released runs in results/wgo reproduce the published table, and every run covers all 100 episodes."""
import glob
import json
import os

import pytest

from video_chunker.wgo.config import load_configs
from video_chunker.wgo.report import collect

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PUBLISHED = {   # seg F1, e2e F1 on all 100 episodes (results/wgo/RESULTS.md)
    "tempora-1": (0.510, 0.325),
    "tempora-1_no-thinking": (0.476, 0.299),
    "gemini-4-carbon_sheets": (0.547, 0.388),
    "gemini-4-carbon_video_reasoning-off": (0.497, 0.343),
    "pegasus-1.6": (0.280, 0.164),
}


@pytest.fixture(scope="module")
def rows():
    return {r["slug"]: r for r in collect(f"{ROOT}/configs/wgo", f"{ROOT}/results/wgo")}


def test_every_config_has_released_runs(rows):
    assert set(rows) == {c.slug for c in load_configs(f"{ROOT}/configs/wgo")}
    for slug, r in rows.items():
        assert r["episodes"] == 100, slug


@pytest.mark.parametrize("slug", PUBLISHED)
def test_published_numbers(rows, slug):
    m = rows[slug]["mean"]["all"]
    assert (round(m["seg_f1"], 3), round(m["e2e_f1"], 3)) == PUBLISHED[slug]


def test_predictions_and_scores_line_up():
    for d in glob.glob(f"{ROOT}/results/wgo/*/run*"):
        p = [json.loads(l)["id"] for l in open(f"{d}/predictions.jsonl")]
        s = [json.loads(l)["id"] for l in open(f"{d}/scores.jsonl")]
        assert p == s and len(set(p)) == 100, d
