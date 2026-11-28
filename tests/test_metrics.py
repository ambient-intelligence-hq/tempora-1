import pytest

from video_chunker.wgo.metrics import f1, iou, match, normalize, seconds, snap
from video_chunker.wgo.scoring import episode_counts, pool


def seg(s, e, l=""):
    return {"start": s, "end": e, "label": l}


def test_iou():
    assert iou(seg(0, 10), seg(0, 10)) == 1
    assert iou(seg(0, 10), seg(5, 15)) == pytest.approx(5 / 15)
    assert iou(seg(0, 1), seg(2, 3)) == 0


def test_clock_times_and_wgo_keys():
    assert seconds("01:15") == 75 and seconds("0:01:15.5") == 75.5 and seconds(3) == 3.0
    assert normalize([{"start_sec": "00:02", "end_sec": "00:04", "subtask": "x"}]) == [seg(2, 4, "x")]


def test_snap_moves_only_the_outer_boundaries():
    s = snap([seg(0.4, 3), seg(3, 9.7)], [seg(0, 3), seg(3, 10)])
    assert (s[0]["start"], s[0]["end"], s[1]["end"]) == (0, 3, 10)


def test_match_is_one_to_one_at_075():
    gold = [seg(0, 4), seg(4, 8)]
    assert len(match([seg(0, 4), seg(0, 4)], gold)) == 1             # a duplicate cannot match twice
    assert match([seg(0, 3.1)], gold) == [(0, 0, pytest.approx(3.1 / 4))]
    assert match([seg(0, 2.9)], gold) == []                          # IoU 0.725 < 0.75


def test_f1():
    assert f1(0, 0, 5) == (0.0, 0.0, 0.0)
    assert f1(3, 4, 6)[0] == pytest.approx(2 * 0.75 * 0.5 / 1.25)


def test_episode_counts_and_pool():
    ep = {"id": "e", "source": "droid", "segments": [seg(0, 4, "pick cup"), seg(4, 8, "place cup")]}
    pred = {"output": '{"chunks":[{"start":0.5,"end":4.2,"label":"pick up the cup"},'
                      '{"start":4.2,"end":7.5,"label":"put the cup down"},{"start":7.5,"end":7.9,"label":"x"}]}'}
    c = episode_counts(pred, ep)
    assert (c["tp"], c["n_pred"], c["n_gold"], c["valid"]) == (2, 3, 2, True)
    assert c["judged_pairs"] == [["pick up the cup", "pick cup"], ["put the cup down", "place cup"]]
    c["judge_tp"] = 1
    s = pool([c])
    assert s["all"]["seg_f1"] == pytest.approx(0.8) and s["all"]["e2e_f1"] == pytest.approx(0.4)
    assert s["droid"]["label_acc"] == 0.5
