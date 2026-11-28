"""Label judge for end-to-end F1: google/gemini-3.5-flash, the judge model named in the WGO-Bench write-up, with a
rubric reconstructed from its description. Called once per episode with all of that episode's matched pairs.

Environment: JUDGE_BASE_URL / JUDGE_API_KEY (default: API_BASE_URL / API_KEY), JUDGE_MODEL.
The judge is an LLM: re-judging the same predictions moves end-to-end F1 by about 0.01 to 0.03.
"""
import json
import os

from ..apiclient import client as api_client

JUDGE_MODEL = "google/gemini-3.5-flash"
JUDGE_PROMPT = """You judge whether a PREDICTED subtask label for a robot / egocentric manipulation video segment describes
the same completed event as the GOLD human label for that segment. Timing is already matched; ignore it.

ACCEPT when the predicted label describes the same action on the same object with the same source/destination,
even if worded differently (paraphrases, synonyms, more or less detail that does not contradict the gold).
REJECT when any of these differ: the action/verb (e.g. pick vs place, open vs close, pour vs stir), the object,
the source or destination location, or the direction of the change (in vs out, on vs off, up vs down).
A vaguer label that omits the object or destination the gold specifies is REJECTED.

Pairs:
{pairs}

Answer with JSON only: {{"decisions":[{{"i":0,"match":true}}, ...]}} with one entry per pair."""


def judge_client():
    return api_client(prefix="JUDGE", timeout=300, max_retries=8)


def judge(client, pairs, model=None) -> list[bool]:
    """pairs: [(predicted_label, gold_label)] -> one accept/reject decision per pair."""
    if not pairs:
        return []
    model = model or os.environ.get("JUDGE_MODEL", JUDGE_MODEL)
    txt = "\n".join(f'[{k}] PREDICTED: "{p}" | GOLD: "{g}"' for k, (p, g) in enumerate(pairs))
    msgs = [{"role": "user", "content": JUDGE_PROMPT.format(pairs=txt)}]
    for _ in range(3):
        # capped output: an uncapped call reserves the model's whole output window with some gateways
        r = client.chat.completions.create(model=model, messages=msgs, temperature=0.0,
                                           response_format={"type": "json_object"}, max_tokens=16384)
        try:
            d = {x["i"]: bool(x["match"]) for x in json.loads(r.choices[0].message.content)["decisions"]}
            if len(d) == len(pairs):
                return [d[k] for k in range(len(pairs))]
        except Exception:  # noqa: BLE001
            pass
    raise ValueError("judge failed")
