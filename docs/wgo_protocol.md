# WGO-Bench evaluation protocol

This is how every number in [results/wgo/RESULTS.md](../results/wgo/RESULTS.md) is produced. The code paths are named
so you can check each step.

## Benchmark

[WGO-Bench](https://huggingface.co/datasets/macrodata/WGO-Bench) (CC BY-NC-SA 4.0) has 100 episodes, 1.238 hours of
video in all, from three sources:

| Source | Episodes | What it is |
|---|---:|---|
| DROID | 50 | Short single-arm robot clips, usually one pick and one place |
| Galaxea | 25 | Dual-arm robot, longer, several objects |
| HomER | 25 | First-person household video, some over two minutes, often 10 to 30 events |

Each gold segment is one completed manipulation event. `wgo prepare` (`wgo/data.py`) downloads the dataset parquet,
extracts the embedded MP4s and writes `episodes.jsonl` with the gold segments and the episode's task text.

We report every number on all 100 episodes. Ten of them (5 DROID, 2 Galaxea, 3 HomER) served as our development set
while we built the model; the other 90 were held out until the final comparison.

## Inputs and prompts

Each system gets one episode at a time. `wgo/prompts.py` holds the text, and every system that takes a prompt gets
the same text for the same kind:

| Kind | Text |
|---|---|
| **PPT** (headline) | "Separate segments for picking up and for placing each object." + `Task: <episode task>` |
| RT | WGO's annotation rules as a bulleted list + `Task: <episode task>` (used for the Pegasus rules row) |
| refiner | The Refiner subtask-annotation prompt + `Episode instruction: <episode task>` (contact-sheet rows) |

How the video reaches each system:

| Runner | Systems | Video input |
|---|---|---|
| `vllm_local` | Tempora-1, Qwen3.8-27B | 3 fps, at most 540 frames, 112 visual tokens per frame (qwen-vl-utils), greedy decoding |
| `api_video` | Gemini (native video rows) | The MP4 as one base64 `file` part, long side capped at 1280 px, no audio; the provider samples frames |
| `api_sheets` | Refiner pipeline rows | Frames every 0.5 s at 224 px wide with a printed timestamp, 20 per contact sheet (4 x 5) |
| `pegasus` | Pegasus 1.6 | TwelveLabs "Segment videos" API; the instruction goes in the segment description; clips under 360 px upscaled |

The contact-sheet runner reproduces the pipeline in the WGO-Bench write-up (Macrodata Refiner,
`refiner/robotics/subtask_annotation`). It gives a stronger frontier-model baseline than native video for Gemini 4
Carbon, so both are reported.

API settings are in each row's config: temperature 0.1 for Gemini and Glimpse (0 for Pegasus), JSON mode where the
model supports it, and the reasoning effort named in the row. Gemini 4 Neon and Hydrogen cannot switch reasoning off:
their lowest settings still spend a few hundred reasoning tokens per episode.

## Metrics

Implemented from the write-up's description (the official scorer is not public) in `wgo/metrics.py` and
`wgo/scoring.py`:

1. Parse the answer as JSON (a bare list of chunks, a fenced block and `segments` in place of `chunks` are accepted).
   Times may be seconds or clock strings ("01:15"). An unparseable answer counts as zero predictions.
2. Snap the first predicted start and the last predicted end to the first gold start and the last gold end.
3. Match predictions to gold one-to-one, greedily by temporal IoU, keeping pairs with IoU ≥ 0.75.
4. **Seg F1** from true positives, number of predictions and number of gold segments, pooled over all episodes.
5. **E2E F1**: a true positive also needs the label judge to accept the predicted label against its gold label.
   **Label accuracy** is the share of matched pairs the judge accepts.

The label judge (`wgo/judge.py`) is Gemini 3.5 Flash, the judge named in the write-up, with a rubric reconstructed
from its description. It accepts paraphrases and rejects a different action, object, source or destination, or
direction. It sees one episode's matched pairs per call. Judging is not deterministic: asking again for the same
predictions moved end-to-end F1 by 0.01 to 0.03 in our checks. To keep the released numbers reproducible,
`scores.jsonl` stores each episode's judged pairs and accepted count, and re-scoring reuses them while the pairs are
unchanged.

## Runs

Our model is decoded greedily, but vLLM batching is not bit-exact, so repeated runs differ slightly (about 60% of
answers were identical between runs). We report the mean of 3 runs and their range. The API baselines were run once
each.

## Cost per hour of video

Cost per video-hour = the run's cost divided by the hours of video in the run (1.238 h for 100 episodes).

- API models: the cost the gateway billed for each call (`usage.cost`), summed. This includes cached-input discounts
  where the provider applies them; Elorian Glimpse's list-price cost for the same tokens (15.6M input, 2.2M output)
  would be about $12.9 per video-hour against the $6.97 billed. Calls blocked by a content filter returned no usage and
  were not billed.
- Our model and the base model: token counts priced at the OpenRouter list price of `qwen/qwen3.8-27b` ($0.035 per
  million input tokens, $1.50 per million output tokens, reasoning included). Your own GPU costs will differ.
- Pegasus 1.6: TwelveLabs' list price per hour of video.

## Scoring notes

- **Exact gold times.** Gold times are used at full precision for every system.
- **Clock-format times.** Some Gemini answers give times as "mm:ss"; they are parsed, not dropped.
- **Content-filter blocks.** One episode each was blocked for Gemini 4 Carbon and Hydrogen on contact sheets. They
  count as empty answers (zero predictions).
