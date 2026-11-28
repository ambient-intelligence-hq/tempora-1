# Tempora-1

**Instruction-conditioned video segmentation for general video and robotics.** Tempora-1 is an open 27B
vision-language model, fine-tuned from Qwen3.8-27B. Give it a video and a plain-language instruction that says what
counts as a segment; it returns the matching events in order as JSON, each with a start time, an end time, a short
label and any metadata fields you ask for. The instruction sets the granularity and the filter: every pick and every
place in a robot episode, the steps of a recipe, the sections of a talk with the speaker's name, or only the stretches
where a trackside banner is in view.

[Blog post](#) · [Model weights](#) · [WGO-Bench results](results/wgo/RESULTS.md) · [Evaluation protocol](docs/wgo_protocol.md)

<!-- TODO(release): link the blog post and the Hugging Face model repo; set MODEL_ID in src/video_chunker/__init__.py -->

```text
Instruction: Separate segments for picking up and for placing each object.
Task: Remove the pen from the mug and put it on the table
metadata_fields: []
Return JSON: {"chunks":[{"start":sec,"end":sec,"label":...}]}
```
```json
{"chunks": [
  {"start": 0.0, "end": 8.0, "label": "Pick up the pen from the cup"},
  {"start": 8.0, "end": 12.6, "label": "Place the pen on the table"}
]}
```
<sub>A real answer on WGO-Bench episode robointer_droid_000006, a 12.6 s robot clip (from
results/wgo/tempora-1/run1).</sub>

Tempora-1 reads video at 3 frames per second (up to 540 frames) and reasons before it answers by default. It is
meant as one tool for temporal segmentation and event labelling:

- **Retrieval**: index complete events with clean timestamps and filterable fields instead of fixed 10 or 30 second
  windows that cut actions in half.
- **Video agents**: a cheap map of the timeline, so later calls look only at the seconds that matter.
- **Robotics data annotation**: subtask segments with pick and place kept apart, as a labeller or as draft cuts for
  human review.

## Results

WGO-Bench has 100 episodes of robot and first-person manipulation video (DROID, Galaxea, HomER), annotated with one
segment per completed event. It is our hardest test: pick and place are separate events, approach and retreat never
get a segment of their own, and many segments are under two seconds. Every model gets the same pick/place instruction
and the episode task. Each row below is the model's best run on all 100 episodes; where we ran a model on both the
video and contact sheets, the better one is shown.

| Model | Input | Seg F1 | E2E F1 | Label acc. | $ / video-hour | Cost vs Tempora-1 |
|---|---|---:|---:|---:|---:|---:|
| ***With reasoning*** (each model's default) | | | | | | |
| **Tempora-1** (mean of 3 runs) | video | **0.510** | 0.325 | 0.64 | **0.09** | **1×** |
| Gemini 4 Carbon | contact sheets | 0.547 | 0.388 | 0.71 | 1.59 | 17× |
| Gemini 4 Hydrogen | contact sheets | 0.413 | 0.293 | 0.71 | 3.03 | 32× |
| Gemini 4 Neon | video | 0.431 | 0.292 | 0.68 | 3.77 | 40× |
| Elorian Glimpse | contact sheets | 0.393 | 0.239 | 0.61 | 6.97 | 74× |
| Gemini 3.8 Flash | contact sheets | 0.369 | 0.221 | 0.60 | 1.42 | 15× |
| Pegasus 1.6 (no reasoning setting) | video | 0.280 | 0.164 | 0.58 | 1.75 | 19× |
| ***Without reasoning*** (off, or the lowest setting allowed) | | | | | | |
| **Tempora-1** (mean of 3 runs) | video | **0.476** | 0.299 | 0.63 | **0.04** | **1×** |
| Gemini 4 Carbon | video | 0.497 | 0.343 | 0.69 | 0.72 | 17× |
| Gemini 4 Neon | video | 0.458 | 0.289 | 0.63 | 1.72 | 41× |
| Gemini 4 Hydrogen | video | 0.376 | 0.194 | 0.52 | 0.79 | 19× |
| Gemini 3.8 Flash | video | 0.238 | 0.118 | 0.49 | 0.24 | 6× |
| Qwen3.8-27B, no fine-tuning | video | 0.259 | 0.043 | 0.17 | 0.04 | 0.9× |

**Seg F1** counts a predicted segment as correct when it overlaps a human segment with temporal IoU ≥ 0.75.
**E2E F1** also requires its label to describe the same event (judged by Gemini 3.5 Flash). *Contact sheets* rows
reproduce the WGO-Bench authors' Refiner setup (timestamped frame grids and their prompt). Costs are what each run was
billed, per hour of video; ours is priced at the public list price of the base Qwen3.8-27B.

Tempora-1 scores above every model we tested except Gemini 4 Carbon, at 15 to 74 times less cost than the API models
with reasoning on. Carbon leads on end-to-end F1 (0.343 on video with reasoning off against our 0.325, whose three
runs span 0.315 to 0.343), mostly from better labels. Fine-tuning nearly doubles the base model's segment F1 and
multiplies its end-to-end F1 by more than seven. HomER, long first-person household video, is the hardest source for
every model; there Tempora-1 has 0.403 segment F1, level with Carbon on contact sheets (0.393). Galaxea is a robot the
model never saw in training. All 17 rows, per-source scores and run ranges: [results/wgo/RESULTS.md](results/wgo/RESULTS.md).
How every number is produced: [docs/wgo_protocol.md](docs/wgo_protocol.md).

## Installation

```bash
git clone <this repo> && cd tempora-1
pip install -e ".[infer]"        # run the model (one GPU with >= 80 GB; we use an H200)
pip install -e ".[wgo]"          # benchmark data, API baselines, scoring (no GPU)
pip install -e ".[client]"       # only talk to a running vLLM / SGLang server
```

## Usage

### Python

```python
from video_chunker import VideoChunker

vc = VideoChunker()                      # released weights, thinking on
res = vc.chunk("talk.mp4",
               instruction="Segment by the talk sections",
               fields=["person_speaking", "slide_title"])
for c in res.chunks:
    print(f"{c.start:7.1f} {c.end:7.1f}  {c.label}  {c.metadata}")
```

For many videos, build `Request`s and call `vc.generate(requests)`: each video is decoded once and the prompts run as
one vLLM batch.

### Command line

```bash
video-chunker kitchen.mp4 --instruction "Segment by finer steps" --field detailed_step_instruction
video-chunker robot.mp4 --instruction "Separate segments for picking up and for placing each object." \
    --task "put the cups in the sink" --no-thinking --out chunks.json
```

### Serving with vLLM or SGLang

```bash
docker run --gpus all --ipc=host -p 8000:8000 -v ~/.cache/huggingface:/root/.cache/huggingface -e HF_TOKEN \
    -e VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES=4000000000 vllm/vllm-openai:v0.33.0 TBD/tempora-1 \
    --served-model-name tempora-1 --max-model-len 65536 --max-num-batched-tokens 32768 \
    --limit-mm-per-prompt '{"image": 0, "video": 1}' --trust-request-mm-kwargs --reasoning-parser qwen3
```
```python
from video_chunker.client import ChunkerClient
res = ChunkerClient("http://localhost:8000/v1").chunk("talk.mp4", instruction="Segment by the talk sections")
```

Use the client, or send what it sends. A server samples frames with its own defaults, which differ from the training
sampling: a 720p clip gets about 5.6 times the visual tokens and the frame timestamps shift. The client adds
per-video settings that make vLLM give the model the same frames, timestamps and prompt tokens as offline inference.
One resize step still differs, and on WGO-Bench the server scores 0.47 to 0.49 seg F1 against 0.51 offline, all of
it on the long HomER clips; for benchmark numbers, use offline inference. SGLang also works (0.48) but cannot be
configured to match. Details, the SGLang command and the measurements: [docs/serving.md](docs/serving.md).

### Writing instructions

- **Instruction**: what counts as one chunk, in your own words ("one segment per slide", "only the parts where the
  dog is on screen", "the steps of the procedure"). A multi-line list of rules also works.
- **Task** (optional): what the person or robot is trying to do. It helps the model name objects and goals.
- **metadata_fields**: names of fields to fill for every chunk. `metadata_fields_description` (optional, one entry per
  field) says what each should hold.
- **Thinking** is on by default and improves boundaries on long first-person video, at about 2.5 times the generation
  time. Turn it off for throughput.
- Videos up to three minutes are seen at the full 3 frames per second; longer videos are sampled more sparsely.
  Cut hour-long footage into windows first.

Use the sampling settings in `VideoConfig` (the defaults). The model was trained with them, and other frame rates or
resolutions shift its timestamps.

## Reproducing WGO-Bench

Every row of the table is a config in [`configs/wgo/`](configs/wgo), and every released run is in
[`results/wgo/`](results/wgo) with its predictions and per-episode scores.

```bash
wgo report                          # rebuild the table from the released runs (no data or API needed)
pytest                              # includes a check that the released runs give the published numbers
```

To run a system yourself:

```bash
wgo prepare                                             # 100 episodes -> data/wgo (videos + human segments)
wgo run configs/wgo/tempora-1.yaml --score              # our model, 3 runs, one H200
wgo run configs/wgo/gemini-4-carbon_video_reasoning-off.yaml --score   # API baselines: set API_KEY
wgo run configs/wgo/pegasus-1.6.yaml --score            # set TWELVELABS_API_KEY
wgo report --results runs/wgo                           # your runs, same table
```

`wgo score <run dir> --no-judge` gives segment F1 without any API call. Re-scoring a released run reuses its stored
label judgements wherever the matched pairs are unchanged, so it reproduces the end-to-end numbers exactly;
`--rejudge` asks the judge again (expect ±0.01 to 0.03 end-to-end F1 from judge noise). `scripts/reproduce_wgo.sh`
runs every row. API keys go in `.env` (see [`.env.example`](.env.example)).

## Repository layout

```text
src/video_chunker/
  model.py           VideoChunker: vLLM inference with the training-time video sampling
  prompt.py          the prompt format
  parsing.py         answer -> chunks
  video.py           frame sampling settings
  client.py          client for a vLLM / SGLang server that matches the training sampling
  cli.py             `video-chunker`
  wgo/
    data.py          download WGO-Bench, extract the videos
    prompts.py       the benchmark instructions (shared by every system) and the Refiner prompt
    metrics.py       IoU matching, boundary snapping, F1
    judge.py         label judge for end-to-end F1
    scoring.py       predictions -> per-episode counts -> pooled metrics
    report.py        results table and cost per video-hour
    runners/         vllm_local · api_video · api_sheets (Refiner replica) · pegasus
    cli.py           `wgo prepare | run | score | report`
configs/wgo/         one YAML per results row
results/wgo/         released predictions and scores for every row
docs/wgo_protocol.md how the benchmark is run and scored
docs/serving.md      vLLM and SGLang setup
scripts/             reproduce_wgo.sh · check_serving_parity.py
tests/
```

## Limitations

- Like every frontier model we tested, it sometimes misnames small objects at low resolution and confuses a robot's
  left and right arm.
- In fine-grained labelling it sometimes merges two close, related events into one.
- It sees frames only. Sound, such as spoken instructions or beeps, is not used.
- Labels are short and generic where the instruction is vague; name the objects or the task when labels matter.
- On WGO-Bench, first-person household video (HomER) is much harder than robot video (seg F1 0.40 against about 0.70).
- The reasoning trace is not trained for correctness; occasionally it argues the model into merging a pick with its
  place. In our WGO-Bench runs, one of 1,140 thinking answers ran out of its 32k-token budget without an answer.
- Timestamps are only as fine as the sampling: 1/3 s at the default rate, coarser for long videos.

## License

<!-- TODO(release): code and weights license. WGO-Bench is CC BY-NC-SA 4.0; the released predictions in results/wgo
are derived from it. -->
To be decided before release.

## Acknowledgements

WGO-Bench and the Refiner annotation pipeline are by Macrodata (WGO-Bench: CC BY-NC-SA 4.0; Refiner: Apache-2.0); the
contact-sheet baseline reproduces Refiner's subtask-annotation prompt and sheet layout. The model is fine-tuned from
Qwen3.8-27B.

## Citation

```bibtex
@misc{tempora1,
  title  = {Tempora-1: instruction-conditioned video segmentation for general video and robotics},
  author = {Ambient},
  year   = {2026},
  note   = {TODO(release): URL}
}
```
