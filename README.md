# Tempora-1


[![Blog](https://img.shields.io/badge/Blog-Tempora--1-ff5a14)](https://goambient.ai/blog/tempora-1/)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-tempora--1-ffcc4d)](https://huggingface.co/ambient-intelligence-labs/tempora-1)
[![Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Space-Try%20it-ffcc4d)](https://huggingface.co/spaces/infinitylogesh/tempora-1)
[![Discord](https://img.shields.io/badge/Discord-Join-5865F2?logo=discord&logoColor=white)](https://discord.gg/j5w2bpunek)

[WGO-Bench results](results/wgo/RESULTS.md) · [Evaluation protocol](docs/wgo_protocol.md)

**Instruction-conditioned teporal video segmentation model for general video and robotics.** 

Tempora-1 is an open 27B vision-language model, fine-tuned from Qwen3.8-27B. Give it a video and a plain-language instruction that says what
counts as a segment; it returns the matching events in order as JSON, each with a start time, an end time, a short
label and any metadata fields you ask for. The instruction sets the granularity and the filter: every pick and every
place in a robot episode, the steps of a recipe, the sections of a talk with the speaker's name, or only the stretches
where a trackside banner is in view.

<img width="923" height="658" alt="image" src="https://github.com/user-attachments/assets/b32749f6-67f1-4c79-8ff8-97b72331be6e" />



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

if __name__ == "__main__":
    vc = VideoChunker()                      # released weights, thinking on
    res = vc.chunk("talk.mp4",
                   instruction="Segment by the talk sections",
                   fields=["person_speaking", "slide_title"])
    for c in res.chunks:
        print(f"{c.start:7.1f} {c.end:7.1f}  {c.label}  {c.metadata}")
```

Keep the `if __name__ == "__main__":` guard in scripts: vLLM starts its engine in a new process that re-imports the
script, and without the guard startup fails. vLLM's logs go to stderr, so stdout carries only your output.

For many videos, build `Request`s and call `vc.generate(requests)`: each video is decoded once and the prompts run as
one vLLM batch.

### Command line

```bash
video-chunker kitchen.mp4 --instruction "Segment by finer steps" --field detailed_step_instruction
video-chunker robot.mp4 --instruction "Separate segments for picking up and for placing each object." \
    --task "put the cups in the sink" --no-thinking --out chunks.json
```

### Serving with vLLM

Start the server:

```bash
docker run --gpus all --ipc=host -p 8000:8000 \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -e HF_TOKEN \
    -e VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES=8000000000 \
    vllm/vllm-openai:v0.33.0 \
    ambient-intelligence-labs/tempora-1 \
        --served-model-name tempora-1 \
        --max-num-batched-tokens 65536 \
        --limit-mm-per-prompt '{"image": 0, "video": 1}' \
        --trust-request-mm-kwargs \
        --reasoning-parser qwen3
```

Send a video (a 2-minute archival basketball newsreel; the server downloads it):

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "tempora-1",
  "temperature": 0,
  "chat_template_kwargs": {"enable_thinking": true},
  "media_io_kwargs": {"video": {"fps": 3.0008, "backend": "torchcodec"}},
  "mm_processor_kwargs": {"do_sample_frames": false,
    "size": {"shortest_edge": 25296896, "longest_edge": 44269568}},
  "messages": [{"role": "user", "content": [
    {"type": "video_url", "video_url": {"url": "https://goambient.ai/assets/blog/video-chunker/ncaa_1963.mp4"}},
    {"type": "text", "text": "Instruction: Segment only the parts where gameplay is not shown: only the audience or cheerleaders are on screen.\nmetadata_fields: [\"description\"]\nReturn JSON: {\"chunks\":[{\"start\":sec,\"end\":sec,\"label\":...}]}"}
  ]}]
}'
```

The answer is in `choices[0].message.content` as `{"chunks": [{"start", "end", "label", "metadata"}]}`; the reasoning,
with thinking on, is in `reasoning_content`. Put your own instruction in the text: `Instruction:` says what counts as
a segment, `Task:` (optional) what the person or robot is doing, and `metadata_fields` the fields to fill per segment.

#### Video settings: compute them for each video

`fps`, `shortest_edge` and `longest_edge` in the request above are for **this 128.8-second video**. They make the
server show the model its best configuration : 3 frames per second, at most 540 frames, and 64 to 112 visual
tokens (65,536 to 114,688 pixels) per frame. For another video:

- `n` = 3 × duration in seconds, at most 540, rounded down to an even number (If your hardware/setup supports >540, go for it)
- `fps` = (n + 0.5) / duration (the 0.5 makes the server keep exactly `n` frames)
- `shortest_edge` = 65536 × n and `longest_edge` = 114688 × n (pixel limits for the whole clip)

> [!WARNING]
> Don't reuse these values on a longer video, and don't leave out `size`. Too few pixels get spread over too many
> frames: the model can't read on-screen text and guesses names and labels.

This snippet computes them from the video and sends the same request:

```bash
VIDEO=https://goambient.ai/assets/blog/video-chunker/ncaa_1963.mp4
MAX_FRAMES=540   # frame cap; raise it only if your server limits allow (see below)
read FPS SMIN SMAX < <(ffprobe -v error -show_entries format=duration -of csv=p=0 "$VIDEO" | MAX_FRAMES=$MAX_FRAMES python3 -c '
import os, sys; d = float(sys.stdin.read()); n = int(min(max(3 * d, 4), int(os.environ["MAX_FRAMES"]))) // 2 * 2
print(f"{(n + 0.5) / d:.4f}", 65536 * n, 114688 * n)')

curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d @- <<EOF
{
  "model": "tempora-1",
  "temperature": 0,
  "max_tokens": 32768,
  "chat_template_kwargs": {"enable_thinking": true},
  "media_io_kwargs": {"video": {"fps": $FPS, "backend": "torchcodec"}},
  "mm_processor_kwargs": {"do_sample_frames": false,
    "size": {"shortest_edge": $SMIN, "longest_edge": $SMAX}},
  "messages": [{"role": "user", "content": [
    {"type": "video_url", "video_url": {"url": "$VIDEO"}},
    {"type": "text", "text": "Instruction: Segment only the parts where gameplay is not shown: only the audience or cheerleaders are on screen.\nmetadata_fields: [\"description\"]\nReturn JSON: {\"chunks\":[{\"start\":sec,\"end\":sec,\"label\":...}]}"}
  ]}]
}
EOF
```

Values for common lengths:

| Video length | `n` | `fps` | `shortest_edge` | `longest_edge` |
|---|---|---|---|---|
| 30 s | 90 | 3.0167 | 5,898,240 | 10,321,920 |
| 60 s | 180 | 3.0083 | 11,796,480 | 20,643,840 |
| 2 min | 360 | 3.0042 | 23,592,960 | 41,287,680 |
| 3 min or longer | 540 | 540.5 / seconds | 35,389,440 | 61,931,520 |

The Python client does this for you:

```python
from video_chunker.client import ChunkerClient
res = ChunkerClient("http://localhost:8000/v1").chunk("talk.mp4", instruction="Segment by the talk sections")
```

#### Server flags

- `--max-num-batched-tokens 65536` also sets the vision cache; it fits 540-1024 frames. A request that fails with "exceeds
  the pre-allocated encoder cache size" needs a larger value (the default is 12,288).
- `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES`: 540 decoded 1080p frames are about 3.4 GB; the default limit is about 0.7 GB.
- `--trust-request-mm-kwargs` lets each request carry its video settings. It also lets any caller change them, so set
  `--api-key` on a server others can reach.

**More frames for long videos.** The model's default is 540 frames, so videos longer than 3 minutes are
sampled below 3 fps (16 minutes: 0.55 fps) and short events can fall between frames. If your GPU has room, raise
`MAX_FRAMES` and the server limits together. For longer videos, higher frames should give improved results.

| Frame cap | `--max-num-batched-tokens` | `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES` |
|---|---|---|
| 540 (trained) | 32768 | 4000000000 |
| 1080 | 65536 | 8000000000 |
| 2160 | 131072 | 16000000000 |

On WGO-Bench the vLLM server scores 0.47 to 0.49 seg F1 against 0.51 offline; use offline inference for benchmark
numbers.

### Serving with SGLang

```bash
docker run --gpus all --ipc=host -p 30000:30000 \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -e HF_TOKEN \
    lmsysorg/sglang:v0.5.23 \
    python3 -m sglang.launch_server \
        --model-path ambient-intelligence-labs/tempora-1 \
        --host 0.0.0.0 --port 30000 \
        --served-model-name tempora-1 \
        --context-length 65536 \
        --reasoning-parser qwen3 \
        --limit-mm-data-per-request '{"video": 1}' \
        --mem-fraction-static 0.7 \
        --mm-process-config '{
          "video": {
            "fps": 3, "min_frames": 4, "max_frames": 540,
            "min_pixels": 65536, "max_pixels": 114688,
            "size": {"shortest_edge": 4096, "longest_edge": 61931520}
          }
        }'
```

SGLang sets the video settings once for the whole server, so requests are the first curl above sent to port 30000
without `media_io_kwargs` and `mm_processor_kwargs`. In `--mm-process-config`:

- `fps`, `min_frames`, `max_frames`: 3 frames per second, at least 4 and at most 540 frames.
- `min_pixels`, `max_pixels`: 64 to 112 visual tokens per frame.
- `size`: a cap on the whole clip (114688 × 540) with a near-zero floor, so the per-frame limits apply at every
  length. To allow more frames, raise `max_frames`, set `longest_edge` to 114688 × `max_frames`, and raise
  `--context-length`.

SGLang cannot match the training frame sampling exactly (0.48 seg F1 on WGO-Bench). Keep concurrency at 2 for long
HD video.

Details and measurements: [docs/serving.md](docs/serving.md).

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


## Acknowledgements

WGO-Bench and the Refiner annotation pipeline are by Macrodata (WGO-Bench: CC BY-NC-SA 4.0; Refiner: Apache-2.0); the
contact-sheet baseline reproduces Refiner's subtask-annotation prompt and sheet layout. The model is fine-tuned from
Qwen3.8-27B.

## Citation

```bibtex
@misc{tempora1,
  title  = {Tempora-1: instruction-conditioned temporal video segmentation model for general video and robotics},
  author = {Umapathi, Logesh Kumar},
  year   = {2026},
  note   = {https://goambient.ai/blog/tempora-1/}
}
```
