# Serving with vLLM or SGLang

Tempora-1 can run behind an OpenAI-compatible server. One thing needs care: **the server samples and resizes
the video itself**, and with default settings it does not do it the way the model was trained (3 frames per second, at
most 540 frames, 64 to 112 visual tokens per frame). The model reads time from per-frame timestamps, so different
frames mean different boundaries.

What a default server gives the model, against offline inference, on WGO-Bench clips
(`scripts/check_serving_parity.py --naive`):

| Clip | Offline frames / tokens | Default server (fps 3) | Timestamps that differ |
|---|---|---|---|
| DROID, 10 s, 320x180 | 30 / 1,124 | 31 / 1,102 | 15 of 15 |
| Galaxea, 13 s, 1280x720 | 40 / 2,138 | 40 / 12,058 | 0 of 20 |
| HomER, 38 s, 1920x1080 | 112 / 5,990 | 113 / 12,424 | 48 of 56 |

`video_chunker.client.ChunkerClient` fixes this for vLLM by sending per-video settings with each request. SGLang has
no per-request video settings for this model; it runs with a fixed server-wide configuration.

## Measured on WGO-Bench

All 100 episodes, thinking on, PPT prompt, one H200, served from the official images. Seg F1 only (no label judge).
The same setup varies by about ±0.01 from run to run.

| Setup | Runs | Seg F1 | DROID | Galaxea | HomER |
|---|---|---|---|---|---|
| Offline `VideoChunker` (released runs) | 3 | 0.510 (0.505–0.512) | 0.700 | 0.714 | 0.403 |
| Offline `VideoChunker`, inside `vllm/vllm-openai:v0.33.0` | 1 | 0.510 | 0.715 | 0.720 | 0.397 |
| `vllm serve` + `ChunkerClient` | 2 | 0.473 (0.470–0.475) | 0.721 | 0.724 | 0.344 |
| `vllm serve` + `ChunkerClient(processor_device="cuda")` | 2 | 0.488 (0.481–0.496) | 0.696 | 0.743 | 0.366 |
| SGLang, closest configuration | 1 | 0.483 | 0.714 | 0.692 | 0.364 |

The servers match offline inference on DROID and Galaxea and lose about 0.04 to 0.06 on HomER, the long
first-person clips. With `ChunkerClient`, vLLM gives the model the same frames, timestamps and prompt: the full prompt
token ids match offline inference on every clip we checked, and the decoded frames are bit-identical on all 100
videos. What remains is one resize step (see
[Why the server is still slightly different](#why-the-server-is-still-slightly-different)). For numbers comparable to
the benchmark, use offline inference (`VideoChunker`, or `wgo run`).

## Offline inference in the vLLM image

The image also runs `VideoChunker` and `wgo run` directly, which gives the benchmark numbers without a server:

```bash
docker run --gpus all --ipc=host -v ~/.cache/huggingface:/root/.cache/huggingface -e HF_TOKEN \
    -v "$PWD":/work -w /work --entrypoint bash vllm/vllm-openai:v0.33.0 \
    -c 'pip install -q ".[infer,wgo]" && wgo prepare && wgo run configs/wgo/tempora-1.yaml --runs 1 &&
        wgo score runs/wgo/tempora-1/run1 --no-judge'
```

Pass `-e API_KEY` (or `-e JUDGE_API_KEY`) and drop `--no-judge` for e2e F1, which calls the label judge (see
[wgo_protocol.md](wgo_protocol.md)). Files the container writes into the checkout are owned by root.

The image already has the pinned vLLM, transformers, torch and torchcodec, so pip only adds qwen-vl-utils and the
benchmark's dependencies. All 100 WGO-Bench episodes take 4 to 11 minutes on one H200; the longer runs are the ones
where an episode reasons up to the 32k-token budget.

## vLLM server (recommended for serving)

```bash
docker run --gpus all --ipc=host -p 8000:8000 \
    -v ~/.cache/huggingface:/root/.cache/huggingface -e HF_TOKEN \
    -v /data/videos:/data/videos:ro \
    -e VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES=4000000000 \
    vllm/vllm-openai:v0.33.0 ambient-intelligence-labs/tempora-1 \
    --served-model-name tempora-1 \
    --max-model-len 65536 \
    --max-num-batched-tokens 32768 \
    --limit-mm-per-prompt '{"image": 0, "video": 1}' \
    --trust-request-mm-kwargs \
    --reasoning-parser qwen3 \
    --allowed-local-media-path /data/videos
```

- `--max-model-len 65536` leaves room for the longest videos (about 28k prompt tokens) plus a 32k-token reasoning
  budget. With thinking off, 40960 is enough.
- `--max-num-batched-tokens 32768` also sizes the vision encoder's cache. At the default (12,288 on an H200) the
  server rejects any video with more visual tokens than that: 13 of the 25 HomER clips.
- `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES`: 540 decoded 1080p frames are about 3.4 GB; the default limit is about 0.7 GB.
- `--trust-request-mm-kwargs` lets each request carry its own video settings, which is how the client matches
  offline sampling. It also lets any caller change those settings, so keep the server private or set `--api-key`.
- `--reasoning-parser qwen3` returns the reasoning separately (`message.reasoning`) from the answer (`message.content`).
- `--allowed-local-media-path` lets requests name files the server can read (`file:///data/videos/clip.mp4`), which
  avoids sending large videos as base64. Mount the folder at the same path the client uses. Without it, the client
  sends the video inline.

Without Docker, `pip install "vllm==0.33.0" torchcodec` and run `vllm serve` with the same arguments. On a machine
without a CUDA toolkit (no `nvcc`), also set `VLLM_USE_FLASHINFER_SAMPLER=0`: FlashInfer's sampling kernels compile on
first use and fail there. Decoding is greedy, so the output does not change. The image includes the toolkit.

Then use the client, which computes the per-video settings:

```python
from video_chunker.client import ChunkerClient

client = ChunkerClient("http://localhost:8000/v1")            # thinking on, as released
res = client.chunk("/data/videos/talk.mp4", instruction="Segment by the talk sections", fields=["person_speaking"],
                   video_url="file:///data/videos/talk.mp4")  # leave video_url out to send the file inline
for c in res.chunks:
    print(c.start, c.end, c.label, c.metadata)
```

```bash
pip install -e ".[client]"
video-chunker-client kitchen.mp4 --instruction "Segment by finer steps" --url http://localhost:8000/v1
```

The client reads the local file for its frame count and frame rate, so it needs the video even when the server reads
it from `video_url`. We ran WGO-Bench at 16 concurrent requests without errors.

### What the client sends

For each video the client reads the frame count and frame rate, computes n, the number of frames offline inference
samples (`frame_count`), and adds to the request:

```json
{
  "media_io_kwargs": {"video": {"fps": 2.9965, "backend": "torchcodec"}},
  "mm_processor_kwargs": {"do_sample_frames": false,
                          "size": {"shortest_edge": 16646144, "longest_edge": 29130752}},
  "chat_template_kwargs": {"enable_thinking": true}
}
```

- `fps` = (n + 0.5) / duration. vLLM's loader keeps int(duration × fps) = n frames, at the same evenly spaced indices
  as offline inference. A plain fps of 3 gives an odd count about half the time, which shifts every frame after the
  first.
- `size` = the per-frame limits (64 and 112 tokens of 32 x 32 px) times n, because the processor budgets pixels over
  the whole clip. The checkpoint's default budget (25.2M pixels per clip) gives short clips several times the
  training resolution.
- `do_sample_frames: false` keeps the loader's frames. Without it, the processor resamples whenever the loader keeps
  every frame of a low-frame-rate video.
- `backend: torchcodec` decodes with the same library as offline inference (the vLLM image includes it). Pass
  `decoder=None` to use vLLM's default (OpenCV).

Any other client can do the same with `video_chunker.client.request_kwargs(total_frames, fps)` and the OpenAI SDK's
`extra_body`. Use `temperature=0` and `max_tokens` 32768 with thinking on (3072 with it off).

### Why the server is still slightly different

Offline inference resizes frames with qwen-vl-utils, which calls torchvision's v1 `resize` (bicubic, antialiased): on
uint8 frames it interpolates in float and rounds back. The server's Hugging Face processor calls torchvision's v2
`resize` with the same settings, and on CPU v2 runs a fixed-point uint8 kernel instead. Pixels differ by 0.1 levels
(of 255) on average and by up to 13. The frames, timestamps and visual grid are the same. The answers still change,
because greedy decoding follows any change in the input.

`ChunkerClient(..., processor_device="cuda")` adds `"device": "cuda"` to the processor settings, so the server
resizes on the GPU. There v2 interpolates in float as v1 does, and differences drop to one level on a few pixels. The
processor then runs on the GPU inside the API server process, which used up to 13 GB at 16 concurrent requests, so
start the server with `--gpu-memory-utilization 0.8` to leave room. On WGO-Bench this scored 0.488 against 0.473 (two
runs each), still below offline inference.

### Checking parity

`scripts/check_serving_parity.py` runs the Hugging Face processor (the one vLLM calls) both ways on your videos, on
CPU: offline sampling, and vLLM's loader rule with the client's settings. It checks frame indices, timestamps, the
visual grid and the prompt length.

```bash
python scripts/check_serving_parity.py data/wgo/videos/galaxea_047.mp4 data/wgo/videos/homer_52.mp4 --naive
```

To rerun the benchmark through a server, start it with `--allowed-local-media-path` covering `data/wgo/videos`, then:

```bash
wgo run configs/serving/tempora-1_vllm-server.yaml --score
```

Each prediction records the server's prompt-token count, so a server run can be compared episode by episode with an
offline run.

## SGLang

```bash
docker run --gpus all --ipc=host --shm-size 32g -p 30000:30000 \
    -v ~/.cache/huggingface:/root/.cache/huggingface -e HF_TOKEN \
    -v /data/videos:/data/videos:ro \
    lmsysorg/sglang:v0.5.23 python3 -m sglang.launch_server \
    --model-path ambient-intelligence-labs/tempora-1 --host 0.0.0.0 --port 30000 \
    --served-model-name tempora-1 \
    --context-length 65536 \
    --reasoning-parser qwen3 \
    --limit-mm-data-per-request '{"video": 1}' \
    --mem-fraction-static 0.7 \
    --mm-process-config '{"video": {"fps": 3, "min_frames": 4, "max_frames": 540,
                                    "min_pixels": 65536, "max_pixels": 114688,
                                    "size": {"shortest_edge": 4096, "longest_edge": 61931520}}}'
```

```python
client = ChunkerClient("http://localhost:30000/v1", server="sglang")   # sends only the prompt and the video
```

- SGLang preprocesses video on the GPU, outside the memory it reserves for the model. Long high-resolution clips
  (1080p and 1440p, up to 540 frames) need 5 to 9 GB each. With `--mem-fraction-static 0.8`, 5 of 100 WGO-Bench clips
  failed with out-of-memory errors at 2 concurrent requests; at 0.7 none did. At 8 concurrent requests, 3 of the first
  10 failed. Keep concurrency at 2 for long HD video, or downscale it first.
- The reasoning comes back in `message.reasoning_content`; the client reads either field.

SGLang's Qwen video path cannot be set to match training:

- it takes no per-request video settings for this model, only the server-wide `--mm-process-config`;
- it picks frame indices by truncating instead of rounding, so timestamps shift;
- it resizes each frame to multiples of 28 px with bilinear filtering, then the processor resizes again to multiples
  of 32.

We reproduced that pipeline on CPU for five of the six clips from the parity check. The frame count matches, but on
every clip 1 to 22 of the timestamps differ, and on the three clips larger than 320x180 the visual grid changes
(14 x 28 patches become 16 x 28). The configuration above is the closest we found; it scored 0.483 seg F1 on
WGO-Bench.

## Thinking on or off

Thinking is on by default (the released configuration). Per request, the client sets
`chat_template_kwargs.enable_thinking`; `ChunkerClient(..., thinking=False)` turns it off. For a server where it
should be off by default, start it with `--default-chat-template-kwargs '{"enable_thinking": false}'` (both servers).

## Tested with

One H200 (141 GB). `vllm/vllm-openai:v0.33.0` (vLLM 0.33.0, transformers 5.20.2, torch 2.14.0, torchcodec 0.17.0) and
`lmsysorg/sglang:v0.5.23` (SGLang 0.5.23, transformers 5.19.0, torch 2.14.1). The same versions installed with pip
gave results within run-to-run spread (vLLM server 0.491 and 0.481, SGLang 0.485).
