"""Client for Tempora-1 behind an OpenAI-compatible server (see docs/serving.md).

A server samples and resizes video itself, and its defaults differ from the sampling the model was trained with
(3 fps, at most 540 frames, 64 to 112 visual tokens per frame): a 720p clip gets about 5.6 times the visual tokens,
and frame counts, and with them the timestamps the model reads, shift. With vLLM this client fixes that per video:

  media_io_kwargs.video.fps   = (n + 0.5) / duration   vLLM's loader then keeps exactly the n frames, at the same
                                                        indices, that offline inference (qwen-vl-utils) uses
  mm_processor_kwargs.size    = per-frame pixel limits x n   (the processor budgets pixels over the whole clip)
  mm_processor_kwargs.do_sample_frames = false          the processor keeps the loader's frames

This needs `vllm serve ... --trust-request-mm-kwargs`. SGLang has no per-request video settings for this model; with
server="sglang" the client sends only the prompt and the video, and the server's own configuration applies.

    from video_chunker.client import ChunkerClient
    client = ChunkerClient("http://localhost:8000/v1")
    res = client.chunk("talk.mp4", instruction="Segment by the talk sections", fields=["person_speaking"])
"""
import base64
import os
from dataclasses import dataclass

from .parsing import Chunk, parse_chunks
from .prompt import build_prompt
from .video import VideoConfig

PATCH = 32   # 16 px patches, merged 2 x 2


def video_meta(path: str) -> tuple[int, float]:
    """(number of frames, average fps) of a video file."""
    import av
    with av.open(path) as c:
        st = c.streams.video[0]
        fps = float(st.average_rate)
        n = st.frames or sum(1 for _ in c.decode(video=0))
    return n, fps


def frame_count(total_frames: int, video_fps: float, cfg: VideoConfig = VideoConfig()) -> int:
    """The number of frames qwen-vl-utils samples (rounded down to an even count)."""
    n = min(max(total_frames / video_fps * cfg.fps, 4), min(cfg.max_frames, total_frames))
    return max(2, int(n // 2 * 2))


def request_kwargs(total_frames: int, video_fps: float, cfg: VideoConfig = VideoConfig(),
                   decoder: str | None = "torchcodec", processor_device: str | None = None) -> dict:
    """vLLM per-request settings that reproduce offline sampling and resizing for one video."""
    n = frame_count(total_frames, video_fps, cfg)
    video = {"fps": (n + 0.5) / (total_frames / video_fps)}
    if decoder:
        video["backend"] = decoder
    proc = {"do_sample_frames": False,
            "size": {"shortest_edge": cfg.min_tokens_per_frame * PATCH * PATCH * n,
                     "longest_edge": cfg.max_tokens_per_frame * PATCH * PATCH * n}}
    if processor_device:
        proc["device"] = processor_device
    return {"media_io_kwargs": {"video": video}, "mm_processor_kwargs": proc}


@dataclass
class ServerResult:
    text: str                      # the answer
    chunks: list[Chunk] | None     # None when the answer is not valid JSON
    reasoning: str | None
    prompt: str
    usage: dict | None


class ChunkerClient:
    def __init__(self, base_url: str = "http://localhost:8000/v1", model: str | None = None, api_key: str = "EMPTY",
                 server: str = "vllm", thinking: bool = True, max_tokens: int | None = None, timeout: float = 1800,
                 decoder: str | None = "torchcodec", video: VideoConfig = VideoConfig(),
                 processor_device: str | None = None):
        from openai import OpenAI
        if server not in ("vllm", "sglang"):
            raise ValueError("server must be 'vllm' or 'sglang'")
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self.model = model or self.client.models.list().data[0].id
        self.server, self.thinking, self.decoder, self.video = server, thinking, decoder, video
        self.processor_device = processor_device
        self.max_tokens = max_tokens or (32768 if thinking else 3072)

    def chunk(self, video: str, instruction: str = "", task: str = "", fields=(), field_descriptions=None,
              prompt: str | None = None, video_url: str | None = None) -> ServerResult:
        """Segment one local video. It is sent inline (base64) unless `video_url` points at a copy the server can
        read: http(s)://, or file:// under vLLM's --allowed-local-media-path. The local file is still read for its
        frame count and frame rate."""
        text = prompt or build_prompt(instruction, task, fields, field_descriptions)
        if video_url is None:
            video_url = "data:video/mp4;base64," + base64.b64encode(open(video, "rb").read()).decode()
        extra = {"chat_template_kwargs": {"enable_thinking": self.thinking}}
        if self.server == "vllm":
            extra |= request_kwargs(*video_meta(video), self.video, self.decoder, self.processor_device)
        r = self.client.chat.completions.create(
            model=self.model, temperature=0.0, top_p=1.0, max_tokens=self.max_tokens, extra_body=extra,
            messages=[{"role": "user", "content": [{"type": "video_url", "video_url": {"url": video_url}},
                                                   {"type": "text", "text": text}]}])
        msg = r.choices[0].message
        out = (msg.content or "").strip()                     # the reasoning parser leaves leading newlines
        reasoning = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None)
        if reasoning is None and "</think>" in out:          # server started without a reasoning parser
            reasoning, _, out = out.partition("</think>")
            out = out.strip()
        return ServerResult(text=out, chunks=parse_chunks(out), reasoning=reasoning, prompt=text,
                            usage=r.usage.model_dump() if r.usage else None)


def main(argv=None):
    import argparse
    import json
    ap = argparse.ArgumentParser(prog="video-chunker-client", description="Segment a video with a running server.")
    ap.add_argument("video")
    ap.add_argument("--instruction", default="")
    ap.add_argument("--task", default="")
    ap.add_argument("--field", action="append", default=[])
    ap.add_argument("--url", default=os.environ.get("VIDEO_CHUNKER_URL", "http://localhost:8000/v1"))
    ap.add_argument("--server", choices=["vllm", "sglang"], default="vllm")
    ap.add_argument("--no-thinking", action="store_true")
    a = ap.parse_args(argv)
    res = ChunkerClient(a.url, server=a.server, thinking=not a.no_thinking).chunk(
        a.video, a.instruction, a.task, a.field)
    print(json.dumps({"chunks": [c.to_dict() for c in res.chunks or []]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
