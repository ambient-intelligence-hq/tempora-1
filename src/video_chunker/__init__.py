"""Tempora-1: split a video into events at the granularity an instruction asks for.

    from video_chunker import VideoChunker
    vc = VideoChunker()                                   # thinking on, as released
    res = vc.chunk("kitchen.mp4", instruction="Segment by the recipe steps.", fields=["tool_used"])
    for c in res.chunks:
        print(c.start, c.end, c.label, c.metadata)
"""
from .parsing import Chunk, parse_chunks
from .prompt import build_prompt
from .video import VideoConfig

MODEL_ID = "ambient-intelligence-labs/tempora-1"   # Hugging Face repo of the released weights

__all__ = ["MODEL_ID", "Chunk", "VideoChunker", "VideoConfig", "build_prompt", "parse_chunks"]


def __getattr__(name):   # keep `import video_chunker` free of the GPU stack
    if name == "VideoChunker":
        from .model import VideoChunker
        return VideoChunker
    raise AttributeError(name)
