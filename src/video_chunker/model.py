"""Offline inference with vLLM.

The video is decoded once per unique file with qwen-vl-utils (VideoConfig) and handed to vLLM as pre-sampled frames,
so the model sees the same frames and timestamp markers as in training. Decoding is greedy.
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .parsing import Chunk, parse_chunks
from .prompt import build_prompt
from .video import VideoConfig, load_video


@dataclass
class Request:
    video: str
    prompt: str                      # the text block from build_prompt()
    key: object = None               # passed through to the result


@dataclass
class Result:
    key: object
    prompt: str
    text: str                        # the answer (after the reasoning block when thinking is on)
    chunks: list[Chunk] | None       # None when the answer is not valid JSON
    reasoning: str | None = None
    finish_reason: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0           # includes reasoning tokens
    stats: dict = field(default_factory=dict)


class VideoChunker:
    def __init__(self, model: str | None = None, thinking: bool = True, max_tokens: int | None = None,
                 max_model_len: int | None = None, video: VideoConfig = VideoConfig(),
                 gpu_memory_utilization: float = 0.90, tensor_parallel_size: int = 1, max_num_seqs: int = 256,
                 max_num_batched_tokens: int = 32768, decode_workers: int = 12):
        # Decoding is greedy, so FlashInfer's sampling kernels are not needed; they compile on first use and fail on
        # machines without a CUDA toolkit (nvcc, ninja). vLLM's own sampler gives the same greedy tokens.
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        # vLLM logs to stdout by default, which mixes its logs into JSON that the CLI or a user's script prints there.
        # Send them to stderr (set VLLM_LOGGING_STREAM yourself to override). Must be set before vllm is imported.
        os.environ.setdefault("VLLM_LOGGING_STREAM", "ext://sys.stderr")
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams

        from . import MODEL_ID
        self.model = model or MODEL_ID
        self.thinking = thinking
        self.video = video
        self.decode_workers = decode_workers
        video.apply()
        # thinking: the longest WGO prompt is ~28k tokens, plus a 32k reasoning budget
        max_tokens = max_tokens or (32768 if thinking else 3072)
        max_model_len = max_model_len or (65536 if thinking else 40960)
        self.processor = AutoProcessor.from_pretrained(self.model)
        self.llm = LLM(model=self.model, max_model_len=max_model_len, limit_mm_per_prompt={"video": 1},
                       gpu_memory_utilization=gpu_memory_utilization, tensor_parallel_size=tensor_parallel_size,
                       enable_prefix_caching=True, seed=0, max_num_seqs=max_num_seqs,
                       max_num_batched_tokens=max_num_batched_tokens)
        self.sampling = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens)

    def _input(self, req: Request, decoded):
        msgs = [{"role": "user", "content": [{"type": "video", "video": req.video},
                                             {"type": "text", "text": req.prompt}]}]
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=self.thinking)
        frames, kwargs = decoded[req.video]
        return {"prompt": text, "multi_modal_data": {"video": frames},
                "mm_processor_kwargs": {**kwargs, "do_sample_frames": False, "do_resize": False}}

    def generate(self, requests: list[Request], batch_size: int = 96, progress=print) -> list[Result]:
        """Run many requests. Each batch decodes its videos once (shared by prompts on the same file), generates,
        then frees the frames, which keeps host memory bounded on long lists."""
        results = []
        for b0 in range(0, len(requests), batch_size):
            batch = requests[b0:b0 + batch_size]
            t0 = time.time()
            paths = list(dict.fromkeys(r.video for r in batch))
            with ThreadPoolExecutor(self.decode_workers) as ex:
                decoded = dict(zip(paths, ex.map(load_video, paths)))
            inputs = [self._input(r, decoded) for r in batch]
            t1 = time.time()
            outs = self.llm.generate(inputs, self.sampling, use_tqdm=False)
            t2 = time.time()
            del decoded, inputs
            for r, o in zip(batch, outs):
                text, reasoning = o.outputs[0].text, None
                if self.thinking:   # no closing tag = the reasoning used the whole budget = no answer
                    reasoning, sep, answer = text.partition("</think>")
                    text = answer.strip() if sep else ""
                results.append(Result(key=r.key, prompt=r.prompt, text=text, chunks=parse_chunks(text),
                                      reasoning=reasoning, finish_reason=o.outputs[0].finish_reason,
                                      input_tokens=len(o.prompt_token_ids or []),
                                      output_tokens=len(o.outputs[0].token_ids),
                                      stats={"batch_decode_s": round(t1 - t0, 1),
                                             "batch_generate_s": round(t2 - t1, 1)}))
            if progress:
                progress(f"batch {b0 // batch_size + 1}/{-(-len(requests) // batch_size)}: {len(batch)} prompts, "
                         f"{len(paths)} videos, decode {t1 - t0:.0f}s, generate {t2 - t1:.0f}s")
        return results

    def chunk(self, video: str, instruction: str = "", task: str = "", fields=(), field_descriptions=None,
              prompt: str | None = None) -> Result:
        """Segment one video. `prompt` overrides the text block built from the other arguments."""
        p = prompt or build_prompt(instruction, task, fields, field_descriptions)
        return self.generate([Request(video, p)], progress=None)[0]
