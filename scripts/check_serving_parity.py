"""Check, on CPU, that a vLLM server driven by video_chunker.client gives the model the same inputs as offline
inference (VideoChunker): same frames, timestamps, visual grid and prompt length, near-identical pixels.

It runs the Hugging Face processor both ways on each video:
  offline  qwen-vl-utils samples and resizes the frames; the processor only patchifies them (what VideoChunker does)
  server   frames picked by vLLM's Qwen3-VL loader rule at the client's per-request fps, then resized by the
           processor with the client's per-request size (what `vllm serve` does with ChunkerClient's settings)
and, with --naive, the same server path with a plain fps=3 and the checkpoint's default size, for contrast.

    python scripts/check_serving_parity.py data/wgo/videos/galaxea_047.mp4 data/wgo/videos/homer_29.mp4 [--naive]
Needs: pip install -e ".[infer]" (transformers, qwen-vl-utils; torchcodec, or PyAV as a stand-in reader). No GPU.
"""
import argparse
import os
import re

import numpy as np
import torch

BASE = "Qwen/Qwen3.8-27B"   # same processor as the released model


def pyav_reader(vp):
    """Stand-in for qwen-vl-utils' torchcodec reader where torchcodec is not installed (same index logic)."""
    import av

    def read(ele):
        frames, fps = decode_all(ele["video"])
        total = len(frames)
        s0, e0, total = vp.calculate_video_frame_range(ele, total, fps)
        n = vp.smart_nframes(ele, total_frames=total, video_fps=fps)
        idx = torch.linspace(s0, e0, n).round().long().tolist()
        return frames[idx], dict(fps=fps, frames_indices=idx, total_num_frames=total, video_backend="pyav"), \
            n / max(total, 1e-6) * fps
    return read


def decode_all(path):
    import av
    with av.open(path) as c:
        fps = float(c.streams.video[0].average_rate)
        fr = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    return torch.from_numpy(np.stack(fr)).permute(0, 3, 1, 2), fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--naive", action="store_true", help="also show a server with plain fps=3 and default size")
    a = ap.parse_args()
    from qwen_vl_utils import process_vision_info
    from qwen_vl_utils import vision_process as vp
    from transformers import AutoProcessor

    from video_chunker.client import frame_count, request_kwargs
    from video_chunker.video import VideoConfig
    VideoConfig().apply()
    try:
        import torchcodec  # noqa: F401
    except ImportError:
        vp.VIDEO_READER_BACKENDS["torchcodec"] = pyav_reader(vp)
    proc = AutoProcessor.from_pretrained(BASE)

    def run(path, video, meta, **kw):
        msgs = [{"role": "user", "content": [{"type": "video", "video": path}, {"type": "text", "text": "x"}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        out = proc(text=[text], videos=[video], video_metadata=[meta], return_tensors="pt", **kw)
        stamps = re.findall(r"<[\d.]+ seconds>", proc.tokenizer.decode(out["input_ids"][0]))
        return out, stamps

    def compare(name, path, ref, ref_stamps, out, stamps, indices_equal):
        pa, pb = ref["pixel_values_videos"], out["pixel_values_videos"]
        pix = f"{(pa - pb).abs().mean().item():.4f}" if pa.shape == pb.shape else "-"
        ok = indices_equal and stamps == ref_stamps and ref["video_grid_thw"].tolist() == out["video_grid_thw"].tolist()
        print(f"  {name:8s} {'MATCH' if ok else 'DIFFERS':8s} grid {out['video_grid_thw'].tolist()[0]} "
              f"tokens {out['input_ids'].shape[1]:6d}  timestamps differ {sum(x != y for x, y in zip(stamps, ref_stamps))}"
              f"/{len(ref_stamps)}  mean |pixel diff| {pix}")

    for path in a.videos:
        msgs = [{"role": "user", "content": [{"type": "video", "video": path}, {"type": "text", "text": "x"}]}]
        _, videos, vkw = process_vision_info(msgs, image_patch_size=16, return_video_kwargs=True,
                                             return_video_metadata=True)
        v, md = videos[0]
        ref, ref_stamps = run(path, v, md, **{**vkw, "do_sample_frames": False, "do_resize": False})
        print(f"{os.path.basename(path)}: offline grid {ref['video_grid_thw'].tolist()[0]} tokens {ref['input_ids'].shape[1]}")

        frames, fps = decode_all(path)
        total = len(frames)
        rk = request_kwargs(total, fps)

        def loader(target_fps):   # vLLM Qwen3VLVideoBackend.compute_frames_index_to_sample
            n = min(max(int(total / fps * min(target_fps, 30)), 4), 768, total)
            return np.linspace(0, total - 1, n).round().astype(int).tolist()
        idx = loader(rk["media_io_kwargs"]["video"]["fps"])
        assert len(idx) == frame_count(total, fps)
        meta = {"fps": fps, "total_num_frames": total, "frames_indices": idx, "duration": total / fps}
        out, stamps = run(path, frames[idx], meta, do_sample_frames=False, size=rk["mm_processor_kwargs"]["size"])
        compare("server", path, ref, ref_stamps, out, stamps, idx == list(md["frames_indices"]))
        if a.naive:
            idx = loader(3.0)
            meta = {**meta, "frames_indices": idx}
            out, stamps = run(path, frames[idx], meta, do_sample_frames=False)
            compare("naive", path, ref, ref_stamps, out, stamps, idx == list(md["frames_indices"]))


if __name__ == "__main__":
    main()
