import pytest

from video_chunker.client import frame_count, request_kwargs


def vllm_loader_frames(total, fps, target_fps):
    """vLLM Qwen3VLVideoBackend.compute_frames_index_to_sample: how many frames the server keeps."""
    return min(max(int(total / fps * min(target_fps, 30)), 4), 768, total)


@pytest.mark.parametrize("total,fps", [(104, 10.0), (232, 10.0), (130, 30.0), (403, 30.0), (2463, 29.97),
                                       (29444, 30.0), (9, 3.0), (5, 25.0)])
def test_server_keeps_exactly_the_offline_frame_count(total, fps):
    n = frame_count(total, fps)
    assert n % 2 == 0 and n <= 540
    kw = request_kwargs(total, fps)
    assert vllm_loader_frames(total, fps, kw["media_io_kwargs"]["video"]["fps"]) == n


def test_offline_frame_count_rule():
    assert frame_count(104, 10.0) == 30          # 31.2 -> 30 (even)
    assert frame_count(29444, 30.0) == 540       # long talk: capped
    assert frame_count(9, 3.0) == 8              # short clip: at least 4, at most the frames there are, even


def test_pixel_budget_scales_with_frames():
    kw = request_kwargs(104, 10.0)["mm_processor_kwargs"]
    assert kw["do_sample_frames"] is False
    assert kw["size"] == {"shortest_edge": 64 * 32 * 32 * 30, "longest_edge": 112 * 32 * 32 * 30}


def test_processor_device_is_sent_only_when_set():
    assert "device" not in request_kwargs(104, 10.0)["mm_processor_kwargs"]
    assert request_kwargs(104, 10.0, processor_device="cuda")["mm_processor_kwargs"]["device"] == "cuda"
