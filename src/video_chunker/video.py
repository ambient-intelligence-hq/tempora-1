"""Video sampling. The model was trained and evaluated with these settings; keep them for comparable results."""
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class VideoConfig:
    fps: float = 3.0                 # frames per second sampled from the video
    max_frames: int = 540            # beyond 180 s the video is sampled more sparsely to stay under this
    max_tokens_per_frame: int = 112  # visual tokens per frame (qwen-vl-utils VIDEO_MAX_TOKEN_NUM)
    min_tokens_per_frame: int = 64
    reader: str = "torchcodec"

    def apply(self):
        """Set qwen-vl-utils' module-level sampling limits (it reads them at call time)."""
        os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", self.reader)
        from qwen_vl_utils import vision_process
        # qwen-vl-utils reads the reader choice once at import; set it directly in case it was imported earlier
        vision_process.FORCE_QWENVL_VIDEO_READER = os.environ["FORCE_QWENVL_VIDEO_READER"]
        vision_process.get_video_reader_backend.cache_clear()
        vision_process.FPS = float(self.fps)
        vision_process.FPS_MAX_FRAMES = int(self.max_frames)
        vision_process.VIDEO_MAX_TOKEN_NUM = int(self.max_tokens_per_frame)
        vision_process.VIDEO_MIN_TOKEN_NUM = int(self.min_tokens_per_frame)


def load_video(path: str):
    """Decode and sample one video. Returns (frames, processor kwargs) for vLLM's multi_modal_data."""
    from qwen_vl_utils import process_vision_info
    msgs = [{"role": "user", "content": [{"type": "video", "video": path}, {"type": "text", "text": ""}]}]
    _, videos, kwargs = process_vision_info(msgs, image_patch_size=16, return_video_kwargs=True,
                                            return_video_metadata=True)
    return videos, kwargs
