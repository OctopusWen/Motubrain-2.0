"""Reference video windowing, 3-view collage layout, and temporal-offset RoPE packing."""

from pathlib import Path

import torch
import torch.nn.functional as F

from motubrain2.model.encoders import _video_tokens

STITCHED_RESOLUTION = (384, 464)
STITCHED_NATIVE_HW = (1080, 1280)
_VAE_ALIGN = 16


def _letterbox_box(
    src_hw: tuple[int, int], dst_hw: tuple[int, int]
) -> tuple[int, int, int, int]:
    """Return (top, left, content_h, content_w) for a centered letterbox."""
    src_h, src_w = src_hw
    dst_h, dst_w = dst_hw
    scale = min(dst_h / src_h, dst_w / src_w)
    content_h = max(1, int(src_h * scale))
    content_w = max(1, int(src_w * scale))
    top = (dst_h - content_h) // 2
    left = (dst_w - content_w) // 2
    return top, left, content_h, content_w


def _align_up(value: int, align: int = _VAE_ALIGN) -> int:
    return ((max(1, value) + align - 1) // align) * align


def _ref_canvas_hw(
    src_h: int,
    src_w: int,
    content_w: int,
    canvas_w: int,
    align: int = _VAE_ALIGN,
) -> tuple[int, int]:
    """Choose a VAE-aligned head canvas matching the stitched target head width."""
    if src_h <= 0 or src_w <= 0:
        raise ValueError(f"invalid reference spatial size {(src_h, src_w)}")
    content_h = max(1, int(src_h * content_w / src_w))
    return _align_up(content_h, align), canvas_w


def _resize_uint8_tchw(frames: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    if tuple(frames.shape[-2:]) == size:
        return frames
    return (
        F.interpolate(frames.float(), size=size, mode="bilinear", align_corners=False)
        .round()
        .clamp(0, 255)
        .to(torch.uint8)
    )


def top_letterbox_reference(
    frames: torch.Tensor,
    *,
    target_resolution: tuple[int, int] = STITCHED_RESOLUTION,
    native_hw: tuple[int, int] = STITCHED_NATIVE_HW,
    align: int = _VAE_ALIGN,
) -> torch.Tensor:
    """Fit a [T, 3, H, W] uint8 reference clip into a top-aligned head-camera canvas.

    The horizontal content span matches the centered letterbox of the stitched
    target layout so local (h, w) coordinates align between human reference and
    robot head-camera patches.
    """
    if frames.ndim != 4 or frames.shape[1] != 3 or frames.dtype != torch.uint8:
        raise ValueError("reference frames must be uint8 [T, 3, H, W]")
    _, left, _, content_w = _letterbox_box(native_hw, target_resolution)
    dst_h, dst_w = _ref_canvas_hw(
        frames.shape[-2], frames.shape[-1], content_w, target_resolution[1], align=align
    )
    src_h, src_w = frames.shape[-2:]
    scale = min(dst_h / src_h, content_w / src_w)
    new_h = max(1, int(src_h * scale))
    new_w = max(1, int(src_w * scale))
    resized = _resize_uint8_tchw(frames, (new_h, new_w))
    canvas = torch.zeros(
        (frames.shape[0], 3, dst_h, dst_w), dtype=torch.uint8, device=frames.device
    )
    x0 = left + (content_w - new_w) // 2
    canvas[:, :, :new_h, x0 : x0 + new_w] = resized
    return canvas


def stitch_target_frame(
    head: torch.Tensor,
    left_wrist: torch.Tensor,
    right_wrist: torch.Tensor,
    *,
    resolution: tuple[int, int] = STITCHED_RESOLUTION,
    native_hw: tuple[int, int] = STITCHED_NATIVE_HW,
) -> torch.Tensor:
    """Compose three uint8 [T, 3, H, W] camera streams into the 3-view target collage.

    Top two-thirds contain the head camera; bottom-left and bottom-right thirds
    contain the left and right wrist cameras, letterboxed to ``resolution``.
    """
    for clip in (head, left_wrist, right_wrist):
        if clip.ndim != 4 or clip.shape[1] != 3 or clip.dtype != torch.uint8:
            raise ValueError("camera clips must be uint8 [T, 3, H, W]")
    steps = head.shape[0]
    if left_wrist.shape[0] != steps or right_wrist.shape[0] != steps:
        raise ValueError("stitched camera clips must share the same frame count")
    nat_h, nat_w = native_hw
    head_h = round(nat_h * 2 / 3)
    wrist_h = nat_h - head_h
    wrist_w = nat_w // 2
    collage = torch.zeros((steps, 3, nat_h, nat_w), dtype=torch.uint8, device=head.device)
    collage[:, :, :head_h, :] = _resize_uint8_tchw(head, (head_h, nat_w))
    collage[:, :, head_h:, :wrist_w] = _resize_uint8_tchw(left_wrist, (wrist_h, wrist_w))
    collage[:, :, head_h:, wrist_w:] = _resize_uint8_tchw(
        right_wrist, (wrist_h, nat_w - wrist_w)
    )
    top, left, content_h, content_w = _letterbox_box(native_hw, resolution)
    dst_h, dst_w = resolution
    canvas = torch.zeros((steps, 3, dst_h, dst_w), dtype=torch.uint8, device=head.device)
    canvas[:, :, top : top + content_h, left : left + content_w] = _resize_uint8_tchw(
        collage, (content_h, content_w)
    )
    return canvas


def split_stitched_frame(frame: torch.Tensor) -> list[torch.Tensor]:
    """Split one [3, H, W] stitched target frame into [head, left_wrist, right_wrist]."""
    if frame.ndim != 3 or frame.shape[0] != 3:
        raise ValueError("stitched frame must have shape [3, H, W]")
    row = round(frame.shape[-2] * 2 / 3)
    col = frame.shape[-1] // 2
    return [
        frame[:, :row, :].contiguous(),
        frame[:, row:, :col].contiguous(),
        frame[:, row:, col:].contiguous(),
    ]


def stitched_view_ids(frames: int, height: int, width: int) -> torch.Tensor:
    """Assign per-token camera IDs for a stitched target latent grid [F, H, W]."""
    ids = torch.zeros((frames, height, width), dtype=torch.long)
    row = round(height * 2 / 3)
    col = width // 2
    ids[:, row:, :col] = 1
    ids[:, row:, col:] = 2
    return ids.flatten()


def sample_timestamps(
    start_sec: float, *, num_frames: int = 13, sample_hz: float = 5.0
) -> list[float]:
    """Return uniform window timestamps tau + k / sample_hz."""
    if type(num_frames) is not int or num_frames < 1:
        raise ValueError("num_frames must be a positive integer")
    if sample_hz <= 0:
        raise ValueError("sample_hz must be positive")
    if start_sec < 0:
        raise ValueError("start_sec must be nonnegative")
    return [start_sec + i / sample_hz for i in range(num_frames)]


def select_nearest_frame_indices(
    timestamps: list[float], *, source_fps: float, total_frames: int
) -> list[int]:
    """Map requested seconds to nearest source frame indices, clamping at video end."""
    if source_fps <= 0 or total_frames < 1:
        raise ValueError("source_fps and total_frames must be positive")
    last = total_frames - 1
    return [min(max(round(t * source_fps), 0), last) for t in timestamps]


def read_reference_window(
    source,
    directory: Path,
    *,
    start_sec: float = 0.0,
    num_frames: int = 13,
    sample_hz: float = 5.0,
) -> torch.Tensor:
    """Read a [T, H, W, 3] uint8 human-demonstration window from images, video, or tensor.

    Supports:
    - a ``torch.Tensor`` of shape ``[T, H, W, 3]`` (uint8),
    - a list of image paths relative to ``directory``,
    - a video file path (str / Path) sampled at ``sample_hz`` from ``start_sec`` with
      nearest-timestamp selection and last-frame clamping,
    - a dict ``{"video": path, "start_sec": ..., "num_frames": ..., "sample_hz": ...}``
      or ``{"video": path, "indices": [...]}`` or ``{"images": [...], "indices": [...]}``.
    """
    import numpy as np

    if isinstance(source, torch.Tensor):
        if source.ndim != 4 or source.shape[-1] != 3 or source.dtype != torch.uint8:
            raise ValueError("reference tensor must be uint8 [T, H, W, 3]")
        return source
    if isinstance(source, (str, Path)):
        source = {"video": str(source)}
    if isinstance(source, list):
        from PIL import Image

        if not source or not all(isinstance(p, (str, Path)) for p in source):
            raise ValueError("reference image list must contain nonempty paths")
        frames = []
        for item in source:
            with Image.open(directory / item) as img:
                frames.append(torch.from_numpy(np.array(img.convert("RGB"))))
        return torch.stack(frames)
    if not isinstance(source, dict):
        raise ValueError("unsupported reference video specification")
    if "images" in source:
        paths = source["images"]
        if not isinstance(paths, list) or not paths:
            raise ValueError("reference images must be a nonempty list")
        if "indices" in source:
            indices = source["indices"]
            if not isinstance(indices, list) or not indices:
                raise ValueError("indices must be a nonempty list of integers")
            selected = [paths[min(max(int(i), 0), len(paths) - 1)] for i in indices]
        else:
            fps = float(source.get("fps", sample_hz))
            t0 = float(source.get("start_sec", start_sec))
            n = int(source.get("num_frames", num_frames))
            hz = float(source.get("sample_hz", sample_hz))
            indices = select_nearest_frame_indices(
                sample_timestamps(t0, num_frames=n, sample_hz=hz),
                source_fps=fps,
                total_frames=len(paths),
            )
            selected = [paths[i] for i in indices]
        return read_reference_window(selected, directory)
    if "video" not in source:
        raise ValueError("reference dict must contain 'video' or 'images'")

    import av

    video_path = Path(source["video"])
    if not video_path.is_absolute():
        video_path = directory / video_path
    t0 = float(source.get("start_sec", start_sec))
    n = int(source.get("num_frames", num_frames))
    hz = float(source.get("sample_hz", sample_hz))

    decoded: list[tuple[float, torch.Tensor]] = []
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        avg_fps = float(stream.average_rate) if stream.average_rate else float(hz)
        time_base = float(stream.time_base) if stream.time_base else (1.0 / avg_fps)
        for idx, frame in enumerate(container.decode(video=0)):
            ts = frame.pts * time_base if frame.pts is not None else idx / avg_fps
            decoded.append((float(ts), torch.from_numpy(frame.to_ndarray(format="rgb24"))))
    if not decoded:
        raise ValueError(f"reference video contains no frames: {video_path}")

    if "indices" in source:
        indices = source["indices"]
        if not isinstance(indices, list) or not indices:
            raise ValueError("indices must be a nonempty list of integers")
        last = len(decoded) - 1
        return torch.stack([decoded[min(max(int(i), 0), last)][1] for i in indices])

    base_ts = decoded[0][0]
    frame_times = [ts - base_ts for ts, _ in decoded]
    targets = sample_timestamps(t0, num_frames=n, sample_hz=hz)
    selected_frames = []
    for target in targets:
        if target >= frame_times[-1]:
            best = len(decoded) - 1
        elif target <= frame_times[0]:
            best = 0
        else:
            best = min(range(len(frame_times)), key=lambda i: abs(frame_times[i] - target))
        selected_frames.append(decoded[best][1])
    return torch.stack(selected_frames)


@torch.inference_mode()
def encode_entangle_videos(
    video_encoder,
    reference_clip: torch.Tensor,
    target_clip: torch.Tensor,
    *,
    target_latent_frames: int,
    observed_frames: int = 1,
    patch_size: int = 1,
    reference_view_id: int = 0,
) -> dict[str, torch.Tensor | int]:
    """Encode human reference + stitched robot target into a temporal-offset RoPE sequence.

    Reference tokens occupy ``t in [0, F_c - 1]`` with ``observed = True``;
    target tokens follow sequentially at ``t in [F_c, F_c + F_q - 1]`` while
    preserving local ``(h, w)`` spatial coordinates.
    """
    if type(target_latent_frames) is not int or target_latent_frames < 1:
        raise ValueError("target_latent_frames must be a positive integer")
    if type(observed_frames) is not int or not 1 <= observed_frames <= target_latent_frames:
        raise ValueError("expected 1 <= observed_frames <= target_latent_frames")
    if type(patch_size) is not int or patch_size < 1:
        raise ValueError("patch_size must be a positive integer")
    if reference_clip.ndim != 4 or reference_clip.shape[1] != 3 or reference_clip.dtype != torch.uint8:
        raise ValueError("reference_clip must be uint8 [T, 3, H, W]")

    stride = video_encoder.temporal_stride
    expected_obs_rgb = 1 + (observed_frames - 1) * stride
    if (len(reference_clip) - 1) % stride != 0:
        raise ValueError(
            f"reference frame count {len(reference_clip)} must satisfy (T - 1) % {stride} == 0"
        )
    if (
        target_clip.ndim != 4
        or target_clip.shape[:2] != (expected_obs_rgb, 3)
        or target_clip.dtype != torch.uint8
    ):
        raise ValueError(
            f"target_clip must be uint8 [{expected_obs_rgb}, 3, H, W]"
        )

    ref_grid = _video_tokens(video_encoder._encode_clip(reference_clip), patch_size)
    ref_frames, ref_rows, ref_cols, width = ref_grid.shape
    ref_positions = torch.cartesian_prod(
        torch.arange(ref_frames),
        torch.arange(ref_rows),
        torch.arange(ref_cols),
    )
    ref_tokens = ref_grid.flatten(0, 2)
    ref_observed = torch.ones(len(ref_tokens), dtype=torch.bool)
    ref_views = torch.full((len(ref_tokens),), reference_view_id, dtype=torch.long)

    tgt_obs = _video_tokens(video_encoder._encode_clip(target_clip), patch_size)
    _, tgt_rows, tgt_cols, _ = tgt_obs.shape
    tgt_grid = tgt_obs.new_zeros(target_latent_frames, tgt_rows, tgt_cols, width)
    tgt_grid[:observed_frames] = tgt_obs
    tgt_positions = torch.cartesian_prod(
        torch.arange(target_latent_frames) + ref_frames,
        torch.arange(tgt_rows),
        torch.arange(tgt_cols),
    )
    tgt_tokens = tgt_grid.flatten(0, 2)
    tgt_observed = tgt_positions[:, 0] < ref_frames + observed_frames
    tgt_views = stitched_view_ids(target_latent_frames, tgt_rows, tgt_cols)

    return {
        "video": torch.cat([ref_tokens, tgt_tokens]),
        "video_positions": torch.cat([ref_positions, tgt_positions]),
        "observed": torch.cat([ref_observed, tgt_observed]),
        "view_ids": torch.cat([ref_views, tgt_views]),
        "action_time_offset": torch.tensor(ref_frames, dtype=torch.float32),
        "ref_token_count": int(len(ref_tokens)),
        "ref_latent_frames": int(ref_frames),
        "ref_spatial_tokens": int(ref_rows * ref_cols),
    }
