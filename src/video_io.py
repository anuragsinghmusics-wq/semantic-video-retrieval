"""Video discovery and frame sampling utilities with exact MP4 timestamps."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from PIL import Image

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


@dataclass(frozen=True)
class FrameRecord:
    """Metadata for a single sampled video frame."""

    video_id: str
    frame_idx: int
    time_s: float
    pos_msec_s: float | None = None

    def to_dict(self, row: int) -> dict:
        return {
            "row": row,
            "video_id": self.video_id,
            "frame_idx": self.frame_idx,
            "time_s": round(self.time_s, 4),
        }


@dataclass
class VideoInfo:
    """Technical metadata collected while decoding a video."""

    video_id: str
    filename: str
    native_fps: float
    frame_count_header: int
    frames_decoded: int
    frames_sampled: int
    width: int
    height: int
    duration_s: float
    max_pos_msec_drift_s: float

    def to_dict(self) -> dict:
        return asdict(self)


def list_videos(videos_dir: Path) -> list[Path]:
    """Return sorted video paths under videos_dir and enforce unique video IDs."""
    if not videos_dir.exists() or not videos_dir.is_dir():
        raise FileNotFoundError(f"Videos directory not found: {videos_dir}")

    paths = sorted(
        (
            p
            for p in videos_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
        ),
        key=lambda p: (p.stem, p.name),
    )
    if not paths:
        raise FileNotFoundError(
            f"No supported video files ({sorted(SUPPORTED_VIDEO_EXTENSIONS)}) in {videos_dir}"
        )

    seen_ids: dict[str, Path] = {}
    for p in paths:
        if p.stem in seen_ids:
            raise ValueError(
                f"Duplicate video_id '{p.stem}' from {seen_ids[p.stem].name} and {p.name}"
            )
        seen_ids[p.stem] = p
    return paths


def _resolve_timestamp_s(
    frame_idx: int,
    native_fps: float,
    pos_msec: float,
    last_time_s: float,
) -> tuple[float, float | None, float]:
    """Return (chosen_time_s, pos_msec_s_if_valid, drift_vs_fps_s)."""
    fps_time_s = (frame_idx / native_fps) if native_fps > 0 else 0.0
    pos_s: float | None = None
    if math.isfinite(pos_msec) and pos_msec >= 0.0:
        pos_s = pos_msec / 1000.0

    # Prefer CAP_PROP_POS_MSEC when it is valid and strictly monotonic after frame 0;
    # fall back to frame_idx / native_fps for frame 0 or containers with broken PTS.
    if frame_idx == 0:
        chosen = 0.0 if (pos_s is None or pos_s < 0.05) else pos_s
    elif pos_s is not None and pos_s > last_time_s:
        chosen = pos_s
    else:
        chosen = max(fps_time_s, last_time_s)

    drift_s = abs(pos_s - fps_time_s) if (pos_s is not None and native_fps > 0) else 0.0
    return chosen, pos_s, drift_s


def iter_sampled_frames(
    video_path: Path,
    target_fps: float = 1.0,
) -> tuple[Iterator[tuple[FrameRecord, Image.Image]], VideoInfo]:
    """Stream uniformly sampled RGB PIL frames from a video using grab/retrieve.

    Uses a single forward demux pass with grab() on skipped frames and retrieve()
    only on sampled frames to keep decoding fast and timestamps faithful to the MP4.
    """
    if target_fps <= 0:
        raise ValueError(f"target_fps must be positive, got {target_fps}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {video_path}")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count_header = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration_est = (frame_count_header / native_fps) if native_fps > 0 else 0.0

    info = VideoInfo(
        video_id=video_path.stem,
        filename=video_path.name,
        native_fps=round(native_fps, 4),
        frame_count_header=frame_count_header,
        frames_decoded=0,
        frames_sampled=0,
        width=width,
        height=height,
        duration_s=round(duration_est, 4),
        max_pos_msec_drift_s=0.0,
    )

    step_s = 1.0 / target_fps

    def _gen() -> Iterator[tuple[FrameRecord, Image.Image]]:
        frame_idx = 0
        next_sample_k = 0
        last_time_s = -1.0
        max_drift_s = 0.0
        try:
            while True:
                grabbed = cap.grab()
                if not grabbed:
                    break

                # Estimate timestamp before retrieve to decide whether to decode pixels.
                est_pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                est_time_s = (
                    est_pos_msec / 1000.0
                    if (math.isfinite(est_pos_msec) and est_pos_msec >= 0.0 and frame_idx > 0)
                    else (frame_idx / native_fps if native_fps > 0 else 0.0)
                )

                target_time_s = next_sample_k * step_s
                if frame_idx == 0 or est_time_s >= target_time_s - 1e-6:
                    ok, frame_bgr = cap.retrieve()
                    if not ok or frame_bgr is None:
                        raise RuntimeError(
                            f"Failed to retrieve frame {frame_idx} from {video_path}"
                        )
                    pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                    chosen_time_s, pos_s, drift_s = _resolve_timestamp_s(
                        frame_idx=frame_idx,
                        native_fps=native_fps,
                        pos_msec=pos_msec,
                        last_time_s=last_time_s,
                    )
                    max_drift_s = max(max_drift_s, drift_s)
                    last_time_s = chosen_time_s

                    # Advance target counter past chosen_time_s to avoid duplicate samples.
                    while next_sample_k * step_s <= chosen_time_s + 1e-6:
                        next_sample_k += 1

                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    pil_image = Image.fromarray(frame_rgb)
                    info.frames_sampled += 1
                    yield (
                        FrameRecord(
                            video_id=info.video_id,
                            frame_idx=frame_idx,
                            time_s=chosen_time_s,
                            pos_msec_s=pos_s,
                        ),
                        pil_image,
                    )

                frame_idx += 1
        finally:
            info.frames_decoded = frame_idx
            info.max_pos_msec_drift_s = round(max_drift_s, 4)
            if last_time_s >= 0.0 and native_fps > 0:
                info.duration_s = round(max(info.duration_s, frame_idx / native_fps), 4)
            cap.release()

    return _gen(), info


def extract_frame_at_time(video_path: Path, time_s: float) -> tuple[Image.Image, float]:
    """Extract the frame closest to time_s (seconds) from video_path for visualization."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {video_path}")
    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        target_idx = max(0, int(round(time_s * native_fps))) if native_fps > 0 else 0
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            # Fallback to exact sequential walk if random seek fails on the codec.
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            last_good = None
            idx = 0
            while True:
                ok_seq, f_seq = cap.read()
                if not ok_seq or f_seq is None:
                    break
                last_good = f_seq
                if idx >= target_idx:
                    break
                idx += 1
            if last_good is None:
                raise RuntimeError(f"Could not read frame near {time_s}s from {video_path}")
            frame_bgr = last_good
            actual_time = (idx / native_fps) if native_fps > 0 else time_s
        else:
            pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            actual_time = (
                pos_msec / 1000.0
                if (math.isfinite(pos_msec) and pos_msec >= 0.0)
                else (target_idx / native_fps if native_fps > 0 else time_s)
            )
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb), actual_time
    finally:
        cap.release()
