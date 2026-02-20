"""Main processing pipeline for barbell tracking."""

import os
import uuid
import tempfile
from typing import Tuple, Optional
from pathlib import Path

import cv2

from .models import TrackingMetadata, TrackingResponse, FrameData, TrackingSummary, OverlayType
from .video_io import (
    VideoInfo, VideoWriter, validate_video_file, get_video_info,
    read_frames, ms_to_frame, save_temp_video, reencode_h264
)
from .tracker import BarbellTracker, TrackingResult, TrackerType
from .renderer import VideoRenderer, OverlayConfig


# Directory for output videos
OUTPUT_DIR = Path(tempfile.gettempdir()) / "barbell_tracker_output"
OUTPUT_DIR.mkdir(exist_ok=True)


class ProcessingError(Exception):
    """Exception raised during video processing."""
    pass


def process_video(
    video_path: str,
    metadata: TrackingMetadata,
    output_dir: Optional[Path] = None
) -> Tuple[TrackingResponse, Optional[str]]:
    """
    Main processing function for barbell tracking.
    
    Args:
        video_path: Path to input video file
        metadata: Tracking metadata from request
        output_dir: Directory for output files
        
    Returns:
        Tuple of (TrackingResponse, output_video_path)
    """
    if output_dir is None:
        output_dir = OUTPUT_DIR
    
    output_dir.mkdir(exist_ok=True)
    
    # Validate video
    is_valid, message, video_info = validate_video_file(
        video_path, 
        max_duration_sec=metadata.max_duration_sec or 120.0
    )
    
    if not is_valid or video_info is None:
        return TrackingResponse(
            success=False,
            message="Video validation failed",
            error=message
        ), None
    
    # Convert seed_time_ms to seed_frame if needed
    if metadata.seed_frame is not None:
        seed_frame = metadata.seed_frame
    else:
        seed_frame = ms_to_frame(metadata.seed_time_ms, video_info.fps)
    
    # Validate seed frame
    if seed_frame < 0 or seed_frame >= video_info.frame_count:
        return TrackingResponse(
            success=False,
            message="Invalid seed frame",
            error=f"Seed frame {seed_frame} is out of range [0, {video_info.frame_count})"
        ), None
    
    # Validate seed point
    if metadata.seed_x >= video_info.width or metadata.seed_y >= video_info.height:
        return TrackingResponse(
            success=False,
            message="Invalid seed point",
            error=f"Seed point ({metadata.seed_x}, {metadata.seed_y}) is outside video dimensions ({video_info.width}x{video_info.height})"
        ), None
    
    # Initialize tracker
    tracker = BarbellTracker(
        tracker_type=TrackerType.CSRT,
        roi_size=120,
        confidence_threshold=0.3,
        use_refinement=True,
        smoothing=metadata.smoothing,
        smoothing_window=5
    )
    
    # Perform tracking
    if metadata.direction == "forward":
        tracking_result = tracker.track_forward(
            video_path,
            video_info,
            metadata.seed_x,
            metadata.seed_y,
            seed_frame
        )
    else:  # "both"
        tracking_result = tracker.track_bidirectional(
            video_path,
            video_info,
            metadata.seed_x,
            metadata.seed_y,
            seed_frame
        )
    
    if not tracking_result.success:
        return TrackingResponse(
            success=False,
            message="Tracking failed",
            error=tracking_result.error_message
        ), None
    
    # Check if we got any valid tracks
    valid_points = tracking_result.valid_points
    if len(valid_points) < 2:
        return TrackingResponse(
            success=False,
            message="Tracking failed",
            error="Could not track barbell for more than 1 frame"
        ), None
    
    # Render output video
    output_filename = f"tracked_{uuid.uuid4().hex[:8]}.mp4"
    output_path = str(output_dir / output_filename)
    
    try:
        render_output_video(
            video_path,
            output_path,
            video_info,
            tracking_result,
            metadata
        )
    except Exception as e:
        return TrackingResponse(
            success=False,
            message="Video rendering failed",
            error=str(e)
        ), None
    
    # Build response
    frames_data = [
        FrameData(
            frame=p.frame_idx,
            t_ms=p.timestamp_ms,
            x=p.x,
            y=p.y,
            confidence=p.confidence
        )
        for p in tracking_result.points
    ]
    
    metrics = tracking_result.compute_metrics()
    summary = TrackingSummary(
        total_travel_px=metrics["total_travel_px"],
        max_vertical_displacement_px=metrics["max_vertical_displacement_px"],
        max_horizontal_displacement_px=metrics["max_horizontal_displacement_px"],
        tracking_success_rate=metrics["tracking_success_rate"],
        total_frames=len(tracking_result.points),
        tracked_frames=len(valid_points)
    )
    
    response = TrackingResponse(
        success=True,
        message="Tracking completed successfully",
        video_url=f"/download/{output_filename}",
        frames=frames_data,
        summary=summary
    )
    
    return response, output_path


def render_output_video(
    input_path: str,
    output_path: str,
    video_info: VideoInfo,
    tracking_result: TrackingResult,
    metadata: TrackingMetadata
) -> None:
    """
    Render output video with tracking overlays.
    
    Args:
        input_path: Path to input video
        output_path: Path for output video
        video_info: Video metadata
        tracking_result: Tracking result with points
        metadata: Request metadata
    """
    # Determine output FPS
    output_fps = metadata.output_fps or video_info.fps
    
    # Initialize renderer - only line, no text overlays
    renderer = VideoRenderer(
        overlay_type=metadata.overlay,
        config=OverlayConfig(
            show_frame_info=False,  # No frame/time text
            show_bbox=False,
            trail_fade=True,
            show_watermark=True  # Athlifyr watermark on bottom right
        )
    )
    
    # Get frame range from tracking result
    if tracking_result.points:
        start_frame = min(p.frame_idx for p in tracking_result.points)
        end_frame = max(p.frame_idx for p in tracking_result.points) + 1
    else:
        start_frame = 0
        end_frame = video_info.frame_count
    
    # Write output video (raw frames via OpenCV)
    with VideoWriter(output_path, video_info.width, video_info.height, output_fps) as writer:
        for frame_idx, frame in read_frames(input_path, start_frame, end_frame):
            # Render overlays
            output_frame = renderer.render_frame(frame, frame_idx, tracking_result)
            writer.write_frame(output_frame)

    # Re-encode to H.264 Baseline + faststart for universal browser/mobile support
    reencode_h264(output_path, output_path)


def cleanup_old_files(output_dir: Path, max_age_hours: float = 1.0) -> int:
    """
    Clean up old output files.

    Args:
        output_dir: Directory to clean
        max_age_hours: Maximum age in hours (ignored — uses VIDEO_RETENTION_SEC env var
                       or the value passed via the seconds-based internal constant)

    Returns:
        Number of files deleted
    """
    import time
    import os

    # Retention in seconds — configurable via env var, default 60s (1 minute)
    retention_sec = int(os.getenv("VIDEO_RETENTION_SEC", "60"))
    current_time = time.time()

    deleted = 0
    # Match all generated video patterns (full_*, body_*, tracked_* for legacy)
    patterns = ["full_*.mp4", "body_*.mp4", "tracked_*.mp4"]
    for pattern in patterns:
        for file_path in output_dir.glob(pattern):
            try:
                age = current_time - file_path.stat().st_mtime
                if age > retention_sec:
                    file_path.unlink()
                    deleted += 1
            except Exception:
                pass

    return deleted
