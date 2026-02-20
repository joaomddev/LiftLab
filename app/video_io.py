"""Video I/O utilities for reading and writing video files."""

import os
import shutil
import subprocess
import tempfile
from typing import Tuple, Optional, Generator
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class VideoInfo:
    """Information about a video file."""
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    codec: str


class VideoReadError(Exception):
    """Exception raised when video cannot be read."""
    pass


class VideoWriteError(Exception):
    """Exception raised when video cannot be written."""
    pass


def get_video_info(video_path: str) -> VideoInfo:
    """
    Extract video metadata.
    
    Args:
        video_path: Path to the video file
        
    Returns:
        VideoInfo object with video metadata
        
    Raises:
        VideoReadError: If video cannot be opened or read
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise VideoReadError(f"Cannot open video file: {video_path}")
    
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Get codec info
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)])
        
        if fps <= 0:
            fps = 30.0  # Default fallback
        
        duration_sec = frame_count / fps if fps > 0 else 0
        
        return VideoInfo(
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration_sec=duration_sec,
            codec=codec
        )
    finally:
        cap.release()


def read_frames(
    video_path: str,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    max_frames: Optional[int] = None
) -> Generator[Tuple[int, np.ndarray], None, None]:
    """
    Generator that yields frames from a video.
    
    Args:
        video_path: Path to the video file
        start_frame: First frame to read (0-indexed)
        end_frame: Last frame to read (exclusive), None for end of video
        max_frames: Maximum number of frames to read
        
    Yields:
        Tuple of (frame_index, frame_array)
        
    Raises:
        VideoReadError: If video cannot be read
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise VideoReadError(f"Cannot open video file: {video_path}")
    
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if end_frame is None:
            end_frame = total_frames
        else:
            end_frame = min(end_frame, total_frames)
        
        # Seek to start frame
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        frames_read = 0
        frame_idx = start_frame
        
        while frame_idx < end_frame:
            if max_frames is not None and frames_read >= max_frames:
                break
                
            ret, frame = cap.read()
            if not ret:
                break
            
            yield frame_idx, frame
            frame_idx += 1
            frames_read += 1
            
    finally:
        cap.release()


def read_frame_at(video_path: str, frame_idx: int) -> np.ndarray:
    """
    Read a specific frame from a video.
    
    Args:
        video_path: Path to the video file
        frame_idx: Frame index to read (0-indexed)
        
    Returns:
        Frame as numpy array (BGR format)
        
    Raises:
        VideoReadError: If frame cannot be read
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise VideoReadError(f"Cannot open video file: {video_path}")
    
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if frame_idx < 0 or frame_idx >= total_frames:
            raise VideoReadError(f"Frame index {frame_idx} out of range [0, {total_frames})")
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        
        if not ret:
            raise VideoReadError(f"Cannot read frame {frame_idx}")
        
        return frame
    finally:
        cap.release()


class VideoWriter:
    """Context manager for writing video files."""
    
    def __init__(
        self,
        output_path: str,
        width: int,
        height: int,
        fps: float,
        codec: str = "avc1"
    ):
        """
        Initialize video writer.
        
        Args:
            output_path: Path for output video
            width: Frame width
            height: Frame height
            fps: Frames per second
            codec: FourCC codec code (default: avc1 / H.264 for broad compatibility)
        """
        self.output_path = output_path
        self.width = width
        self.height = height
        self.fps = fps
        self.codec = codec
        self.writer: Optional[cv2.VideoWriter] = None
        self.frames_written = 0
    
    def __enter__(self) -> "VideoWriter":
        # Try codecs in order of compatibility preference:
        # avc1 (H.264) → mp4v (MPEG-4) → XVID
        codecs_to_try = [self.codec] + [c for c in ("avc1", "mp4v", "XVID") if c != self.codec]

        for codec in codecs_to_try:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            self.writer = cv2.VideoWriter(
                self.output_path,
                fourcc,
                self.fps,
                (self.width, self.height)
            )
            if self.writer.isOpened():
                break
            self.writer.release()
            self.writer = None

        if self.writer is None or not self.writer.isOpened():
            raise VideoWriteError(f"Cannot create video writer for {self.output_path}")
        
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.writer is not None:
            self.writer.release()
    
    def write_frame(self, frame: np.ndarray):
        """Write a frame to the video."""
        if self.writer is None:
            raise VideoWriteError("Video writer not initialized")
        
        # Ensure frame has correct dimensions
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height))
        
        self.writer.write(frame)
        self.frames_written += 1


def ms_to_frame(ms: float, fps: float) -> int:
    """Convert milliseconds to frame index."""
    return int((ms / 1000.0) * fps)


def frame_to_ms(frame_idx: int, fps: float) -> float:
    """Convert frame index to milliseconds."""
    return (frame_idx / fps) * 1000.0


def validate_video_file(file_path: str, max_duration_sec: float = 120.0) -> Tuple[bool, str, Optional[VideoInfo]]:
    """
    Validate a video file.
    
    Args:
        file_path: Path to the video file
        max_duration_sec: Maximum allowed duration in seconds
        
    Returns:
        Tuple of (is_valid, message, video_info)
    """
    if not os.path.exists(file_path):
        return False, "Video file does not exist", None
    
    try:
        info = get_video_info(file_path)
    except VideoReadError as e:
        return False, str(e), None
    
    if info.frame_count == 0:
        return False, "Video has no frames", None
    
    if info.width == 0 or info.height == 0:
        return False, "Invalid video dimensions", None
    
    if info.duration_sec > max_duration_sec:
        return False, f"Video duration ({info.duration_sec:.1f}s) exceeds maximum ({max_duration_sec}s)", None
    
    return True, "Video is valid", info


def save_temp_video(video_bytes: bytes, suffix: str = ".mp4") -> str:
    """
    Save video bytes to a temporary file.
    
    Args:
        video_bytes: Video file contents
        suffix: File extension
        
    Returns:
        Path to temporary file
    """
    fd, path = tempfile.mkstemp(suffix=suffix)
    try:
        os.write(fd, video_bytes)
    finally:
        os.close(fd)
    return path


def reencode_h264(input_path: str, output_path: str) -> None:
    """
    Re-encode a video to H.264 (Baseline profile) with faststart for broad
    browser / mobile compatibility.

    Uses ffmpeg under the hood. The input file is replaced by the re-encoded
    output when *input_path* == *output_path*; otherwise the re-encoded file
    is written to *output_path* directly.

    Args:
        input_path:  Path to the source video (any codec).
        output_path: Destination path for the H.264 MP4.

    Raises:
        VideoWriteError: If ffmpeg is not found or exits with a non-zero code.
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise VideoWriteError(
            "ffmpeg not found in PATH – cannot re-encode to H.264"
        )

    same_file = os.path.abspath(input_path) == os.path.abspath(output_path)

    # Write to a temp file first when src == dst to avoid clobbering
    if same_file:
        fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        final_path = tmp_path
    else:
        final_path = output_path

    cmd = [
        ffmpeg_bin,
        "-y",                    # overwrite without asking
        "-i", input_path,
        "-c:v", "libx264",
        "-profile:v", "baseline",
        "-level", "3.1",
        "-pix_fmt", "yuv420p",
        "-preset", "fast",
        "-crf", "23",
        "-an",                   # strip audio (none expected)
        "-movflags", "+faststart",
        final_path,
    ]

    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=300,
        )
    except subprocess.TimeoutExpired:
        raise VideoWriteError("ffmpeg timed out during H.264 re-encode")

    if result.returncode != 0:
        stderr_text = result.stderr.decode("utf-8", errors="replace")[-2000:]
        raise VideoWriteError(
            f"ffmpeg re-encode failed (exit {result.returncode}):\n{stderr_text}"
        )

    if same_file:
        shutil.move(tmp_path, output_path)
