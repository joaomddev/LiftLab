"""Video I/O utilities for reading and writing video files."""

import os
import shutil
import subprocess
import tempfile
from typing import Tuple, Optional, Generator
from dataclasses import dataclass

import cv2
import httpx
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
    import os as _os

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

    # Reject resolutions above the configured maximum to prevent OOM on the server.
    max_dim = int(_os.getenv("MAX_VIDEO_DIMENSION", "1080"))
    longest_side = max(info.width, info.height)
    if longest_side > max_dim * 4:
        # Hard block for extreme resolutions (e.g. 8K) that would certainly OOM.
        return (
            False,
            f"Resolução demasiado elevada ({info.width}×{info.height}). "
            f"Máximo suportado: {max_dim * 4}px no lado maior. "
            f"Por favor redimensiona o vídeo antes de enviar.",
            None,
        )

    if info.duration_sec > max_duration_sec + 1.0:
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


def reencode_h264(input_path: str, output_path: str, max_dimension: int = 1080) -> None:
    """
    Re-encode a video to H.264 (Baseline profile) with faststart for broad
    browser / mobile compatibility.

    Automatically downscales the video so that its longest side does not
    exceed *max_dimension* pixels (default 1080).  This prevents OOM kills
    on memory-constrained servers when 4K / vertical-4K footage is uploaded.
    Aspect ratio is always preserved; dimensions are rounded to the nearest
    even number (required by libx264 yuv420p).

    Uses ffmpeg under the hood. The input file is replaced by the re-encoded
    output when *input_path* == *output_path*; otherwise the re-encoded file
    is written to *output_path* directly.

    Args:
        input_path:     Path to the source video (any codec).
        output_path:    Destination path for the H.264 MP4.
        max_dimension:  Maximum pixels on the longest side (default 1080).
                        Override via MAX_VIDEO_DIMENSION env var.

    Raises:
        VideoWriteError: If ffmpeg is not found or exits with a non-zero code.
    """
    import os as _os
    max_dimension = int(_os.getenv("MAX_VIDEO_DIMENSION", str(max_dimension)))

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

    # Scale filter: shrink if the longest side exceeds max_dimension.
    # `scale='if(gt(iw\,ih),min(iw\,D),-2):if(gt(iw\,ih),-2,min(ih\,D))'`
    # simplifies to: scale w/h to max_dimension on the longer axis, keep
    # the other axis proportional and divisible by 2.
    D = max_dimension
    scale_filter = (
        f"scale='if(gt(iw,ih),min(iw,{D}),-2):"
        f"if(gt(iw,ih),-2,min(ih,{D}))'"
    )

    cmd = [
        ffmpeg_bin,
        "-y",                    # overwrite without asking
        "-i", input_path,
        "-vf", scale_filter,     # downscale to max 1080p on longest side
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


def downscale_if_needed(input_path: str, max_dimension: int = 1080) -> str:
    """
    Downscale the video to at most *max_dimension* pixels on its longest side
    using ffmpeg, **only if the source exceeds that limit**.

    This must be called on the raw upload *before* OpenCV / MediaPipe process
    the video — processing 4K frames frame-by-frame causes OOM on the server.

    Args:
        input_path:    Path to the uploaded video.
        max_dimension: Max pixels on the longest side (default 1080).
                       Override via MAX_VIDEO_DIMENSION env var.

    Returns:
        - *input_path* unchanged if the video is already small enough.
        - Path to a new temp file with the downscaled video otherwise.
          The caller is responsible for deleting this temp file when done.
    """
    max_dimension = int(os.getenv("MAX_VIDEO_DIMENSION", str(max_dimension)))

    # Read current dimensions without decoding all frames
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        return input_path  # can't read — let the normal pipeline fail gracefully
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if max(w, h) <= max_dimension:
        return input_path  # already small enough — nothing to do

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        return input_path  # ffmpeg unavailable — fall through, will OOM or error later

    fd, out_path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)

    D = max_dimension
    scale_filter = (
        f"scale='if(gt(iw,ih),min(iw,{D}),-2):"
        f"if(gt(iw,ih),-2,min(ih,{D}))'"
    )

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i", input_path,
        "-vf", scale_filter,
        "-c:v", "libx264",
        "-profile:v", "baseline",
        "-level", "3.1",
        "-pix_fmt", "yuv420p",
        "-preset", "ultrafast",  # speed over compression — this is a pre-process step
        "-crf", "23",
        "-an",
        "-movflags", "+faststart",
        out_path,
    ]

    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    if result.returncode != 0:
        # Downscale failed — clean up and fall back to original (will likely OOM, but at least we tried)
        try:
            os.unlink(out_path)
        except Exception:
            pass
        return input_path

    return out_path


def compress_if_needed(input_path: str, max_size_bytes: int = 100 * 1024 * 1024) -> str:
    """
    Re-encode the video with a higher CRF (lower quality / smaller file) if it
    exceeds *max_size_bytes*, so the upload size limit is never hit.

    The compressed file is written to a new temp path.  The caller is
    responsible for deleting it when done (just like ``downscale_if_needed``).

    Args:
        input_path:     Path to the uploaded video file.
        max_size_bytes: Byte threshold above which compression is triggered
                        (default 100 MB, matches MAX_FILE_SIZE in main.py).

    Returns:
        - *input_path* unchanged if the file is already small enough.
        - Path to a new temp .mp4 file otherwise (caller must delete).
    """
    try:
        file_size = os.path.getsize(input_path)
    except OSError:
        return input_path  # can't stat — fall through

    if file_size <= max_size_bytes:
        return input_path  # already small enough

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        return input_path  # no ffmpeg — fall through

    fd, out_path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)

    # CRF 28 gives a good size reduction while keeping reasonable quality.
    # scale filter: keep within 1080p on the longest side (same as downscale_if_needed).
    max_dimension = int(os.getenv("MAX_VIDEO_DIMENSION", "1080"))
    scale_filter = (
        f"scale='if(gt(iw,ih),min(iw,{max_dimension}),-2):"
        f"if(gt(iw,ih),-2,min(ih,{max_dimension}))'"
    )

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i", input_path,
        "-vf", scale_filter,
        "-c:v", "libx264",
        "-profile:v", "baseline",
        "-level", "3.1",
        "-pix_fmt", "yuv420p",
        "-preset", "fast",
        "-crf", "28",          # higher CRF = smaller file
        "-an",                 # drop audio (not needed for analysis)
        "-movflags", "+faststart",
        out_path,
    ]

    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
    if result.returncode != 0:
        try:
            os.unlink(out_path)
        except Exception:
            pass
        return input_path  # compression failed — return original (will hit size check)

    return out_path


# ============================================================
# URL-based video download, trim, and transcode
# ============================================================

CONTENT_TYPE_TO_EXT = {
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/webm": ".webm",
    "video/x-msvideo": ".avi",
    "video/x-matroska": ".mkv",
    "video/3gpp": ".3gp",
    "video/mp2t": ".ts",
}


async def download_video_from_url(
    video_url: str,
    content_type: str = "video/mp4",
    max_size_bytes: int = 500 * 1024 * 1024,
    timeout_sec: float = 120.0,
) -> str:
    """
    Download a video from a presigned URL to a temporary file.

    Args:
        video_url:      Presigned S3/B2 URL (GET, no auth headers needed).
        content_type:   MIME type — used to choose the temp file extension.
        max_size_bytes: Hard limit; raises HTTPException(400) if exceeded.
        timeout_sec:    Total HTTP timeout for the download.

    Returns:
        Absolute path to the downloaded temp file.  Caller must delete it.

    Raises:
        fastapi.HTTPException on download failure, timeout, or oversized file.
    """
    from fastapi import HTTPException  # local import to avoid circular dep

    suffix = CONTENT_TYPE_TO_EXT.get(content_type, ".mp4")

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_sec, connect=30.0),
            follow_redirects=True,
        ) as client:
            async with client.stream("GET", video_url) as response:
                if response.status_code != 200:
                    raise HTTPException(
                        status_code=502,
                        detail=f"Failed to download video from URL: HTTP {response.status_code}",
                    )

                # Check Content-Length header when available
                content_length = response.headers.get("content-length")
                if content_length and int(content_length) > max_size_bytes:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Video exceeds {max_size_bytes // (1024 * 1024)} MB limit",
                    )

                # Stream to a temp file, enforcing the size limit as we go
                fd, tmp_path = tempfile.mkstemp(suffix=suffix)
                try:
                    total = 0
                    async for chunk in response.aiter_bytes(chunk_size=65_536):
                        total += len(chunk)
                        if total > max_size_bytes:
                            os.close(fd)
                            os.unlink(tmp_path)
                            raise HTTPException(
                                status_code=400,
                                detail=f"Video exceeds {max_size_bytes // (1024 * 1024)} MB limit",
                            )
                        os.write(fd, chunk)
                finally:
                    os.close(fd)

                return tmp_path

    except HTTPException:
        raise
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Video download timeout")
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to download video from URL: {exc}",
        )


def trim_video(input_path: str, start_sec: float, end_sec: float) -> str:
    """
    Trim a video to [start_sec, end_sec] using ffmpeg (stream copy, fast).

    Returns the path to a new temp file with the trimmed segment.
    The caller is responsible for deleting it.

    Raises:
        VideoWriteError if ffmpeg is missing or fails.
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise VideoWriteError("ffmpeg not found — cannot trim video")

    fd, out_path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)

    duration = end_sec - start_sec

    cmd = [
        ffmpeg_bin,
        "-y",
        "-ss", str(start_sec),
        "-i", input_path,
        "-t", str(duration),
        "-c", "copy",           # stream copy — no re-encode, very fast
        "-movflags", "+faststart",
        "-avoid_negative_ts", "make_zero",
        out_path,
    ]

    try:
        result = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60,
        )
    except subprocess.TimeoutExpired:
        try:
            os.unlink(out_path)
        except Exception:
            pass
        raise VideoWriteError("ffmpeg timed out during trim")

    if result.returncode != 0:
        stderr_text = result.stderr.decode("utf-8", errors="replace")[-2000:]
        try:
            os.unlink(out_path)
        except Exception:
            pass
        raise VideoWriteError(f"ffmpeg trim failed (exit {result.returncode}):\n{stderr_text}")

    return out_path


def transcode_webm_to_mp4(input_path: str) -> str:
    """
    Transcode a WebM (VP8/VP9) file to H.264 MP4 for OpenCV compatibility.

    Returns the path to a new temp MP4 file.
    The caller is responsible for deleting it.

    Raises:
        VideoWriteError if ffmpeg is missing or fails.
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise VideoWriteError("ffmpeg not found — cannot transcode WebM to MP4")

    fd, out_path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)

    max_dimension = int(os.getenv("MAX_VIDEO_DIMENSION", "1080"))
    scale_filter = (
        f"scale='if(gt(iw,ih),min(iw,{max_dimension}),-2):"
        f"if(gt(iw,ih),-2,min(ih,{max_dimension}))'"
    )

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i", input_path,
        "-vf", scale_filter,
        "-c:v", "libx264",
        "-profile:v", "baseline",
        "-level", "3.1",
        "-pix_fmt", "yuv420p",
        "-preset", "fast",
        "-crf", "23",
        "-an",
        "-movflags", "+faststart",
        out_path,
    ]

    try:
        result = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300,
        )
    except subprocess.TimeoutExpired:
        try:
            os.unlink(out_path)
        except Exception:
            pass
        raise VideoWriteError("ffmpeg timed out during WebM → MP4 transcode")

    if result.returncode != 0:
        stderr_text = result.stderr.decode("utf-8", errors="replace")[-2000:]
        try:
            os.unlink(out_path)
        except Exception:
            pass
        raise VideoWriteError(
            f"ffmpeg transcode failed (exit {result.returncode}):\n{stderr_text}"
        )

    return out_path


# ============================================================
# Upload processed result video to B2 via presigned PUT URL
# ============================================================

async def upload_result_to_b2(file_path: str, upload_url: str, timeout: float = 120.0) -> bool:
    """
    Upload a processed video to Backblaze B2 using a presigned PUT URL.

    Returns True if upload succeeded, False otherwise.
    """
    import logging
    _logger = logging.getLogger(__name__)
    try:
        file_size = os.path.getsize(file_path)
        _logger.info("Uploading result video to B2 (%d bytes)...", file_size)
        async with httpx.AsyncClient(timeout=timeout) as client:
            with open(file_path, "rb") as f:
                response = await client.put(
                    upload_url,
                    content=f,
                    headers={
                        "Content-Type": "video/mp4",
                        "Content-Length": str(file_size),
                    },
                )
            if response.status_code in (200, 201):
                _logger.info("Result video uploaded to B2 successfully")
                return True
            else:
                _logger.warning("B2 upload failed: HTTP %d — %s", response.status_code, response.text[:500])
                return False
    except Exception as e:
        _logger.warning("B2 upload failed (exception): %s", e)
        return False


# ============================================================
# Delete input video from B2 after processing (cleanup)
# ============================================================

def _get_b2_s3_client():
    """
    Create a boto3 S3 client for Backblaze B2 using env vars.
    Returns None if credentials are not configured.
    """
    import logging
    _logger = logging.getLogger(__name__)
    try:
        import boto3
        key_id = os.environ.get("B2_APPLICATION_KEY_ID", "")
        app_key = os.environ.get("B2_APPLICATION_KEY", "")
        bucket_url = os.environ.get("B2_BUCKET_URL", "")
        if not key_id or not app_key or not bucket_url:
            _logger.warning("B2 credentials not configured — skipping S3 client creation")
            return None
        # B2 S3-compatible endpoint: https://s3.{region}.backblazeb2.com
        # Derive from B2_BUCKET_URL (e.g. https://f003.backblazeb2.com → s3.us-east-005.backblazeb2.com)
        # Or use the standard S3 endpoint for the region
        endpoint = os.environ.get("B2_S3_ENDPOINT", "https://s3.us-east-005.backblazeb2.com")
        return boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id=key_id,
            aws_secret_access_key=app_key,
        )
    except ImportError:
        _logger.warning("boto3 not installed — cannot delete from B2")
        return None
    except Exception as e:
        _logger.warning("Failed to create B2 S3 client: %s", e)
        return None


def delete_video_from_b2(video_url: str) -> bool:
    """
    Delete the input video from B2 after processing.

    Extracts the object key from the presigned download URL and deletes it
    using the B2 S3-compatible API.

    Returns True if deletion succeeded, False otherwise.
    """
    import logging
    _logger = logging.getLogger(__name__)
    try:
        from urllib.parse import urlparse
        parsed = urlparse(video_url)
        # The path is /{bucket}/{key} — strip the leading /bucket/ part
        path_parts = parsed.path.lstrip("/").split("/", 1)
        if len(path_parts) < 2:
            _logger.warning("Cannot extract object key from URL: %s", video_url)
            return False
        bucket_name = path_parts[0]
        object_key = path_parts[1]

        # Use env bucket name if it matches, otherwise use from URL
        env_bucket = os.environ.get("B2_BUCKET_NAME", "")
        if env_bucket:
            bucket_name = env_bucket

        client = _get_b2_s3_client()
        if client is None:
            return False

        _logger.info("Deleting input video from B2: bucket=%s key=%s", bucket_name, object_key)
        client.delete_object(Bucket=bucket_name, Key=object_key)
        _logger.info("Input video deleted from B2 successfully")
        return True
    except Exception as e:
        _logger.warning("Failed to delete input video from B2 (non-fatal): %s", e)
        return False
