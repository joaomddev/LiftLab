"""FastAPI application for barbell path tracking."""

import os
import json
import tempfile
from pathlib import Path
from typing import Optional

import cv2
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from .models import (
    TrackingMetadata, TrackingResponse, HealthResponse,
    TrackingDirection, OverlayType
)
from .processing import process_video, OUTPUT_DIR, cleanup_old_files


# Application metadata
APP_VERSION = "1.0.0"
APP_TITLE = "Barbell Path Tracker API"
APP_DESCRIPTION = """
API for tracking barbell path in side-view weightlifting videos.

## Features
- Track barbell position from a user-selected seed point
- Support for forward and bidirectional tracking
- Customizable overlay rendering
- Trajectory smoothing
- Comprehensive metrics calculation

## Usage
1. Upload a side-view video of a weightlifting exercise
2. Provide seed point coordinates where the barbell/plate is visible
3. Receive tracked video with path overlay and detailed metrics
"""

app = FastAPI(
    title=APP_TITLE,
    description=APP_DESCRIPTION,
    version=APP_VERSION
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Allowed video extensions
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
MAX_FILE_SIZE = 500 * 1024 * 1024  # 500 MB


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.
    
    Returns service status and version information.
    """
    return HealthResponse(
        status="healthy",
        version=APP_VERSION,
        opencv_version=cv2.__version__
    )


@app.post("/track", response_model=TrackingResponse)
async def track_barbell(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(..., description="Video file (mp4, mov, avi)"),
    seed_x: int = Form(..., ge=0, description="X coordinate of seed point"),
    seed_y: int = Form(..., ge=0, description="Y coordinate of seed point"),
    seed_time_ms: Optional[int] = Form(None, ge=0, description="Timestamp in ms"),
    seed_frame: Optional[int] = Form(None, ge=0, description="Frame index"),
    direction: str = Form("both", description="Tracking direction: 'forward' or 'both'"),
    overlay: str = Form("both", description="Overlay type: 'points', 'line', or 'both'"),
    smoothing: bool = Form(True, description="Apply trajectory smoothing"),
    output_fps: Optional[float] = Form(None, gt=0, description="Output video FPS"),
    max_duration_sec: Optional[float] = Form(120.0, gt=0, le=300, description="Max video duration")
):
    """
    Track barbell path in a video.
    
    ## Parameters
    - **video**: Video file (mp4, mov, avi, mkv, webm)
    - **seed_x**: X coordinate of the seed point on the barbell
    - **seed_y**: Y coordinate of the seed point on the barbell
    - **seed_time_ms**: Timestamp (ms) where seed point was selected (or use seed_frame)
    - **seed_frame**: Frame index where seed point was selected (or use seed_time_ms)
    - **direction**: "forward" (from seed to end) or "both" (full video)
    - **overlay**: "points", "line", or "both"
    - **smoothing**: Apply temporal smoothing to trajectory
    - **output_fps**: Output video FPS (default: same as input)
    - **max_duration_sec**: Maximum video duration to process (default: 120s)
    
    ## Returns
    JSON response with:
    - **video_url**: URL to download the rendered video
    - **frames**: Per-frame tracking data
    - **summary**: Tracking metrics
    """
    # Validate seed time or frame
    if seed_time_ms is None and seed_frame is None:
        raise HTTPException(
            status_code=400,
            detail="Either seed_time_ms or seed_frame must be provided"
        )
    
    # Validate file extension
    if video.filename:
        ext = Path(video.filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {ext}. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
            )
    
    # Validate direction and overlay enums
    try:
        direction_enum = TrackingDirection(direction.lower())
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid direction: {direction}. Use 'forward' or 'both'"
        )
    
    try:
        overlay_enum = OverlayType(overlay.lower())
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid overlay: {overlay}. Use 'points', 'line', or 'both'"
        )
    
    # Save uploaded video to temp file
    temp_video_path = None
    try:
        # Read video content
        content = await video.read()
        
        # Check file size
        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"File too large. Maximum size: {MAX_FILE_SIZE // (1024*1024)} MB"
            )
        
        # Save to temp file
        suffix = Path(video.filename).suffix if video.filename else ".mp4"
        fd, temp_video_path = tempfile.mkstemp(suffix=suffix)
        try:
            os.write(fd, content)
        finally:
            os.close(fd)
        
        # Create metadata
        metadata = TrackingMetadata(
            seed_x=seed_x,
            seed_y=seed_y,
            seed_time_ms=seed_time_ms,
            seed_frame=seed_frame,
            direction=direction_enum,
            overlay=overlay_enum,
            smoothing=smoothing,
            output_fps=output_fps,
            max_duration_sec=max_duration_sec
        )
        
        # Process video
        response, output_path = process_video(temp_video_path, metadata)
        
        # Schedule cleanup of old files
        background_tasks.add_task(cleanup_old_files, OUTPUT_DIR, 1.0)
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Processing error: {str(e)}"
        )
    finally:
        # Clean up temp input file
        if temp_video_path and os.path.exists(temp_video_path):
            try:
                os.unlink(temp_video_path)
            except Exception:
                pass


@app.get("/download/{filename}")
async def download_video(filename: str):
    """
    Download a processed video.
    
    ## Parameters
    - **filename**: Name of the processed video file
    
    ## Returns
    The video file as a download.
    """
    # Validate filename (prevent path traversal)
    if ".." in filename or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    
    file_path = OUTPUT_DIR / filename
    
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Video not found")
    
    return FileResponse(
        path=str(file_path),
        media_type="video/mp4",
        filename=filename
    )


@app.delete("/cleanup")
async def cleanup_videos():
    """
    Clean up old processed videos.
    
    Removes videos older than 1 hour.
    
    ## Returns
    Number of files deleted.
    """
    deleted = cleanup_old_files(OUTPUT_DIR, 1.0)
    return {"deleted": deleted}


# For running directly with uvicorn
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
