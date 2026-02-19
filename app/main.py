"""FastAPI application for barbell path tracking."""

import os
import json
import tempfile
from pathlib import Path
from typing import Optional

import cv2
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware

from .models import (
    TrackingMetadata, TrackingResponse, HealthResponse,
    TrackingDirection, OverlayType,
    DetectionResponse, DetectedPlate, BoundingBox, SeedPoint,
    PoseResponse, PoseLandmark, PoseAngles, PoseVideoResponse,
    FullAnalysisResponse
)
from .processing import process_video, OUTPUT_DIR, cleanup_old_files
from .detection import detect_plate_at_click, draw_detection_preview, find_circle_at_point
from .pose import estimate_pose, draw_pose_skeleton, draw_pose_simple, process_pose_video, process_full_analysis_video
from .tracker import BarbellTracker, TrackerType
from .video_io import validate_video_file, get_video_info, ms_to_frame


# Application metadata
APP_VERSION = "1.1.0"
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
    overlay: str = Form("line", description="Overlay type: 'points', 'line', or 'both'"),
    smoothing: bool = Form(True, description="Apply trajectory smoothing"),
    output_fps: Optional[float] = Form(None, gt=0, description="Output video FPS"),
    max_duration_sec: Optional[float] = Form(120.0, gt=0, le=300, description="Max video duration"),
    auto_detect: bool = Form(True, description="Auto-detect plate center from click point")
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
    - **auto_detect**: Use circle detection to find plate center (default: true)
    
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
        
        # Auto-detect plate center if enabled
        final_seed_x = seed_x
        final_seed_y = seed_y
        detected_radius = None
        
        if auto_detect:
            # Read the seed frame to detect plate
            cap = cv2.VideoCapture(temp_video_path)
            try:
                frame_idx = seed_frame if seed_frame is not None else 0
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                
                if ret and frame is not None:
                    # Use circle detection to find plate center
                    detected = find_circle_at_point(frame, seed_x, seed_y)
                    if detected:
                        final_seed_x = detected.center_x
                        final_seed_y = detected.center_y
                        detected_radius = detected.radius
            finally:
                cap.release()
        
        # Create metadata with detected or original coordinates
        metadata = TrackingMetadata(
            seed_x=final_seed_x,
            seed_y=final_seed_y,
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
        
        # Add auto-detection info to response
        if auto_detect and response.success:
            response.auto_detected = detected_radius is not None
            if detected_radius is not None:
                response.detected_center_x = final_seed_x
                response.detected_center_y = final_seed_y
                response.detected_radius = detected_radius
        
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


@app.post("/track/full", response_model=FullAnalysisResponse)
async def track_full_analysis(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(..., description="Video file (mp4, mov, avi)"),
    seed_x: int = Form(..., ge=0, description="X coordinate of seed point"),
    seed_y: int = Form(..., ge=0, description="Y coordinate of seed point"),
    seed_frame: Optional[int] = Form(0, ge=0, description="Frame index"),
    show_angles: bool = Form(True, description="Show angle values on video"),
    max_duration_sec: Optional[float] = Form(60.0, gt=0, le=120, description="Max video duration"),
    auto_detect: bool = Form(True, description="Auto-detect plate center from click point")
):
    """
    FULL ANALYSIS: Barbell tracking + Pose estimation combined! 🏋️🦴
    
    This endpoint combines both features in one video:
    - Golden barbell path line tracking the weight
    - Green neon skeleton with joint angles
    - Athlifyr watermark
    
    Perfect for Instagram-ready fitness analysis videos!
    
    ## Parameters
    - **video**: Video file (mp4, mov, avi, mkv, webm)
    - **seed_x**: X coordinate where you clicked on the barbell/plate
    - **seed_y**: Y coordinate where you clicked on the barbell/plate
    - **seed_frame**: Frame index where seed point was selected (default: 0)
    - **show_angles**: Show joint angle values on the video (default: true)
    - **max_duration_sec**: Maximum video duration to process (default: 60s)
    - **auto_detect**: Use circle detection to find plate center (default: true)
    
    ## Returns
    JSON response with:
    - **video_url**: URL to download the processed video
    - **tracking_success**: Whether barbell tracking worked
    - **pose_detection_rate**: Percentage of frames with pose detected
    - **average_angles**: Average joint angles throughout the video
    - **total_travel_px**: How far the barbell traveled
    """
    # Validate file extension
    if video.filename:
        ext = Path(video.filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {ext}. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
            )
    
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
        
        # Validate video
        is_valid, message, video_info = validate_video_file(
            temp_video_path,
            max_duration_sec=max_duration_sec or 60.0
        )
        
        if not is_valid or video_info is None:
            raise HTTPException(status_code=400, detail=f"Video validation failed: {message}")
        
        # Auto-detect plate center if enabled
        final_seed_x = seed_x
        final_seed_y = seed_y
        detected_radius = None
        
        if auto_detect:
            cap = cv2.VideoCapture(temp_video_path)
            try:
                frame_idx = seed_frame if seed_frame is not None else 0
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                
                if ret and frame is not None:
                    detected = find_circle_at_point(frame, seed_x, seed_y)
                    if detected:
                        final_seed_x = detected.center_x
                        final_seed_y = detected.center_y
                        detected_radius = detected.radius
            finally:
                cap.release()
        
        # Initialize tracker
        tracker = BarbellTracker(
            tracker_type=TrackerType.CSRT,
            roi_size=120,
            confidence_threshold=0.3,
            use_refinement=True,
            smoothing=True,
            smoothing_window=5
        )
        
        # Perform bidirectional tracking
        tracking_result = tracker.track_bidirectional(
            temp_video_path,
            video_info,
            final_seed_x,
            final_seed_y,
            seed_frame or 0
        )
        
        tracking_success = tracking_result.success and len(tracking_result.valid_points) >= 2
        
        # Generate output filename
        import uuid
        output_filename = f"full_{uuid.uuid4().hex[:8]}.mp4"
        output_path = str(OUTPUT_DIR / output_filename)
        
        # Process video with BOTH tracking and pose
        stats = process_full_analysis_video(
            input_path=temp_video_path,
            output_path=output_path,
            tracking_result=tracking_result if tracking_success else None,
            show_angles=show_angles,
            max_duration_sec=max_duration_sec or 60.0
        )
        
        # Build video URL
        video_url = f"/download/{output_filename}"
        
        # Convert average angles
        avg_angles = None
        if stats.get("average_angles"):
            avg_angles = PoseAngles(**stats["average_angles"])
        
        # Get tracking metrics
        tracking_metrics = stats.get("tracking_metrics", {})
        
        # Schedule cleanup
        background_tasks.add_task(cleanup_old_files, OUTPUT_DIR, 1.0)
        
        return FullAnalysisResponse(
            success=True,
            message=f"Full analysis complete! Tracking: {'✓' if tracking_success else '✗'}, Pose: {stats['pose_detection_rate']:.0f}%",
            video_url=video_url,
            tracking_success=tracking_success,
            auto_detected=detected_radius is not None if auto_detect else None,
            detected_center_x=final_seed_x if detected_radius else None,
            detected_center_y=final_seed_y if detected_radius else None,
            detected_radius=detected_radius,
            total_travel_px=tracking_metrics.get("total_travel_px"),
            max_vertical_displacement_px=tracking_metrics.get("max_vertical_displacement_px"),
            max_horizontal_displacement_px=tracking_metrics.get("max_horizontal_displacement_px"),
            frames_processed=stats["frames_processed"],
            frames_with_pose=stats["frames_with_pose"],
            pose_detection_rate=stats["pose_detection_rate"],
            duration_sec=stats["duration_sec"],
            average_angles=avg_angles
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Full analysis error: {str(e)}"
        )
    finally:
        if temp_video_path and os.path.exists(temp_video_path):
            try:
                os.unlink(temp_video_path)
            except Exception:
                pass


@app.post("/detect", response_model=DetectionResponse)
async def detect_barbell(
    video: UploadFile = File(..., description="Video file (mp4, mov, avi)"),
    click_x: int = Form(..., ge=0, description="X coordinate where user clicked"),
    click_y: int = Form(..., ge=0, description="Y coordinate where user clicked"),
    frame_index: Optional[int] = Form(None, ge=0, description="Frame index to analyze (default: 0)"),
    time_ms: Optional[int] = Form(None, ge=0, description="Timestamp in ms to analyze")
):
    """
    Detect weight plate at the point where user clicked.
    
    User clicks on the weight plate in their app, sends those coordinates here,
    and this endpoint finds the exact circle/plate and returns its center.
    
    ## Parameters
    - **video**: Video file (mp4, mov, avi, mkv, webm)
    - **click_x**: X coordinate where user clicked on the plate
    - **click_y**: Y coordinate where user clicked on the plate
    - **frame_index**: Frame index to analyze (default: 0 - first frame)
    - **time_ms**: Timestamp in ms to analyze (alternative to frame_index)
    
    ## Returns
    JSON response with:
    - **detected**: Whether a circular plate was found at click point
    - **plate**: Detected plate info (center, radius, bbox)
    - **seed_point**: The coordinates to use for tracking (plate center or click point)
    
    ## Usage
    1. User taps on the weight plate in your mobile app
    2. Send click_x, click_y along with video to this endpoint
    3. Use the returned seed_point.x and seed_point.y in /track endpoint
    """
    # Validate file extension
    if video.filename:
        ext = Path(video.filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {ext}. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
            )
    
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
        
        # Open video and get frame
        cap = cv2.VideoCapture(temp_video_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not open video file")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        
        # Determine which frame to analyze
        if frame_index is not None:
            target_frame = min(frame_index, total_frames - 1)
        elif time_ms is not None:
            target_frame = min(int((time_ms / 1000.0) * fps), total_frames - 1)
        else:
            # Default: first frame
            target_frame = 0
        
        # Seek to target frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ret, frame = cap.read()
        cap.release()
        
        if not ret or frame is None:
            raise HTTPException(status_code=400, detail="Could not read video frame")
        
        # Run detection at click point
        result = detect_plate_at_click(frame, click_x, click_y)
        
        # Build response
        plate = None
        if result["detected"] and result["plate"]:
            p = result["plate"]
            plate = DetectedPlate(
                center_x=p["center_x"],
                center_y=p["center_y"],
                radius=p["radius"],
                confidence=p["confidence"],
                bbox=BoundingBox(
                    x=p["bbox"]["x"],
                    y=p["bbox"]["y"],
                    width=p["bbox"]["width"],
                    height=p["bbox"]["height"]
                )
            )
        
        seed = SeedPoint(
            x=result["seed_point"]["x"],
            y=result["seed_point"]["y"]
        )
        
        if result["detected"]:
            message = f"Plate detected! Center at ({seed.x}, {seed.y}), radius {plate.radius}px"
        else:
            message = result.get("message", "No plate detected. Using click coordinates.")
        
        return DetectionResponse(
            success=True,
            message=message,
            frame_width=result["frame_width"],
            frame_height=result["frame_height"],
            frame_index=target_frame,
            click_x=click_x,
            click_y=click_y,
            detected=result["detected"],
            plate=plate,
            seed_point=seed
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Detection error: {str(e)}"
        )
    finally:
        # Clean up temp file
        if temp_video_path and os.path.exists(temp_video_path):
            try:
                os.unlink(temp_video_path)
            except Exception:
                pass


@app.post("/detect/preview")
async def detect_barbell_preview(
    video: UploadFile = File(..., description="Video file (mp4, mov, avi)"),
    click_x: int = Form(..., ge=0, description="X coordinate where user clicked"),
    click_y: int = Form(..., ge=0, description="Y coordinate where user clicked"),
    frame_index: Optional[int] = Form(None, ge=0, description="Frame index to analyze (default: 0)"),
    time_ms: Optional[int] = Form(None, ge=0, description="Timestamp in ms to analyze")
):
    """
    Detect weight plate and return a preview IMAGE showing the detection.
    
    Returns a JPEG image with:
    - Red X: where you clicked
    - Green circle: detected plate
    - Magenta dot: center of plate (seed point for tracking)
    
    ## Parameters
    - **video**: Video file (mp4, mov, avi, mkv, webm)
    - **click_x**: X coordinate where user clicked on the plate
    - **click_y**: Y coordinate where user clicked on the plate
    - **frame_index**: Frame index to analyze (default: 0)
    
    ## Returns
    JPEG image with detection visualization
    """
    from fastapi.responses import Response
    
    # Validate file extension
    if video.filename:
        ext = Path(video.filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {ext}. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
            )
    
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
        
        # Open video and get frame
        cap = cv2.VideoCapture(temp_video_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not open video file")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        
        # Determine which frame to analyze
        if frame_index is not None:
            target_frame = min(frame_index, total_frames - 1)
        elif time_ms is not None:
            target_frame = min(int((time_ms / 1000.0) * fps), total_frames - 1)
        else:
            target_frame = 0
        
        # Seek to target frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ret, frame = cap.read()
        cap.release()
        
        if not ret or frame is None:
            raise HTTPException(status_code=400, detail="Could not read video frame")
        
        # Detect plate at click point
        plate = find_circle_at_point(frame, click_x, click_y)
        
        # Draw visualization
        preview_frame = draw_detection_preview(frame, click_x, click_y, plate)
        
        # Encode as JPEG
        _, buffer = cv2.imencode('.jpg', preview_frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        
        return Response(
            content=buffer.tobytes(),
            media_type="image/jpeg",
            headers={
                "Content-Disposition": "inline; filename=detection_preview.jpg"
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Detection error: {str(e)}"
        )
    finally:
        # Clean up temp file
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


# ============================================================
# POSE ESTIMATION ENDPOINTS
# ============================================================

@app.post("/pose", response_model=PoseResponse)
async def analyze_pose(
    video: UploadFile = File(..., description="Video file (mp4, mov, avi)"),
    frame_index: Optional[int] = Form(None, ge=0, description="Frame index to analyze (default: 0)"),
    time_ms: Optional[int] = Form(None, ge=0, description="Timestamp in ms to analyze")
):
    """
    Analyze body pose in a video frame.
    
    Detects body landmarks and calculates joint angles for fitness analysis.
    Perfect for analyzing CrossFit movements, weightlifting form, etc.
    
    ## Parameters
    - **video**: Video file (mp4, mov, avi, mkv, webm)
    - **frame_index**: Frame index to analyze (default: 0 - first frame)
    - **time_ms**: Timestamp in ms to analyze (alternative to frame_index)
    
    ## Returns
    JSON response with:
    - **landmarks**: List of body landmarks with coordinates
    - **angles**: Calculated joint angles (elbow, shoulder, hip, knee, back)
    
    ## Landmarks Detected
    - Head: nose, ears
    - Upper body: shoulders, elbows, wrists
    - Core: hips
    - Lower body: knees, ankles, feet
    """
    # Validate file extension
    if video.filename:
        ext = Path(video.filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {ext}. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
            )
    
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
        
        # Open video
        cap = cv2.VideoCapture(temp_video_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not open video file")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Determine which frame to analyze
        if time_ms is not None:
            target_frame = int((time_ms / 1000.0) * fps)
        elif frame_index is not None:
            target_frame = frame_index
        else:
            target_frame = 0
        
        # Validate frame
        if target_frame >= frame_count:
            target_frame = frame_count - 1
        
        # Seek to frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ret, frame = cap.read()
        cap.release()
        
        if not ret or frame is None:
            raise HTTPException(status_code=400, detail="Could not read frame from video")
        
        # Estimate pose
        pose_result = estimate_pose(frame)
        
        # Convert to response
        landmarks = [
            PoseLandmark(
                name=lm.name,
                x=round(lm.x, 4),
                y=round(lm.y, 4),
                z=round(lm.z, 4),
                visibility=round(lm.visibility, 3),
                pixel_x=lm.pixel_x,
                pixel_y=lm.pixel_y
            )
            for lm in pose_result.landmarks
        ]
        
        angles = None
        if pose_result.angles:
            angles = PoseAngles(**{k: round(v, 1) for k, v in pose_result.angles.items()})
        
        return PoseResponse(
            success=True,
            message="Pose analysis complete" if pose_result.detected else "No pose detected",
            frame_width=width,
            frame_height=height,
            frame_index=target_frame,
            detected=pose_result.detected,
            landmarks=landmarks,
            angles=angles
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Pose estimation error: {str(e)}"
        )
    finally:
        if temp_video_path and os.path.exists(temp_video_path):
            try:
                os.unlink(temp_video_path)
            except Exception:
                pass


@app.post("/pose/preview")
async def pose_preview(
    video: UploadFile = File(..., description="Video file (mp4, mov, avi)"),
    frame_index: Optional[int] = Form(None, ge=0, description="Frame index to analyze (default: 0)"),
    time_ms: Optional[int] = Form(None, ge=0, description="Timestamp in ms to analyze"),
    show_angles: bool = Form(True, description="Show angle values on image")
):
    """
    Get a preview image with the skeleton overlay.
    
    Returns a JPEG image showing the detected pose skeleton.
    
    ## Parameters
    - **video**: Video file (mp4, mov, avi, mkv, webm)
    - **frame_index**: Frame index to analyze (default: 0 - first frame)
    - **time_ms**: Timestamp in ms to analyze (alternative to frame_index)
    - **show_angles**: Show joint angle values on the image
    
    ## Returns
    JPEG image with skeleton overlay.
    """
    # Validate file extension
    if video.filename:
        ext = Path(video.filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {ext}. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
            )
    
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
        
        # Open video
        cap = cv2.VideoCapture(temp_video_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not open video file")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Determine which frame to analyze
        if time_ms is not None:
            target_frame = int((time_ms / 1000.0) * fps)
        elif frame_index is not None:
            target_frame = frame_index
        else:
            target_frame = 0
        
        # Validate frame
        if target_frame >= frame_count:
            target_frame = frame_count - 1
        
        # Seek to frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ret, frame = cap.read()
        cap.release()
        
        if not ret or frame is None:
            raise HTTPException(status_code=400, detail="Could not read frame from video")
        
        # Estimate pose and draw
        pose_result = estimate_pose(frame)
        preview = draw_pose_skeleton(frame, pose_result, draw_angles=show_angles)
        
        # Encode as JPEG
        _, buffer = cv2.imencode('.jpg', preview, [cv2.IMWRITE_JPEG_QUALITY, 90])
        
        return Response(
            content=buffer.tobytes(),
            media_type="image/jpeg",
            headers={
                "X-Pose-Detected": str(pose_result.detected).lower(),
                "X-Frame-Index": str(target_frame)
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Pose preview error: {str(e)}"
        )
    finally:
        if temp_video_path and os.path.exists(temp_video_path):
            try:
                os.unlink(temp_video_path)
            except Exception:
                pass


@app.post("/pose/video", response_model=PoseVideoResponse)
async def pose_video(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(..., description="Video file (mp4, mov, avi)"),
    show_angles: bool = Form(False, description="Show angle values on video"),
    max_duration_sec: Optional[float] = Form(60.0, gt=0, le=120, description="Max video duration (seconds)")
):
    """
    Process entire video with pose estimation.
    
    Analyzes every frame and draws the skeleton/stick figure on each one.
    Perfect for form analysis in CrossFit, weightlifting, etc.
    
    ## Parameters
    - **video**: Video file (mp4, mov, avi, mkv, webm)
    - **show_angles**: Show joint angle values on the video (default: false)
    - **max_duration_sec**: Maximum video duration to process (default: 60s, max: 120s)
    
    ## Returns
    JSON response with:
    - **video_url**: URL to download the processed video with skeleton overlay
    - **frames_with_pose**: Number of frames where pose was detected
    - **pose_detection_rate**: Percentage of successful pose detection
    - **average_angles**: Average joint angles throughout the video
    
    ## Output Video
    The video will show:
    - Golden skeleton connecting all joints
    - Athlifyr watermark on bottom right
    - Optional: angle values for each joint
    """
    # Validate file extension
    if video.filename:
        ext = Path(video.filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {ext}. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
            )
    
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
        
        # Generate output filename
        import uuid
        output_filename = f"pose_{uuid.uuid4().hex[:8]}.mp4"
        output_path = str(OUTPUT_DIR / output_filename)
        
        # Process video with pose estimation
        stats = process_pose_video(
            input_path=temp_video_path,
            output_path=output_path,
            show_angles=show_angles,
            max_duration_sec=max_duration_sec or 60.0
        )
        
        # Build video URL
        video_url = f"/download/{output_filename}"
        
        # Convert average angles to PoseAngles model
        avg_angles = None
        if stats.get("average_angles"):
            avg_angles = PoseAngles(**stats["average_angles"])
        
        # Schedule cleanup
        background_tasks.add_task(cleanup_old_files, OUTPUT_DIR, 1.0)
        
        return PoseVideoResponse(
            success=True,
            message=f"Pose video processed successfully. {stats['frames_with_pose']}/{stats['frames_processed']} frames with pose detected.",
            video_url=video_url,
            frames_processed=stats["frames_processed"],
            frames_with_pose=stats["frames_with_pose"],
            pose_detection_rate=stats["pose_detection_rate"],
            duration_sec=stats["duration_sec"],
            average_angles=avg_angles
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Pose video processing error: {str(e)}"
        )
    finally:
        if temp_video_path and os.path.exists(temp_video_path):
            try:
                os.unlink(temp_video_path)
            except Exception:
                pass


# For running directly with uvicorn
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
