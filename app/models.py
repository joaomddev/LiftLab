"""Pydantic models for request/response validation."""

from enum import Enum
from typing import Optional, List
from pydantic import BaseModel, Field, model_validator, field_validator


class TrackingDirection(str, Enum):
    FORWARD = "forward"
    BOTH = "both"


class OverlayType(str, Enum):
    POINTS = "points"
    LINE = "line"
    BOTH = "both"


class TrackingMetadata(BaseModel):
    """Metadata for tracking request."""
    seed_x: int = Field(..., ge=0, description="X coordinate of seed point in pixels")
    seed_y: int = Field(..., ge=0, description="Y coordinate of seed point in pixels")
    seed_time_ms: Optional[int] = Field(None, ge=0, description="Timestamp in milliseconds where seed point was selected")
    seed_frame: Optional[int] = Field(None, ge=0, description="Frame index where seed point was selected")
    direction: TrackingDirection = Field(default=TrackingDirection.BOTH, description="Tracking direction")
    overlay: OverlayType = Field(default=OverlayType.BOTH, description="Type of overlay to draw")
    smoothing: bool = Field(default=True, description="Apply temporal smoothing to trajectory")
    output_fps: Optional[float] = Field(None, gt=0, description="Output video FPS (keep original if not specified)")
    max_duration_sec: Optional[float] = Field(default=120.0, gt=0, le=300, description="Maximum video duration to process in seconds")

    @model_validator(mode='after')
    def check_seed_time_or_frame(self):
        if self.seed_time_ms is None and self.seed_frame is None:
            raise ValueError("Either seed_time_ms or seed_frame must be provided")
        return self


class FrameData(BaseModel):
    """Tracking data for a single frame."""
    frame: int = Field(..., description="Frame index")
    t_ms: float = Field(..., description="Timestamp in milliseconds")
    x: float = Field(..., description="X coordinate of tracked point")
    y: float = Field(..., description="Y coordinate of tracked point")
    confidence: float = Field(..., ge=0, le=1, description="Tracking confidence score")


class TrackingSummary(BaseModel):
    """Summary metrics for the tracking result."""
    total_travel_px: float = Field(..., description="Total distance traveled in pixels")
    max_vertical_displacement_px: float = Field(..., description="Maximum vertical displacement in pixels")
    max_horizontal_displacement_px: float = Field(..., description="Maximum horizontal displacement in pixels")
    tracking_success_rate: float = Field(..., ge=0, le=100, description="Percentage of frames successfully tracked")
    total_frames: int = Field(..., description="Total number of frames processed")
    tracked_frames: int = Field(..., description="Number of frames successfully tracked")


class TrackingResponse(BaseModel):
    """Response model for tracking endpoint."""
    success: bool = Field(..., description="Whether tracking was successful")
    message: str = Field(..., description="Status message")
    video_url: Optional[str] = Field(None, description="URL to download processed video")
    frames: List[FrameData] = Field(default_factory=list, description="Tracking data per frame")
    summary: Optional[TrackingSummary] = Field(None, description="Summary metrics")
    error: Optional[str] = Field(None, description="Error message if tracking failed")
    # Auto-detection info
    auto_detected: Optional[bool] = Field(None, description="Whether plate was auto-detected")
    detected_center_x: Optional[int] = Field(None, description="Detected plate center X")
    detected_center_y: Optional[int] = Field(None, description="Detected plate center Y")
    detected_radius: Optional[int] = Field(None, description="Detected plate radius")


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    opencv_version: str = Field(..., description="OpenCV version")


class BoundingBox(BaseModel):
    """Bounding box for detected object."""
    x: int = Field(..., description="X coordinate of top-left corner")
    y: int = Field(..., description="Y coordinate of top-left corner")
    width: int = Field(..., description="Width of bounding box")
    height: int = Field(..., description="Height of bounding box")


class DetectedPlate(BaseModel):
    """Detected weight plate."""
    center_x: int = Field(..., description="X coordinate of plate center")
    center_y: int = Field(..., description="Y coordinate of plate center")
    radius: int = Field(..., description="Radius of detected plate")
    confidence: float = Field(..., ge=0, le=1, description="Detection confidence")
    bbox: BoundingBox = Field(..., description="Bounding box of plate")


class SeedPoint(BaseModel):
    """Seed point for tracking."""
    x: int = Field(..., description="X coordinate")
    y: int = Field(..., description="Y coordinate")


class DetectionResponse(BaseModel):
    """Response model for detection endpoint."""
    success: bool = Field(..., description="Whether detection was successful")
    message: str = Field(..., description="Status message")
    frame_width: int = Field(..., description="Frame width in pixels")
    frame_height: int = Field(..., description="Frame height in pixels")
    frame_index: int = Field(..., description="Frame index analyzed")
    click_x: int = Field(..., description="X coordinate where user clicked")
    click_y: int = Field(..., description="Y coordinate where user clicked")
    detected: bool = Field(..., description="Whether a plate was detected at click point")
    plate: Optional[DetectedPlate] = Field(None, description="Detected plate info")
    seed_point: SeedPoint = Field(..., description="Recommended seed point for tracking")
    error: Optional[str] = Field(None, description="Error message if detection failed")


# Pose Estimation Models

class Landmark3D(BaseModel):
    """A single body landmark with full 3D coordinates."""
    name: str = Field(..., description="Landmark name (e.g., 'left_shoulder')")
    index: int = Field(..., description="MediaPipe landmark index (0-32)")
    # Normalized coordinates (0-1 range)
    x: float = Field(..., description="Normalized X coordinate (0-1, left to right)")
    y: float = Field(..., description="Normalized Y coordinate (0-1, top to bottom)")
    z: float = Field(..., description="Depth relative to hips (negative = closer to camera)")
    visibility: float = Field(..., ge=0, le=1, description="Visibility confidence (0-1)")
    # Pixel coordinates for 2D overlay
    pixel_x: int = Field(..., description="Pixel X coordinate")
    pixel_y: int = Field(..., description="Pixel Y coordinate")
    # World coordinates (meters, real-world scale when available)
    world_x: Optional[float] = Field(None, description="World X coordinate in meters")
    world_y: Optional[float] = Field(None, description="World Y coordinate in meters")
    world_z: Optional[float] = Field(None, description="World Z coordinate in meters")


class SkeletonBone(BaseModel):
    """A bone connection between two landmarks."""
    start_index: int = Field(..., description="Start landmark index")
    end_index: int = Field(..., description="End landmark index")
    start_name: str = Field(..., description="Start landmark name")
    end_name: str = Field(..., description="End landmark name")


class Skeleton3D(BaseModel):
    """Complete 3D skeleton data for frontend rendering."""
    landmarks: List[Landmark3D] = Field(default_factory=list, description="All body landmarks with 3D coordinates")
    bones: List[SkeletonBone] = Field(default_factory=list, description="Bone connections for rendering skeleton")
    # Metadata for proper scaling
    frame_width: int = Field(..., description="Original frame width in pixels")
    frame_height: int = Field(..., description="Original frame height in pixels")
    
    
class PoseLandmark(BaseModel):
    """A single body landmark (legacy, use Landmark3D for 3D rendering)."""
    name: str = Field(..., description="Landmark name (e.g., 'left_shoulder')")
    x: float = Field(..., description="Normalized X coordinate (0-1)")
    y: float = Field(..., description="Normalized Y coordinate (0-1)")
    z: float = Field(..., description="Relative depth")
    visibility: float = Field(..., ge=0, le=1, description="Visibility confidence")
    pixel_x: int = Field(..., description="Pixel X coordinate")
    pixel_y: int = Field(..., description="Pixel Y coordinate")


class PoseAngles(BaseModel):
    """Joint angles calculated from pose."""
    left_elbow: Optional[float] = Field(None, description="Left elbow angle in degrees")
    right_elbow: Optional[float] = Field(None, description="Right elbow angle in degrees")
    left_shoulder: Optional[float] = Field(None, description="Left shoulder angle in degrees")
    right_shoulder: Optional[float] = Field(None, description="Right shoulder angle in degrees")
    left_hip: Optional[float] = Field(None, description="Left hip angle in degrees")
    right_hip: Optional[float] = Field(None, description="Right hip angle in degrees")
    left_knee: Optional[float] = Field(None, description="Left knee angle in degrees")
    right_knee: Optional[float] = Field(None, description="Right knee angle in degrees")
    back_angle: Optional[float] = Field(None, description="Back/spine angle in degrees")


class PoseResponse(BaseModel):
    """Response model for pose estimation endpoint."""
    success: bool = Field(..., description="Whether pose estimation was successful")
    message: str = Field(..., description="Status message")
    frame_width: int = Field(..., description="Frame width in pixels")
    frame_height: int = Field(..., description="Frame height in pixels")
    frame_index: int = Field(..., description="Frame index analyzed")
    detected: bool = Field(..., description="Whether a body pose was detected")
    landmarks: List[PoseLandmark] = Field(default_factory=list, description="Body landmarks")
    angles: Optional[PoseAngles] = Field(None, description="Calculated joint angles")
    error: Optional[str] = Field(None, description="Error message if estimation failed")


class PoseVideoResponse(BaseModel):
    """Response model for pose video processing endpoint."""
    success: bool = Field(..., description="Whether processing was successful")
    message: str = Field(..., description="Status message")
    video_url: Optional[str] = Field(None, description="URL to download processed video")
    frames_processed: int = Field(..., description="Total frames processed")
    frames_with_pose: int = Field(..., description="Frames where pose was detected")
    pose_detection_rate: float = Field(..., description="Percentage of frames with pose")
    duration_sec: float = Field(..., description="Video duration in seconds")
    average_angles: Optional[PoseAngles] = Field(None, description="Average joint angles")
    error: Optional[str] = Field(None, description="Error message if processing failed")


# ============================================================
# AI Analysis Models
# ============================================================

class RepAnalysis(BaseModel):
    """AI analysis of a single repetition."""
    rep_number: int = Field(..., description="Rep number (1-based)")
    start_frame: Optional[int] = Field(None, description="Frame where rep starts")
    end_frame: Optional[int] = Field(None, description="Frame where rep ends")
    phase_eccentric_frames: Optional[List[int]] = Field(None, description="[start, end] frames of eccentric phase")
    phase_concentric_frames: Optional[List[int]] = Field(None, description="[start, end] frames of concentric phase")
    min_knee_angle: Optional[float] = Field(None, description="Minimum knee angle in degrees")
    min_hip_angle: Optional[float] = Field(None, description="Minimum hip angle in degrees")
    rom_degrees: Optional[float] = Field(None, description="Range of motion of primary joint in degrees")
    form_score: Optional[float] = Field(None, ge=0, le=10, description="Form score for this rep (0-10)")
    notes: List[str] = Field(default_factory=list, description="Specific feedback for this rep")


class AIAnalysis(BaseModel):
    """Complete AI-powered movement analysis."""
    exercise: Optional[str] = Field(None, description="Detected exercise name (Portuguese)")
    exercise_en: Optional[str] = Field(None, description="Detected exercise name (English)")
    confidence: Optional[float] = Field(None, ge=0, le=1, description="Classification confidence")
    total_reps: Optional[int] = Field(None, ge=0, description="Total repetitions counted")
    duration_sec: Optional[float] = Field(None, description="Exercise duration in seconds")
    tempo_avg_sec: Optional[float] = Field(None, description="Average seconds per rep")
    overall_score: Optional[float] = Field(None, ge=0, le=10, description="Overall form score (0-10)")
    overall_notes: Optional[str] = Field(None, description="General assessment")
    reps: List[RepAnalysis] = Field(default_factory=list, description="Per-rep analysis")
    strengths: List[str] = Field(default_factory=list, description="What the athlete does well")
    improvements: List[str] = Field(default_factory=list, description="What to improve")
    safety_flags: List[str] = Field(default_factory=list, description="Safety concerns")


class FullAnalysisResponse(BaseModel):
    """Response model for full analysis endpoint (tracking + pose combined)."""
    success: bool = Field(..., description="Whether processing was successful")
    message: str = Field(..., description="Status message")
    video_url: Optional[str] = Field(None, description="URL to download processed video")
    video_uploaded_to_b2: Optional[bool] = Field(None, description="Whether the processed video was uploaded to B2")
    
    # Tracking info
    tracking_success: bool = Field(default=False, description="Whether barbell tracking succeeded")
    auto_detected: Optional[bool] = Field(None, description="Whether plate was auto-detected")
    detected_center_x: Optional[int] = Field(None, description="Detected plate center X")
    detected_center_y: Optional[int] = Field(None, description="Detected plate center Y")
    detected_radius: Optional[int] = Field(None, description="Detected plate radius")
    total_travel_px: Optional[float] = Field(None, description="Total barbell travel in pixels")
    max_vertical_displacement_px: Optional[float] = Field(None, description="Max vertical displacement")
    max_horizontal_displacement_px: Optional[float] = Field(None, description="Max horizontal displacement")
    
    # Pose info
    frames_processed: int = Field(default=0, description="Total frames processed")
    frames_with_pose: int = Field(default=0, description="Frames where pose was detected")
    pose_detection_rate: float = Field(default=0, description="Percentage of frames with pose")
    duration_sec: float = Field(default=0, description="Video duration in seconds")
    average_angles: Optional[PoseAngles] = Field(None, description="Average joint angles")
    
    # 3D skeleton data for frontend rendering (per-frame data)
    skeleton_frames: List[Skeleton3D] = Field(default_factory=list, description="3D skeleton data for each frame (for frontend 3D rendering)")
    
    # AI-powered movement analysis (optional — requires OPENAI_API_KEY)
    ai_analysis: Optional[AIAnalysis] = Field(None, description="AI-powered exercise analysis: exercise ID, rep count, form score, coaching feedback")
    
    error: Optional[str] = Field(None, description="Error message if processing failed")


class BodyAnalysisResponse(BaseModel):
    """Response model for body analysis endpoint (full body pose, no tracking)."""
    success: bool = Field(..., description="Whether processing was successful")
    message: str = Field(..., description="Status message")
    video_url: Optional[str] = Field(None, description="URL to download processed video")
    video_uploaded_to_b2: Optional[bool] = Field(None, description="Whether the processed video was uploaded to B2")
    
    # Pose info
    frames_processed: int = Field(default=0, description="Total frames processed")
    frames_with_pose: int = Field(default=0, description="Frames where pose was detected")
    pose_detection_rate: float = Field(default=0, description="Percentage of frames with pose")
    duration_sec: float = Field(default=0, description="Video duration in seconds")
    average_angles: Optional[PoseAngles] = Field(None, description="Average joint angles")
    
    # 3D skeleton data for frontend rendering (per-frame data)
    skeleton_frames: List[Skeleton3D] = Field(default_factory=list, description="3D skeleton data for each frame (for frontend 3D rendering)")
    
    # AI-powered movement analysis (optional — requires OPENAI_API_KEY)
    ai_analysis: Optional[AIAnalysis] = Field(None, description="AI-powered exercise analysis: exercise ID, rep count, form score, coaching feedback")
    
    error: Optional[str] = Field(None, description="Error message if processing failed")


# ============================================================
# URL-based Analysis Request Models (Backblaze B2 flow)
# ============================================================

ALLOWED_CONTENT_TYPES = {
    "video/mp4",
    "video/quicktime",
    "video/webm",
    "video/x-msvideo",
    "video/x-matroska",
    "video/3gpp",
    "video/mp2t",
}


class AnalyzeFullUrlRequest(BaseModel):
    """Request model for /analyze/full/url — accepts a presigned video URL."""
    video_url: str = Field(..., description="Presigned S3/B2 download URL for the video")
    content_type: str = Field(default="video/mp4", description="MIME type of the video")
    seed_x: float = Field(..., ge=0, le=100, description="X position of barbell as % of video width (0–100)")
    seed_y: float = Field(..., ge=0, le=100, description="Y position of barbell as % of video height (0–100)")
    seed_frame: int = Field(default=0, ge=0, description="Frame index where the seed point was selected")
    show_angles: bool = Field(default=True, description="Overlay joint angles on the output video")
    show_body: bool = Field(default=True, description="Draw body skeleton on the video. When false, only the barbell path is rendered.")
    max_duration_sec: float = Field(default=30, gt=0, le=31, description="Maximum video duration to process (seconds)")
    auto_detect: bool = Field(default=True, description="Auto-detect barbell plate center")
    enable_ai: bool = Field(default=False, description="Enable AI exercise analysis")
    language: str = Field(default="en", description="Language for AI analysis output (en, pt, es, fr, de, it)")
    trim_start_sec: Optional[float] = Field(default=None, description="Start of trim range (seconds)")
    trim_end_sec: Optional[float] = Field(default=None, description="End of trim range (seconds)")
    result_upload_url: Optional[str] = Field(default=None, description="Presigned PUT URL where Railway should upload the processed video")

    @field_validator("content_type")
    @classmethod
    def validate_content_type(cls, v: str) -> str:
        if v not in ALLOWED_CONTENT_TYPES:
            raise ValueError(f"Unsupported content type: {v}. Allowed: {', '.join(sorted(ALLOWED_CONTENT_TYPES))}")
        return v

    @model_validator(mode="after")
    def validate_trim_range(self):
        if self.trim_start_sec is not None and self.trim_end_sec is not None:
            if self.trim_end_sec <= self.trim_start_sec:
                raise ValueError("trim_end_sec must be > trim_start_sec")
        elif (self.trim_start_sec is None) != (self.trim_end_sec is None):
            raise ValueError("Both trim_start_sec and trim_end_sec must be provided together, or both omitted")
        return self


class AnalyzeBodyUrlRequest(BaseModel):
    """Request model for /analyze/body/url — accepts a presigned video URL."""
    video_url: str = Field(..., description="Presigned S3/B2 download URL for the video")
    content_type: str = Field(default="video/mp4", description="MIME type of the video")
    show_angles: bool = Field(default=True, description="Overlay joint angles on the output video")
    max_duration_sec: float = Field(default=30, gt=0, le=31, description="Maximum video duration to process (seconds)")
    enable_ai: bool = Field(default=False, description="Enable AI exercise analysis")
    language: str = Field(default="en", description="Language for AI analysis output (en, pt, es, fr, de, it)")
    trim_start_sec: Optional[float] = Field(default=None, description="Start of trim range (seconds)")
    trim_end_sec: Optional[float] = Field(default=None, description="End of trim range (seconds)")
    result_upload_url: Optional[str] = Field(default=None, description="Presigned PUT URL where Railway should upload the processed video")

    @field_validator("content_type")
    @classmethod
    def validate_content_type(cls, v: str) -> str:
        if v not in ALLOWED_CONTENT_TYPES:
            raise ValueError(f"Unsupported content type: {v}. Allowed: {', '.join(sorted(ALLOWED_CONTENT_TYPES))}")
        return v

    @model_validator(mode="after")
    def validate_trim_range(self):
        if self.trim_start_sec is not None and self.trim_end_sec is not None:
            if self.trim_end_sec <= self.trim_start_sec:
                raise ValueError("trim_end_sec must be > trim_start_sec")
        elif (self.trim_start_sec is None) != (self.trim_end_sec is None):
            raise ValueError("Both trim_start_sec and trim_end_sec must be provided together, or both omitted")
        return self


# ============================================================
# Golf Swing Analysis Models
# ============================================================

class AnalyzeGolfUrlRequest(BaseModel):
    """Request model for /analyze/golf/url — golf swing analysis via presigned URL."""
    video_url: str = Field(..., description="Presigned S3/B2 download URL for the video")
    content_type: str = Field(default="video/mp4", description="MIME type of the video")
    show_angles: bool = Field(default=True, description="Overlay joint angles on the output video")
    show_body: bool = Field(default=True, description="Draw body skeleton on the video")
    max_duration_sec: float = Field(default=30, gt=0, le=31, description="Maximum video duration to process (seconds)")
    enable_ai: bool = Field(default=False, description="Enable AI swing analysis")
    language: str = Field(default="en", description="Language for AI analysis output (en, pt, es, fr, de, it)")
    trim_start_sec: Optional[float] = Field(default=None, description="Start of trim range (seconds)")
    trim_end_sec: Optional[float] = Field(default=None, description="End of trim range (seconds)")
    result_upload_url: Optional[str] = Field(default=None, description="Presigned PUT URL where Railway should upload the processed video")

    @field_validator("content_type")
    @classmethod
    def validate_content_type(cls, v: str) -> str:
        if v not in ALLOWED_CONTENT_TYPES:
            raise ValueError(f"Unsupported content type: {v}. Allowed: {', '.join(sorted(ALLOWED_CONTENT_TYPES))}")
        return v

    @model_validator(mode="after")
    def validate_trim_range(self):
        if self.trim_start_sec is not None and self.trim_end_sec is not None:
            if self.trim_end_sec <= self.trim_start_sec:
                raise ValueError("trim_end_sec must be > trim_start_sec")
        elif (self.trim_start_sec is None) != (self.trim_end_sec is None):
            raise ValueError("Both trim_start_sec and trim_end_sec must be provided together, or both omitted")
        return self


class GolfSwingPhase(BaseModel):
    """A single detected phase in the golf swing."""
    name: str = Field(..., description="Phase name: address, backswing, top, downswing, impact, follow_through, finish")
    start_frame: int = Field(..., description="Frame where this phase starts")
    end_frame: int = Field(..., description="Frame where this phase ends")
    duration_ms: float = Field(..., description="Phase duration in milliseconds")


class GolfSwingAngles(BaseModel):
    """Key angles measured during the golf swing."""
    # Address angles
    spine_angle_address: Optional[float] = Field(None, description="Spine tilt at address (degrees)")
    knee_flex_address: Optional[float] = Field(None, description="Knee flexion at address (degrees)")
    # Top of backswing
    shoulder_turn_top: Optional[float] = Field(None, description="Shoulder rotation at top of backswing (degrees)")
    hip_turn_top: Optional[float] = Field(None, description="Hip rotation at top of backswing (degrees)")
    left_arm_angle_top: Optional[float] = Field(None, description="Lead arm angle at top (degrees, 180=straight)")
    # Impact
    spine_angle_impact: Optional[float] = Field(None, description="Spine tilt at impact (degrees)")
    hip_turn_impact: Optional[float] = Field(None, description="Hip rotation at impact (degrees)")
    # General
    x_factor: Optional[float] = Field(None, description="Shoulder-hip rotation differential at top (degrees)")


class GolfSwingMetrics(BaseModel):
    """Computed metrics for the golf swing."""
    tempo_ratio: Optional[float] = Field(None, description="Backswing:Downswing time ratio (ideal ~3:1)")
    backswing_duration_ms: Optional[float] = Field(None, description="Backswing duration in ms")
    downswing_duration_ms: Optional[float] = Field(None, description="Downswing duration in ms")
    total_swing_duration_ms: Optional[float] = Field(None, description="Total swing time (address to finish) in ms")
    balance_score: Optional[float] = Field(None, ge=0, le=10, description="Balance/stability score (0-10)")
    hand_path_consistency: Optional[float] = Field(None, ge=0, le=10, description="Consistency of hand path (0-10)")


class GolfAnalysisResponse(BaseModel):
    """Response model for golf swing analysis."""
    success: bool = Field(..., description="Whether processing was successful")
    message: str = Field(..., description="Status message")
    video_url: Optional[str] = Field(None, description="URL to download processed video")
    video_uploaded_to_b2: Optional[bool] = Field(None, description="Whether the processed video was uploaded to B2")

    # Swing detection
    swing_detected: bool = Field(default=False, description="Whether a golf swing was detected")
    phases: List[GolfSwingPhase] = Field(default_factory=list, description="Detected swing phases")

    # Angles
    swing_angles: Optional[GolfSwingAngles] = Field(None, description="Key swing angles at critical positions")

    # Metrics
    swing_metrics: Optional[GolfSwingMetrics] = Field(None, description="Computed swing metrics (tempo, balance)")

    # Pose info (shared with other endpoints)
    frames_processed: int = Field(default=0, description="Total frames processed")
    frames_with_pose: int = Field(default=0, description="Frames where pose was detected")
    pose_detection_rate: float = Field(default=0, description="Percentage of frames with pose")
    duration_sec: float = Field(default=0, description="Video duration in seconds")
    average_angles: Optional[PoseAngles] = Field(None, description="Average joint angles across all frames")

    # 3D skeleton data
    skeleton_frames: List[Skeleton3D] = Field(default_factory=list, description="3D skeleton data for each frame")

    # AI analysis
    ai_analysis: Optional[AIAnalysis] = Field(None, description="AI-powered swing analysis")

    error: Optional[str] = Field(None, description="Error message if processing failed")
