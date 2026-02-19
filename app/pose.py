"""Pose estimation module using MediaPipe for body landmark detection."""

import cv2
import numpy as np
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field
import mediapipe as mp


# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Athlifyr brand color (golden) - #f5c356 in BGR
ATHLIFYR_COLOR_BGR = (86, 195, 245)

# ============================================================
# SHARED VISUAL STYLE CONSTANTS - Consistent across all endpoints
# ============================================================

# Skeleton colors (BGR format)
SKELETON_LINE_COLOR = (57, 255, 20)      # Neon green for lines
SKELETON_JOINT_BORDER = (0, 255, 255)    # Yellow border for joint circles
SKELETON_JOINT_CENTER = (0, 0, 0)        # Black center fill
SKELETON_ANGLE_COLOR = (0, 255, 255)     # Yellow for angle text

# Skeleton dimensions
SKELETON_LINE_THICKNESS = 5              # Thick lines for visibility
SKELETON_JOINT_OUTER_MAJOR = 18          # Outer radius for major joints (hip, knee, shoulder)
SKELETON_JOINT_INNER_MAJOR = 12          # Inner radius for major joints
SKELETON_JOINT_OUTER_MINOR = 12          # Outer radius for minor joints (ankle, elbow, wrist)
SKELETON_JOINT_INNER_MINOR = 8           # Inner radius for minor joints
SKELETON_JOINT_DOT = 4                   # Center dot radius

# Angle label style
ANGLE_FONT = cv2.FONT_HERSHEY_SIMPLEX
ANGLE_FONT_SCALE = 1.1
ANGLE_FONT_THICKNESS = 3
ANGLE_DEGREE_RADIUS = 4

# Watermark style - MODERN & INSTAGRAMMABLE
WATERMARK_TEXT = "ATHLIFYR"              # ALL CAPS for modern look
WATERMARK_FONT = cv2.FONT_HERSHEY_DUPLEX # Cleaner, more modern font
WATERMARK_FONT_SCALE = 1.8               # Much bigger
WATERMARK_FONT_THICKNESS = 2             # Clean thickness (not too heavy)
WATERMARK_SHADOW_OFFSET = 3              # Shadow offset
WATERMARK_MARGIN = 25                    # Margin from edges


# Key landmarks for fitness/weightlifting analysis
# These are the most important for analyzing lifts
KEY_LANDMARKS = {
    # Head
    "nose": mp_pose.PoseLandmark.NOSE,
    "left_ear": mp_pose.PoseLandmark.LEFT_EAR,
    "right_ear": mp_pose.PoseLandmark.RIGHT_EAR,
    
    # Upper body
    "left_shoulder": mp_pose.PoseLandmark.LEFT_SHOULDER,
    "right_shoulder": mp_pose.PoseLandmark.RIGHT_SHOULDER,
    "left_elbow": mp_pose.PoseLandmark.LEFT_ELBOW,
    "right_elbow": mp_pose.PoseLandmark.RIGHT_ELBOW,
    "left_wrist": mp_pose.PoseLandmark.LEFT_WRIST,
    "right_wrist": mp_pose.PoseLandmark.RIGHT_WRIST,
    
    # Core/Hips
    "left_hip": mp_pose.PoseLandmark.LEFT_HIP,
    "right_hip": mp_pose.PoseLandmark.RIGHT_HIP,
    
    # Lower body
    "left_knee": mp_pose.PoseLandmark.LEFT_KNEE,
    "right_knee": mp_pose.PoseLandmark.RIGHT_KNEE,
    "left_ankle": mp_pose.PoseLandmark.LEFT_ANKLE,
    "right_ankle": mp_pose.PoseLandmark.RIGHT_ANKLE,
    
    # Feet
    "left_heel": mp_pose.PoseLandmark.LEFT_HEEL,
    "right_heel": mp_pose.PoseLandmark.RIGHT_HEEL,
    "left_foot_index": mp_pose.PoseLandmark.LEFT_FOOT_INDEX,
    "right_foot_index": mp_pose.PoseLandmark.RIGHT_FOOT_INDEX,
}


# ============================================================
# SHARED DRAWING UTILITIES - Used by both endpoints for consistency
# ============================================================

def draw_skeleton_line(output: np.ndarray, pt1: tuple, pt2: tuple, thickness: int = None) -> None:
    """Draw a thick neon green skeleton line."""
    if pt1 is None or pt2 is None:
        return
    t = thickness if thickness else SKELETON_LINE_THICKNESS
    cv2.line(output, pt1, pt2, SKELETON_LINE_COLOR, t, cv2.LINE_AA)


def draw_skeleton_joint(output: np.ndarray, center: tuple, is_major: bool = False) -> None:
    """Draw a professional joint marker (yellow border, black center)."""
    if center is None:
        return
    
    if is_major:
        radius_outer = SKELETON_JOINT_OUTER_MAJOR
        radius_inner = SKELETON_JOINT_INNER_MAJOR
    else:
        radius_outer = SKELETON_JOINT_OUTER_MINOR
        radius_inner = SKELETON_JOINT_INNER_MINOR
    
    # Outer yellow ring
    cv2.circle(output, center, radius_outer, SKELETON_JOINT_BORDER, 3, cv2.LINE_AA)
    # Inner black fill
    cv2.circle(output, center, radius_inner, SKELETON_JOINT_CENTER, -1, cv2.LINE_AA)
    # Center accent dot
    cv2.circle(output, center, SKELETON_JOINT_DOT, SKELETON_JOINT_BORDER, -1, cv2.LINE_AA)


def draw_angle_label(output: np.ndarray, center: tuple, angle_value: float, offset_x: int = 25, offset_y: int = -10) -> None:
    """Draw angle value next to a joint with degree symbol."""
    if center is None or angle_value is None:
        return
    
    text = f"{int(angle_value)}"
    text_pos = (center[0] + offset_x, center[1] + offset_y)
    
    # Get text size for degree symbol positioning
    (text_w, text_h), _ = cv2.getTextSize(text, ANGLE_FONT, ANGLE_FONT_SCALE, ANGLE_FONT_THICKNESS)
    
    # Shadow
    cv2.putText(output, text, (text_pos[0] + 2, text_pos[1] + 2),
                ANGLE_FONT, ANGLE_FONT_SCALE, (0, 0, 0), ANGLE_FONT_THICKNESS + 2, cv2.LINE_AA)
    # Main text (yellow)
    cv2.putText(output, text, text_pos,
                ANGLE_FONT, ANGLE_FONT_SCALE, SKELETON_ANGLE_COLOR, ANGLE_FONT_THICKNESS, cv2.LINE_AA)
    
    # Degree symbol as small circle
    degree_center = (text_pos[0] + text_w + 8, text_pos[1] - text_h + 8)
    cv2.circle(output, degree_center, ANGLE_DEGREE_RADIUS + 1, (0, 0, 0), 2, cv2.LINE_AA)  # Shadow
    cv2.circle(output, degree_center, ANGLE_DEGREE_RADIUS, SKELETON_ANGLE_COLOR, 2, cv2.LINE_AA)  # Yellow ring


def draw_watermark(output: np.ndarray) -> None:
    """Draw ATHLIFYR watermark - modern, clean, instagrammable style."""
    h, w = output.shape[:2]
    
    # Calculate text size
    (text_w, text_h), baseline = cv2.getTextSize(WATERMARK_TEXT, WATERMARK_FONT, WATERMARK_FONT_SCALE, WATERMARK_FONT_THICKNESS)
    
    # Position in bottom right
    pos_x = w - text_w - WATERMARK_MARGIN
    pos_y = h - WATERMARK_MARGIN
    
    # Layer 1: Outer glow (soft dark shadow for depth)
    cv2.putText(output, WATERMARK_TEXT, (pos_x + WATERMARK_SHADOW_OFFSET, pos_y + WATERMARK_SHADOW_OFFSET),
                WATERMARK_FONT, WATERMARK_FONT_SCALE, (0, 0, 0), WATERMARK_FONT_THICKNESS + 4, cv2.LINE_AA)
    
    # Layer 2: Subtle dark outline for crispness
    cv2.putText(output, WATERMARK_TEXT, (pos_x, pos_y),
                WATERMARK_FONT, WATERMARK_FONT_SCALE, (30, 30, 30), WATERMARK_FONT_THICKNESS + 2, cv2.LINE_AA)
    
    # Layer 3: Main text (golden Athlifyr color) - clean and bold
    cv2.putText(output, WATERMARK_TEXT, (pos_x, pos_y),
                WATERMARK_FONT, WATERMARK_FONT_SCALE, ATHLIFYR_COLOR_BGR, WATERMARK_FONT_THICKNESS, cv2.LINE_AA)


def calculate_angle_from_points(pt1: tuple, pt2: tuple, pt3: tuple) -> Optional[float]:
    """Calculate angle at pt2 between pt1-pt2-pt3."""
    if pt1 is None or pt2 is None or pt3 is None:
        return None
    
    import math
    
    # Vectors
    v1 = (pt1[0] - pt2[0], pt1[1] - pt2[1])
    v2 = (pt3[0] - pt2[0], pt3[1] - pt2[1])
    
    # Dot product and magnitudes
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    mag1 = math.sqrt(v1[0]**2 + v1[1]**2)
    mag2 = math.sqrt(v2[0]**2 + v2[1]**2)
    
    if mag1 == 0 or mag2 == 0:
        return None
    
    cos_angle = max(-1, min(1, dot / (mag1 * mag2)))
    angle = math.degrees(math.acos(cos_angle))
    
    return angle


@dataclass
class Landmark:
    """A single body landmark."""
    name: str
    x: float  # Normalized 0-1
    y: float  # Normalized 0-1
    z: float  # Depth (relative)
    visibility: float  # 0-1 confidence
    pixel_x: int = 0  # Actual pixel coordinate
    pixel_y: int = 0  # Actual pixel coordinate


@dataclass 
class PoseResult:
    """Result of pose estimation."""
    detected: bool
    landmarks: List[Landmark] = field(default_factory=list)
    angles: Dict[str, float] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON response."""
        return {
            "detected": self.detected,
            "landmarks": [
                {
                    "name": lm.name,
                    "x": round(lm.x, 4),
                    "y": round(lm.y, 4),
                    "z": round(lm.z, 4),
                    "visibility": round(lm.visibility, 3),
                    "pixel_x": lm.pixel_x,
                    "pixel_y": lm.pixel_y
                }
                for lm in self.landmarks
            ],
            "angles": {k: round(v, 1) for k, v in self.angles.items()}
        }


def calculate_angle(a: Landmark, b: Landmark, c: Landmark) -> float:
    """
    Calculate angle at point b formed by points a-b-c.
    
    Args:
        a: First point
        b: Middle point (vertex)
        c: Third point
        
    Returns:
        Angle in degrees
    """
    import math
    
    # Vector from b to a
    ba = (a.x - b.x, a.y - b.y)
    # Vector from b to c
    bc = (c.x - b.x, c.y - b.y)
    
    # Dot product
    dot = ba[0] * bc[0] + ba[1] * bc[1]
    
    # Magnitudes
    mag_ba = math.sqrt(ba[0]**2 + ba[1]**2)
    mag_bc = math.sqrt(bc[0]**2 + bc[1]**2)
    
    if mag_ba == 0 or mag_bc == 0:
        return 0.0
    
    # Angle in radians
    cos_angle = dot / (mag_ba * mag_bc)
    cos_angle = max(-1, min(1, cos_angle))  # Clamp to [-1, 1]
    angle_rad = math.acos(cos_angle)
    
    return math.degrees(angle_rad)


def estimate_pose(frame: np.ndarray) -> PoseResult:
    """
    Estimate body pose from a single frame.
    
    Args:
        frame: BGR image
        
    Returns:
        PoseResult with landmarks and angles
    """
    h, w = frame.shape[:2]
    
    # Try with original and enhanced images
    images_to_try = []
    
    # 1. Original image
    images_to_try.append(frame)
    
    # 2. Enhanced contrast/brightness
    enhanced = cv2.convertScaleAbs(frame, alpha=1.2, beta=10)
    images_to_try.append(enhanced)
    
    # 3. Histogram equalization (helps with poor lighting)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    enhanced_lab = cv2.merge([l, a, b])
    enhanced2 = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
    images_to_try.append(enhanced2)
    
    results = None
    found = False
    
    for img in images_to_try:
        if found:
            break
            
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Try different model complexities if detection fails
        for model_complexity in [1, 2, 0]:  # Try medium first, then high, then fast
            if found:
                break
                
            for min_confidence in [0.3, 0.2, 0.1]:  # Try progressively lower thresholds
                with mp_pose.Pose(
                    static_image_mode=True,
                    model_complexity=model_complexity,
                    enable_segmentation=False,
                    min_detection_confidence=min_confidence,
                    min_tracking_confidence=0.3
                ) as pose:
                    results = pose.process(rgb_frame)
                    
                    if results.pose_landmarks:
                        found = True
                        break
    
    if not results or not results.pose_landmarks:
        return PoseResult(detected=False)
    
    # Extract key landmarks
    landmarks = []
    landmark_dict = {}  # For angle calculations
    
    for name, landmark_id in KEY_LANDMARKS.items():
        lm = results.pose_landmarks.landmark[landmark_id]
        landmark = Landmark(
            name=name,
            x=lm.x,
            y=lm.y,
            z=lm.z,
            visibility=lm.visibility,
            pixel_x=int(lm.x * w),
            pixel_y=int(lm.y * h)
        )
        landmarks.append(landmark)
        landmark_dict[name] = landmark
    
    # Calculate key angles for fitness analysis
    angles = {}
    
    # Left side angles (for side view)
    if all(landmark_dict.get(k) for k in ["left_shoulder", "left_elbow", "left_wrist"]):
        angles["left_elbow"] = calculate_angle(
            landmark_dict["left_shoulder"],
            landmark_dict["left_elbow"],
            landmark_dict["left_wrist"]
        )
    
    if all(landmark_dict.get(k) for k in ["left_hip", "left_shoulder", "left_elbow"]):
        angles["left_shoulder"] = calculate_angle(
            landmark_dict["left_hip"],
            landmark_dict["left_shoulder"],
            landmark_dict["left_elbow"]
        )
    
    if all(landmark_dict.get(k) for k in ["left_shoulder", "left_hip", "left_knee"]):
        angles["left_hip"] = calculate_angle(
            landmark_dict["left_shoulder"],
            landmark_dict["left_hip"],
            landmark_dict["left_knee"]
        )
    
    if all(landmark_dict.get(k) for k in ["left_hip", "left_knee", "left_ankle"]):
        angles["left_knee"] = calculate_angle(
            landmark_dict["left_hip"],
            landmark_dict["left_knee"],
            landmark_dict["left_ankle"]
        )
    
    # Right side angles
    if all(landmark_dict.get(k) for k in ["right_shoulder", "right_elbow", "right_wrist"]):
        angles["right_elbow"] = calculate_angle(
            landmark_dict["right_shoulder"],
            landmark_dict["right_elbow"],
            landmark_dict["right_wrist"]
        )
    
    if all(landmark_dict.get(k) for k in ["right_hip", "right_shoulder", "right_elbow"]):
        angles["right_shoulder"] = calculate_angle(
            landmark_dict["right_hip"],
            landmark_dict["right_shoulder"],
            landmark_dict["right_elbow"]
        )
    
    if all(landmark_dict.get(k) for k in ["right_shoulder", "right_hip", "right_knee"]):
        angles["right_hip"] = calculate_angle(
            landmark_dict["right_shoulder"],
            landmark_dict["right_hip"],
            landmark_dict["right_knee"]
        )
    
    if all(landmark_dict.get(k) for k in ["right_hip", "right_knee", "right_ankle"]):
        angles["right_knee"] = calculate_angle(
            landmark_dict["right_hip"],
            landmark_dict["right_knee"],
            landmark_dict["right_ankle"]
        )
    
    # Back angle (spine) - useful for deadlift/squat form
    if all(landmark_dict.get(k) for k in ["left_shoulder", "left_hip", "left_knee"]):
        angles["back_angle"] = calculate_angle(
            landmark_dict["left_shoulder"],
            landmark_dict["left_hip"],
            landmark_dict["left_knee"]
        )
    
    return PoseResult(
        detected=True,
        landmarks=landmarks,
        angles=angles
    )


def draw_pose_skeleton(
    frame: np.ndarray,
    pose_result: PoseResult,
    draw_angles: bool = True
) -> np.ndarray:
    """
    Draw skeleton overlay on frame with Athlifyr branding (SIDE PROFILE view).
    
    Uses shared visual style for consistency with full body endpoint.
    
    Args:
        frame: BGR image
        pose_result: Pose estimation result
        draw_angles: Whether to draw angle values
        
    Returns:
        Frame with skeleton drawn
    """
    if not pose_result.detected:
        cv2.putText(frame, "Pose not detected", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        return frame
    
    output = frame.copy()
    
    # Create landmark lookup
    lm_dict = {lm.name: lm for lm in pose_result.landmarks}
    
    def get_best_side():
        """Determine which side of the body is more visible"""
        left_landmarks = ["left_shoulder", "left_hip", "left_knee", "left_ankle"]
        right_landmarks = ["right_shoulder", "right_hip", "right_knee", "right_ankle"]
        
        left_vis = sum(lm_dict[n].visibility for n in left_landmarks if n in lm_dict)
        right_vis = sum(lm_dict[n].visibility for n in right_landmarks if n in lm_dict)
        
        return "left" if left_vis >= right_vis else "right"
    
    def get_point(name: str):
        """Get pixel coordinates for a landmark"""
        if name in lm_dict and lm_dict[name].visibility > 0.1:
            lm = lm_dict[name]
            return (lm.pixel_x, lm.pixel_y)
        return None
    
    # Determine which side is most visible
    side = get_best_side()
    
    # Get key points for the visible side
    shoulder = get_point(f"{side}_shoulder")
    hip = get_point(f"{side}_hip")
    knee = get_point(f"{side}_knee")
    ankle = get_point(f"{side}_ankle")
    
    # ============================================================
    # DRAW SKELETON LINES (using shared style)
    # ============================================================
    
    # 1. TORSO - shoulder to hip
    draw_skeleton_line(output, shoulder, hip)
    
    # 2. UPPER LEG - hip to knee
    draw_skeleton_line(output, hip, knee)
    
    # 3. LOWER LEG - knee to ankle
    draw_skeleton_line(output, knee, ankle)
    
    # ============================================================
    # CALCULATE ANGLES
    # ============================================================
    
    hip_angle = calculate_angle_from_points(shoulder, hip, knee)
    knee_angle = calculate_angle_from_points(hip, knee, ankle)
    
    # ============================================================
    # DRAW JOINT MARKERS (using shared style)
    # ============================================================
    
    draw_skeleton_joint(output, shoulder, is_major=True)
    draw_skeleton_joint(output, hip, is_major=True)
    draw_skeleton_joint(output, knee, is_major=True)
    draw_skeleton_joint(output, ankle, is_major=False)
    
    # ============================================================
    # DRAW ANGLE LABELS (using shared style)
    # ============================================================
    
    if draw_angles:
        if hip and hip_angle:
            draw_angle_label(output, hip, hip_angle, offset_x=30, offset_y=-15)
        if knee and knee_angle:
            draw_angle_label(output, knee, knee_angle, offset_x=30, offset_y=-15)
    
    # Draw watermark (using shared style - heavier weight)
    draw_watermark(output)
    
    return output


def draw_pose_simple(
    frame: np.ndarray,
    pose_result: PoseResult
) -> np.ndarray:
    """
    Draw a simplified stick figure (just the skeleton, no angles).
    
    Args:
        frame: BGR image
        pose_result: Pose estimation result
        
    Returns:
        Frame with skeleton drawn
    """
    return draw_pose_skeleton(frame, pose_result, draw_angles=False)


def process_pose_video(
    input_path: str,
    output_path: str,
    show_angles: bool = False,
    max_duration_sec: float = 120.0
) -> Dict[str, Any]:
    """
    Process entire video with pose estimation, drawing skeleton on each frame.
    
    Args:
        input_path: Path to input video
        output_path: Path to output video
        show_angles: Whether to show angle values on video
        max_duration_sec: Maximum video duration to process
        
    Returns:
        Dictionary with processing stats
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError("Could not open video file")
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Limit frames based on max duration
    max_frames = int(max_duration_sec * fps)
    frames_to_process = min(total_frames, max_frames)
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Stats
    frames_processed = 0
    frames_with_pose = 0
    all_angles = []
    
    # Use video mode pose estimation (faster, with tracking)
    with mp_pose.Pose(
        static_image_mode=False,  # Video mode - uses tracking
        model_complexity=1,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.3,
        min_tracking_confidence=0.3
    ) as pose:
        
        while frames_processed < frames_to_process:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb_frame)
            
            if results.pose_landmarks:
                frames_with_pose += 1
                
                # Extract landmarks for this frame
                landmarks = []
                landmark_dict = {}
                
                for name, landmark_id in KEY_LANDMARKS.items():
                    lm = results.pose_landmarks.landmark[landmark_id]
                    landmark = Landmark(
                        name=name,
                        x=lm.x,
                        y=lm.y,
                        z=lm.z,
                        visibility=lm.visibility,
                        pixel_x=int(lm.x * width),
                        pixel_y=int(lm.y * height)
                    )
                    landmarks.append(landmark)
                    landmark_dict[name] = landmark
                
                # Calculate angles
                angles = {}
                
                # Left elbow
                if all(landmark_dict.get(k) for k in ["left_shoulder", "left_elbow", "left_wrist"]):
                    angles["left_elbow"] = calculate_angle(
                        landmark_dict["left_shoulder"],
                        landmark_dict["left_elbow"],
                        landmark_dict["left_wrist"]
                    )
                
                # Left knee
                if all(landmark_dict.get(k) for k in ["left_hip", "left_knee", "left_ankle"]):
                    angles["left_knee"] = calculate_angle(
                        landmark_dict["left_hip"],
                        landmark_dict["left_knee"],
                        landmark_dict["left_ankle"]
                    )
                
                # Right knee
                if all(landmark_dict.get(k) for k in ["right_hip", "right_knee", "right_ankle"]):
                    angles["right_knee"] = calculate_angle(
                        landmark_dict["right_hip"],
                        landmark_dict["right_knee"],
                        landmark_dict["right_ankle"]
                    )
                
                # Back angle
                if all(landmark_dict.get(k) for k in ["left_shoulder", "left_hip", "left_knee"]):
                    angles["back_angle"] = calculate_angle(
                        landmark_dict["left_shoulder"],
                        landmark_dict["left_hip"],
                        landmark_dict["left_knee"]
                    )
                
                all_angles.append(angles)
                
                # Create pose result and draw
                pose_result = PoseResult(
                    detected=True,
                    landmarks=landmarks,
                    angles=angles
                )
                output_frame = draw_pose_skeleton(frame, pose_result, draw_angles=show_angles)
            else:
                # No pose detected, just add watermark
                output_frame = frame.copy()
                h, w = frame.shape[:2]
                watermark = "Athlifyr"
                font = cv2.FONT_HERSHEY_SIMPLEX
                (text_w, _), _ = cv2.getTextSize(watermark, font, 1.0, 2)
                cv2.putText(output_frame, watermark, (w - text_w - 15 + 2, h - 15 + 2), font, 1.0, (0, 0, 0), 3)
                cv2.putText(output_frame, watermark, (w - text_w - 15, h - 15), font, 1.0, ATHLIFYR_COLOR_BGR, 2)
            
            out.write(output_frame)
            frames_processed += 1
    
    cap.release()
    out.release()
    
    # Calculate average angles
    avg_angles = {}
    if all_angles:
        angle_keys = set()
        for a in all_angles:
            angle_keys.update(a.keys())
        
        for key in angle_keys:
            values = [a[key] for a in all_angles if key in a]
            if values:
                avg_angles[key] = round(sum(values) / len(values), 1)
    
    return {
        "frames_processed": frames_processed,
        "frames_with_pose": frames_with_pose,
        "pose_detection_rate": round(frames_with_pose / frames_processed * 100, 1) if frames_processed > 0 else 0,
        "average_angles": avg_angles,
        "fps": fps,
        "duration_sec": round(frames_processed / fps, 2) if fps > 0 else 0
    }


def process_full_analysis_video(
    input_path: str,
    output_path: str,
    tracking_result,  # TrackingResult from tracker
    show_angles: bool = True,
    max_duration_sec: float = 120.0
) -> Dict[str, Any]:
    """
    Process video with BOTH barbell tracking AND pose estimation.
    
    This is the 2-in-1 endpoint that combines:
    - Golden barbell path line (from tracking)
    - Green neon skeleton with angles (from pose)
    - Athlifyr watermark
    
    Args:
        input_path: Path to input video
        output_path: Path to output video
        tracking_result: TrackingResult object with barbell positions
        show_angles: Whether to show angle values on video
        max_duration_sec: Maximum video duration to process
        
    Returns:
        Dictionary with processing stats for both tracking and pose
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError("Could not open video file")
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Limit frames based on max duration
    max_frames = int(max_duration_sec * fps)
    
    # Get frame range from tracking result
    if tracking_result and tracking_result.points:
        start_frame = min(p.frame_idx for p in tracking_result.points)
        end_frame = min(max(p.frame_idx for p in tracking_result.points) + 1, max_frames)
    else:
        start_frame = 0
        end_frame = min(total_frames, max_frames)
    
    frames_to_process = end_frame - start_frame
    
    # Build frame -> point lookup for tracking
    tracking_points_by_frame = {}
    all_tracking_points = []
    if tracking_result and tracking_result.points:
        for p in tracking_result.points:
            tracking_points_by_frame[p.frame_idx] = p
            if p.confidence > 0:
                all_tracking_points.append((int(p.x), int(p.y)))
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Stats
    frames_processed = 0
    frames_with_pose = 0
    all_angles = []
    
    # Seek to start frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    current_frame_idx = start_frame
    
    # Use video mode pose estimation (faster, with tracking)
    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.3,
        min_tracking_confidence=0.3
    ) as pose:
        
        while current_frame_idx < end_frame:
            ret, frame = cap.read()
            if not ret:
                break
            
            output_frame = frame.copy()
            
            # ============================================================
            # 1. DRAW BARBELL TRACKING (golden line)
            # ============================================================
            
            # Get all valid tracking points up to current frame
            trail_points = []
            for f_idx in range(start_frame, current_frame_idx + 1):
                if f_idx in tracking_points_by_frame:
                    p = tracking_points_by_frame[f_idx]
                    if p.confidence > 0:
                        trail_points.append((int(p.x), int(p.y)))
            
            # Draw the golden barbell path line
            if len(trail_points) >= 2:
                # Draw glow effect
                for i in range(len(trail_points) - 1):
                    pt1 = trail_points[i]
                    pt2 = trail_points[i + 1]
                    # Outer glow (darker gold)
                    cv2.line(output_frame, pt1, pt2, (43, 98, 123), 6, cv2.LINE_AA)
                
                # Draw main line (golden)
                for i in range(len(trail_points) - 1):
                    pt1 = trail_points[i]
                    pt2 = trail_points[i + 1]
                    cv2.line(output_frame, pt1, pt2, ATHLIFYR_COLOR_BGR, 3, cv2.LINE_AA)
                
                # Draw current position marker
                if trail_points:
                    current_pos = trail_points[-1]
                    cv2.circle(output_frame, current_pos, 10, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(output_frame, current_pos, 7, ATHLIFYR_COLOR_BGR, -1, cv2.LINE_AA)
            
            # ============================================================
            # 2. DRAW POSE SKELETON (green neon with angles)
            # ============================================================
            
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb_frame)
            
            if results.pose_landmarks:
                frames_with_pose += 1
                
                # Extract landmarks
                landmarks = []
                landmark_dict = {}
                
                for name, landmark_id in KEY_LANDMARKS.items():
                    lm = results.pose_landmarks.landmark[landmark_id]
                    landmark = Landmark(
                        name=name,
                        x=lm.x,
                        y=lm.y,
                        z=lm.z,
                        visibility=lm.visibility,
                        pixel_x=int(lm.x * width),
                        pixel_y=int(lm.y * height)
                    )
                    landmarks.append(landmark)
                    landmark_dict[name] = landmark
                
                # Calculate angles
                angles = {}
                if all(landmark_dict.get(k) for k in ["left_shoulder", "left_elbow", "left_wrist"]):
                    angles["left_elbow"] = calculate_angle(
                        landmark_dict["left_shoulder"],
                        landmark_dict["left_elbow"],
                        landmark_dict["left_wrist"]
                    )
                if all(landmark_dict.get(k) for k in ["left_hip", "left_knee", "left_ankle"]):
                    angles["left_knee"] = calculate_angle(
                        landmark_dict["left_hip"],
                        landmark_dict["left_knee"],
                        landmark_dict["left_ankle"]
                    )
                if all(landmark_dict.get(k) for k in ["right_hip", "right_knee", "right_ankle"]):
                    angles["right_knee"] = calculate_angle(
                        landmark_dict["right_hip"],
                        landmark_dict["right_knee"],
                        landmark_dict["right_ankle"]
                    )
                if all(landmark_dict.get(k) for k in ["left_shoulder", "left_hip", "left_knee"]):
                    angles["back_angle"] = calculate_angle(
                        landmark_dict["left_shoulder"],
                        landmark_dict["left_hip"],
                        landmark_dict["left_knee"]
                    )
                
                all_angles.append(angles)
                
                # Draw pose skeleton on the frame (already has tracking line)
                pose_result = PoseResult(
                    detected=True,
                    landmarks=landmarks,
                    angles=angles
                )
                output_frame = draw_pose_skeleton(output_frame, pose_result, draw_angles=show_angles)
            else:
                # No pose, just add watermark
                h, w = frame.shape[:2]
                watermark = "Athlifyr"
                font = cv2.FONT_HERSHEY_SIMPLEX
                (text_w, _), _ = cv2.getTextSize(watermark, font, 1.0, 2)
                cv2.putText(output_frame, watermark, (w - text_w - 15 + 2, h - 15 + 2), font, 1.0, (0, 0, 0), 3)
                cv2.putText(output_frame, watermark, (w - text_w - 15, h - 15), font, 1.0, ATHLIFYR_COLOR_BGR, 2)
            
            out.write(output_frame)
            frames_processed += 1
            current_frame_idx += 1
    
    cap.release()
    out.release()
    
    # Calculate average angles
    avg_angles = {}
    if all_angles:
        angle_keys = set()
        for a in all_angles:
            angle_keys.update(a.keys())
        for key in angle_keys:
            values = [a[key] for a in all_angles if key in a]
            if values:
                avg_angles[key] = round(sum(values) / len(values), 1)
    
    # Calculate tracking metrics
    tracking_metrics = {}
    if tracking_result:
        tracking_metrics = tracking_result.compute_metrics()
    
    return {
        "frames_processed": frames_processed,
        "frames_with_pose": frames_with_pose,
        "pose_detection_rate": round(frames_with_pose / frames_processed * 100, 1) if frames_processed > 0 else 0,
        "average_angles": avg_angles,
        "tracking_metrics": tracking_metrics,
        "fps": fps,
        "duration_sec": round(frames_processed / fps, 2) if fps > 0 else 0
    }


def draw_full_body_skeleton(frame: np.ndarray, pose_result: PoseResult, draw_angles: bool = True) -> np.ndarray:
    """
    Draw FULL BODY skeleton with all connections (not just side profile).
    
    Uses shared visual style for consistency with side profile endpoint.
    This version shows both sides of the body for front/back views.
    """
    if not pose_result.detected:
        return frame
    
    output = frame.copy()
    
    # Create landmark lookup
    lm_dict = {lm.name: lm for lm in pose_result.landmarks}
    
    # All body connections for full body view
    connections = [
        # Torso
        ("left_shoulder", "right_shoulder"),
        ("left_shoulder", "left_hip"),
        ("right_shoulder", "right_hip"),
        ("left_hip", "right_hip"),
        
        # Left arm
        ("left_shoulder", "left_elbow"),
        ("left_elbow", "left_wrist"),
        
        # Right arm
        ("right_shoulder", "right_elbow"),
        ("right_elbow", "right_wrist"),
        
        # Left leg
        ("left_hip", "left_knee"),
        ("left_knee", "left_ankle"),
        
        # Right leg
        ("right_hip", "right_knee"),
        ("right_knee", "right_ankle"),
    ]
    
    def get_point(name: str):
        if name in lm_dict and lm_dict[name].visibility > 0.3:
            lm = lm_dict[name]
            return (lm.pixel_x, lm.pixel_y)
        return None
    
    # Draw all connections using shared style
    for start_name, end_name in connections:
        pt1 = get_point(start_name)
        pt2 = get_point(end_name)
        draw_skeleton_line(output, pt1, pt2)
    
    # Draw joint markers using shared style
    major_joints = ["left_shoulder", "right_shoulder", "left_hip", "right_hip",
                    "left_knee", "right_knee"]
    minor_joints = ["left_elbow", "right_elbow", "left_wrist", "right_wrist",
                    "left_ankle", "right_ankle"]
    
    for joint_name in major_joints:
        pt = get_point(joint_name)
        draw_skeleton_joint(output, pt, is_major=True)
    
    for joint_name in minor_joints:
        pt = get_point(joint_name)
        draw_skeleton_joint(output, pt, is_major=False)
    
    # Draw angles if requested using shared style
    if draw_angles and pose_result.angles:
        # Left side angles
        if "left_knee" in pose_result.angles and pose_result.angles["left_knee"]:
            pt = get_point("left_knee")
            if pt:
                draw_angle_label(output, pt, pose_result.angles["left_knee"], 25, -10)
        
        if "right_knee" in pose_result.angles and pose_result.angles["right_knee"]:
            pt = get_point("right_knee")
            if pt:
                draw_angle_label(output, pt, pose_result.angles["right_knee"], -70, -10)
        
        if "back_angle" in pose_result.angles and pose_result.angles["back_angle"]:
            pt = get_point("left_hip")
            if pt:
                draw_angle_label(output, pt, pose_result.angles["back_angle"], 25, -10)
        
        if "left_elbow" in pose_result.angles and pose_result.angles["left_elbow"]:
            pt = get_point("left_elbow")
            if pt:
                draw_angle_label(output, pt, pose_result.angles["left_elbow"], 25, -10)
        
        if "right_elbow" in pose_result.angles and pose_result.angles["right_elbow"]:
            pt = get_point("right_elbow")
            if pt:
                draw_angle_label(output, pt, pose_result.angles["right_elbow"], -70, -10)
    
    # Draw watermark using shared style (heavier weight)
    draw_watermark(output)
    
    return output


def process_body_analysis_video(
    input_path: str,
    output_path: str,
    show_angles: bool = True,
    max_duration_sec: float = 120.0
) -> Dict[str, Any]:
    """
    Process video with FULL BODY pose estimation (no barbell tracking).
    
    This draws the complete skeleton for any angle view (front, side, back).
    Perfect for mobility, stretching, and general form analysis.
    
    Args:
        input_path: Path to input video
        output_path: Path to output video
        show_angles: Whether to show angle values on video
        max_duration_sec: Maximum video duration to process
        
    Returns:
        Dictionary with processing stats
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError("Could not open video file")
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Limit frames based on max duration
    max_frames = int(max_duration_sec * fps)
    frames_to_process = min(total_frames, max_frames)
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Stats
    frames_processed = 0
    frames_with_pose = 0
    all_angles = []
    
    # Use video mode pose estimation
    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.3,
        min_tracking_confidence=0.3
    ) as pose:
        
        while frames_processed < frames_to_process:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb_frame)
            
            if results.pose_landmarks:
                frames_with_pose += 1
                
                # Extract landmarks
                landmarks = []
                landmark_dict = {}
                
                for name, landmark_id in KEY_LANDMARKS.items():
                    lm = results.pose_landmarks.landmark[landmark_id]
                    landmark = Landmark(
                        name=name,
                        x=lm.x,
                        y=lm.y,
                        z=lm.z,
                        visibility=lm.visibility,
                        pixel_x=int(lm.x * width),
                        pixel_y=int(lm.y * height)
                    )
                    landmarks.append(landmark)
                    landmark_dict[name] = landmark
                
                # Calculate angles
                angles = {}
                if all(landmark_dict.get(k) for k in ["left_shoulder", "left_elbow", "left_wrist"]):
                    angles["left_elbow"] = calculate_angle(
                        landmark_dict["left_shoulder"],
                        landmark_dict["left_elbow"],
                        landmark_dict["left_wrist"]
                    )
                if all(landmark_dict.get(k) for k in ["right_shoulder", "right_elbow", "right_wrist"]):
                    angles["right_elbow"] = calculate_angle(
                        landmark_dict["right_shoulder"],
                        landmark_dict["right_elbow"],
                        landmark_dict["right_wrist"]
                    )
                if all(landmark_dict.get(k) for k in ["left_hip", "left_knee", "left_ankle"]):
                    angles["left_knee"] = calculate_angle(
                        landmark_dict["left_hip"],
                        landmark_dict["left_knee"],
                        landmark_dict["left_ankle"]
                    )
                if all(landmark_dict.get(k) for k in ["right_hip", "right_knee", "right_ankle"]):
                    angles["right_knee"] = calculate_angle(
                        landmark_dict["right_hip"],
                        landmark_dict["right_knee"],
                        landmark_dict["right_ankle"]
                    )
                if all(landmark_dict.get(k) for k in ["left_shoulder", "left_hip", "left_knee"]):
                    angles["back_angle"] = calculate_angle(
                        landmark_dict["left_shoulder"],
                        landmark_dict["left_hip"],
                        landmark_dict["left_knee"]
                    )
                
                all_angles.append(angles)
                
                # Create pose result and draw FULL BODY skeleton
                pose_result = PoseResult(
                    detected=True,
                    landmarks=landmarks,
                    angles=angles
                )
                output_frame = draw_full_body_skeleton(frame, pose_result, draw_angles=show_angles)
            else:
                # No pose detected, just add watermark
                output_frame = frame.copy()
                h, w = frame.shape[:2]
                watermark = "Athlifyr"
                font = cv2.FONT_HERSHEY_SIMPLEX
                (text_w, _), _ = cv2.getTextSize(watermark, font, 1.0, 2)
                cv2.putText(output_frame, watermark, (w - text_w - 15 + 2, h - 15 + 2), font, 1.0, (0, 0, 0), 3)
                cv2.putText(output_frame, watermark, (w - text_w - 15, h - 15), font, 1.0, ATHLIFYR_COLOR_BGR, 2)
            
            out.write(output_frame)
            frames_processed += 1
    
    cap.release()
    out.release()
    
    # Calculate average angles
    avg_angles = {}
    if all_angles:
        angle_keys = set()
        for a in all_angles:
            angle_keys.update(a.keys())
        for key in angle_keys:
            values = [a[key] for a in all_angles if key in a]
            if values:
                avg_angles[key] = round(sum(values) / len(values), 1)
    
    return {
        "frames_processed": frames_processed,
        "frames_with_pose": frames_with_pose,
        "pose_detection_rate": round(frames_with_pose / frames_processed * 100, 1) if frames_processed > 0 else 0,
        "average_angles": avg_angles,
        "fps": fps,
        "duration_sec": round(frames_processed / fps, 2) if fps > 0 else 0
    }
