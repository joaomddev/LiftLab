"""Pose estimation module using MediaPipe for body landmark detection."""

import cv2
import numpy as np
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field
import mediapipe as mp

from .video_io import reencode_h264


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
# 3D SKELETON BONES - Connections for Three.js rendering
# ============================================================
# Each tuple is (start_landmark_index, end_landmark_index)
# Based on MediaPipe Pose landmark indices

SKELETON_BONES = [
    # Face
    (0, 1),   # nose -> left_eye_inner
    (0, 4),   # nose -> right_eye_inner
    (1, 2),   # left_eye_inner -> left_eye
    (2, 3),   # left_eye -> left_eye_outer
    (4, 5),   # right_eye_inner -> right_eye
    (5, 6),   # right_eye -> right_eye_outer
    (3, 7),   # left_eye_outer -> left_ear
    (6, 8),   # right_eye_outer -> right_ear
    (9, 10),  # mouth_left -> mouth_right
    
    # Torso
    (11, 12), # left_shoulder -> right_shoulder
    (11, 23), # left_shoulder -> left_hip
    (12, 24), # right_shoulder -> right_hip
    (23, 24), # left_hip -> right_hip
    
    # Left arm
    (11, 13), # left_shoulder -> left_elbow
    (13, 15), # left_elbow -> left_wrist
    (15, 17), # left_wrist -> left_pinky
    (15, 19), # left_wrist -> left_index
    (15, 21), # left_wrist -> left_thumb
    (17, 19), # left_pinky -> left_index
    
    # Right arm
    (12, 14), # right_shoulder -> right_elbow
    (14, 16), # right_elbow -> right_wrist
    (16, 18), # right_wrist -> right_pinky
    (16, 20), # right_wrist -> right_index
    (16, 22), # right_wrist -> right_thumb
    (18, 20), # right_pinky -> right_index
    
    # Left leg
    (23, 25), # left_hip -> left_knee
    (25, 27), # left_knee -> left_ankle
    (27, 29), # left_ankle -> left_heel
    (27, 31), # left_ankle -> left_foot_index
    (29, 31), # left_heel -> left_foot_index
    
    # Right leg
    (24, 26), # right_hip -> right_knee
    (26, 28), # right_knee -> right_ankle
    (28, 30), # right_ankle -> right_heel
    (28, 32), # right_ankle -> right_foot_index
    (30, 32), # right_heel -> right_foot_index
]

# Landmark names by index (MediaPipe Pose)
LANDMARK_NAMES = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
]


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
    index: int = 0    # MediaPipe landmark index
    # World coordinates (meters) - available when using world landmarks
    world_x: Optional[float] = None
    world_y: Optional[float] = None
    world_z: Optional[float] = None


@dataclass 
class PoseResult:
    """Result of pose estimation."""
    detected: bool
    landmarks: List[Landmark] = field(default_factory=list)
    angles: Dict[str, float] = field(default_factory=dict)
    frame_width: int = 0
    frame_height: int = 0
    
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
    
    def to_skeleton_3d(self) -> Dict[str, Any]:
        """Convert to Skeleton3D format for frontend 3D rendering."""
        landmarks_3d = []
        for lm in self.landmarks:
            landmarks_3d.append({
                "name": lm.name,
                "index": lm.index,
                "x": round(lm.x, 4),
                "y": round(lm.y, 4),
                "z": round(lm.z, 4),
                "visibility": round(lm.visibility, 3),
                "pixel_x": lm.pixel_x,
                "pixel_y": lm.pixel_y,
                "world_x": round(lm.world_x, 4) if lm.world_x is not None else None,
                "world_y": round(lm.world_y, 4) if lm.world_y is not None else None,
                "world_z": round(lm.world_z, 4) if lm.world_z is not None else None,
            })
        
        bones = []
        for start_idx, end_idx in SKELETON_BONES:
            bones.append({
                "start_index": start_idx,
                "end_index": end_idx,
                "start_name": LANDMARK_NAMES[start_idx],
                "end_name": LANDMARK_NAMES[end_idx],
            })
        
        return {
            "landmarks": landmarks_3d,
            "bones": bones,
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
        }


def extract_all_landmarks_3d(results, width: int, height: int) -> List[Landmark]:
    """
    Extract ALL 33 MediaPipe landmarks with full 3D data.
    
    Args:
        results: MediaPipe pose results
        width: Frame width in pixels
        height: Frame height in pixels
        
    Returns:
        List of all 33 Landmark objects with 3D coordinates
    """
    landmarks = []
    
    if not results or not results.pose_landmarks:
        return landmarks
    
    # Get world landmarks if available (real-world 3D coordinates in meters)
    world_landmarks = results.pose_world_landmarks.landmark if results.pose_world_landmarks else None
    
    for i, lm in enumerate(results.pose_landmarks.landmark):
        world_x = world_landmarks[i].x if world_landmarks else None
        world_y = world_landmarks[i].y if world_landmarks else None
        world_z = world_landmarks[i].z if world_landmarks else None
        
        landmark = Landmark(
            name=LANDMARK_NAMES[i] if i < len(LANDMARK_NAMES) else f"landmark_{i}",
            x=lm.x,
            y=lm.y,
            z=lm.z,
            visibility=lm.visibility,
            pixel_x=int(lm.x * width),
            pixel_y=int(lm.y * height),
            index=i,
            world_x=world_x,
            world_y=world_y,
            world_z=world_z,
        )
        landmarks.append(landmark)
    
    return landmarks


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
                # No pose detected
                output_frame = frame.copy()
            
            out.write(output_frame)
            frames_processed += 1
    
    cap.release()
    out.release()

    # Re-encode to H.264 Baseline + faststart for universal browser/mobile support
    reencode_h264(output_path, output_path)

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
        "all_angles": all_angles,  # Per-frame angles for AI analysis
        "fps": fps,
        "duration_sec": round(frames_processed / fps, 2) if fps > 0 else 0
    }


def process_full_analysis_video(
    input_path: str,
    output_path: str,
    tracking_result,  # TrackingResult from tracker
    show_angles: bool = True,
    show_body: bool = True,
    max_duration_sec: float = 120.0
) -> Dict[str, Any]:
    """
    Process video with BOTH barbell tracking AND pose estimation.
    
    This is the 2-in-1 endpoint that combines:
    - Golden barbell path line (from tracking)
    - Green neon skeleton with angles (from pose) — only when show_body=True
    - Athlifyr watermark
    
    Args:
        input_path: Path to input video
        output_path: Path to output video
        tracking_result: TrackingResult object with barbell positions
        show_angles: Whether to show angle values on video
        show_body: Whether to draw the body skeleton on video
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
    skeleton_frames = []  # Store 3D skeleton data for each frame
    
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
                
                # Extract ALL 33 landmarks with full 3D data
                all_landmarks = extract_all_landmarks_3d(results, width, height)
                landmark_dict = {lm.name: lm for lm in all_landmarks}
                
                # Also extract key landmarks for drawing (legacy)
                landmarks = [lm for lm in all_landmarks if lm.name in KEY_LANDMARKS]
                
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
                
                # Draw pose skeleton on the frame (only when show_body is True)
                if show_body:
                    pose_result = PoseResult(
                        detected=True,
                        landmarks=landmarks,
                        angles=angles
                    )
                    output_frame = draw_pose_skeleton(output_frame, pose_result, draw_angles=show_angles)
                
                # Store full 3D skeleton data for this frame
                full_pose_result = PoseResult(
                    detected=True,
                    landmarks=all_landmarks,
                    angles=angles,
                    frame_width=width,
                    frame_height=height
                )
                skeleton_frames.append(full_pose_result.to_skeleton_3d())
            else:
                # No pose detected - add empty skeleton frame
                skeleton_frames.append({
                    "landmarks": [],
                    "bones": [],
                    "frame_width": width,
                    "frame_height": height,
                })
            
            out.write(output_frame)
            frames_processed += 1
            current_frame_idx += 1
    
    cap.release()
    out.release()

    # Re-encode to H.264 Baseline + faststart for universal browser/mobile support
    reencode_h264(output_path, output_path)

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
        "skeleton_frames": skeleton_frames,  # 3D skeleton data for each frame
        "all_angles": all_angles,  # Per-frame angles for AI analysis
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
    skeleton_frames = []  # Store 3D skeleton data for each frame
    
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
                
                # Extract ALL 33 landmarks with full 3D data
                all_landmarks = extract_all_landmarks_3d(results, width, height)
                
                # Also extract key landmarks for angle calculation (legacy compatibility)
                landmark_dict = {lm.name: lm for lm in all_landmarks}
                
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
                
                # Create pose result with ALL landmarks for drawing
                # Filter to key landmarks for drawing (legacy behavior)
                key_landmarks = [lm for lm in all_landmarks if lm.name in KEY_LANDMARKS]
                pose_result = PoseResult(
                    detected=True,
                    landmarks=key_landmarks,
                    angles=angles,
                    frame_width=width,
                    frame_height=height
                )
                
                # Store full 3D skeleton data for this frame
                full_pose_result = PoseResult(
                    detected=True,
                    landmarks=all_landmarks,
                    angles=angles,
                    frame_width=width,
                    frame_height=height
                )
                skeleton_frames.append(full_pose_result.to_skeleton_3d())
                
                output_frame = draw_full_body_skeleton(frame, pose_result, draw_angles=show_angles)
            else:
                # No pose detected - add empty skeleton frame
                skeleton_frames.append({
                    "landmarks": [],
                    "bones": [],
                    "frame_width": width,
                    "frame_height": height,
                })
                
                output_frame = frame.copy()
            
            out.write(output_frame)
            frames_processed += 1
    
    cap.release()
    out.release()

    # Re-encode to H.264 Baseline + faststart for universal browser/mobile support
    reencode_h264(output_path, output_path)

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
        "duration_sec": round(frames_processed / fps, 2) if fps > 0 else 0,
        "skeleton_frames": skeleton_frames,  # 3D skeleton data for each frame
        "all_angles": all_angles,  # Per-frame angles for AI analysis
    }


# ============================================================
# GOLF SWING ANALYSIS
# ============================================================

# Golf-specific colors (BGR)
GOLF_TRAIL_COLOR = (245, 147, 66)       # Blue-ish for hand trail
GOLF_PHASE_COLOR = (0, 255, 255)        # Yellow for phase labels

# Golf swing phase names
GOLF_PHASES = ["address", "backswing", "top", "downswing", "impact", "follow_through", "finish"]


def _detect_swing_phases(wrist_positions, fps):
    """
    Detect golf swing phases from wrist (lead hand) vertical position changes.

    Strategy:
    - address: relatively stable position at the start
    - backswing: wrist moves upward (y decreases)
    - top: highest point reached (min y)
    - downswing: wrist moves downward quickly (y increases)
    - impact: wrist returns near address height (roughly)
    - follow_through: wrist continues upward after impact
    - finish: wrist stabilises at the end

    Returns list of phase dicts: {name, start_frame, end_frame, duration_ms}
    """
    if len(wrist_positions) < 10:
        return []

    # Smooth the y-positions with a moving average
    n = len(wrist_positions)
    window = max(3, int(fps * 0.1))  # ~100ms window
    smoothed = []
    for i in range(n):
        lo = max(0, i - window // 2)
        hi = min(n, i + window // 2 + 1)
        vals = [p[1] for p in wrist_positions[lo:hi] if p is not None]
        smoothed.append(sum(vals) / len(vals) if vals else 0)

    # Find the frame with minimum y (top of backswing = highest point)
    top_frame = min(range(n), key=lambda i: smoothed[i])

    # Find the frame with maximum y after top (impact area)
    post_top = smoothed[top_frame:]
    if len(post_top) < 3:
        return []
    impact_offset = max(range(len(post_top)), key=lambda i: post_top[i])
    impact_frame = top_frame + impact_offset

    # Clamp to sensible ranges
    if top_frame < 3 or impact_frame >= n - 2:
        return []

    # Build phases
    ms_per_frame = 1000.0 / fps if fps > 0 else 33.33

    # Address: first frames until significant upward movement starts
    address_end = 0
    baseline_y = smoothed[0]
    threshold = abs(smoothed[0] - smoothed[top_frame]) * 0.1
    for i in range(1, top_frame):
        if abs(smoothed[i] - baseline_y) > threshold:
            address_end = max(i - 1, 0)
            break
    else:
        address_end = max(top_frame // 4, 1)

    backswing_start = address_end + 1
    downswing_start = top_frame + 1

    # Follow-through: after impact, wrist goes up again
    follow_start = impact_frame + 1 if impact_frame + 1 < n else impact_frame
    finish_start = min(follow_start + int(fps * 0.5), n - 1)  # ~0.5s after follow-through starts

    phases = []
    phase_ranges = [
        ("address",        0,               address_end),
        ("backswing",      backswing_start,  top_frame),
        ("top",            top_frame,        top_frame),      # single frame
        ("downswing",      downswing_start,  impact_frame),
        ("impact",         impact_frame,     impact_frame),   # single frame
        ("follow_through", follow_start,     finish_start),
        ("finish",         finish_start,     n - 1),
    ]

    for name, sf, ef in phase_ranges:
        if sf > ef:
            continue
        phases.append({
            "name": name,
            "start_frame": sf,
            "end_frame": ef,
            "duration_ms": round((ef - sf + 1) * ms_per_frame, 1),
        })

    return phases


def _compute_golf_metrics(phases, wrist_positions, hip_center_positions, fps):
    """Compute swing metrics from detected phases."""
    metrics = {}

    phase_map = {p["name"]: p for p in phases}

    # Tempo ratio
    bs = phase_map.get("backswing")
    ds = phase_map.get("downswing")
    if bs and ds and ds["duration_ms"] > 0:
        metrics["backswing_duration_ms"] = bs["duration_ms"]
        metrics["downswing_duration_ms"] = ds["duration_ms"]
        metrics["tempo_ratio"] = round(bs["duration_ms"] / ds["duration_ms"], 2)

    # Total swing time
    if phases:
        total_ms = sum(p["duration_ms"] for p in phases)
        metrics["total_swing_duration_ms"] = round(total_ms, 1)

    # Balance score — based on hip centre horizontal stability
    if hip_center_positions and len(hip_center_positions) > 5:
        xs = [p[0] for p in hip_center_positions if p is not None]
        if xs:
            import statistics
            mean_x = statistics.mean(xs)
            std_x = statistics.stdev(xs) if len(xs) > 1 else 0
            # Lower std = better balance. Normalise to 0-10 scale.
            balance = max(0, min(10, 10 - (std_x - 5) * (10 / 45)))
            metrics["balance_score"] = round(balance, 1)

    # Hand path consistency — how smooth the wrist trajectory is
    if wrist_positions and len(wrist_positions) > 10:
        import math
        diffs = []
        for i in range(1, len(wrist_positions)):
            p0 = wrist_positions[i - 1]
            p1 = wrist_positions[i]
            if p0 and p1:
                d = math.sqrt((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2)
                diffs.append(d)
        if diffs and len(diffs) > 1:
            import statistics
            mean_d = statistics.mean(diffs)
            std_d = statistics.stdev(diffs)
            cv = std_d / mean_d if mean_d > 0 else 1
            # Lower CV = smoother. cv<0.3 → 10, cv>1.5 → 0
            consistency = max(0, min(10, 10 - (cv - 0.3) * (10 / 1.2)))
            metrics["hand_path_consistency"] = round(consistency, 1)

    return metrics


def _measure_swing_angles(landmark_frames, phases, width, height):
    """
    Measure key golf swing angles at critical phases.
    landmark_frames: list of Landmark lists per frame.
    """
    angles = {}
    phase_map = {p["name"]: p for p in phases}

    def _get_lm(frame_idx, name):
        if frame_idx >= len(landmark_frames):
            return None
        lm_list = landmark_frames[frame_idx]
        for lm in lm_list:
            if lm.name == name and lm.visibility > 0.3:
                return lm
        return None

    def _spine_angle(frame_idx):
        sh = _get_lm(frame_idx, "left_shoulder") or _get_lm(frame_idx, "right_shoulder")
        hp = _get_lm(frame_idx, "left_hip") or _get_lm(frame_idx, "right_hip")
        kn = _get_lm(frame_idx, "left_knee") or _get_lm(frame_idx, "right_knee")
        if sh and hp and kn:
            return round(calculate_angle(sh, hp, kn), 1)
        return None

    def _knee_flex(frame_idx):
        hp = _get_lm(frame_idx, "left_hip") or _get_lm(frame_idx, "right_hip")
        kn = _get_lm(frame_idx, "left_knee") or _get_lm(frame_idx, "right_knee")
        ak = _get_lm(frame_idx, "left_ankle") or _get_lm(frame_idx, "right_ankle")
        if hp and kn and ak:
            return round(calculate_angle(hp, kn, ak), 1)
        return None

    def _lead_arm_angle(frame_idx):
        sh = _get_lm(frame_idx, "left_shoulder")
        el = _get_lm(frame_idx, "left_elbow")
        wr = _get_lm(frame_idx, "left_wrist")
        if sh and el and wr:
            return round(calculate_angle(sh, el, wr), 1)
        return None

    def _shoulder_turn(frame_idx):
        ls = _get_lm(frame_idx, "left_shoulder")
        rs = _get_lm(frame_idx, "right_shoulder")
        if ls and rs:
            return abs(rs.pixel_x - ls.pixel_x)
        return None

    def _hip_turn(frame_idx):
        lh = _get_lm(frame_idx, "left_hip")
        rh = _get_lm(frame_idx, "right_hip")
        if lh and rh:
            return abs(rh.pixel_x - lh.pixel_x)
        return None

    # Address angles
    addr = phase_map.get("address")
    if addr:
        f = addr["start_frame"]
        angles["spine_angle_address"] = _spine_angle(f)
        angles["knee_flex_address"] = _knee_flex(f)
        addr_shoulder_dx = _shoulder_turn(f)
        addr_hip_dx = _hip_turn(f)
    else:
        addr_shoulder_dx = None
        addr_hip_dx = None

    # Top of backswing angles
    top = phase_map.get("top")
    if top:
        f = top["start_frame"]
        angles["left_arm_angle_top"] = _lead_arm_angle(f)

        top_s_dx = _shoulder_turn(f)
        top_h_dx = _hip_turn(f)

        if addr_shoulder_dx and top_s_dx and addr_shoulder_dx > 0:
            import math
            ratio = top_s_dx / addr_shoulder_dx
            ratio = max(-1, min(1, ratio))
            shoulder_deg = round(math.degrees(math.acos(ratio)), 1)
            angles["shoulder_turn_top"] = shoulder_deg
        if addr_hip_dx and top_h_dx and addr_hip_dx > 0:
            import math
            ratio = top_h_dx / addr_hip_dx
            ratio = max(-1, min(1, ratio))
            hip_deg = round(math.degrees(math.acos(ratio)), 1)
            angles["hip_turn_top"] = hip_deg

        if angles.get("shoulder_turn_top") and angles.get("hip_turn_top"):
            angles["x_factor"] = round(angles["shoulder_turn_top"] - angles["hip_turn_top"], 1)

    # Impact angles
    imp = phase_map.get("impact")
    if imp:
        f = imp["start_frame"]
        angles["spine_angle_impact"] = _spine_angle(f)
        imp_h_dx = _hip_turn(f)
        if addr_hip_dx and imp_h_dx and addr_hip_dx > 0:
            import math
            ratio = imp_h_dx / addr_hip_dx
            ratio = max(-1, min(1, ratio))
            angles["hip_turn_impact"] = round(math.degrees(math.acos(ratio)), 1)

    return angles


def _smooth_wrist_positions(raw_positions, window=7):
    """
    Smooth raw wrist positions using moving-average + linear interpolation
    of gaps (None values).  Returns a new list of (x, y) | None with the
    same length as *raw_positions* but much less jitter.
    """
    n = len(raw_positions)
    if n == 0:
        return raw_positions

    # 1. Interpolate None gaps linearly
    filled = list(raw_positions)
    for i in range(n):
        if filled[i] is not None:
            continue
        # find previous and next valid points
        prev_idx = next_idx = None
        for j in range(i - 1, -1, -1):
            if filled[j] is not None:
                prev_idx = j
                break
        for j in range(i + 1, n):
            if raw_positions[j] is not None:
                next_idx = j
                break
        if prev_idx is not None and next_idx is not None:
            t = (i - prev_idx) / (next_idx - prev_idx)
            px, py = filled[prev_idx]
            nx, ny = raw_positions[next_idx]
            filled[i] = (int(px + (nx - px) * t), int(py + (ny - py) * t))
        elif prev_idx is not None:
            filled[i] = filled[prev_idx]
        elif next_idx is not None:
            filled[i] = raw_positions[next_idx]

    # 2. Moving-average smooth
    half = window // 2
    smoothed = [None] * n
    for i in range(n):
        if filled[i] is None:
            continue
        xs, ys = [], []
        for j in range(max(0, i - half), min(n, i + half + 1)):
            if filled[j] is not None:
                xs.append(filled[j][0])
                ys.append(filled[j][1])
        if xs:
            smoothed[i] = (int(sum(xs) / len(xs)), int(sum(ys) / len(ys)))

    return smoothed


def _catmull_rom_spline(points, num_interpolated=3):
    """
    Generate a smooth curve through *points* using Catmull-Rom interpolation.
    Returns a list of (x, y) tuples with *num_interpolated* extra points
    between each pair.
    """
    if len(points) < 2:
        return list(points)
    if len(points) == 2:
        return list(points)

    result = []
    # Pad start/end so every segment has 4 control points
    pts = [points[0]] + list(points) + [points[-1]]

    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        result.append(p1)
        for s in range(1, num_interpolated + 1):
            t = s / (num_interpolated + 1)
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (
                (2 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
            )
            result.append((int(x), int(y)))
    result.append(pts[-2])
    return result


def _draw_hand_trail(output, wrist_positions, current_frame):
    """Draw a smooth wrist trail (hand path arc) on the frame.

    Uses pre-smoothed wrist_positions and Catmull-Rom spline interpolation
    for a continuous, professional-looking arc instead of raw jittery lines.
    """
    # Collect trail points (last ~60 raw frames)
    trail_raw = []
    for i in range(max(0, current_frame - 60), current_frame + 1):
        if i < len(wrist_positions) and wrist_positions[i] is not None:
            trail_raw.append(wrist_positions[i])

    if len(trail_raw) < 2:
        # Still draw current dot even if not enough for a line
        if current_frame < len(wrist_positions) and wrist_positions[current_frame] is not None:
            pt = wrist_positions[current_frame]
            cv2.circle(output, pt, 8, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(output, pt, 5, ATHLIFYR_COLOR_BGR, -1, cv2.LINE_AA)
        return

    # Sub-sample to reduce density before spline (every 2nd point keeps shape)
    if len(trail_raw) > 8:
        key_points = trail_raw[::2]
        # Always include the last point (current position)
        if key_points[-1] != trail_raw[-1]:
            key_points.append(trail_raw[-1])
    else:
        key_points = trail_raw

    # Generate smooth spline curve
    smooth_curve = _catmull_rom_spline(key_points, num_interpolated=4)

    if len(smooth_curve) >= 2:
        # Convert to numpy array for cv2.polylines
        import numpy as np
        pts_array = np.array(smooth_curve, dtype=np.int32).reshape((-1, 1, 2))

        # Glow (thicker, darker)
        cv2.polylines(output, [pts_array], isClosed=False, color=(30, 75, 130), thickness=6, lineType=cv2.LINE_AA)
        # Main line (golden Athlifyr)
        cv2.polylines(output, [pts_array], isClosed=False, color=ATHLIFYR_COLOR_BGR, thickness=3, lineType=cv2.LINE_AA)

    # Current wrist dot
    if current_frame < len(wrist_positions) and wrist_positions[current_frame] is not None:
        pt = wrist_positions[current_frame]
        cv2.circle(output, pt, 8, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(output, pt, 5, ATHLIFYR_COLOR_BGR, -1, cv2.LINE_AA)


def _draw_phase_label(output, phase_name, width, height):
    """Draw the current swing phase as a label on the frame."""
    label = phase_name.upper().replace("_", " ")
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 1.0
    thickness = 2
    (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)

    x = 20
    y = 50
    cv2.rectangle(output, (x - 5, y - th - 10), (x + tw + 10, y + 10), (0, 0, 0), -1)
    cv2.putText(output, label, (x, y), font, scale, GOLF_PHASE_COLOR, thickness, cv2.LINE_AA)


def process_golf_swing_video(
    input_path: str,
    output_path: str,
    show_angles: bool = True,
    show_body: bool = True,
    max_duration_sec: float = 30.0,
) -> Dict[str, Any]:
    """
    Process a golf swing video with pose estimation, phase detection,
    angle measurement, and hand-path visualisation.

    Args:
        input_path: Path to input video
        output_path: Path to output video
        show_angles: Whether to show angle values on video
        show_body: Whether to draw body skeleton on video
        max_duration_sec: Maximum video duration to process

    Returns:
        Dictionary with processing stats, phases, angles and metrics
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError("Could not open video file")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    max_frames = int(max_duration_sec * fps)
    frames_to_process = min(total_frames, max_frames)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # ---------- collection buffers ----------
    frames_processed = 0
    frames_with_pose = 0
    all_angles: list = []
    skeleton_frames: list = []
    landmark_frames: list = []            # list of Landmark lists per frame
    wrist_positions: list = []            # (x, y) | None per frame (lead hand)
    hip_center_positions: list = []       # (x, y) | None per frame
    raw_frames: list = []                 # keep frames for 2nd pass draw

    # ======== PASS 1 — pose estimation + data collection ========
    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.3,
        min_tracking_confidence=0.3,
    ) as pose:
        while frames_processed < frames_to_process:
            ret, frame = cap.read()
            if not ret:
                break

            raw_frames.append(frame.copy())
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb_frame)

            if results.pose_landmarks:
                frames_with_pose += 1

                all_landmarks = extract_all_landmarks_3d(results, width, height)
                landmark_dict = {lm.name: lm for lm in all_landmarks}
                landmark_frames.append(all_landmarks)

                # --- wrist position (lead hand = left for right-handed golfer) ---
                lw = landmark_dict.get("left_wrist")
                rw = landmark_dict.get("right_wrist")
                wrist = lw if (lw and lw.visibility > 0.3) else rw
                if wrist and wrist.visibility > 0.3:
                    wrist_positions.append((wrist.pixel_x, wrist.pixel_y))
                else:
                    wrist_positions.append(None)

                # --- hip centre ---
                lh = landmark_dict.get("left_hip")
                rh = landmark_dict.get("right_hip")
                if lh and rh and lh.visibility > 0.3 and rh.visibility > 0.3:
                    hip_center_positions.append(((lh.pixel_x + rh.pixel_x) // 2, (lh.pixel_y + rh.pixel_y) // 2))
                else:
                    hip_center_positions.append(None)

                # --- standard body angles ---
                angles = {}
                if all(landmark_dict.get(k) for k in ["left_shoulder", "left_elbow", "left_wrist"]):
                    angles["left_elbow"] = calculate_angle(
                        landmark_dict["left_shoulder"], landmark_dict["left_elbow"], landmark_dict["left_wrist"])
                if all(landmark_dict.get(k) for k in ["right_shoulder", "right_elbow", "right_wrist"]):
                    angles["right_elbow"] = calculate_angle(
                        landmark_dict["right_shoulder"], landmark_dict["right_elbow"], landmark_dict["right_wrist"])
                if all(landmark_dict.get(k) for k in ["left_hip", "left_knee", "left_ankle"]):
                    angles["left_knee"] = calculate_angle(
                        landmark_dict["left_hip"], landmark_dict["left_knee"], landmark_dict["left_ankle"])
                if all(landmark_dict.get(k) for k in ["right_hip", "right_knee", "right_ankle"]):
                    angles["right_knee"] = calculate_angle(
                        landmark_dict["right_hip"], landmark_dict["right_knee"], landmark_dict["right_ankle"])
                if all(landmark_dict.get(k) for k in ["left_shoulder", "left_hip", "left_knee"]):
                    angles["back_angle"] = calculate_angle(
                        landmark_dict["left_shoulder"], landmark_dict["left_hip"], landmark_dict["left_knee"])
                all_angles.append(angles)

                # Skeleton 3D data
                full_pose = PoseResult(detected=True, landmarks=all_landmarks, angles=angles,
                                       frame_width=width, frame_height=height)
                skeleton_frames.append(full_pose.to_skeleton_3d())
            else:
                landmark_frames.append([])
                wrist_positions.append(None)
                hip_center_positions.append(None)
                all_angles.append({})
                skeleton_frames.append({"landmarks": [], "bones": [], "frame_width": width, "frame_height": height})

            frames_processed += 1

    cap.release()

    # ======== Phase detection & metrics ========
    phases = _detect_swing_phases(wrist_positions, fps)
    swing_detected = len(phases) >= 3

    golf_metrics = _compute_golf_metrics(phases, wrist_positions, hip_center_positions, fps)
    swing_angles = _measure_swing_angles(landmark_frames, phases, width, height) if swing_detected else {}

    # Build phase lookup for frame → phase name
    phase_for_frame = [None] * frames_processed
    for p in phases:
        for f in range(p["start_frame"], min(p["end_frame"] + 1, frames_processed)):
            phase_for_frame[f] = p["name"]

    # Smooth wrist positions for a clean hand trail (removes jitter)
    smooth_window = max(5, int(fps * 0.2))  # ~200ms window, adapts to FPS
    if smooth_window % 2 == 0:
        smooth_window += 1  # keep odd for symmetry
    smoothed_wrist = _smooth_wrist_positions(wrist_positions, window=smooth_window)

    # ======== PASS 2 — render output video ========
    for i, frame in enumerate(raw_frames):
        output_frame = frame.copy()

        # Draw body skeleton
        if show_body and i < len(landmark_frames) and landmark_frames[i]:
            key_lm = [lm for lm in landmark_frames[i] if lm.name in KEY_LANDMARKS]
            pr = PoseResult(detected=True, landmarks=key_lm,
                            angles=all_angles[i] if i < len(all_angles) else {},
                            frame_width=width, frame_height=height)
            output_frame = draw_full_body_skeleton(output_frame, pr, draw_angles=show_angles)

        # Draw hand trail (golden arc) — uses smoothed positions
        _draw_hand_trail(output_frame, smoothed_wrist, i)

        # Draw phase label
        if phase_for_frame[i]:
            _draw_phase_label(output_frame, phase_for_frame[i], width, height)

        # Watermark
        draw_watermark(output_frame)

        out.write(output_frame)

    out.release()

    # Re-encode
    reencode_h264(output_path, output_path)

    # Average angles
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
        "duration_sec": round(frames_processed / fps, 2) if fps > 0 else 0,
        "skeleton_frames": skeleton_frames,
        "all_angles": all_angles,
        # Golf-specific
        "swing_detected": swing_detected,
        "phases": phases,
        "swing_angles": swing_angles,
        "swing_metrics": golf_metrics,
    }