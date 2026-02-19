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
    Draw skeleton overlay on frame with Athlifyr branding.
    
    Args:
        frame: BGR image
        pose_result: Pose estimation result
        draw_angles: Whether to draw angle values
        
    Returns:
        Frame with skeleton drawn
    """
    if not pose_result.detected:
        # Draw "No pose detected" message
        cv2.putText(
            frame,
            "Pose not detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            2
        )
        return frame
    
    output = frame.copy()
    h, w = frame.shape[:2]
    
    # Create landmark lookup
    lm_dict = {lm.name: lm for lm in pose_result.landmarks}
    
    # ============================================================
    # PRO FITNESS ANALYSIS STYLE - Like professional motion analysis
    # Green neon lines, big joint circles, angle labels at joints
    # ============================================================
    
    # Colors (BGR format)
    NEON_GREEN = (57, 255, 20)       # Bright neon green for lines
    JOINT_BORDER = (0, 255, 255)     # Yellow border for circles
    JOINT_CENTER = (0, 0, 0)         # Black center
    ANGLE_COLOR = (0, 255, 255)      # Yellow for angle text
    
    def get_best_side():
        """Determine which side of the body is more visible (left or right)"""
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
    
    def draw_pro_line(pt1, pt2, thickness=4):
        """Draw a thick neon green line"""
        if pt1 is None or pt2 is None:
            return
        # Main line (neon green)
        cv2.line(output, pt1, pt2, NEON_GREEN, thickness, cv2.LINE_AA)
    
    def draw_big_joint(center, radius_outer=18, radius_inner=12):
        """Draw a big professional joint marker (yellow border, black center)"""
        if center is None:
            return
        # Outer yellow ring
        cv2.circle(output, center, radius_outer, JOINT_BORDER, 3, cv2.LINE_AA)
        # Inner black fill
        cv2.circle(output, center, radius_inner, JOINT_CENTER, -1, cv2.LINE_AA)
        # Small center dot (optional accent)
        cv2.circle(output, center, 4, JOINT_BORDER, -1, cv2.LINE_AA)
    
    def draw_angle_label(center, angle_value, offset_x=25, offset_y=-10):
        """Draw angle value next to a joint with degree symbol"""
        if center is None or angle_value is None:
            return
        
        # Use simple number without special char (OpenCV doesn't support Unicode well)
        text = f"{int(angle_value)}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.2
        thickness = 3
        
        # Position text near the joint
        text_pos = (center[0] + offset_x, center[1] + offset_y)
        
        # Get text size to position the degree symbol
        (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
        
        # Draw shadow for better visibility
        cv2.putText(output, text, (text_pos[0] + 2, text_pos[1] + 2), 
                    font, font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        # Draw main text (yellow)
        cv2.putText(output, text, text_pos, 
                    font, font_scale, ANGLE_COLOR, thickness, cv2.LINE_AA)
        
        # Draw degree symbol as a small circle (°)
        degree_center = (text_pos[0] + text_w + 8, text_pos[1] - text_h + 8)
        cv2.circle(output, degree_center, 5, (0, 0, 0), 2, cv2.LINE_AA)  # Shadow
        cv2.circle(output, degree_center, 4, ANGLE_COLOR, 2, cv2.LINE_AA)  # Yellow ring
    
    def calculate_angle(pt1, pt2, pt3):
        """Calculate angle at pt2 between pt1-pt2-pt3"""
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
    
    # Determine which side is most visible
    side = get_best_side()
    
    # Get key points for the visible side
    shoulder = get_point(f"{side}_shoulder")
    hip = get_point(f"{side}_hip")
    knee = get_point(f"{side}_knee")
    ankle = get_point(f"{side}_ankle")
    
    # ============================================================
    # DRAW THE PRO SKELETON (3 main segments)
    # ============================================================
    
    LINE_THICK = 5
    
    # 1. TORSO - shoulder to hip
    draw_pro_line(shoulder, hip, LINE_THICK)
    
    # 2. UPPER LEG - hip to knee (thigh)
    draw_pro_line(hip, knee, LINE_THICK)
    
    # 3. LOWER LEG - knee to ankle (shin)
    draw_pro_line(knee, ankle, LINE_THICK)
    
    # ============================================================
    # CALCULATE ANGLES
    # ============================================================
    
    # Hip angle (shoulder-hip-knee)
    hip_angle = calculate_angle(shoulder, hip, knee)
    
    # Knee angle (hip-knee-ankle)
    knee_angle = calculate_angle(hip, knee, ankle)
    
    # ============================================================
    # DRAW BIG JOINT MARKERS
    # ============================================================
    
    # Main joints with big circles
    draw_big_joint(shoulder, 16, 10)
    draw_big_joint(hip, 20, 14)      # Bigger for hip (main pivot)
    draw_big_joint(knee, 20, 14)     # Bigger for knee (main pivot)
    draw_big_joint(ankle, 14, 8)
    
    # ============================================================
    # DRAW ANGLE LABELS AT JOINTS
    # ============================================================
    
    if draw_angles:
        # Hip angle - position to the right of hip
        if hip and hip_angle:
            draw_angle_label(hip, hip_angle, offset_x=30, offset_y=-15)
        
        # Knee angle - position to the right of knee
        if knee and knee_angle:
            draw_angle_label(knee, knee_angle, offset_x=30, offset_y=-15)
    
    # Draw Athlifyr watermark
    watermark = "Athlifyr"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, _), _ = cv2.getTextSize(watermark, font, 1.0, 2)
    cv2.putText(
        output,
        watermark,
        (w - text_w - 15 + 2, h - 15 + 2),
        font,
        1.0,
        (0, 0, 0),
        3
    )
    cv2.putText(
        output,
        watermark,
        (w - text_w - 15, h - 15),
        font,
        1.0,
        ATHLIFYR_COLOR_BGR,
        2
    )
    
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
            if p.valid:
                all_tracking_points.append((p.x, p.y))
    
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
                    if p.valid:
                        trail_points.append((p.x, p.y))
            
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
    
    This version shows both sides of the body for front/back views.
    """
    if not pose_result.detected:
        return frame
    
    output = frame.copy()
    h, w = frame.shape[:2]
    
    # Create landmark lookup
    lm_dict = {lm.name: lm for lm in pose_result.landmarks}
    
    # Colors (BGR format)
    NEON_GREEN = (57, 255, 20)       # Bright neon green for lines
    JOINT_BORDER = (0, 255, 255)     # Yellow border for circles
    JOINT_CENTER = (0, 0, 0)         # Black center
    ANGLE_COLOR = (0, 255, 255)      # Yellow for angle text
    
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
    
    # Draw all connections
    for start_name, end_name in connections:
        pt1 = get_point(start_name)
        pt2 = get_point(end_name)
        if pt1 and pt2:
            cv2.line(output, pt1, pt2, NEON_GREEN, 4, cv2.LINE_AA)
    
    # Draw joint markers
    key_joints = ["left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
                  "left_wrist", "right_wrist", "left_hip", "right_hip",
                  "left_knee", "right_knee", "left_ankle", "right_ankle"]
    
    for joint_name in key_joints:
        pt = get_point(joint_name)
        if pt:
            # Bigger markers for major joints
            is_major = "hip" in joint_name or "knee" in joint_name or "shoulder" in joint_name
            radius_outer = 14 if is_major else 10
            radius_inner = 10 if is_major else 7
            
            cv2.circle(output, pt, radius_outer, JOINT_BORDER, 2, cv2.LINE_AA)
            cv2.circle(output, pt, radius_inner, JOINT_CENTER, -1, cv2.LINE_AA)
            cv2.circle(output, pt, 3, JOINT_BORDER, -1, cv2.LINE_AA)
    
    # Draw angles if requested
    if draw_angles and pose_result.angles:
        def draw_angle_at_joint(joint_name: str, angle_key: str, offset_x: int, offset_y: int):
            if angle_key in pose_result.angles and pose_result.angles[angle_key]:
                pt = get_point(joint_name)
                if pt:
                    angle_val = pose_result.angles[angle_key]
                    text = f"{int(angle_val)}"
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    text_pos = (pt[0] + offset_x, pt[1] + offset_y)
                    
                    # Get text size for degree symbol
                    (text_w, text_h), _ = cv2.getTextSize(text, font, 0.9, 2)
                    
                    # Shadow
                    cv2.putText(output, text, (text_pos[0] + 2, text_pos[1] + 2),
                                font, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
                    # Main text
                    cv2.putText(output, text, text_pos,
                                font, 0.9, ANGLE_COLOR, 2, cv2.LINE_AA)
                    # Degree symbol
                    degree_center = (text_pos[0] + text_w + 6, text_pos[1] - text_h + 6)
                    cv2.circle(output, degree_center, 4, (0, 0, 0), 2, cv2.LINE_AA)
                    cv2.circle(output, degree_center, 3, ANGLE_COLOR, 2, cv2.LINE_AA)
        
        # Draw angles at joints
        draw_angle_at_joint("left_knee", "left_knee", 20, -10)
        draw_angle_at_joint("right_knee", "right_knee", -60, -10)
        draw_angle_at_joint("left_hip", "back_angle", 20, -10)
        draw_angle_at_joint("left_elbow", "left_elbow", 20, -10)
        draw_angle_at_joint("right_elbow", "right_elbow", -60, -10)
    
    # Draw Athlifyr watermark
    watermark = "Athlifyr"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, _), _ = cv2.getTextSize(watermark, font, 1.0, 2)
    cv2.putText(output, watermark, (w - text_w - 15 + 2, h - 15 + 2), font, 1.0, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(output, watermark, (w - text_w - 15, h - 15), font, 1.0, ATHLIFYR_COLOR_BGR, 2, cv2.LINE_AA)
    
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
