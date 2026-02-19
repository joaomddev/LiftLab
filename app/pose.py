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
    
    # Define skeleton connections (pairs of landmarks to connect)
    connections = [
        # Head
        ("nose", "left_ear"),
        ("nose", "right_ear"),
        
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
        ("left_ankle", "left_heel"),
        ("left_ankle", "left_foot_index"),
        
        # Right leg
        ("right_hip", "right_knee"),
        ("right_knee", "right_ankle"),
        ("right_ankle", "right_heel"),
        ("right_ankle", "right_foot_index"),
    ]
    
    # Draw connections (bones)
    for start_name, end_name in connections:
        if start_name in lm_dict and end_name in lm_dict:
            start = lm_dict[start_name]
            end = lm_dict[end_name]
            
            # Only draw if both points are visible enough
            if start.visibility > 0.5 and end.visibility > 0.5:
                pt1 = (start.pixel_x, start.pixel_y)
                pt2 = (end.pixel_x, end.pixel_y)
                
                # Draw bone line in golden color
                cv2.line(output, pt1, pt2, ATHLIFYR_COLOR_BGR, 3)
    
    # Draw landmarks (joints)
    for lm in pose_result.landmarks:
        if lm.visibility > 0.5:
            center = (lm.pixel_x, lm.pixel_y)
            
            # Outer circle (white)
            cv2.circle(output, center, 8, (255, 255, 255), -1)
            # Inner circle (golden)
            cv2.circle(output, center, 6, ATHLIFYR_COLOR_BGR, -1)
    
    # Draw angles if requested
    if draw_angles and pose_result.angles:
        y_offset = 30
        for angle_name, angle_value in pose_result.angles.items():
            text = f"{angle_name}: {angle_value:.0f}°"
            cv2.putText(
                output,
                text,
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                3  # Shadow
            )
            cv2.putText(
                output,
                text,
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                ATHLIFYR_COLOR_BGR,
                2
            )
            y_offset += 25
    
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
