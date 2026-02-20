"""Barbell tracking module using OpenCV trackers."""

import math
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass, field
from enum import Enum

import cv2
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import savgol_filter

from .video_io import VideoInfo, read_frame_at, read_frames, ms_to_frame, frame_to_ms


class TrackerType(Enum):
    """Available tracker types."""
    CSRT = "csrt"
    KCF = "kcf"
    MOSSE = "mosse"


@dataclass
class TrackingPoint:
    """A single tracked point."""
    frame_idx: int
    timestamp_ms: float
    x: float
    y: float
    confidence: float
    bbox: Optional[Tuple[int, int, int, int]] = None  # x, y, w, h


@dataclass
class TrackingResult:
    """Result of tracking operation."""
    points: List[TrackingPoint] = field(default_factory=list)
    success: bool = True
    error_message: Optional[str] = None
    
    @property
    def valid_points(self) -> List[TrackingPoint]:
        """Return points with confidence > 0."""
        return [p for p in self.points if p.confidence > 0]
    
    def get_trajectory(self) -> List[Tuple[float, float]]:
        """Get list of (x, y) coordinates for valid points."""
        return [(p.x, p.y) for p in self.valid_points]
    
    def compute_metrics(self) -> Dict[str, float]:
        """Compute tracking metrics."""
        valid = self.valid_points
        
        if len(valid) < 2:
            return {
                "total_travel_px": 0.0,
                "max_vertical_displacement_px": 0.0,
                "max_horizontal_displacement_px": 0.0,
                "tracking_success_rate": 0.0 if not self.points else (len(valid) / len(self.points)) * 100
            }
        
        # Total travel distance
        total_travel = 0.0
        for i in range(1, len(valid)):
            dx = valid[i].x - valid[i-1].x
            dy = valid[i].y - valid[i-1].y
            total_travel += math.sqrt(dx*dx + dy*dy)
        
        # Max displacements from starting point
        start_x, start_y = valid[0].x, valid[0].y
        max_vert = max(abs(p.y - start_y) for p in valid)
        max_horiz = max(abs(p.x - start_x) for p in valid)
        
        success_rate = (len(valid) / len(self.points)) * 100 if self.points else 0.0
        
        return {
            "total_travel_px": total_travel,
            "max_vertical_displacement_px": max_vert,
            "max_horizontal_displacement_px": max_horiz,
            "tracking_success_rate": success_rate
        }


def create_tracker(tracker_type: TrackerType = TrackerType.CSRT) -> cv2.Tracker:
    """
    Create an OpenCV tracker.
    
    Args:
        tracker_type: Type of tracker to create
        
    Returns:
        OpenCV Tracker object
    """
    # In OpenCV 4.5.1+, trackers are in cv2.legacy module
    if tracker_type == TrackerType.CSRT:
        if hasattr(cv2, 'TrackerCSRT_create'):
            return cv2.TrackerCSRT_create()
        else:
            return cv2.legacy.TrackerCSRT_create()
    elif tracker_type == TrackerType.KCF:
        if hasattr(cv2, 'TrackerKCF_create'):
            return cv2.TrackerKCF_create()
        else:
            return cv2.legacy.TrackerKCF_create()
    elif tracker_type == TrackerType.MOSSE:
        if hasattr(cv2, 'TrackerMOSSE_create'):
            return cv2.TrackerMOSSE_create()
        else:
            return cv2.legacy.TrackerMOSSE_create()
    else:
        return cv2.TrackerCSRT_create()


def get_initial_bbox(
    frame: np.ndarray,
    seed_x: int,
    seed_y: int,
    roi_size: int = 120
) -> Tuple[int, int, int, int]:
    """
    Create initial bounding box centered on seed point.
    
    Args:
        frame: Video frame
        seed_x: X coordinate of seed point
        seed_y: Y coordinate of seed point
        roi_size: Size of the ROI (width and height)
        
    Returns:
        Bounding box as (x, y, width, height)
    """
    h, w = frame.shape[:2]
    half_size = roi_size // 2
    
    # Calculate bbox ensuring it stays within frame bounds
    x = max(0, seed_x - half_size)
    y = max(0, seed_y - half_size)
    
    # Adjust if bbox goes beyond frame
    bbox_w = min(roi_size, w - x)
    bbox_h = min(roi_size, h - y)
    
    return (x, y, bbox_w, bbox_h)


def refine_center_hough_circles(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    current_center: Tuple[float, float]
) -> Tuple[float, float, float]:
    """
    Refine center using Hough circles detection.
    
    Args:
        frame: Video frame
        bbox: Current bounding box
        current_center: Current estimated center
        
    Returns:
        Tuple of (refined_x, refined_y, confidence)
    """
    x, y, w, h = bbox
    roi = frame[y:y+h, x:x+w]
    
    if roi.size == 0:
        return current_center[0], current_center[1], 0.5
    
    # Convert to grayscale
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
    
    # Apply blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    
    # Detect circles
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=20,
        param1=50,
        param2=30,
        minRadius=10,
        maxRadius=min(w, h) // 2
    )
    
    if circles is not None:
        # Get the most prominent circle (first one)
        circle = circles[0][0]
        refined_x = x + circle[0]
        refined_y = y + circle[1]
        confidence = 0.9
        return refined_x, refined_y, confidence
    
    return current_center[0], current_center[1], 0.6


def refine_center_edges(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    current_center: Tuple[float, float]
) -> Tuple[float, float, float]:
    """
    Refine center using edge detection and centroid calculation.
    
    Args:
        frame: Video frame
        bbox: Current bounding box
        current_center: Current estimated center
        
    Returns:
        Tuple of (refined_x, refined_y, confidence)
    """
    x, y, w, h = bbox
    roi = frame[y:y+h, x:x+w]
    
    if roi.size == 0:
        return current_center[0], current_center[1], 0.5
    
    # Convert to grayscale
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
    
    # Edge detection
    edges = cv2.Canny(gray, 50, 150)
    
    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # Get largest contour
        largest = max(contours, key=cv2.contourArea)
        
        # Calculate moments and centroid
        M = cv2.moments(largest)
        if M["m00"] > 0:
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
            refined_x = x + cx
            refined_y = y + cy
            confidence = 0.8
            return refined_x, refined_y, confidence
    
    return current_center[0], current_center[1], 0.5


def smooth_trajectory(
    points: List[TrackingPoint],
    method: str = "savgol",
    window_size: int = 5
) -> List[TrackingPoint]:
    """
    Apply temporal smoothing to trajectory.
    
    Args:
        points: List of tracking points
        method: Smoothing method ('moving_avg', 'savgol')
        window_size: Window size for smoothing
        
    Returns:
        Smoothed tracking points
    """
    if len(points) < window_size:
        return points
    
    # Extract coordinates
    x_coords = np.array([p.x for p in points])
    y_coords = np.array([p.y for p in points])
    
    # Create mask for valid points
    valid_mask = np.array([p.confidence > 0 for p in points])
    
    if np.sum(valid_mask) < window_size:
        return points
    
    if method == "moving_avg":
        # Simple moving average
        x_smooth = uniform_filter1d(x_coords, size=window_size, mode='nearest')
        y_smooth = uniform_filter1d(y_coords, size=window_size, mode='nearest')
    elif method == "savgol":
        # Savitzky-Golay filter (preserves peaks better)
        window = min(window_size, len(points))
        if window % 2 == 0:
            window -= 1
        if window < 3:
            return points
        
        polyorder = min(2, window - 1)
        x_smooth = savgol_filter(x_coords, window, polyorder, mode='nearest')
        y_smooth = savgol_filter(y_coords, window, polyorder, mode='nearest')
    else:
        return points
    
    # Update points with smoothed coordinates
    smoothed_points = []
    for i, p in enumerate(points):
        if valid_mask[i]:
            smoothed_points.append(TrackingPoint(
                frame_idx=p.frame_idx,
                timestamp_ms=p.timestamp_ms,
                x=float(x_smooth[i]),
                y=float(y_smooth[i]),
                confidence=p.confidence,
                bbox=p.bbox
            ))
        else:
            smoothed_points.append(p)
    
    return smoothed_points


class BarbellTracker:
    """Main tracker class for barbell path tracking."""
    
    def __init__(
        self,
        tracker_type: TrackerType = TrackerType.CSRT,
        roi_size: int = 120,
        confidence_threshold: float = 0.3,
        use_refinement: bool = True,
        smoothing: bool = True,
        smoothing_window: int = 5
    ):
        """
        Initialize barbell tracker.
        
        Args:
            tracker_type: Type of OpenCV tracker to use
            roi_size: Size of ROI for tracking
            confidence_threshold: Minimum confidence to consider tracking valid
            use_refinement: Whether to refine center position
            smoothing: Whether to apply trajectory smoothing
            smoothing_window: Window size for smoothing
        """
        self.tracker_type = tracker_type
        self.roi_size = roi_size
        self.confidence_threshold = confidence_threshold
        self.use_refinement = use_refinement
        self.smoothing = smoothing
        self.smoothing_window = smoothing_window
    
    def track_forward(
        self,
        video_path: str,
        video_info: VideoInfo,
        seed_x: int,
        seed_y: int,
        seed_frame: int,
        end_frame: Optional[int] = None
    ) -> TrackingResult:
        """
        Track forward from seed frame.
        
        Args:
            video_path: Path to video file
            video_info: Video metadata
            seed_x: X coordinate of seed point
            seed_y: Y coordinate of seed point
            seed_frame: Starting frame index
            end_frame: Ending frame index (None for end of video)
            
        Returns:
            TrackingResult with tracked points
        """
        result = TrackingResult()
        
        if end_frame is None:
            end_frame = video_info.frame_count
        
        # Validate seed frame
        if seed_frame < 0 or seed_frame >= video_info.frame_count:
            result.success = False
            result.error_message = f"Seed frame {seed_frame} out of range [0, {video_info.frame_count})"
            return result
        
        # Read seed frame and initialize tracker
        try:
            seed_frame_img = read_frame_at(video_path, seed_frame)
        except Exception as e:
            result.success = False
            result.error_message = f"Failed to read seed frame: {str(e)}"
            return result
        
        # Validate seed point
        h, w = seed_frame_img.shape[:2]
        if seed_x < 0 or seed_x >= w or seed_y < 0 or seed_y >= h:
            result.success = False
            result.error_message = f"Seed point ({seed_x}, {seed_y}) out of frame bounds ({w}x{h})"
            return result
        
        # Create initial bbox
        bbox = get_initial_bbox(seed_frame_img, seed_x, seed_y, self.roi_size)
        
        # Create and initialize tracker
        tracker = create_tracker(self.tracker_type)
        tracker.init(seed_frame_img, bbox)
        
        # Add seed frame point
        result.points.append(TrackingPoint(
            frame_idx=seed_frame,
            timestamp_ms=frame_to_ms(seed_frame, video_info.fps),
            x=float(seed_x),
            y=float(seed_y),
            confidence=1.0,
            bbox=bbox
        ))
        
        # Track forward
        last_known_pos = (seed_x, seed_y)
        
        for frame_idx, frame in read_frames(video_path, seed_frame + 1, end_frame):
            success, new_bbox = tracker.update(frame)
            
            if success:
                # Calculate center of bbox
                x, y, bw, bh = [int(v) for v in new_bbox]
                center_x = x + bw / 2
                center_y = y + bh / 2
                confidence = 0.8
                
                # Optional refinement
                if self.use_refinement:
                    refined_x, refined_y, ref_conf = refine_center_hough_circles(
                        frame, (x, y, bw, bh), (center_x, center_y)
                    )
                    
                    # Only use refined position if confidence is high AND
                    # the refined position is close to the tracker bbox center.
                    # This prevents Hough from "hijacking" the path with a
                    # false-positive circle elsewhere in the ROI.
                    ref_dist = math.sqrt((refined_x - center_x)**2 + (refined_y - center_y)**2)
                    max_ref_shift = max(bw, bh) * 0.25  # at most 25 % of bbox
                    if ref_conf > 0.7 and ref_dist <= max_ref_shift:
                        center_x, center_y = refined_x, refined_y
                        confidence = max(confidence, ref_conf)
                
                # Validate position is reasonable (not too far from last known)
                dist = math.sqrt((center_x - last_known_pos[0])**2 + (center_y - last_known_pos[1])**2)
                max_reasonable_dist = max(bw, bh) * 0.8  # should not jump more than 80% of bbox per frame

                if dist > max_reasonable_dist:
                    # Jump is too large — the tracker probably drifted.
                    # Keep last known position and lower confidence so the
                    # smoothing pass can iron it out.
                    center_x, center_y = last_known_pos
                    confidence = 0.2
                
                if confidence >= self.confidence_threshold:
                    last_known_pos = (center_x, center_y)
                
                result.points.append(TrackingPoint(
                    frame_idx=frame_idx,
                    timestamp_ms=frame_to_ms(frame_idx, video_info.fps),
                    x=float(center_x),
                    y=float(center_y),
                    confidence=confidence,
                    bbox=(x, y, bw, bh)
                ))
            else:
                # Tracking failed - try to recover
                recovery_success, new_pos = self._attempt_recovery(
                    frame, last_known_pos, video_info
                )
                
                if recovery_success:
                    center_x, center_y = new_pos
                    confidence = 0.4
                    last_known_pos = (center_x, center_y)
                    
                    # Re-initialize tracker
                    bbox = get_initial_bbox(frame, int(center_x), int(center_y), self.roi_size)
                    tracker = create_tracker(self.tracker_type)
                    tracker.init(frame, bbox)
                    
                    result.points.append(TrackingPoint(
                        frame_idx=frame_idx,
                        timestamp_ms=frame_to_ms(frame_idx, video_info.fps),
                        x=float(center_x),
                        y=float(center_y),
                        confidence=confidence,
                        bbox=bbox
                    ))
                else:
                    # Mark as failed tracking for this frame
                    result.points.append(TrackingPoint(
                        frame_idx=frame_idx,
                        timestamp_ms=frame_to_ms(frame_idx, video_info.fps),
                        x=float(last_known_pos[0]),
                        y=float(last_known_pos[1]),
                        confidence=0.0,
                        bbox=None
                    ))
        
        return result
    
    def track_backward(
        self,
        video_path: str,
        video_info: VideoInfo,
        seed_x: int,
        seed_y: int,
        seed_frame: int
    ) -> TrackingResult:
        """
        Track backward from seed frame to start.
        
        Args:
            video_path: Path to video file
            video_info: Video metadata
            seed_x: X coordinate of seed point
            seed_y: Y coordinate of seed point
            seed_frame: Starting frame index
            
        Returns:
            TrackingResult with tracked points (reversed)
        """
        if seed_frame <= 0:
            return TrackingResult()
        
        result = TrackingResult()
        
        # For backward tracking, we process frames in reverse
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            result.success = False
            result.error_message = "Cannot open video for backward tracking"
            return result
        
        try:
            # Read all frames up to seed_frame and process in reverse
            frames_to_process = []
            for frame_idx in range(seed_frame - 1, -1, -1):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if not ret:
                    break
                frames_to_process.append((frame_idx, frame))
            
            if not frames_to_process:
                return result
            
            # Initialize tracker on the first frame (seed_frame - 1) using the
            # seed point.  We record this frame's position directly from the
            # tracker init (bbox center) and only call tracker.update() starting
            # from the *second* frame in the list to avoid updating on the same
            # frame we initialised on (which gives unreliable results).
            first_frame_idx, first_frame = frames_to_process[0]
            
            bbox = get_initial_bbox(first_frame, seed_x, seed_y, self.roi_size)
            tracker = create_tracker(self.tracker_type)
            tracker.init(first_frame, bbox)

            # Record the first backward frame at the seed position
            last_known_pos = (float(seed_x), float(seed_y))
            result.points.append(TrackingPoint(
                frame_idx=first_frame_idx,
                timestamp_ms=frame_to_ms(first_frame_idx, video_info.fps),
                x=last_known_pos[0],
                y=last_known_pos[1],
                confidence=0.9,
                bbox=bbox
            ))

            # Track from the second frame onward (already in reverse order)
            for frame_idx, frame in frames_to_process[1:]:
                success, new_bbox = tracker.update(frame)
                
                if success:
                    x, y, bw, bh = [int(v) for v in new_bbox]
                    center_x = x + bw / 2
                    center_y = y + bh / 2
                    confidence = 0.8
                    
                    if self.use_refinement:
                        refined_x, refined_y, ref_conf = refine_center_hough_circles(
                            frame, (x, y, bw, bh), (center_x, center_y)
                        )
                        ref_dist = math.sqrt((refined_x - center_x)**2 + (refined_y - center_y)**2)
                        max_ref_shift = max(bw, bh) * 0.25
                        if ref_conf > 0.7 and ref_dist <= max_ref_shift:
                            center_x, center_y = refined_x, refined_y
                            confidence = max(confidence, ref_conf)

                    # Jump guard — same as track_forward
                    dist = math.sqrt((center_x - last_known_pos[0])**2 + (center_y - last_known_pos[1])**2)
                    max_reasonable_dist = max(bw, bh) * 0.8
                    if dist > max_reasonable_dist:
                        center_x, center_y = last_known_pos
                        confidence = 0.2

                    if confidence >= self.confidence_threshold:
                        last_known_pos = (center_x, center_y)
                    
                    result.points.append(TrackingPoint(
                        frame_idx=frame_idx,
                        timestamp_ms=frame_to_ms(frame_idx, video_info.fps),
                        x=float(center_x),
                        y=float(center_y),
                        confidence=confidence,
                        bbox=(x, y, bw, bh)
                    ))
                else:
                    result.points.append(TrackingPoint(
                        frame_idx=frame_idx,
                        timestamp_ms=frame_to_ms(frame_idx, video_info.fps),
                        x=float(last_known_pos[0]),
                        y=float(last_known_pos[1]),
                        confidence=0.0,
                        bbox=None
                    ))
            
            # Reverse to get chronological order
            result.points.reverse()
            
        finally:
            cap.release()
        
        return result
    
    def track_bidirectional(
        self,
        video_path: str,
        video_info: VideoInfo,
        seed_x: int,
        seed_y: int,
        seed_frame: int
    ) -> TrackingResult:
        """
        Track both backward and forward from seed frame.
        
        Args:
            video_path: Path to video file
            video_info: Video metadata
            seed_x: X coordinate of seed point
            seed_y: Y coordinate of seed point
            seed_frame: Starting frame index
            
        Returns:
            TrackingResult with all tracked points
        """
        # Track backward
        backward_result = self.track_backward(
            video_path, video_info, seed_x, seed_y, seed_frame
        )
        
        # Track forward
        forward_result = self.track_forward(
            video_path, video_info, seed_x, seed_y, seed_frame
        )
        
        # Merge results
        result = TrackingResult()
        
        if not forward_result.success:
            result.success = False
            result.error_message = forward_result.error_message
            return result
        
        # Combine: backward points + forward points (excluding duplicate seed frame)
        result.points = backward_result.points + forward_result.points
        
        # Sort by frame index to ensure correct order
        result.points.sort(key=lambda p: p.frame_idx)
        
        # Apply smoothing if enabled
        if self.smoothing and len(result.points) >= self.smoothing_window:
            result.points = smooth_trajectory(
                result.points, 
                method="savgol",
                window_size=self.smoothing_window
            )
        
        return result
    
    def _attempt_recovery(
        self,
        frame: np.ndarray,
        last_known_pos: Tuple[float, float],
        video_info: VideoInfo
    ) -> Tuple[bool, Tuple[float, float]]:
        """
        Attempt to recover tracking using a larger search window.
        
        Args:
            frame: Current frame
            last_known_pos: Last known position
            video_info: Video metadata
            
        Returns:
            Tuple of (success, new_position)
        """
        h, w = frame.shape[:2]
        search_size = self.roi_size * 2
        
        # Create search ROI
        x = max(0, int(last_known_pos[0] - search_size / 2))
        y = max(0, int(last_known_pos[1] - search_size / 2))
        sw = min(search_size, w - x)
        sh = min(search_size, h - y)
        
        search_roi = frame[y:y+sh, x:x+sw]
        
        if search_roi.size == 0:
            return False, last_known_pos
        
        # Try circle detection in larger area
        gray = cv2.cvtColor(search_roi, cv2.COLOR_BGR2GRAY) if len(search_roi.shape) == 3 else search_roi
        blurred = cv2.GaussianBlur(gray, (9, 9), 2)
        
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=30,
            param1=50,
            param2=25,
            minRadius=15,
            maxRadius=min(sw, sh) // 2
        )
        
        if circles is not None:
            # Find circle closest to last known position
            best_circle = None
            best_dist = float('inf')
            
            for circle in circles[0]:
                cx, cy = x + circle[0], y + circle[1]
                dist = math.sqrt((cx - last_known_pos[0])**2 + (cy - last_known_pos[1])**2)
                
                if dist < best_dist:
                    best_dist = dist
                    best_circle = (cx, cy)
            
            if best_circle and best_dist < search_size:
                return True, best_circle
        
        return False, last_known_pos
