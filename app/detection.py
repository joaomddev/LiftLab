"""Automatic barbell/plate detection module."""

import cv2
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class DetectedObject:
    """Represents a detected barbell or plate."""
    x: int
    y: int
    width: int
    height: int
    confidence: float
    label: str  # "plate" or "barbell"
    
    @property
    def center(self) -> Tuple[int, int]:
        """Get center point of the detected object."""
        return (self.x + self.width // 2, self.y + self.height // 2)


def detect_circles(frame: np.ndarray, min_radius: int = 20, max_radius: int = 150) -> List[DetectedObject]:
    """
    Detect circular objects (weight plates) using Hough Circle Transform.
    
    Args:
        frame: Input frame (BGR)
        min_radius: Minimum circle radius to detect
        max_radius: Maximum circle radius to detect
        
    Returns:
        List of detected circular objects (likely plates)
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 2)
    
    # Detect circles using Hough transform
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=50,
        param1=100,
        param2=30,
        minRadius=min_radius,
        maxRadius=max_radius
    )
    
    detected = []
    if circles is not None:
        circles = np.uint16(np.around(circles))
        for circle in circles[0, :]:
            x, y, r = circle
            detected.append(DetectedObject(
                x=int(x - r),
                y=int(y - r),
                width=int(r * 2),
                height=int(r * 2),
                confidence=0.7,
                label="plate"
            ))
    
    return detected


def detect_edges_barbell(frame: np.ndarray) -> List[DetectedObject]:
    """
    Detect barbell bar using edge detection and line detection.
    
    Args:
        frame: Input frame (BGR)
        
    Returns:
        List of detected barbell bars
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    
    # Detect lines
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi/180,
        threshold=100,
        minLineLength=100,
        maxLineGap=10
    )
    
    detected = []
    if lines is not None:
        # Filter for mostly horizontal lines (barbell bar)
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
            
            # Horizontal lines (angle close to 0 or 180)
            if angle < 15 or angle > 165:
                length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
                if length > 100:  # Minimum length
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2
                    detected.append(DetectedObject(
                        x=min(x1, x2),
                        y=min(y1, y2) - 10,
                        width=abs(x2 - x1),
                        height=20,
                        confidence=0.5,
                        label="barbell"
                    ))
    
    return detected


def detect_contours(frame: np.ndarray, min_area: int = 1000, max_area: int = 50000) -> List[DetectedObject]:
    """
    Detect objects using contour detection.
    Good for finding weight plates based on their shape.
    
    Args:
        frame: Input frame (BGR)
        min_area: Minimum contour area
        max_area: Maximum contour area
        
    Returns:
        List of detected objects
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Adaptive thresholding
    thresh = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11, 2
    )
    
    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    detected = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if min_area < area < max_area:
            # Check circularity (plates are round)
            perimeter = cv2.arcLength(contour, True)
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                
                # Circular objects (plates) have circularity close to 1
                if circularity > 0.5:
                    x, y, w, h = cv2.boundingRect(contour)
                    aspect_ratio = w / h if h > 0 else 0
                    
                    # Filter by aspect ratio (plates are roughly square when viewed from side)
                    if 0.3 < aspect_ratio < 3.0:
                        detected.append(DetectedObject(
                            x=x,
                            y=y,
                            width=w,
                            height=h,
                            confidence=circularity,
                            label="plate"
                        ))
    
    return detected


def detect_barbell_auto(
    frame: np.ndarray,
    use_circles: bool = True,
    use_contours: bool = True,
    use_edges: bool = False
) -> List[DetectedObject]:
    """
    Automatically detect barbell and plates in a frame.
    Combines multiple detection methods.
    
    Args:
        frame: Input frame (BGR)
        use_circles: Use Hough circle detection
        use_contours: Use contour detection
        use_edges: Use edge/line detection for bar
        
    Returns:
        List of all detected objects, sorted by confidence
    """
    all_detections = []
    
    # Get frame dimensions for adaptive parameters
    height, width = frame.shape[:2]
    min_radius = max(15, width // 50)
    max_radius = min(200, width // 4)
    
    if use_circles:
        circles = detect_circles(frame, min_radius, max_radius)
        all_detections.extend(circles)
    
    if use_contours:
        min_area = max(500, (width * height) // 1000)
        max_area = (width * height) // 10
        contours = detect_contours(frame, min_area, max_area)
        all_detections.extend(contours)
    
    if use_edges:
        edges = detect_edges_barbell(frame)
        all_detections.extend(edges)
    
    # Sort by confidence
    all_detections.sort(key=lambda x: x.confidence, reverse=True)
    
    # Remove duplicates (objects with overlapping centers)
    filtered = []
    for det in all_detections:
        is_duplicate = False
        for existing in filtered:
            cx1, cy1 = det.center
            cx2, cy2 = existing.center
            distance = np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)
            if distance < 50:  # Within 50 pixels
                is_duplicate = True
                break
        if not is_duplicate:
            filtered.append(det)
    
    return filtered


def get_best_seed_point(frame: np.ndarray) -> Optional[Tuple[int, int, float]]:
    """
    Get the best seed point for tracking from automatic detection.
    
    Args:
        frame: Input frame (BGR)
        
    Returns:
        Tuple of (x, y, confidence) or None if no detection
    """
    detections = detect_barbell_auto(frame)
    
    if not detections:
        return None
    
    # Return center of the highest confidence detection
    best = detections[0]
    cx, cy = best.center
    
    return (cx, cy, best.confidence)


def analyze_frame_for_barbell(frame: np.ndarray) -> dict:
    """
    Analyze a frame and return all possible barbell/plate locations.
    
    Args:
        frame: Input frame (BGR)
        
    Returns:
        Dictionary with detection results
    """
    detections = detect_barbell_auto(frame)
    
    height, width = frame.shape[:2]
    
    result = {
        "frame_width": width,
        "frame_height": height,
        "detections": [],
        "suggested_seed": None
    }
    
    for det in detections:
        cx, cy = det.center
        result["detections"].append({
            "x": cx,
            "y": cy,
            "bbox": {
                "x": det.x,
                "y": det.y,
                "width": det.width,
                "height": det.height
            },
            "confidence": round(det.confidence, 3),
            "label": det.label
        })
    
    if detections:
        best = detections[0]
        cx, cy = best.center
        result["suggested_seed"] = {
            "x": cx,
            "y": cy,
            "confidence": round(best.confidence, 3)
        }
    
    return result
