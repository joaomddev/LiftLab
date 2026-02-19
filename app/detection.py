"""Barbell/plate detection module - finds circle at clicked point."""

import cv2
import numpy as np
from typing import Optional, Tuple
from dataclasses import dataclass


@dataclass
class DetectedPlate:
    """Represents a detected weight plate."""
    center_x: int
    center_y: int
    radius: int
    confidence: float
    
    @property
    def bbox(self) -> dict:
        """Get bounding box."""
        return {
            "x": self.center_x - self.radius,
            "y": self.center_y - self.radius,
            "width": self.radius * 2,
            "height": self.radius * 2
        }


def find_circle_at_point(
    frame: np.ndarray,
    click_x: int,
    click_y: int,
    search_radius: int = 100,
    min_plate_radius: int = 20,
    max_plate_radius: int = 150
) -> Optional[DetectedPlate]:
    """
    Find a circular weight plate at or near the clicked point.
    
    Args:
        frame: Input frame (BGR)
        click_x: X coordinate where user clicked
        click_y: Y coordinate where user clicked
        search_radius: How far from click point to search
        min_plate_radius: Minimum plate radius to detect
        max_plate_radius: Maximum plate radius to detect
        
    Returns:
        DetectedPlate if found, None otherwise
    """
    height, width = frame.shape[:2]
    
    # Validate click is within frame
    if not (0 <= click_x < width and 0 <= click_y < height):
        return None
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 2)
    
    # Detect all circles in the frame
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=40,
        param1=100,
        param2=35,
        minRadius=min_plate_radius,
        maxRadius=max_plate_radius
    )
    
    if circles is None:
        return None
    
    circles = np.uint16(np.around(circles))
    
    # Find the circle closest to the click point (or containing it)
    best_circle = None
    best_score = float('inf')
    
    for circle in circles[0, :]:
        cx, cy, r = int(circle[0]), int(circle[1]), int(circle[2])
        
        # Validate circle is within frame
        if not (0 <= cx < width and 0 <= cy < height):
            continue
        
        # Distance from click to circle center
        distance = np.sqrt((click_x - cx)**2 + (click_y - cy)**2)
        
        # Check if click is inside the circle
        if distance <= r:
            # Click is inside - prioritize this circle
            # Score by how centered the click is (lower = better)
            score = distance
            if score < best_score:
                best_score = score
                best_circle = (cx, cy, r, 0.95)  # High confidence if inside
        
        elif distance <= search_radius + r:
            # Click is near the circle
            # Score by distance (penalize more than inside)
            score = distance + 1000  # Bias towards circles containing the click
            if score < best_score:
                best_score = score
                # Confidence decreases with distance
                conf = max(0.5, 1.0 - (distance / (search_radius + r)))
                best_circle = (cx, cy, r, conf)
    
    if best_circle:
        cx, cy, r, conf = best_circle
        return DetectedPlate(
            center_x=cx,
            center_y=cy,
            radius=r,
            confidence=round(conf, 3)
        )
    
    return None


def find_contour_at_point(
    frame: np.ndarray,
    click_x: int,
    click_y: int,
    min_area: int = 1000,
    max_area: int = 50000
) -> Optional[DetectedPlate]:
    """
    Find a circular contour at the clicked point (fallback if Hough fails).
    
    Args:
        frame: Input frame (BGR)
        click_x: X coordinate where user clicked
        click_y: Y coordinate where user clicked
        
    Returns:
        DetectedPlate if found, None otherwise
    """
    height, width = frame.shape[:2]
    
    if not (0 <= click_x < width and 0 <= click_y < height):
        return None
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=2)
    
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    best_contour = None
    best_distance = float('inf')
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if not (min_area < area < max_area):
            continue
        
        # Check circularity
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            continue
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        
        if circularity < 0.5:  # Not circular enough
            continue
        
        # Check if click point is inside or near the contour
        x, y, w, h = cv2.boundingRect(contour)
        cx, cy = x + w // 2, y + h // 2
        
        # Is click inside bounding box?
        if x <= click_x <= x + w and y <= click_y <= y + h:
            distance = np.sqrt((click_x - cx)**2 + (click_y - cy)**2)
            if distance < best_distance:
                best_distance = distance
                best_contour = (cx, cy, max(w, h) // 2, circularity)
    
    if best_contour:
        cx, cy, r, circ = best_contour
        return DetectedPlate(
            center_x=cx,
            center_y=cy,
            radius=r,
            confidence=round(min(circ, 0.9), 3)
        )
    
    return None


def detect_plate_at_click(
    frame: np.ndarray,
    click_x: int,
    click_y: int
) -> dict:
    """
    Main function: detect weight plate at the point where user clicked.
    
    Args:
        frame: Input frame (BGR)
        click_x: X coordinate where user clicked
        click_y: Y coordinate where user clicked
        
    Returns:
        Dictionary with detection result
    """
    height, width = frame.shape[:2]
    
    result = {
        "frame_width": width,
        "frame_height": height,
        "click_x": click_x,
        "click_y": click_y,
        "detected": False,
        "plate": None
    }
    
    # Validate click coordinates
    if not (0 <= click_x < width and 0 <= click_y < height):
        result["error"] = "Click coordinates outside frame bounds"
        return result
    
    # Try Hough circle detection first (more accurate for circles)
    plate = find_circle_at_point(frame, click_x, click_y)
    
    # Fallback to contour detection
    if plate is None:
        plate = find_contour_at_point(frame, click_x, click_y)
    
    if plate:
        result["detected"] = True
        result["plate"] = {
            "center_x": plate.center_x,
            "center_y": plate.center_y,
            "radius": plate.radius,
            "confidence": plate.confidence,
            "bbox": plate.bbox
        }
        # Return center as the tracking seed point
        result["seed_point"] = {
            "x": plate.center_x,
            "y": plate.center_y
        }
    else:
        # If no circle found, return the click point itself
        result["detected"] = False
        result["seed_point"] = {
            "x": click_x,
            "y": click_y
        }
        result["message"] = "No circular plate detected at click point. Using click coordinates directly."
    
    return result


def draw_detection_preview(
    frame: np.ndarray,
    click_x: int,
    click_y: int,
    plate: Optional[DetectedPlate] = None
) -> np.ndarray:
    """
    Draw detection visualization on frame.
    
    Args:
        frame: Input frame (BGR)
        click_x: X coordinate where user clicked
        click_y: Y coordinate where user clicked
        plate: Detected plate (if any)
        
    Returns:
        Frame with visualization drawn
    """
    # Make a copy to not modify original
    output = frame.copy()
    
    # Colors (BGR)
    CLICK_COLOR = (0, 0, 255)      # Red - where user clicked
    CIRCLE_COLOR = (0, 255, 0)     # Green - detected circle
    CENTER_COLOR = (255, 0, 255)   # Magenta - center of circle
    TEXT_COLOR = (255, 255, 255)   # White
    
    # Draw click point (red X)
    size = 15
    thickness = 3
    cv2.line(output, (click_x - size, click_y - size), (click_x + size, click_y + size), CLICK_COLOR, thickness)
    cv2.line(output, (click_x - size, click_y + size), (click_x + size, click_y - size), CLICK_COLOR, thickness)
    
    # Add label for click point
    cv2.putText(output, "Click", (click_x + 20, click_y - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, CLICK_COLOR, 2)
    
    if plate:
        # Draw detected circle (green)
        cv2.circle(output, (plate.center_x, plate.center_y), plate.radius, CIRCLE_COLOR, 3)
        
        # Draw center point (magenta dot)
        cv2.circle(output, (plate.center_x, plate.center_y), 8, CENTER_COLOR, -1)
        cv2.circle(output, (plate.center_x, plate.center_y), 8, (0, 0, 0), 2)
        
        # Add label for center
        cv2.putText(output, f"Center ({plate.center_x}, {plate.center_y})", 
                    (plate.center_x + 20, plate.center_y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, CENTER_COLOR, 2)
        
        # Add radius info
        cv2.putText(output, f"Radius: {plate.radius}px", 
                    (plate.center_x - plate.radius, plate.center_y - plate.radius - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, CIRCLE_COLOR, 2)
        
        # Draw line from click to center
        cv2.line(output, (click_x, click_y), (plate.center_x, plate.center_y), 
                 (255, 255, 0), 2, cv2.LINE_AA)
    else:
        # No detection - show message
        cv2.putText(output, "No circle detected", (click_x + 20, click_y + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
    
    # Add legend in top-left corner
    y_offset = 30
    cv2.putText(output, "Legend:", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_COLOR, 2)
    y_offset += 25
    cv2.putText(output, "X = Your click", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, CLICK_COLOR, 2)
    y_offset += 20
    cv2.putText(output, "O = Detected circle", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, CIRCLE_COLOR, 2)
    y_offset += 20
    cv2.putText(output, "* = Center (seed point)", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, CENTER_COLOR, 2)
    
    return output
