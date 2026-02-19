"""Video rendering module for drawing overlays on tracked videos."""

from typing import List, Tuple, Optional

import cv2
import numpy as np

from .tracker import TrackingPoint, TrackingResult
from .models import OverlayType


# Athlifyr brand color (golden) - #f5c356 in BGR
ATHLIFYR_COLOR_BGR = (86, 195, 245)  # BGR format for OpenCV


class OverlayConfig:
    """Configuration for overlay rendering."""
    
    def __init__(
        self,
        point_color: Tuple[int, int, int] = (0, 255, 0),  # Green
        point_radius: int = 8,
        point_thickness: int = -1,  # Filled
        line_color: Tuple[int, int, int] = (86, 195, 245),  # Athlifyr golden in BGR
        line_thickness: int = 3,
        text_color: Tuple[int, int, int] = (255, 255, 255),  # White
        text_bg_color: Tuple[int, int, int] = (0, 0, 0),  # Black
        font_scale: float = 0.6,
        font_thickness: int = 2,
        show_frame_info: bool = False,  # Disabled by default now
        show_bbox: bool = False,
        bbox_color: Tuple[int, int, int] = (255, 0, 0),  # Blue
        trail_fade: bool = True,
        trail_max_points: int = 500,
        show_watermark: bool = True,  # Athlifyr watermark
        watermark_opacity: float = 0.85
    ):
        self.point_color = point_color
        self.point_radius = point_radius
        self.point_thickness = point_thickness
        self.line_color = line_color
        self.line_thickness = line_thickness
        self.text_color = text_color
        self.text_bg_color = text_bg_color
        self.font_scale = font_scale
        self.font_thickness = font_thickness
        self.show_frame_info = show_frame_info
        self.show_bbox = show_bbox
        self.bbox_color = bbox_color
        self.trail_fade = trail_fade
        self.trail_max_points = trail_max_points
        self.show_watermark = show_watermark
        self.watermark_opacity = watermark_opacity


def draw_point(
    frame: np.ndarray,
    point: TrackingPoint,
    config: OverlayConfig
) -> np.ndarray:
    """
    Draw a tracking point on a frame.
    
    Args:
        frame: Video frame to draw on
        point: Tracking point to draw
        config: Overlay configuration
        
    Returns:
        Frame with point drawn
    """
    if point.confidence <= 0:
        return frame
    
    center = (int(point.x), int(point.y))
    
    # Draw outer ring (white) for visibility
    cv2.circle(frame, center, config.point_radius + 2, (255, 255, 255), 2)
    
    # Draw filled point
    cv2.circle(frame, center, config.point_radius, config.point_color, config.point_thickness)
    
    # Draw center dot
    cv2.circle(frame, center, 2, (0, 0, 0), -1)
    
    return frame


def draw_trajectory(
    frame: np.ndarray,
    points: List[TrackingPoint],
    up_to_frame: int,
    config: OverlayConfig
) -> np.ndarray:
    """
    Draw trajectory line up to a specific frame.
    
    Args:
        frame: Video frame to draw on
        points: All tracking points
        up_to_frame: Draw trajectory up to this frame index
        config: Overlay configuration
        
    Returns:
        Frame with trajectory drawn
    """
    # Get valid points up to current frame
    trajectory_points = [
        p for p in points 
        if p.frame_idx <= up_to_frame and p.confidence > 0
    ]
    
    if len(trajectory_points) < 2:
        return frame
    
    # Limit number of points for performance
    if len(trajectory_points) > config.trail_max_points:
        trajectory_points = trajectory_points[-config.trail_max_points:]
    
    # Create list of coordinates
    coords = [(int(p.x), int(p.y)) for p in trajectory_points]
    
    if config.trail_fade:
        # Draw with fading effect (older points are more transparent)
        overlay = frame.copy()
        n_points = len(coords)
        
        for i in range(1, n_points):
            # Calculate alpha based on position (newer = more opaque)
            alpha = 0.3 + 0.7 * (i / n_points)
            
            # Calculate color with alpha blending
            color = tuple(int(c * alpha) for c in config.line_color)
            
            # Draw line segment
            cv2.line(overlay, coords[i-1], coords[i], color, config.line_thickness)
        
        # Blend overlay with original frame
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
    else:
        # Draw solid polyline
        pts = np.array(coords, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [pts], False, config.line_color, config.line_thickness)
    
    return frame


def draw_bbox(
    frame: np.ndarray,
    point: TrackingPoint,
    config: OverlayConfig
) -> np.ndarray:
    """
    Draw bounding box for a tracking point.
    
    Args:
        frame: Video frame to draw on
        point: Tracking point with bbox
        config: Overlay configuration
        
    Returns:
        Frame with bbox drawn
    """
    if point.bbox is None:
        return frame
    
    x, y, w, h = point.bbox
    cv2.rectangle(frame, (x, y), (x + w, y + h), config.bbox_color, 2)
    
    return frame


def draw_frame_info(
    frame: np.ndarray,
    frame_idx: int,
    timestamp_ms: float,
    config: OverlayConfig
) -> np.ndarray:
    """
    Draw frame information text on frame.
    
    Args:
        frame: Video frame to draw on
        frame_idx: Current frame index
        timestamp_ms: Current timestamp in milliseconds
        config: Overlay configuration
        
    Returns:
        Frame with text drawn
    """
    text = f"Frame: {frame_idx} | Time: {timestamp_ms/1000:.2f}s"
    
    # Calculate text size for background
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), baseline = cv2.getTextSize(
        text, font, config.font_scale, config.font_thickness
    )
    
    # Draw background rectangle
    margin = 5
    cv2.rectangle(
        frame,
        (margin, margin),
        (margin + text_w + 10, margin + text_h + baseline + 10),
        config.text_bg_color,
        -1
    )
    
    # Draw text
    cv2.putText(
        frame,
        text,
        (margin + 5, margin + text_h + 5),
        font,
        config.font_scale,
        config.text_color,
        config.font_thickness
    )
    
    return frame


def draw_metrics_overlay(
    frame: np.ndarray,
    current_point: TrackingPoint,
    start_point: TrackingPoint,
    config: OverlayConfig
) -> np.ndarray:
    """
    Draw current metrics on frame.
    
    Args:
        frame: Video frame to draw on
        current_point: Current tracking point
        start_point: Starting tracking point
        config: Overlay configuration
        
    Returns:
        Frame with metrics drawn
    """
    if current_point.confidence <= 0:
        return frame
    
    # Calculate displacement from start
    dx = current_point.x - start_point.x
    dy = current_point.y - start_point.y
    
    text = f"Δx: {dx:.0f}px | Δy: {dy:.0f}px"
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), baseline = cv2.getTextSize(
        text, font, config.font_scale * 0.8, config.font_thickness
    )
    
    # Position at bottom left
    h = frame.shape[0]
    margin = 5
    y_pos = h - margin - 10
    
    # Draw background
    cv2.rectangle(
        frame,
        (margin, y_pos - text_h - 5),
        (margin + text_w + 10, y_pos + baseline + 5),
        config.text_bg_color,
        -1
    )
    
    # Draw text
    cv2.putText(
        frame,
        text,
        (margin + 5, y_pos),
        font,
        config.font_scale * 0.8,
        config.text_color,
        config.font_thickness
    )
    
    return frame


def draw_watermark(
    frame: np.ndarray,
    config: OverlayConfig
) -> np.ndarray:
    """
    Draw Athlifyr watermark on the bottom RIGHT corner.
    
    Args:
        frame: Video frame to draw on
        config: Overlay configuration
        
    Returns:
        Frame with watermark
    """
    if not config.show_watermark:
        return frame
    
    text = "Athlifyr"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.0
    thickness = 2
    
    # Get text size
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    
    # Position at bottom RIGHT with margin
    h, w = frame.shape[:2]
    margin = 15
    x_pos = w - text_w - margin  # Right side
    y_pos = h - margin
    
    # Create overlay for semi-transparent effect
    overlay = frame.copy()
    
    # Draw text shadow for better visibility
    shadow_offset = 2
    cv2.putText(
        overlay,
        text,
        (x_pos + shadow_offset, y_pos + shadow_offset),
        font,
        font_scale,
        (0, 0, 0),  # Black shadow
        thickness + 1
    )
    
    # Draw main text in Athlifyr golden color
    cv2.putText(
        overlay,
        text,
        (x_pos, y_pos),
        font,
        font_scale,
        ATHLIFYR_COLOR_BGR,
        thickness
    )
    
    # Blend with original frame for opacity effect
    cv2.addWeighted(overlay, config.watermark_opacity, frame, 1 - config.watermark_opacity, 0, frame)
    
    return frame


class VideoRenderer:
    """Renders tracked video with overlays."""
    
    def __init__(
        self,
        overlay_type: OverlayType = OverlayType.BOTH,
        config: Optional[OverlayConfig] = None
    ):
        """
        Initialize video renderer.
        
        Args:
            overlay_type: Type of overlay to draw
            config: Overlay configuration
        """
        self.overlay_type = overlay_type
        self.config = config or OverlayConfig()
    
    def render_frame(
        self,
        frame: np.ndarray,
        frame_idx: int,
        tracking_result: TrackingResult
    ) -> np.ndarray:
        """
        Render overlays on a single frame.
        
        Args:
            frame: Video frame to render on
            frame_idx: Current frame index
            tracking_result: Full tracking result
            
        Returns:
            Frame with overlays
        """
        output = frame.copy()
        
        # Find current point
        current_point = None
        for p in tracking_result.points:
            if p.frame_idx == frame_idx:
                current_point = p
                break
        
        # Draw trajectory line
        if self.overlay_type in [OverlayType.LINE, OverlayType.BOTH]:
            output = draw_trajectory(
                output, 
                tracking_result.points, 
                frame_idx, 
                self.config
            )
        
        # Draw current point
        if current_point and self.overlay_type in [OverlayType.POINTS, OverlayType.BOTH]:
            output = draw_point(output, current_point, self.config)
            
            # Draw bbox if enabled
            if self.config.show_bbox:
                output = draw_bbox(output, current_point, self.config)
        
        # Draw frame info
        if self.config.show_frame_info and current_point:
            output = draw_frame_info(
                output, 
                frame_idx, 
                current_point.timestamp_ms, 
                self.config
            )
            
            # Draw displacement metrics
            valid_points = tracking_result.valid_points
            if valid_points:
                output = draw_metrics_overlay(
                    output,
                    current_point,
                    valid_points[0],
                    self.config
                )
        
        # Draw Athlifyr watermark
        output = draw_watermark(output, self.config)
        
        return output
    
    def render_seed_point(
        self,
        frame: np.ndarray,
        seed_x: int,
        seed_y: int,
        bbox: Tuple[int, int, int, int]
    ) -> np.ndarray:
        """
        Render seed point visualization (for initial frame feedback).
        
        Args:
            frame: Video frame
            seed_x: Seed point X coordinate
            seed_y: Seed point Y coordinate
            bbox: Initial bounding box
            
        Returns:
            Frame with seed point visualization
        """
        output = frame.copy()
        
        # Draw bbox
        x, y, w, h = bbox
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # Draw crosshair at seed point
        center = (seed_x, seed_y)
        cross_size = 20
        cv2.line(
            output, 
            (seed_x - cross_size, seed_y), 
            (seed_x + cross_size, seed_y), 
            (0, 0, 255), 
            2
        )
        cv2.line(
            output, 
            (seed_x, seed_y - cross_size), 
            (seed_x, seed_y + cross_size), 
            (0, 0, 255), 
            2
        )
        
        # Draw filled circle
        cv2.circle(output, center, 10, (0, 255, 0), -1)
        cv2.circle(output, center, 10, (255, 255, 255), 2)
        
        # Add text
        cv2.putText(
            output,
            "SEED POINT",
            (seed_x + 15, seed_y - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )
        
        return output
