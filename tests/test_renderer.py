"""Tests for the rendering module."""

import pytest
import numpy as np
import cv2

from app.renderer import (
    VideoRenderer, OverlayConfig,
    draw_point, draw_trajectory, draw_frame_info
)
from app.tracker import TrackingPoint, TrackingResult
from app.models import OverlayType


class TestOverlayConfig:
    """Tests for overlay configuration."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = OverlayConfig()
        
        assert config.point_color == (0, 255, 0)
        assert config.point_radius == 8
        assert config.line_thickness == 3
        assert config.show_frame_info is True


class TestDrawPoint:
    """Tests for point drawing."""
    
    def test_draw_point(self, sample_frame):
        """Test drawing a point on frame."""
        config = OverlayConfig()
        point = TrackingPoint(0, 0, 320, 240, 0.9)
        
        original = sample_frame.copy()
        result = draw_point(sample_frame, point, config)
        
        # Frame should be modified
        assert not np.array_equal(result, original)
    
    def test_draw_point_low_confidence(self, sample_frame):
        """Test that low confidence points are not drawn."""
        config = OverlayConfig()
        point = TrackingPoint(0, 0, 320, 240, 0.0)  # Zero confidence
        
        original = sample_frame.copy()
        result = draw_point(sample_frame, point, config)
        
        # Frame should be unchanged
        assert np.array_equal(result, original)


class TestDrawTrajectory:
    """Tests for trajectory drawing."""
    
    def test_draw_trajectory(self, sample_frame):
        """Test drawing trajectory line."""
        config = OverlayConfig()
        points = [
            TrackingPoint(i, i * 33, 100 + i * 20, 240, 0.9)
            for i in range(10)
        ]
        
        original = sample_frame.copy()
        result = draw_trajectory(sample_frame, points, 9, config)
        
        # Frame should be modified
        assert not np.array_equal(result, original)
    
    def test_draw_trajectory_single_point(self, sample_frame):
        """Test that single point doesn't draw line."""
        config = OverlayConfig()
        points = [TrackingPoint(0, 0, 320, 240, 0.9)]
        
        original = sample_frame.copy()
        result = draw_trajectory(sample_frame, points, 0, config)
        
        # Frame should be unchanged (need 2+ points for line)
        assert np.array_equal(result, original)


class TestDrawFrameInfo:
    """Tests for frame info overlay."""
    
    def test_draw_frame_info(self, sample_frame):
        """Test drawing frame info text."""
        config = OverlayConfig()
        
        original = sample_frame.copy()
        result = draw_frame_info(sample_frame, 10, 333.33, config)
        
        # Frame should be modified
        assert not np.array_equal(result, original)


class TestVideoRenderer:
    """Tests for the VideoRenderer class."""
    
    def test_renderer_initialization(self):
        """Test renderer initialization."""
        renderer = VideoRenderer(
            overlay_type=OverlayType.BOTH,
            config=OverlayConfig()
        )
        
        assert renderer.overlay_type == OverlayType.BOTH
    
    def test_render_frame(self, sample_frame):
        """Test rendering overlays on a frame."""
        renderer = VideoRenderer(overlay_type=OverlayType.BOTH)
        
        tracking_result = TrackingResult(points=[
            TrackingPoint(i, i * 33, 100 + i * 20, 240, 0.9)
            for i in range(10)
        ])
        
        original = sample_frame.copy()
        result = renderer.render_frame(sample_frame, 5, tracking_result)
        
        # Frame should be modified
        assert not np.array_equal(result, original)
    
    def test_render_frame_points_only(self, sample_frame):
        """Test rendering with points only."""
        renderer = VideoRenderer(overlay_type=OverlayType.POINTS)
        
        tracking_result = TrackingResult(points=[
            TrackingPoint(0, 0, 320, 240, 0.9)
        ])
        
        original = sample_frame.copy()
        result = renderer.render_frame(sample_frame, 0, tracking_result)
        
        # Frame should be modified
        assert not np.array_equal(result, original)
    
    def test_render_frame_line_only(self, sample_frame):
        """Test rendering with line only."""
        renderer = VideoRenderer(overlay_type=OverlayType.LINE)
        
        tracking_result = TrackingResult(points=[
            TrackingPoint(i, i * 33, 100 + i * 20, 240, 0.9)
            for i in range(10)
        ])
        
        original = sample_frame.copy()
        result = renderer.render_frame(sample_frame, 5, tracking_result)
        
        # Frame should be modified
        assert not np.array_equal(result, original)
    
    def test_render_seed_point(self, sample_frame):
        """Test rendering seed point visualization."""
        renderer = VideoRenderer()
        
        original = sample_frame.copy()
        result = renderer.render_seed_point(
            sample_frame,
            seed_x=320,
            seed_y=240,
            bbox=(270, 190, 100, 100)
        )
        
        # Frame should be modified
        assert not np.array_equal(result, original)
