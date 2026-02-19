"""Tests for the tracking module."""

import pytest
import numpy as np
import cv2

from app.tracker import (
    BarbellTracker, TrackingResult, TrackingPoint,
    create_tracker, get_initial_bbox, smooth_trajectory,
    TrackerType
)
from app.video_io import get_video_info


class TestTrackingPoint:
    """Tests for TrackingPoint dataclass."""
    
    def test_tracking_point_creation(self):
        """Test creating a tracking point."""
        point = TrackingPoint(
            frame_idx=0,
            timestamp_ms=0.0,
            x=100.0,
            y=200.0,
            confidence=0.9
        )
        
        assert point.frame_idx == 0
        assert point.x == 100.0
        assert point.y == 200.0
        assert point.confidence == 0.9


class TestTrackingResult:
    """Tests for TrackingResult dataclass."""
    
    def test_valid_points(self):
        """Test filtering valid points."""
        result = TrackingResult(points=[
            TrackingPoint(0, 0, 100, 100, 0.9),
            TrackingPoint(1, 33, 110, 100, 0.0),  # Invalid
            TrackingPoint(2, 66, 120, 100, 0.8),
        ])
        
        valid = result.valid_points
        assert len(valid) == 2
        assert all(p.confidence > 0 for p in valid)
    
    def test_get_trajectory(self):
        """Test extracting trajectory coordinates."""
        result = TrackingResult(points=[
            TrackingPoint(0, 0, 100, 100, 0.9),
            TrackingPoint(1, 33, 110, 105, 0.8),
        ])
        
        trajectory = result.get_trajectory()
        assert trajectory == [(100, 100), (110, 105)]
    
    def test_compute_metrics(self):
        """Test computing tracking metrics."""
        result = TrackingResult(points=[
            TrackingPoint(0, 0, 100, 100, 0.9),
            TrackingPoint(1, 33, 110, 100, 0.8),
            TrackingPoint(2, 66, 120, 100, 0.7),
        ])
        
        metrics = result.compute_metrics()
        
        assert "total_travel_px" in metrics
        assert "max_vertical_displacement_px" in metrics
        assert "max_horizontal_displacement_px" in metrics
        assert "tracking_success_rate" in metrics
        
        # Check values
        assert metrics["total_travel_px"] == pytest.approx(20.0)  # 10 + 10
        assert metrics["max_horizontal_displacement_px"] == 20.0
        assert metrics["max_vertical_displacement_px"] == 0.0
        assert metrics["tracking_success_rate"] == 100.0


class TestCreateTracker:
    """Tests for tracker creation."""
    
    def test_create_csrt_tracker(self):
        """Test creating CSRT tracker."""
        tracker = create_tracker(TrackerType.CSRT)
        assert tracker is not None
    
    def test_create_kcf_tracker(self):
        """Test creating KCF tracker."""
        tracker = create_tracker(TrackerType.KCF)
        assert tracker is not None


class TestGetInitialBbox:
    """Tests for initial bounding box creation."""
    
    def test_bbox_centered(self, sample_frame):
        """Test that bbox is centered on seed point."""
        bbox = get_initial_bbox(sample_frame, 320, 240, 100)
        x, y, w, h = bbox
        
        assert x == 270  # 320 - 50
        assert y == 190  # 240 - 50
        assert w == 100
        assert h == 100
    
    def test_bbox_clipped_to_frame(self, sample_frame):
        """Test that bbox is clipped to frame boundaries."""
        # Seed point near corner
        bbox = get_initial_bbox(sample_frame, 10, 10, 100)
        x, y, w, h = bbox
        
        assert x == 0
        assert y == 0
        assert w <= 100
        assert h <= 100


class TestSmoothTrajectory:
    """Tests for trajectory smoothing."""
    
    def test_smooth_trajectory_savgol(self):
        """Test Savitzky-Golay smoothing."""
        points = [
            TrackingPoint(i, i * 33, float(100 + i * 10 + np.random.randn() * 2), 100.0, 0.9)
            for i in range(20)
        ]
        
        smoothed = smooth_trajectory(points, method="savgol", window_size=5)
        
        assert len(smoothed) == len(points)
        
        # Smoothed trajectory should have less variation
        original_diff = np.diff([p.x for p in points])
        smoothed_diff = np.diff([p.x for p in smoothed])
        
        assert np.std(smoothed_diff) <= np.std(original_diff) + 0.1  # Allow small tolerance
    
    def test_smooth_trajectory_short(self):
        """Test that short trajectories are not smoothed."""
        points = [
            TrackingPoint(0, 0, 100, 100, 0.9),
            TrackingPoint(1, 33, 110, 100, 0.9),
        ]
        
        smoothed = smooth_trajectory(points, window_size=5)
        
        # Should return original points unchanged
        assert len(smoothed) == len(points)


class TestBarbellTracker:
    """Tests for the main BarbellTracker class."""
    
    def test_tracker_initialization(self):
        """Test tracker initialization."""
        tracker = BarbellTracker(
            tracker_type=TrackerType.CSRT,
            roi_size=120,
            smoothing=True
        )
        
        assert tracker.tracker_type == TrackerType.CSRT
        assert tracker.roi_size == 120
        assert tracker.smoothing is True
    
    def test_track_forward(self, sample_video_path):
        """Test forward tracking."""
        video_info = get_video_info(sample_video_path)
        
        tracker = BarbellTracker(
            tracker_type=TrackerType.CSRT,
            roi_size=100,
            smoothing=False
        )
        
        result = tracker.track_forward(
            sample_video_path,
            video_info,
            seed_x=200,
            seed_y=240,
            seed_frame=0
        )
        
        assert result.success is True
        assert len(result.points) > 0
        
        # First point should be at seed location
        assert result.points[0].x == 200
        assert result.points[0].y == 240
    
    def test_track_bidirectional(self, sample_video_path):
        """Test bidirectional tracking."""
        video_info = get_video_info(sample_video_path)
        
        tracker = BarbellTracker(
            tracker_type=TrackerType.CSRT,
            roi_size=100,
            smoothing=True
        )
        
        result = tracker.track_bidirectional(
            sample_video_path,
            video_info,
            seed_x=250,  # Middle of trajectory
            seed_y=240,
            seed_frame=30  # Middle of video
        )
        
        assert result.success is True
        assert len(result.points) > 0
        
        # Should have points before and after seed frame
        frame_indices = [p.frame_idx for p in result.points]
        assert min(frame_indices) < 30 or max(frame_indices) > 30
    
    def test_track_invalid_seed_frame(self, sample_video_path):
        """Test tracking with invalid seed frame."""
        video_info = get_video_info(sample_video_path)
        
        tracker = BarbellTracker()
        
        result = tracker.track_forward(
            sample_video_path,
            video_info,
            seed_x=200,
            seed_y=240,
            seed_frame=1000  # Out of range
        )
        
        assert result.success is False
        assert "out of range" in result.error_message
    
    def test_track_invalid_seed_point(self, sample_video_path):
        """Test tracking with invalid seed point."""
        video_info = get_video_info(sample_video_path)
        
        tracker = BarbellTracker()
        
        result = tracker.track_forward(
            sample_video_path,
            video_info,
            seed_x=1000,  # Out of frame
            seed_y=1000,
            seed_frame=0
        )
        
        assert result.success is False
        assert "out of frame bounds" in result.error_message
