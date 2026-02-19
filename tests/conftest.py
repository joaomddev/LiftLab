"""Pytest fixtures for testing."""

import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    """FastAPI test client."""
    return TestClient(app)


@pytest.fixture
def sample_video_path(tmp_path):
    """
    Create a sample video with a moving circle (simulating barbell plate).
    
    Returns path to the video file.
    """
    video_path = tmp_path / "test_video.mp4"
    
    # Video parameters
    width, height = 640, 480
    fps = 30
    duration_sec = 2
    total_frames = fps * duration_sec
    
    # Circle parameters (simulating barbell plate)
    circle_radius = 40
    start_x, start_y = 200, 240  # Starting position
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
    
    try:
        for frame_idx in range(total_frames):
            # Create frame with gray background
            frame = np.ones((height, width, 3), dtype=np.uint8) * 128
            
            # Calculate circle position (moves right and slightly up/down)
            progress = frame_idx / total_frames
            x = int(start_x + progress * 200)  # Move right
            y = int(start_y + np.sin(progress * np.pi * 2) * 50)  # Oscillate vertically
            
            # Draw circle (barbell plate)
            cv2.circle(frame, (x, y), circle_radius, (50, 50, 50), -1)  # Dark gray filled
            cv2.circle(frame, (x, y), circle_radius, (200, 200, 200), 3)  # Light gray edge
            cv2.circle(frame, (x, y), circle_radius - 15, (100, 100, 100), 2)  # Inner ring
            
            # Draw center point
            cv2.circle(frame, (x, y), 3, (255, 255, 255), -1)
            
            writer.write(frame)
    finally:
        writer.release()
    
    return str(video_path)


@pytest.fixture
def sample_frame():
    """Create a sample frame with a circle."""
    width, height = 640, 480
    frame = np.ones((height, width, 3), dtype=np.uint8) * 128
    
    # Draw circle at center
    center = (320, 240)
    cv2.circle(frame, center, 40, (50, 50, 50), -1)
    cv2.circle(frame, center, 40, (200, 200, 200), 3)
    
    return frame


@pytest.fixture
def temp_output_dir(tmp_path):
    """Create temporary output directory."""
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    return output_dir
