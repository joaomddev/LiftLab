"""Tests for video I/O utilities."""

import pytest
import numpy as np

from app.video_io import (
    get_video_info, read_frames, read_frame_at, VideoWriter,
    ms_to_frame, frame_to_ms, validate_video_file, VideoReadError
)


class TestVideoInfo:
    """Tests for video info extraction."""
    
    def test_get_video_info(self, sample_video_path):
        """Test extracting video info."""
        info = get_video_info(sample_video_path)
        
        assert info.width == 640
        assert info.height == 480
        assert info.fps == 30.0
        assert info.frame_count == 60  # 2 seconds at 30 fps
        assert info.duration_sec == pytest.approx(2.0, abs=0.1)
    
    def test_get_video_info_invalid_file(self):
        """Test that invalid file raises error."""
        with pytest.raises(VideoReadError):
            get_video_info("nonexistent.mp4")


class TestReadFrames:
    """Tests for frame reading."""
    
    def test_read_all_frames(self, sample_video_path):
        """Test reading all frames."""
        frames = list(read_frames(sample_video_path))
        
        assert len(frames) == 60
        
        # Check frame structure
        for idx, frame in frames:
            assert frame.shape == (480, 640, 3)
            assert frame.dtype == np.uint8
    
    def test_read_frame_range(self, sample_video_path):
        """Test reading a range of frames."""
        frames = list(read_frames(sample_video_path, start_frame=10, end_frame=20))
        
        assert len(frames) == 10
        assert frames[0][0] == 10  # First frame index
        assert frames[-1][0] == 19  # Last frame index
    
    def test_read_max_frames(self, sample_video_path):
        """Test reading limited number of frames."""
        frames = list(read_frames(sample_video_path, max_frames=5))
        
        assert len(frames) == 5
    
    def test_read_frame_at(self, sample_video_path):
        """Test reading specific frame."""
        frame = read_frame_at(sample_video_path, 30)
        
        assert frame.shape == (480, 640, 3)
    
    def test_read_frame_at_out_of_range(self, sample_video_path):
        """Test that out of range frame raises error."""
        with pytest.raises(VideoReadError):
            read_frame_at(sample_video_path, 1000)


class TestVideoWriter:
    """Tests for video writing."""
    
    def test_write_video(self, tmp_path):
        """Test writing a video."""
        output_path = str(tmp_path / "output.mp4")
        
        with VideoWriter(output_path, 640, 480, 30) as writer:
            for _ in range(30):
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                writer.write_frame(frame)
        
        # Verify output
        info = get_video_info(output_path)
        assert info.frame_count == 30


class TestTimeConversion:
    """Tests for time/frame conversion."""
    
    def test_ms_to_frame(self):
        """Test milliseconds to frame conversion."""
        assert ms_to_frame(0, 30) == 0
        assert ms_to_frame(1000, 30) == 30
        assert ms_to_frame(500, 30) == 15
    
    def test_frame_to_ms(self):
        """Test frame to milliseconds conversion."""
        assert frame_to_ms(0, 30) == 0
        assert frame_to_ms(30, 30) == pytest.approx(1000)
        assert frame_to_ms(15, 30) == pytest.approx(500)


class TestValidateVideo:
    """Tests for video validation."""
    
    def test_validate_valid_video(self, sample_video_path):
        """Test validating a valid video."""
        is_valid, message, info = validate_video_file(sample_video_path)
        
        assert is_valid is True
        assert info is not None
    
    def test_validate_nonexistent_file(self):
        """Test validating non-existent file."""
        is_valid, message, info = validate_video_file("nonexistent.mp4")
        
        assert is_valid is False
        assert info is None
    
    def test_validate_too_long_video(self, sample_video_path):
        """Test validating video that exceeds max duration."""
        is_valid, message, info = validate_video_file(
            sample_video_path, 
            max_duration_sec=1.0  # Video is 2 seconds
        )
        
        assert is_valid is False
        assert "exceeds maximum" in message
