"""Tests for the FastAPI endpoints."""

import io
import pytest
from fastapi.testclient import TestClient


class TestHealthEndpoint:
    """Tests for the /health endpoint."""
    
    def test_health_check(self, client):
        """Test that health check returns correct response."""
        response = client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["status"] == "healthy"
        assert "version" in data
        assert "opencv_version" in data


class TestTrackEndpoint:
    """Tests for the /track endpoint."""
    
    def test_track_missing_video(self, client):
        """Test that missing video returns 422."""
        response = client.post(
            "/track",
            data={
                "seed_x": 100,
                "seed_y": 100,
                "seed_frame": 0
            }
        )
        
        assert response.status_code == 422
    
    def test_track_missing_seed_point(self, client, sample_video_path):
        """Test that missing seed point returns 422."""
        with open(sample_video_path, "rb") as f:
            response = client.post(
                "/track",
                files={"video": ("test.mp4", f, "video/mp4")},
                data={
                    "seed_frame": 0
                }
            )
        
        assert response.status_code == 422
    
    def test_track_missing_seed_time_and_frame(self, client, sample_video_path):
        """Test that missing both seed_time_ms and seed_frame returns 400."""
        with open(sample_video_path, "rb") as f:
            response = client.post(
                "/track",
                files={"video": ("test.mp4", f, "video/mp4")},
                data={
                    "seed_x": 200,
                    "seed_y": 240
                }
            )
        
        assert response.status_code == 400
        assert "seed_time_ms or seed_frame" in response.json()["detail"]
    
    def test_track_invalid_direction(self, client, sample_video_path):
        """Test that invalid direction returns 400."""
        with open(sample_video_path, "rb") as f:
            response = client.post(
                "/track",
                files={"video": ("test.mp4", f, "video/mp4")},
                data={
                    "seed_x": 200,
                    "seed_y": 240,
                    "seed_frame": 0,
                    "direction": "invalid"
                }
            )
        
        assert response.status_code == 400
        assert "Invalid direction" in response.json()["detail"]
    
    def test_track_invalid_overlay(self, client, sample_video_path):
        """Test that invalid overlay returns 400."""
        with open(sample_video_path, "rb") as f:
            response = client.post(
                "/track",
                files={"video": ("test.mp4", f, "video/mp4")},
                data={
                    "seed_x": 200,
                    "seed_y": 240,
                    "seed_frame": 0,
                    "overlay": "invalid"
                }
            )
        
        assert response.status_code == 400
        assert "Invalid overlay" in response.json()["detail"]
    
    def test_track_unsupported_file_type(self, client):
        """Test that unsupported file type returns 400."""
        # Create a fake text file
        content = b"not a video"
        
        response = client.post(
            "/track",
            files={"video": ("test.txt", io.BytesIO(content), "text/plain")},
            data={
                "seed_x": 200,
                "seed_y": 240,
                "seed_frame": 0
            }
        )
        
        assert response.status_code == 400
        assert "Unsupported file type" in response.json()["detail"]
    
    def test_track_successful(self, client, sample_video_path):
        """Test successful tracking."""
        with open(sample_video_path, "rb") as f:
            response = client.post(
                "/track",
                files={"video": ("test.mp4", f, "video/mp4")},
                data={
                    "seed_x": 200,
                    "seed_y": 240,
                    "seed_frame": 0,
                    "direction": "both",
                    "overlay": "both",
                    "smoothing": True
                }
            )
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["success"] is True
        assert "video_url" in data
        assert "frames" in data
        assert "summary" in data
        assert len(data["frames"]) > 0
    
    def test_track_forward_only(self, client, sample_video_path):
        """Test forward-only tracking."""
        with open(sample_video_path, "rb") as f:
            response = client.post(
                "/track",
                files={"video": ("test.mp4", f, "video/mp4")},
                data={
                    "seed_x": 200,
                    "seed_y": 240,
                    "seed_frame": 10,
                    "direction": "forward"
                }
            )
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["success"] is True
        # Forward tracking should start from seed frame
        if data["frames"]:
            assert data["frames"][0]["frame"] >= 10
    
    def test_track_with_seed_time_ms(self, client, sample_video_path):
        """Test tracking with seed_time_ms instead of seed_frame."""
        with open(sample_video_path, "rb") as f:
            response = client.post(
                "/track",
                files={"video": ("test.mp4", f, "video/mp4")},
                data={
                    "seed_x": 200,
                    "seed_y": 240,
                    "seed_time_ms": 500  # 0.5 seconds
                }
            )
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["success"] is True


class TestDownloadEndpoint:
    """Tests for the /download endpoint."""
    
    def test_download_not_found(self, client):
        """Test that non-existent file returns 404."""
        response = client.get("/download/nonexistent.mp4")
        
        assert response.status_code == 404
    
    def test_download_path_traversal(self, client):
        """Test that path traversal is blocked."""
        response = client.get("/download/../../../etc/passwd")
        
        assert response.status_code == 400
        assert "Invalid filename" in response.json()["detail"]


class TestCleanupEndpoint:
    """Tests for the /cleanup endpoint."""
    
    def test_cleanup(self, client):
        """Test cleanup endpoint."""
        response = client.delete("/cleanup")
        
        assert response.status_code == 200
        assert "deleted" in response.json()
