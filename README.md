# Barbell Path Tracker API

A Python API for tracking barbell path in side-view weightlifting videos using OpenCV.

## Features

- 🎯 **Seed-based tracking**: Select a point on the barbell and track it through the video
- 🔄 **Bidirectional tracking**: Track both forward and backward from the seed point
- 📊 **Comprehensive metrics**: Get total travel distance, max displacement, and success rate
- 🎨 **Customizable overlays**: Points, trajectory lines, or both
- 📹 **Video output**: Get a processed video with path visualization
- ⚡ **Smoothing**: Optional trajectory smoothing using Savitzky-Golay filter

## Quick Start

### Prerequisites

- Python 3.9+
- pip

### Installation

1. Clone the repository:

```bash
git clone <repository-url>
cd barbell-tracker
```

2. Create a virtual environment:

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

### Running the Server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

### API Documentation

Once running, visit:

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## API Endpoints

### Health Check

```bash
curl http://localhost:8000/health
```

Response:

```json
{
  "status": "healthy",
  "version": "1.0.0",
  "opencv_version": "4.9.0"
}
```

### Track Barbell

```bash
curl -X POST http://localhost:8000/track \
  -F "video=@lifting_video.mp4" \
  -F "seed_x=300" \
  -F "seed_y=400" \
  -F "seed_frame=0" \
  -F "direction=both" \
  -F "overlay=both" \
  -F "smoothing=true"
```

#### Parameters

| Parameter          | Type   | Required | Default  | Description                             |
| ------------------ | ------ | -------- | -------- | --------------------------------------- |
| `video`            | file   | Yes      | -        | Video file (mp4, mov, avi, mkv, webm)   |
| `seed_x`           | int    | Yes      | -        | X coordinate of seed point              |
| `seed_y`           | int    | Yes      | -        | Y coordinate of seed point              |
| `seed_time_ms`     | int    | No\*     | -        | Timestamp in ms where seed was selected |
| `seed_frame`       | int    | No\*     | -        | Frame index where seed was selected     |
| `direction`        | string | No       | "both"   | "forward" or "both"                     |
| `overlay`          | string | No       | "both"   | "points", "line", or "both"             |
| `smoothing`        | bool   | No       | true     | Apply trajectory smoothing              |
| `output_fps`       | float  | No       | original | Output video FPS                        |
| `max_duration_sec` | float  | No       | 120      | Max video duration to process           |

\*Either `seed_time_ms` or `seed_frame` must be provided.

#### Response

```json
{
  "success": true,
  "message": "Tracking completed successfully",
  "video_url": "/download/tracked_abc12345.mp4",
  "frames": [
    {
      "frame": 0,
      "t_ms": 0.0,
      "x": 300.0,
      "y": 400.0,
      "confidence": 1.0
    },
    ...
  ],
  "summary": {
    "total_travel_px": 245.5,
    "max_vertical_displacement_px": 180.2,
    "max_horizontal_displacement_px": 15.3,
    "tracking_success_rate": 98.5,
    "total_frames": 150,
    "tracked_frames": 148
  }
}
```

### Download Processed Video

```bash
curl -O http://localhost:8000/download/tracked_abc12345.mp4
```

## Docker

### Build and Run

```bash
docker build -t barbell-tracker .
docker run -p 8000:8000 barbell-tracker
```

### Using Docker Compose

```bash
docker-compose up -d
```

## Testing

Run the test suite:

```bash
pytest tests/ -v
```

Run with coverage:

```bash
pytest tests/ -v --cov=app --cov-report=html
```

## Project Structure

```
barbell-tracker/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI application
│   ├── models.py         # Pydantic models
│   ├── tracker.py        # Barbell tracking logic
│   ├── renderer.py       # Video overlay rendering
│   ├── video_io.py       # Video I/O utilities
│   └── processing.py     # Main processing pipeline
├── tests/
│   ├── __init__.py
│   ├── conftest.py       # Pytest fixtures
│   ├── test_api.py       # API endpoint tests
│   ├── test_tracker.py   # Tracker tests
│   ├── test_renderer.py  # Renderer tests
│   └── test_video_io.py  # Video I/O tests
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## How It Works

1. **Video Upload**: The API receives a video file and seed point coordinates
2. **Tracking Initialization**: Creates a bounding box around the seed point
3. **Frame-by-Frame Tracking**: Uses OpenCV's CSRT tracker to follow the barbell
4. **Center Refinement**: Optionally refines the center using Hough circles or edge detection
5. **Failure Recovery**: Attempts to recover tracking if confidence drops
6. **Smoothing**: Applies Savitzky-Golay filter to smooth the trajectory
7. **Rendering**: Draws points and trajectory on each frame
8. **Output**: Returns processed video and JSON metrics

## Tracking Algorithm

The tracking uses a multi-stage approach:

1. **Primary Tracker**: CSRT (Channel and Spatial Reliability Tracker) for robust tracking
2. **Refinement**: Hough circle detection to find the plate center within the tracked region
3. **Recovery**: If tracking fails, searches a larger area for circular features
4. **Validation**: Ensures tracked position is within reasonable bounds

## Performance Tips

- For faster processing, use `direction=forward` if you don't need the full trajectory
- Set `max_duration_sec` to limit processing time for long videos
- Use lower resolution videos (720p) for faster processing
- Disable smoothing for real-time applications

## Future Improvements

- [ ] Multi-seed tracking for occluded bars
- [ ] Real-world unit calibration using known plate diameter
- [ ] Debug mode with intermediate visualizations
- [ ] Batch processing support
- [ ] WebSocket for real-time tracking feedback

## License

MIT License
