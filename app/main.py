"""Athlifyr Video Analysis API - Simplified endpoints."""

import asyncio
import os
import uuid
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import cv2
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from .models import (
    HealthResponse, PoseAngles, Skeleton3D, Landmark3D, SkeletonBone,
    FullAnalysisResponse, BodyAnalysisResponse
)
from .processing import OUTPUT_DIR, cleanup_old_files
from .detection import find_circle_at_point, draw_detection_preview
from .pose import process_full_analysis_video, process_body_analysis_video
from .tracker import BarbellTracker, TrackerType
from .video_io import validate_video_file, downscale_if_needed, compress_if_needed


# Application metadata
APP_VERSION = "2.0.0"
APP_TITLE = "Athlifyr Video Analysis API"
APP_DESCRIPTION = """
# 🏋️ Athlifyr Video Analysis API

API para análise de vídeos de fitness com **tracking de barra** e **pose estimation**.

## Endpoints Principais

### 🔥 `/analyze/full` - Análise Completa (Perfil)
Combina tracking da barra + pose corporal de perfil.
- Linha dourada do caminho da barra
- Esqueleto verde néon com ângulos
- Perfeito para: Deadlift, Squat, Clean, Snatch

### 🦴 `/analyze/body` - Análise Corporal (Corpo Inteiro)
Apenas análise de pose sem tracking de barra.
- Esqueleto completo (frente ou perfil)
- Ângulos de todas as articulações
- Perfeito para: Mobilidade, Stretching, Form check

---

**Watermark "Athlifyr"** incluído em todos os vídeos processados.
"""

app = FastAPI(
    title=APP_TITLE,
    description=APP_DESCRIPTION,
    version=APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Config
ALLOWED_EXTENSIONS = {".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm", ".3gp", ".3gpp", ".ts", ".mts", ".m2ts", ".flv"}
MAX_FILE_SIZE = 500 * 1024 * 1024  # 500 MB upload limit — oversized files are compressed before processing
PROCESSING_TIMEOUT_SEC = int(os.getenv("PROCESSING_TIMEOUT_SEC", "300"))  # Hard timeout for any processing job

# Thread pool for CPU-bound processing (MediaPipe, OpenCV, ffmpeg)
# Keeps the asyncio event loop free to handle /health and other requests
_executor = ThreadPoolExecutor(max_workers=int(os.getenv("WORKER_THREADS", "4")))

# Semaphore: max concurrent heavy processing jobs to avoid OOM / CPU starvation
_MAX_CONCURRENT_JOBS = int(os.getenv("MAX_CONCURRENT_JOBS", "3"))
_processing_semaphore: Optional[asyncio.Semaphore] = None


def _get_semaphore() -> asyncio.Semaphore:
    """Lazily create the semaphore inside the running event loop."""
    global _processing_semaphore
    if _processing_semaphore is None:
        _processing_semaphore = asyncio.Semaphore(_MAX_CONCURRENT_JOBS)
    return _processing_semaphore


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Health check endpoint.
    
    Returns service status and version information.
    """
    return HealthResponse(
        status="healthy",
        version=APP_VERSION,
        opencv_version=cv2.__version__
    )


# ============================================================
# ANALYZE FULL - Barbell Tracking + Pose (Side Profile)
# ============================================================

@app.post("/analyze/full", response_model=FullAnalysisResponse, tags=["Analysis"])
async def analyze_full(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(..., description="Vídeo de perfil (mp4, mov, avi)"),
    seed_x: float = Form(..., ge=0, le=100, description="Posição X do peso em % da largura (0=esquerda, 100=direita)"),
    seed_y: float = Form(..., ge=0, le=100, description="Posição Y do peso em % da altura (0=topo, 100=fundo)"),
    seed_frame: Optional[int] = Form(0, ge=0, description="Frame onde selecionaste o ponto"),
    show_angles: bool = Form(True, description="Mostrar ângulos no vídeo"),
    max_duration_sec: Optional[float] = Form(20.0, gt=0, le=30, description="Duração máxima (segundos, max 30)"),
    auto_detect: bool = Form(True, description="Auto-detectar centro do disco")
):
    """
    🔥 **ANÁLISE COMPLETA** - Barbell Tracking + Pose de Perfil
    
    Processa um vídeo de perfil e devolve:
    - **Linha dourada** a seguir o caminho da barra
    - **Esqueleto verde néon** com pose do atleta
    - **Ângulos** da anca e joelho em tempo real
    - **Watermark "Athlifyr"**
    
    ## Parâmetros
    - **video**: Ficheiro de vídeo (vista lateral/perfil)
    - **seed_x**: Posição X do peso em % da largura do vídeo (0=esquerda, 100=direita)
    - **seed_y**: Posição Y do peso em % da altura do vídeo (0=topo, 100=fundo)
    - **seed_frame**: Frame onde o ponto foi selecionado (default: 0)
    - **show_angles**: Mostrar valores dos ângulos (default: true)
    - **max_duration_sec**: Duração máxima a processar (default: 60s)
    - **auto_detect**: Detectar automaticamente o centro do disco
    
    ## Resposta
    - **video_url**: URL para download do vídeo processado
    - **tracking_success**: Se o tracking da barra funcionou
    - **pose_detection_rate**: % de frames com pose detectada
    - **average_angles**: Ângulos médios das articulações
    - **total_travel_px**: Distância percorrida pela barra
    
    ## Ideal para
    Deadlift, Squat, Clean, Snatch, Bench Press (vista lateral)
    """
    # Validate file extension
    if video.filename:
        ext = Path(video.filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Formato não suportado: {ext}. Permitidos: {', '.join(ALLOWED_EXTENSIONS)}"
            )
    
    temp_video_path = None
    compressed_path = None
    try:
        # Read video content
        content = await video.read()

        # Hard upper limit — above this even compression would be pointless
        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"Ficheiro demasiado grande. Máximo aceite: {MAX_FILE_SIZE // (1024*1024)} MB"
            )

        # Save to temp file
        suffix = Path(video.filename).suffix if video.filename else ".mp4"
        fd, temp_video_path = tempfile.mkstemp(suffix=suffix)
        try:
            os.write(fd, content)
        finally:
            os.close(fd)

        # If the file is large, compress it first so processing doesn't OOM
        # compress_if_needed returns a new temp path (or the same if already small)
        _PROCESS_SIZE_LIMIT = 100 * 1024 * 1024  # 100 MB threshold for compression
        compressed_path = await asyncio.get_event_loop().run_in_executor(
            _executor, lambda: compress_if_needed(temp_video_path, _PROCESS_SIZE_LIMIT)
        )
        _video_to_process = compressed_path if compressed_path != temp_video_path else temp_video_path

        # Validate video
        is_valid, message, video_info = validate_video_file(
            _video_to_process,
            max_duration_sec=max_duration_sec or 20.0
        )

        if not is_valid or video_info is None:
            raise HTTPException(status_code=400, detail=f"Vídeo inválido: {message}")

        # ── Run all CPU-bound work in a thread so the event loop stays free ──
        def _run_full_analysis():
            # Downscale to 1080p before any OpenCV/MediaPipe work to prevent OOM
            _input_path = downscale_if_needed(_video_to_process)
            _scaled = _input_path != _video_to_process  # True if a new temp file was created
            try:
                # Convert seed percentages (0–100) to absolute pixel coordinates
                # using the actual dimensions of the (possibly downscaled) video
                _cap_dims = cv2.VideoCapture(_input_path)
                _vid_w = int(_cap_dims.get(cv2.CAP_PROP_FRAME_WIDTH))
                _vid_h = int(_cap_dims.get(cv2.CAP_PROP_FRAME_HEIGHT))
                _cap_dims.release()
                _seed_px_x = int(round(seed_x / 100.0 * _vid_w))
                _seed_px_y = int(round(seed_y / 100.0 * _vid_h))

                _final_seed_x = _seed_px_x
                _final_seed_y = _seed_px_y
                _detected_radius = None
                _circle_found = False

                if auto_detect:
                    cap = cv2.VideoCapture(_input_path)
                    try:
                        frame_idx = seed_frame if seed_frame is not None else 0
                        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                        ret, frame = cap.read()
                        if ret and frame is not None:
                            detected = find_circle_at_point(frame, _seed_px_x, _seed_px_y)
                            if detected:
                                _final_seed_x = detected.center_x
                                _final_seed_y = detected.center_y
                                _detected_radius = detected.radius
                                _circle_found = True
                    finally:
                        cap.release()

                # If no circle was detected, disable Hough refinement during
                # tracking — it would just add noise on non-circular objects.
                tracker = BarbellTracker(
                    tracker_type=TrackerType.CSRT,
                    roi_size=120,
                    confidence_threshold=0.3,
                    use_refinement=_circle_found,
                    smoothing=True,
                    smoothing_window=5
                )
                _tracking_result = tracker.track_bidirectional(
                    _input_path, video_info,
                    _final_seed_x, _final_seed_y, seed_frame or 0
                )
                _tracking_success = _tracking_result.success and len(_tracking_result.valid_points) >= 2

                _output_filename = f"full_{uuid.uuid4().hex[:8]}.mp4"
                _output_path = str(OUTPUT_DIR / _output_filename)
                _stats = process_full_analysis_video(
                    input_path=_input_path,
                    output_path=_output_path,
                    tracking_result=_tracking_result if _tracking_success else None,
                    show_angles=show_angles,
                    max_duration_sec=max_duration_sec or 20.0
                )
                return _final_seed_x, _final_seed_y, _detected_radius, _tracking_result, _tracking_success, _output_filename, _stats
            finally:
                # Remove the downscaled temp file if one was created
                if _scaled:
                    try:
                        os.unlink(_input_path)
                    except Exception:
                        pass

        loop = asyncio.get_event_loop()
        async with _get_semaphore():
            try:
                (final_seed_x, final_seed_y, detected_radius,
                 tracking_result, tracking_success,
                 output_filename, stats) = await asyncio.wait_for(
                    loop.run_in_executor(_executor, _run_full_analysis),
                    timeout=PROCESSING_TIMEOUT_SEC
                )
            except asyncio.TimeoutError:
                raise HTTPException(status_code=504, detail="Processamento excedeu o tempo limite. Tente com um vídeo mais curto.")

        output_path = str(OUTPUT_DIR / output_filename)
        
        # Build video URL
        video_url = f"/download/{output_filename}"
        
        # Convert average angles
        avg_angles = None
        if stats.get("average_angles"):
            avg_angles = PoseAngles(**stats["average_angles"])
        
        # Get tracking metrics
        tracking_metrics = stats.get("tracking_metrics", {})
        
        # Convert skeleton frames to Pydantic models
        skeleton_frames_models = []
        for sf in stats.get("skeleton_frames", []):
            landmarks_3d = [
                Landmark3D(
                    name=lm["name"],
                    index=lm["index"],
                    x=lm["x"],
                    y=lm["y"],
                    z=lm["z"],
                    visibility=lm["visibility"],
                    pixel_x=lm["pixel_x"],
                    pixel_y=lm["pixel_y"],
                    world_x=lm.get("world_x"),
                    world_y=lm.get("world_y"),
                    world_z=lm.get("world_z"),
                )
                for lm in sf.get("landmarks", [])
            ]
            bones = [
                SkeletonBone(
                    start_index=b["start_index"],
                    end_index=b["end_index"],
                    start_name=b["start_name"],
                    end_name=b["end_name"],
                )
                for b in sf.get("bones", [])
            ]
            skeleton_frames_models.append(
                Skeleton3D(
                    landmarks=landmarks_3d,
                    bones=bones,
                    frame_width=sf.get("frame_width", 0),
                    frame_height=sf.get("frame_height", 0),
                )
            )
        
        # Schedule cleanup
        background_tasks.add_task(cleanup_old_files, OUTPUT_DIR, 1.0)
        
        return FullAnalysisResponse(
            success=True,
            message=f"Análise completa! Tracking: {'✓' if tracking_success else '✗'}, Pose: {stats['pose_detection_rate']:.0f}%",
            video_url=video_url,
            tracking_success=tracking_success,
            auto_detected=detected_radius is not None if auto_detect else None,
            detected_center_x=final_seed_x if detected_radius else None,
            detected_center_y=final_seed_y if detected_radius else None,
            detected_radius=detected_radius,
            total_travel_px=tracking_metrics.get("total_travel_px"),
            max_vertical_displacement_px=tracking_metrics.get("max_vertical_displacement_px"),
            max_horizontal_displacement_px=tracking_metrics.get("max_horizontal_displacement_px"),
            frames_processed=stats["frames_processed"],
            frames_with_pose=stats["frames_with_pose"],
            pose_detection_rate=stats["pose_detection_rate"],
            duration_sec=stats["duration_sec"],
            average_angles=avg_angles,
            skeleton_frames=skeleton_frames_models
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Erro no processamento: {str(e)}"
        )
    finally:
        if temp_video_path and os.path.exists(temp_video_path):
            try:
                os.unlink(temp_video_path)
            except Exception:
                pass
        # Clean up compressed temp file if it was created
        if compressed_path and compressed_path != temp_video_path and os.path.exists(compressed_path):
            try:
                os.unlink(compressed_path)
            except Exception:
                pass


# ============================================================
# ANALYZE BODY - Full Body Pose (No Barbell Tracking)
# ============================================================

@app.post("/analyze/body", response_model=BodyAnalysisResponse, tags=["Analysis"])
async def analyze_body(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(..., description="Vídeo (qualquer ângulo)"),
    show_angles: bool = Form(True, description="Mostrar ângulos no vídeo"),
    max_duration_sec: Optional[float] = Form(20.0, gt=0, le=30, description="Duração máxima (segundos, max 30)"),
    include_skeleton_3d: bool = Form(False, description="Incluir dados 3D do esqueleto (aumenta tamanho da resposta)")
):
    """
    🦴 **ANÁLISE CORPORAL** - Pose Estimation Completa
    
    Processa um vídeo e desenha o esqueleto completo:
    - **Esqueleto verde néon** com todos os pontos do corpo
    - **Ângulos** de todas as articulações principais
    - **Watermark "Athlifyr"**
    
    **Não requer seleção de ponto** - apenas envia o vídeo!
    
    ## Parâmetros
    - **video**: Ficheiro de vídeo (qualquer ângulo - frente, perfil, etc.)
    - **show_angles**: Mostrar valores dos ângulos (default: true)
    - **max_duration_sec**: Duração máxima a processar (default: 60s)
    
    ## Resposta
    - **video_url**: URL para download do vídeo processado
    - **frames_with_pose**: Nº de frames com pose detectada
    - **pose_detection_rate**: % de frames com pose detectada
    - **average_angles**: Ângulos médios das articulações
    
    ## Ideal para
    Mobilidade, Stretching, Yoga, Form check, Análise de postura
    """
    # Validate file extension
    if video.filename:
        ext = Path(video.filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Formato não suportado: {ext}. Permitidos: {', '.join(ALLOWED_EXTENSIONS)}"
            )
    
    temp_video_path = None
    compressed_path = None
    try:
        # Read video content
        content = await video.read()

        # Hard upper limit — above this even compression would be pointless
        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"Ficheiro demasiado grande. Máximo aceite: {MAX_FILE_SIZE // (1024*1024)} MB"
            )

        # Save to temp file
        suffix = Path(video.filename).suffix if video.filename else ".mp4"
        fd, temp_video_path = tempfile.mkstemp(suffix=suffix)
        try:
            os.write(fd, content)
        finally:
            os.close(fd)

        # If the file is large, compress it first so processing doesn't OOM
        _PROCESS_SIZE_LIMIT = 100 * 1024 * 1024  # 100 MB threshold for compression
        compressed_path = await asyncio.get_event_loop().run_in_executor(
            _executor, lambda: compress_if_needed(temp_video_path, _PROCESS_SIZE_LIMIT)
        )
        _video_to_process = compressed_path if compressed_path != temp_video_path else temp_video_path

        # Validate video
        is_valid, message, video_info = validate_video_file(
            _video_to_process,
            max_duration_sec=max_duration_sec or 20.0
        )

        if not is_valid or video_info is None:
            raise HTTPException(status_code=400, detail=f"Vídeo inválido: {message}")

        # ── Run CPU-bound processing in a thread so the event loop stays free ──
        def _run_body_analysis():
            # Downscale to 1080p before any OpenCV/MediaPipe work to prevent OOM
            _input_path = downscale_if_needed(_video_to_process)
            _scaled = _input_path != _video_to_process
            try:
                _output_filename = f"body_{uuid.uuid4().hex[:8]}.mp4"
                _output_path = str(OUTPUT_DIR / _output_filename)
                _stats = process_body_analysis_video(
                    input_path=_input_path,
                    output_path=_output_path,
                    show_angles=show_angles,
                    max_duration_sec=max_duration_sec or 20.0
                )
                return _output_filename, _stats
            finally:
                # Remove the downscaled temp file if one was created
                if _scaled:
                    try:
                        os.unlink(_input_path)
                    except Exception:
                        pass

        loop = asyncio.get_event_loop()
        async with _get_semaphore():
            try:
                output_filename, stats = await asyncio.wait_for(
                    loop.run_in_executor(_executor, _run_body_analysis),
                    timeout=PROCESSING_TIMEOUT_SEC
                )
            except asyncio.TimeoutError:
                raise HTTPException(status_code=504, detail="Processamento excedeu o tempo limite. Tente com um vídeo mais curto.")
        
        # Build video URL
        video_url = f"/download/{output_filename}"
        
        # Convert average angles
        avg_angles = None
        if stats.get("average_angles"):
            avg_angles = PoseAngles(**stats["average_angles"])
        
        # Convert skeleton frames to Pydantic models
        skeleton_frames_models = []
        for sf in stats.get("skeleton_frames", []):
            landmarks_3d = [
                Landmark3D(
                    name=lm["name"],
                    index=lm["index"],
                    x=lm["x"],
                    y=lm["y"],
                    z=lm["z"],
                    visibility=lm["visibility"],
                    pixel_x=lm["pixel_x"],
                    pixel_y=lm["pixel_y"],
                    world_x=lm.get("world_x"),
                    world_y=lm.get("world_y"),
                    world_z=lm.get("world_z"),
                )
                for lm in sf.get("landmarks", [])
            ]
            bones = [
                SkeletonBone(
                    start_index=b["start_index"],
                    end_index=b["end_index"],
                    start_name=b["start_name"],
                    end_name=b["end_name"],
                )
                for b in sf.get("bones", [])
            ]
            skeleton_frames_models.append(
                Skeleton3D(
                    landmarks=landmarks_3d,
                    bones=bones,
                    frame_width=sf.get("frame_width", 0),
                    frame_height=sf.get("frame_height", 0),
                )
            )
        
        # Schedule cleanup
        background_tasks.add_task(cleanup_old_files, OUTPUT_DIR, 1.0)
        
        return BodyAnalysisResponse(
            success=True,
            message=f"Análise corporal completa! Pose detectada em {stats['pose_detection_rate']:.0f}% dos frames",
            video_url=video_url,
            frames_processed=stats["frames_processed"],
            frames_with_pose=stats["frames_with_pose"],
            pose_detection_rate=stats["pose_detection_rate"],
            duration_sec=stats["duration_sec"],
            average_angles=avg_angles,
            skeleton_frames=skeleton_frames_models
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Erro no processamento: {str(e)}"
        )
    finally:
        if temp_video_path and os.path.exists(temp_video_path):
            try:
                os.unlink(temp_video_path)
            except Exception:
                pass
        # Clean up compressed temp file if it was created
        if compressed_path and compressed_path != temp_video_path and os.path.exists(compressed_path):
            try:
                os.unlink(compressed_path)
            except Exception:
                pass


# ============================================================
# DOWNLOAD VIDEO
# ============================================================

@app.get("/download/{filename}", tags=["Download"])
async def download_video(filename: str):
    """
    Download de vídeo processado.
    
    ## Parâmetros
    - **filename**: Nome do ficheiro de vídeo
    
    ## Resposta
    O ficheiro de vídeo para download.
    """
    # Validate filename (prevent path traversal)
    if ".." in filename or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=400, detail="Nome de ficheiro inválido")
    
    file_path = OUTPUT_DIR / filename
    
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Vídeo não encontrado")
    
    return FileResponse(
        path=str(file_path),
        media_type="video/mp4",
        filename=filename
    )


# ============================================================
# DEBUG - Detection Preview
# ============================================================

@app.post("/debug/detect", tags=["Debug"])
async def debug_detect(
    video: UploadFile = File(..., description="Vídeo para debug"),
    seed_x: float = Form(..., ge=0, le=100, description="Posição X do peso em % da largura (0=esquerda, 100=direita)"),
    seed_y: float = Form(..., ge=0, le=100, description="Posição Y do peso em % da altura (0=topo, 100=fundo)"),
    seed_frame: Optional[int] = Form(0, ge=0, description="Frame onde verificar a deteção"),
):
    """
    🔍 **DEBUG** - Deteção de disco

    Envia um vídeo + coordenadas e recebe um JSON com:
    - **detection**: dados do círculo detectado (centro, raio, área, bbox)
    - **preview_image**: imagem JPEG em base64 com o frame anotado
      (X vermelho = onde clicaste, círculo verde = disco detectado,
       ponto magenta = centro calculado)

    Útil para verificar se as coordenadas da app estão a apontar
    corretamente para o disco da barra.
    """
    import json
    import numpy as np

    # Validate extension
    if video.filename:
        ext = Path(video.filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(status_code=400, detail=f"Formato não suportado: {ext}")

    temp_video_path = None
    try:
        content = await video.read()
        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(status_code=400, detail=f"Ficheiro demasiado grande. Máximo: {MAX_FILE_SIZE // (1024*1024)} MB")

        suffix = Path(video.filename).suffix if video.filename else ".mp4"
        fd, temp_video_path = tempfile.mkstemp(suffix=suffix)
        try:
            os.write(fd, content)
        finally:
            os.close(fd)

        # Open video and read the requested frame
        cap = cv2.VideoCapture(temp_video_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Não foi possível abrir o vídeo")

        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            frame_idx = min(seed_frame or 0, max(total_frames - 1, 0))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                raise HTTPException(status_code=400, detail=f"Não foi possível ler o frame {frame_idx}")
        finally:
            cap.release()

        # Convert seed percentages to pixels
        px_x = int(round(seed_x / 100.0 * frame_w))
        px_y = int(round(seed_y / 100.0 * frame_h))

        # Run detection
        detected = find_circle_at_point(frame, px_x, px_y)

        # Draw preview image
        preview = draw_detection_preview(frame, px_x, px_y, detected)

        # Build detection result JSON
        if detected:
            area_px = round(3.14159265 * detected.radius * detected.radius, 1)
            detection_json = {
                "detected": True,
                "seed_px": {"x": px_x, "y": px_y},
                "seed_pct": {"x": round(seed_x, 2), "y": round(seed_y, 2)},
                "frame": frame_idx,
                "frame_size": {"width": frame_w, "height": frame_h},
                "circle": {
                    "center_x": detected.center_x,
                    "center_y": detected.center_y,
                    "radius": detected.radius,
                    "confidence": detected.confidence,
                    "area_px": area_px,
                    "bbox": detected.bbox,
                },
            }
        else:
            detection_json = {
                "detected": False,
                "seed_px": {"x": px_x, "y": px_y},
                "seed_pct": {"x": round(seed_x, 2), "y": round(seed_y, 2)},
                "frame": frame_idx,
                "frame_size": {"width": frame_w, "height": frame_h},
                "circle": None,
                "message": "Nenhum disco circular detectado nesta posição.",
            }

        # Save preview as JPEG file and return it directly
        preview_filename = f"debug_{uuid.uuid4().hex[:8]}.jpg"
        preview_path = str(OUTPUT_DIR / preview_filename)
        cv2.imwrite(preview_path, preview, [cv2.IMWRITE_JPEG_QUALITY, 90])

        from fastapi.responses import Response
        return Response(
            content=open(preview_path, "rb").read(),
            media_type="image/jpeg",
            headers={
                "Content-Disposition": f'inline; filename="{preview_filename}"',
                "X-Detection-Result": json.dumps(detection_json, ensure_ascii=False),
            },
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro no debug: {str(e)}")
    finally:
        if temp_video_path and os.path.exists(temp_video_path):
            try:
                os.unlink(temp_video_path)
            except Exception:
                pass


# ============================================================
# CLEANUP (internal)
# ============================================================

@app.delete("/cleanup", tags=["Admin"], include_in_schema=False)
async def cleanup_videos():
    """Clean up old processed videos (internal)."""
    deleted = cleanup_old_files(OUTPUT_DIR, 1.0)
    return {"deleted": deleted}


# For running directly with uvicorn
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
