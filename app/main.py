"""Athlifyr Video Analysis API - Simplified endpoints."""

import asyncio
import logging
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

logger = logging.getLogger(__name__)

from .models import (
    HealthResponse, PoseAngles, Skeleton3D, Landmark3D, SkeletonBone,
    FullAnalysisResponse, BodyAnalysisResponse, AIAnalysis, RepAnalysis,
    AnalyzeFullUrlRequest, AnalyzeBodyUrlRequest,
    AnalyzeGolfUrlRequest, GolfAnalysisResponse, GolfSwingPhase,
    GolfSwingAngles, GolfSwingMetrics,
)
from .processing import OUTPUT_DIR, cleanup_old_files
from .detection import find_circle_at_point
from .pose import process_full_analysis_video, process_body_analysis_video, process_golf_swing_video
from .tracker import BarbellTracker, TrackerType
from .video_io import (
    validate_video_file, downscale_if_needed, compress_if_needed,
    download_video_from_url, trim_video, transcode_webm_to_mp4,
    upload_result_to_b2, delete_video_from_b2,
)
from .ai_analysis import prepare_analysis_payload, analyze_with_ai, extract_key_frames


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

**Watermark "Athlifyr"** removido — vídeos limpos sem sobreposição de marca.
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
    show_body: bool = Form(True, description="Desenhar esqueleto corporal no vídeo (false = apenas path da barra)"),
    max_duration_sec: Optional[float] = Form(20.0, gt=0, le=30, description="Duração máxima (segundos, max 30)"),
    auto_detect: bool = Form(True, description="Auto-detectar centro do disco"),
    enable_ai: bool = Form(False, description="Activar análise AI do exercício (requer OPENAI_API_KEY)"),
    language: str = Form("pt", description="Língua da resposta AI: pt, en, es, fr, de, it"),
):
    """
    🔥 **ANÁLISE COMPLETA** - Barbell Tracking + Pose de Perfil
    
    Processa um vídeo de perfil e devolve:
    - **Linha dourada** a seguir o caminho da barra
    - **Esqueleto verde néon** com pose do atleta
    - **Ângulos** da anca e joelho em tempo real
    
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
                    finally:
                        cap.release()

                tracker = BarbellTracker(
                    tracker_type=TrackerType.CSRT,
                    roi_size=120,
                    confidence_threshold=0.3,
                    use_refinement=True,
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
                    show_body=show_body,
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
        
        # ── AI-powered movement analysis (runs async, non-blocking) ──
        ai_result = None
        angles_count = len(stats.get("all_angles", []))
        logger.info("AI check: enable_ai=%s, all_angles_count=%d, language=%s", enable_ai, angles_count, language)
        if enable_ai and stats.get("all_angles") and angles_count > 5:
            try:
                # Prepare compact payload from angle data
                landmark_data = []
                for sf in stats.get("skeleton_frames", []):
                    landmark_data.append(sf.get("landmarks", []))
                
                ai_payload = prepare_analysis_payload(
                    all_angles=stats["all_angles"],
                    all_landmarks=landmark_data,
                    fps=stats.get("fps", 30),
                    duration_sec=stats.get("duration_sec", 0),
                    tracking_data=tracking_metrics if tracking_success else None,
                )
                
                # Extract key frames from video for GPT-4o vision
                video_for_frames = temp_video_path or _video_to_process
                vision_frames = await asyncio.get_event_loop().run_in_executor(
                    _executor, lambda: extract_key_frames(video_for_frames, num_frames=6, max_dimension=512)
                )
                
                raw_ai = await analyze_with_ai(ai_payload, language=language, video_frames=vision_frames)
                logger.info("AI raw result: %s (vision_frames=%d)", "received" if raw_ai else "None", len(vision_frames))
                if raw_ai:
                    # Convert reps list
                    reps_models = []
                    for r in raw_ai.get("reps", []):
                        reps_models.append(RepAnalysis(
                            rep_number=r.get("rep_number", 0),
                            start_frame=r.get("start_frame"),
                            end_frame=r.get("end_frame"),
                            phase_eccentric_frames=r.get("phase_eccentric_frames"),
                            phase_concentric_frames=r.get("phase_concentric_frames"),
                            min_knee_angle=r.get("min_knee_angle"),
                            min_hip_angle=r.get("min_hip_angle"),
                            rom_degrees=r.get("rom_degrees"),
                            form_score=r.get("form_score"),
                            notes=r.get("notes", []),
                        ))
                    ai_result = AIAnalysis(
                        exercise=raw_ai.get("exercise"),
                        exercise_en=raw_ai.get("exercise_en"),
                        confidence=raw_ai.get("confidence"),
                        total_reps=raw_ai.get("total_reps"),
                        duration_sec=raw_ai.get("duration_sec"),
                        tempo_avg_sec=raw_ai.get("tempo_avg_sec"),
                        overall_score=raw_ai.get("overall_score"),
                        overall_notes=raw_ai.get("overall_notes"),
                        reps=reps_models,
                        strengths=raw_ai.get("strengths", []),
                        improvements=raw_ai.get("improvements", []),
                        safety_flags=raw_ai.get("safety_flags", []),
                    )
            except Exception as e:
                logger.warning("AI analysis failed (non-fatal): %s", e)
        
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
            skeleton_frames=skeleton_frames_models,
            ai_analysis=ai_result,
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
    include_skeleton_3d: bool = Form(False, description="Incluir dados 3D do esqueleto (aumenta tamanho da resposta)"),
    enable_ai: bool = Form(False, description="Activar análise AI do exercício (requer OPENAI_API_KEY)"),
    language: str = Form("pt", description="Língua da resposta AI: pt, en, es, fr, de, it"),
):
    """
    🦴 **ANÁLISE CORPORAL** - Pose Estimation Completa
    
    Processa um vídeo e desenha o esqueleto completo:
    - **Esqueleto verde néon** com todos os pontos do corpo
    - **Ângulos** de todas as articulações principais
    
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
        
        # ── AI-powered movement analysis (runs async, non-blocking) ──
        ai_result = None
        angles_count = len(stats.get("all_angles", []))
        logger.info("AI check (body): enable_ai=%s, all_angles_count=%d, language=%s", enable_ai, angles_count, language)
        if enable_ai and stats.get("all_angles") and angles_count > 5:
            try:
                landmark_data = []
                for sf in stats.get("skeleton_frames", []):
                    landmark_data.append(sf.get("landmarks", []))
                
                ai_payload = prepare_analysis_payload(
                    all_angles=stats["all_angles"],
                    all_landmarks=landmark_data,
                    fps=stats.get("fps", 30),
                    duration_sec=stats.get("duration_sec", 0),
                )
                
                # Extract key frames from video for GPT-4o vision
                video_for_frames = temp_video_path or _video_to_process
                vision_frames = await asyncio.get_event_loop().run_in_executor(
                    _executor, lambda: extract_key_frames(video_for_frames, num_frames=6, max_dimension=512)
                )
                
                raw_ai = await analyze_with_ai(ai_payload, language=language, video_frames=vision_frames)
                logger.info("AI raw result (body): %s (vision_frames=%d)", "received" if raw_ai else "None", len(vision_frames))
                if raw_ai:
                    reps_models = []
                    for r in raw_ai.get("reps", []):
                        reps_models.append(RepAnalysis(
                            rep_number=r.get("rep_number", 0),
                            start_frame=r.get("start_frame"),
                            end_frame=r.get("end_frame"),
                            phase_eccentric_frames=r.get("phase_eccentric_frames"),
                            phase_concentric_frames=r.get("phase_concentric_frames"),
                            min_knee_angle=r.get("min_knee_angle"),
                            min_hip_angle=r.get("min_hip_angle"),
                            rom_degrees=r.get("rom_degrees"),
                            form_score=r.get("form_score"),
                            notes=r.get("notes", []),
                        ))
                    ai_result = AIAnalysis(
                        exercise=raw_ai.get("exercise"),
                        exercise_en=raw_ai.get("exercise_en"),
                        confidence=raw_ai.get("confidence"),
                        total_reps=raw_ai.get("total_reps"),
                        duration_sec=raw_ai.get("duration_sec"),
                        tempo_avg_sec=raw_ai.get("tempo_avg_sec"),
                        overall_score=raw_ai.get("overall_score"),
                        overall_notes=raw_ai.get("overall_notes"),
                        reps=reps_models,
                        strengths=raw_ai.get("strengths", []),
                        improvements=raw_ai.get("improvements", []),
                        safety_flags=raw_ai.get("safety_flags", []),
                    )
            except Exception as e:
                logger.warning("AI analysis failed (body, non-fatal): %s", e)
        
        return BodyAnalysisResponse(
            success=True,
            message=f"Análise corporal completa! Pose detectada em {stats['pose_detection_rate']:.0f}% dos frames",
            video_url=video_url,
            frames_processed=stats["frames_processed"],
            frames_with_pose=stats["frames_with_pose"],
            pose_detection_rate=stats["pose_detection_rate"],
            duration_sec=stats["duration_sec"],
            average_angles=avg_angles,
            skeleton_frames=skeleton_frames_models,
            ai_analysis=ai_result,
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
# HELPER: convert stats → Pydantic skeleton frames
# ============================================================

def _build_skeleton_frames(stats: dict) -> list:
    """Convert raw skeleton frame dicts into Pydantic Skeleton3D models."""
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
    return skeleton_frames_models


async def _run_ai_analysis(
    stats: dict,
    enable_ai: bool,
    language: str,
    video_path: str,
    tracking_metrics: Optional[dict] = None,
    tracking_success: bool = False,
) -> Optional[AIAnalysis]:
    """Run AI analysis if enabled and enough data is available."""
    angles_count = len(stats.get("all_angles", []))
    logger.info("AI check: enable_ai=%s, all_angles_count=%d, language=%s", enable_ai, angles_count, language)
    if not (enable_ai and stats.get("all_angles") and angles_count > 5):
        return None

    try:
        landmark_data = [sf.get("landmarks", []) for sf in stats.get("skeleton_frames", [])]

        ai_payload = prepare_analysis_payload(
            all_angles=stats["all_angles"],
            all_landmarks=landmark_data,
            fps=stats.get("fps", 30),
            duration_sec=stats.get("duration_sec", 0),
            tracking_data=tracking_metrics if tracking_success else None,
        )

        vision_frames = await asyncio.get_event_loop().run_in_executor(
            _executor, lambda: extract_key_frames(video_path, num_frames=6, max_dimension=512)
        )

        raw_ai = await analyze_with_ai(ai_payload, language=language, video_frames=vision_frames)
        logger.info("AI raw result: %s (vision_frames=%d)", "received" if raw_ai else "None", len(vision_frames))
        if not raw_ai:
            return None

        reps_models = []
        for r in raw_ai.get("reps", []):
            reps_models.append(RepAnalysis(
                rep_number=r.get("rep_number", 0),
                start_frame=r.get("start_frame"),
                end_frame=r.get("end_frame"),
                phase_eccentric_frames=r.get("phase_eccentric_frames"),
                phase_concentric_frames=r.get("phase_concentric_frames"),
                min_knee_angle=r.get("min_knee_angle"),
                min_hip_angle=r.get("min_hip_angle"),
                rom_degrees=r.get("rom_degrees"),
                form_score=r.get("form_score"),
                notes=r.get("notes", []),
            ))
        return AIAnalysis(
            exercise=raw_ai.get("exercise"),
            exercise_en=raw_ai.get("exercise_en"),
            confidence=raw_ai.get("confidence"),
            total_reps=raw_ai.get("total_reps"),
            duration_sec=raw_ai.get("duration_sec"),
            tempo_avg_sec=raw_ai.get("tempo_avg_sec"),
            overall_score=raw_ai.get("overall_score"),
            overall_notes=raw_ai.get("overall_notes"),
            reps=reps_models,
            strengths=raw_ai.get("strengths", []),
            improvements=raw_ai.get("improvements", []),
            safety_flags=raw_ai.get("safety_flags", []),
        )
    except Exception as e:
        logger.warning("AI analysis failed (non-fatal): %s", e)
        return None


# ============================================================
# HELPER: prepare a downloaded video for processing
# (trim → transcode → compress)
# ============================================================

async def _prepare_downloaded_video(
    temp_path: str,
    content_type: str,
    trim_start_sec: Optional[float],
    trim_end_sec: Optional[float],
) -> tuple:
    """
    Trim, transcode, and compress a downloaded video.

    Returns (final_path, list_of_extra_temp_files_to_clean).
    """
    extra_temps: list[str] = []

    # 1. Trim
    if trim_start_sec is not None and trim_end_sec is not None:
        trimmed = await asyncio.get_event_loop().run_in_executor(
            _executor, lambda: trim_video(temp_path, trim_start_sec, trim_end_sec)
        )
        extra_temps.append(trimmed)
        temp_path = trimmed

    # 2. Transcode WebM → H.264 MP4
    if content_type == "video/webm":
        transcoded = await asyncio.get_event_loop().run_in_executor(
            _executor, lambda: transcode_webm_to_mp4(temp_path)
        )
        extra_temps.append(transcoded)
        temp_path = transcoded

    # 3. Compress if still too large (>100 MB)
    _PROCESS_SIZE_LIMIT = 100 * 1024 * 1024
    compressed = await asyncio.get_event_loop().run_in_executor(
        _executor, lambda: compress_if_needed(temp_path, _PROCESS_SIZE_LIMIT)
    )
    if compressed != temp_path:
        extra_temps.append(compressed)
        temp_path = compressed

    return temp_path, extra_temps


# ============================================================
# ANALYZE FULL/URL - URL-based Barbell Tracking + Pose
# ============================================================

@app.post("/analyze/full/url", response_model=FullAnalysisResponse, tags=["Analysis (URL)"])
async def analyze_full_url(
    request: AnalyzeFullUrlRequest,
    background_tasks: BackgroundTasks,
):
    """
    🔥 **ANÁLISE COMPLETA (URL)** — Same as `/analyze/full` but accepts a
    presigned **video URL** (Backblaze B2) instead of a multipart upload.

    The server downloads the video itself — Vercel only forwards a lightweight
    JSON body (~1 KB) with the URL and parameters.
    """
    downloaded_path: Optional[str] = None
    extra_temps: list[str] = []

    try:
        # 1. Download video from the presigned URL
        downloaded_path = await download_video_from_url(
            request.video_url,
            content_type=request.content_type,
            max_size_bytes=MAX_FILE_SIZE,
        )

        # 2. Trim / transcode / compress
        video_to_process, extra_temps = await _prepare_downloaded_video(
            downloaded_path,
            request.content_type,
            request.trim_start_sec,
            request.trim_end_sec,
        )

        # 3. Validate
        is_valid, message, video_info = validate_video_file(
            video_to_process, max_duration_sec=request.max_duration_sec
        )
        if not is_valid or video_info is None:
            raise HTTPException(status_code=400, detail=f"Vídeo inválido: {message}")

        # 4. Process (same logic as /analyze/full)
        seed_x = request.seed_x
        seed_y = request.seed_y
        seed_frame = request.seed_frame
        auto_detect = request.auto_detect
        show_angles = request.show_angles
        show_body = request.show_body
        max_duration_sec = request.max_duration_sec

        def _run_full_analysis():
            _input_path = downscale_if_needed(video_to_process)
            _scaled = _input_path != video_to_process
            try:
                _cap = cv2.VideoCapture(_input_path)
                _vid_w = int(_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                _vid_h = int(_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                _cap.release()
                _seed_px_x = int(round(seed_x / 100.0 * _vid_w))
                _seed_px_y = int(round(seed_y / 100.0 * _vid_h))

                _final_seed_x = _seed_px_x
                _final_seed_y = _seed_px_y
                _detected_radius = None

                if auto_detect:
                    cap = cv2.VideoCapture(_input_path)
                    try:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, seed_frame)
                        ret, frame = cap.read()
                        if ret and frame is not None:
                            detected = find_circle_at_point(frame, _seed_px_x, _seed_px_y)
                            if detected:
                                _final_seed_x = detected.center_x
                                _final_seed_y = detected.center_y
                                _detected_radius = detected.radius
                    finally:
                        cap.release()

                tracker = BarbellTracker(
                    tracker_type=TrackerType.CSRT,
                    roi_size=120,
                    confidence_threshold=0.3,
                    use_refinement=True,
                    smoothing=True,
                    smoothing_window=5,
                )
                _tracking_result = tracker.track_bidirectional(
                    _input_path, video_info,
                    _final_seed_x, _final_seed_y, seed_frame,
                )
                _tracking_success = _tracking_result.success and len(_tracking_result.valid_points) >= 2

                _output_filename = f"full_{uuid.uuid4().hex[:8]}.mp4"
                _output_path = str(OUTPUT_DIR / _output_filename)
                _stats = process_full_analysis_video(
                    input_path=_input_path,
                    output_path=_output_path,
                    tracking_result=_tracking_result if _tracking_success else None,
                    show_angles=show_angles,
                    show_body=show_body,
                    max_duration_sec=max_duration_sec,
                )
                return (
                    _final_seed_x, _final_seed_y, _detected_radius,
                    _tracking_result, _tracking_success,
                    _output_filename, _stats,
                )
            finally:
                if _scaled:
                    try:
                        os.unlink(_input_path)
                    except Exception:
                        pass

        loop = asyncio.get_event_loop()
        async with _get_semaphore():
            try:
                (
                    final_seed_x, final_seed_y, detected_radius,
                    tracking_result, tracking_success,
                    output_filename, stats,
                ) = await asyncio.wait_for(
                    loop.run_in_executor(_executor, _run_full_analysis),
                    timeout=PROCESSING_TIMEOUT_SEC,
                )
            except asyncio.TimeoutError:
                raise HTTPException(status_code=504, detail="Processing timeout")

        video_url = f"/download/{output_filename}"
        avg_angles = PoseAngles(**stats["average_angles"]) if stats.get("average_angles") else None
        tracking_metrics = stats.get("tracking_metrics", {})
        skeleton_frames_models = _build_skeleton_frames(stats)
        background_tasks.add_task(cleanup_old_files, OUTPUT_DIR, 1.0)

        ai_result = await _run_ai_analysis(
            stats, request.enable_ai, request.language,
            video_to_process,
            tracking_metrics=tracking_metrics,
            tracking_success=tracking_success,
        )

        # Upload processed video to B2 if a presigned PUT URL was provided
        b2_uploaded: Optional[bool] = None
        if request.result_upload_url:
            output_path = str(OUTPUT_DIR / output_filename)
            b2_uploaded = await upload_result_to_b2(output_path, request.result_upload_url)
            if b2_uploaded:
                # Return the clean B2 URL (without presigned query params)
                video_url = request.result_upload_url.split("?")[0]

        # Delete input video from B2 to free storage (fire-and-forget)
        background_tasks.add_task(delete_video_from_b2, request.video_url)

        return FullAnalysisResponse(
            success=True,
            message=f"Analysis complete! Tracking: {'✓' if tracking_success else '✗'}, Pose: {stats['pose_detection_rate']:.0f}%",
            video_url=video_url,
            video_uploaded_to_b2=b2_uploaded,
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
            skeleton_frames=skeleton_frames_models,
            ai_analysis=ai_result,
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")
    finally:
        for p in [downloaded_path, *extra_temps]:
            if p and os.path.exists(p):
                try:
                    os.unlink(p)
                except Exception:
                    pass


# ============================================================
# ANALYZE BODY/URL - URL-based Full Body Pose (No Barbell)
# ============================================================

@app.post("/analyze/body/url", response_model=BodyAnalysisResponse, tags=["Analysis (URL)"])
async def analyze_body_url(
    request: AnalyzeBodyUrlRequest,
    background_tasks: BackgroundTasks,
):
    """
    🦴 **ANÁLISE CORPORAL (URL)** — Same as `/analyze/body` but accepts a
    presigned **video URL** (Backblaze B2) instead of a multipart upload.

    The server downloads the video itself — Vercel only forwards a lightweight
    JSON body (~1 KB) with the URL and parameters.
    """
    downloaded_path: Optional[str] = None
    extra_temps: list[str] = []

    try:
        # 1. Download
        downloaded_path = await download_video_from_url(
            request.video_url,
            content_type=request.content_type,
            max_size_bytes=MAX_FILE_SIZE,
        )

        # 2. Trim / transcode / compress
        video_to_process, extra_temps = await _prepare_downloaded_video(
            downloaded_path,
            request.content_type,
            request.trim_start_sec,
            request.trim_end_sec,
        )

        # 3. Validate
        is_valid, message, video_info = validate_video_file(
            video_to_process, max_duration_sec=request.max_duration_sec
        )
        if not is_valid or video_info is None:
            raise HTTPException(status_code=400, detail=f"Vídeo inválido: {message}")

        # 4. Process (same logic as /analyze/body)
        show_angles = request.show_angles
        max_duration_sec = request.max_duration_sec

        def _run_body_analysis():
            _input_path = downscale_if_needed(video_to_process)
            _scaled = _input_path != video_to_process
            try:
                _output_filename = f"body_{uuid.uuid4().hex[:8]}.mp4"
                _output_path = str(OUTPUT_DIR / _output_filename)
                _stats = process_body_analysis_video(
                    input_path=_input_path,
                    output_path=_output_path,
                    show_angles=show_angles,
                    max_duration_sec=max_duration_sec,
                )
                return _output_filename, _stats
            finally:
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
                    timeout=PROCESSING_TIMEOUT_SEC,
                )
            except asyncio.TimeoutError:
                raise HTTPException(status_code=504, detail="Processing timeout")

        video_url = f"/download/{output_filename}"
        avg_angles = PoseAngles(**stats["average_angles"]) if stats.get("average_angles") else None
        skeleton_frames_models = _build_skeleton_frames(stats)
        background_tasks.add_task(cleanup_old_files, OUTPUT_DIR, 1.0)

        ai_result = await _run_ai_analysis(
            stats, request.enable_ai, request.language, video_to_process,
        )

        # Upload processed video to B2 if a presigned PUT URL was provided
        b2_uploaded: Optional[bool] = None
        if request.result_upload_url:
            output_path = str(OUTPUT_DIR / output_filename)
            b2_uploaded = await upload_result_to_b2(output_path, request.result_upload_url)
            if b2_uploaded:
                # Return the clean B2 URL (without presigned query params)
                video_url = request.result_upload_url.split("?")[0]

        # Delete input video from B2 to free storage (fire-and-forget)
        background_tasks.add_task(delete_video_from_b2, request.video_url)

        return BodyAnalysisResponse(
            success=True,
            message=f"Body analysis complete! Pose detected in {stats['pose_detection_rate']:.0f}% of frames",
            video_url=video_url,
            video_uploaded_to_b2=b2_uploaded,
            frames_processed=stats["frames_processed"],
            frames_with_pose=stats["frames_with_pose"],
            pose_detection_rate=stats["pose_detection_rate"],
            duration_sec=stats["duration_sec"],
            average_angles=avg_angles,
            skeleton_frames=skeleton_frames_models,
            ai_analysis=ai_result,
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")
    finally:
        for p in [downloaded_path, *extra_temps]:
            if p and os.path.exists(p):
                try:
                    os.unlink(p)
                except Exception:
                    pass


# ============================================================
# ANALYZE GOLF/URL - URL-based Golf Swing Analysis
# ============================================================

@app.post("/analyze/golf/url", response_model=GolfAnalysisResponse, tags=["Analysis (URL)"])
async def analyze_golf_url(
    request: AnalyzeGolfUrlRequest,
    background_tasks: BackgroundTasks,
):
    """
    ⛳ **ANÁLISE DE SWING DE GOLF (URL)** — Accepts a presigned **video URL**
    (Backblaze B2) and analyses the golf swing.

    Returns:
    - **Swing phases** detected automatically (address, backswing, top, downswing, impact, follow-through, finish)
    - **Key angles** at critical positions (spine, knee, shoulder/hip turn, X-factor, lead arm)
    - **Swing metrics** (tempo ratio, balance score, hand path consistency)
    - **Hand path** trail drawn on the video (golden arc)
    - **Body skeleton** overlay (optional via show_body)
    - **3D skeleton data** for frontend rendering
    """
    downloaded_path: Optional[str] = None
    extra_temps: list[str] = []

    try:
        # 1. Download video from the presigned URL
        downloaded_path = await download_video_from_url(
            request.video_url,
            content_type=request.content_type,
            max_size_bytes=MAX_FILE_SIZE,
        )

        # 2. Trim / transcode / compress
        video_to_process, extra_temps = await _prepare_downloaded_video(
            downloaded_path,
            request.content_type,
            request.trim_start_sec,
            request.trim_end_sec,
        )

        # 3. Validate
        is_valid, message, video_info = validate_video_file(
            video_to_process, max_duration_sec=request.max_duration_sec
        )
        if not is_valid or video_info is None:
            raise HTTPException(status_code=400, detail=f"Vídeo inválido: {message}")

        # 4. Process golf swing
        show_angles = request.show_angles
        show_body = request.show_body
        max_duration_sec = request.max_duration_sec

        def _run_golf_analysis():
            _input_path = downscale_if_needed(video_to_process)
            _scaled = _input_path != video_to_process
            try:
                _output_filename = f"golf_{uuid.uuid4().hex[:8]}.mp4"
                _output_path = str(OUTPUT_DIR / _output_filename)
                _stats = process_golf_swing_video(
                    input_path=_input_path,
                    output_path=_output_path,
                    show_angles=show_angles,
                    show_body=show_body,
                    max_duration_sec=max_duration_sec,
                )
                return _output_filename, _stats
            finally:
                if _scaled:
                    try:
                        os.unlink(_input_path)
                    except Exception:
                        pass

        loop = asyncio.get_event_loop()
        async with _get_semaphore():
            try:
                output_filename, stats = await asyncio.wait_for(
                    loop.run_in_executor(_executor, _run_golf_analysis),
                    timeout=PROCESSING_TIMEOUT_SEC,
                )
            except asyncio.TimeoutError:
                raise HTTPException(status_code=504, detail="Processing timeout")

        video_url = f"/download/{output_filename}"
        avg_angles = PoseAngles(**stats["average_angles"]) if stats.get("average_angles") else None
        skeleton_frames_models = _build_skeleton_frames(stats)
        background_tasks.add_task(cleanup_old_files, OUTPUT_DIR, 1.0)

        # Build swing phases
        phases_models = [
            GolfSwingPhase(
                name=p["name"],
                start_frame=p["start_frame"],
                end_frame=p["end_frame"],
                duration_ms=p["duration_ms"],
            )
            for p in stats.get("phases", [])
        ]

        # Build swing angles
        sa = stats.get("swing_angles", {})
        swing_angles_model = GolfSwingAngles(
            spine_angle_address=sa.get("spine_angle_address"),
            knee_flex_address=sa.get("knee_flex_address"),
            shoulder_turn_top=sa.get("shoulder_turn_top"),
            hip_turn_top=sa.get("hip_turn_top"),
            left_arm_angle_top=sa.get("left_arm_angle_top"),
            spine_angle_impact=sa.get("spine_angle_impact"),
            hip_turn_impact=sa.get("hip_turn_impact"),
            x_factor=sa.get("x_factor"),
        ) if sa else None

        # Build swing metrics
        sm = stats.get("swing_metrics", {})
        swing_metrics_model = GolfSwingMetrics(
            tempo_ratio=sm.get("tempo_ratio"),
            backswing_duration_ms=sm.get("backswing_duration_ms"),
            downswing_duration_ms=sm.get("downswing_duration_ms"),
            total_swing_duration_ms=sm.get("total_swing_duration_ms"),
            balance_score=sm.get("balance_score"),
            hand_path_consistency=sm.get("hand_path_consistency"),
        ) if sm else None

        # AI analysis (optional)
        ai_result = await _run_ai_analysis(
            stats, request.enable_ai, request.language, video_to_process,
        )

        # Upload processed video to B2 if a presigned PUT URL was provided
        b2_uploaded: Optional[bool] = None
        if request.result_upload_url:
            output_path = str(OUTPUT_DIR / output_filename)
            b2_uploaded = await upload_result_to_b2(output_path, request.result_upload_url)
            if b2_uploaded:
                video_url = request.result_upload_url.split("?")[0]

        # Delete input video from B2 to free storage (fire-and-forget)
        background_tasks.add_task(delete_video_from_b2, request.video_url)

        return GolfAnalysisResponse(
            success=True,
            message=f"Golf swing analysis complete! Swing {'detected ✓' if stats.get('swing_detected') else 'not detected ✗'}, Pose: {stats['pose_detection_rate']:.0f}%",
            video_url=video_url,
            video_uploaded_to_b2=b2_uploaded,
            swing_detected=stats.get("swing_detected", False),
            phases=phases_models,
            swing_angles=swing_angles_model,
            swing_metrics=swing_metrics_model,
            frames_processed=stats["frames_processed"],
            frames_with_pose=stats["frames_with_pose"],
            pose_detection_rate=stats["pose_detection_rate"],
            duration_sec=stats["duration_sec"],
            average_angles=avg_angles,
            skeleton_frames=skeleton_frames_models,
            ai_analysis=ai_result,
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")
    finally:
        for p in [downloaded_path, *extra_temps]:
            if p and os.path.exists(p):
                try:
                    os.unlink(p)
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

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

@app.post("/debug/detect", tags=["Debug"])
async def debug_detect(
    image: UploadFile = File(..., description="Imagem/frame do vídeo (jpg, png)"),
    seed_x: float = Form(..., ge=0, le=100, description="Posição X do peso em % da largura (0=esquerda, 100=direita)"),
    seed_y: float = Form(..., ge=0, le=100, description="Posição Y do peso em % da altura (0=topo, 100=fundo)"),
):
    """
    🔍 **DEBUG** - Deteção de disco (recebe imagem, não vídeo)

    Envia uma **foto/frame** + coordenadas (%) e recebe JSON com dados
    do círculo detectado (centro, raio, área, bbox) para desenhar no frontend.
    """
    import numpy as np

    # Validate extension
    if image.filename:
        ext = Path(image.filename).suffix.lower()
        if ext not in ALLOWED_IMAGE_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Formato não suportado: {ext}. Permitidos: {', '.join(ALLOWED_IMAGE_EXTENSIONS)}"
            )

    try:
        content = await image.read()
        if len(content) > 20 * 1024 * 1024:  # 20 MB max for an image
            raise HTTPException(status_code=400, detail="Imagem demasiado grande. Máximo: 20 MB")

        # Decode image directly from memory (no temp file needed)
        img_array = np.frombuffer(content, dtype=np.uint8)
        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(status_code=400, detail="Não foi possível ler a imagem")

        frame_h, frame_w = frame.shape[:2]

        # Convert seed percentages to pixels
        px_x = int(round(seed_x / 100.0 * frame_w))
        px_y = int(round(seed_y / 100.0 * frame_h))

        # Run detection
        detected = find_circle_at_point(frame, px_x, px_y)

        # Build detection result JSON
        if detected:
            area_px = round(3.14159265 * detected.radius * detected.radius, 1)
            detection_json = {
                "detected": True,
                "seed_px": {"x": px_x, "y": px_y},
                "seed_pct": {"x": round(seed_x, 2), "y": round(seed_y, 2)},
                "frame_size": {"width": frame_w, "height": frame_h},
                "circle": {
                    "center_x": detected.center_x,
                    "center_y": detected.center_y,
                    "radius": detected.radius,
                    "center_x_pct": round(detected.center_x / frame_w * 100, 2),
                    "center_y_pct": round(detected.center_y / frame_h * 100, 2),
                    "radius_pct": round(detected.radius / max(frame_w, frame_h) * 100, 2),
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
                "frame_size": {"width": frame_w, "height": frame_h},
                "circle": None,
                "message": "Nenhum disco circular detectado nesta posição.",
            }

        # Return JSON
        return JSONResponse(content=detection_json)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro no debug: {str(e)}")


# ============================================================
# CLEANUP (internal)
# ============================================================

@app.delete("/cleanup", tags=["Admin"], include_in_schema=False)
async def cleanup_videos():
    """Clean up old processed videos (internal)."""
    deleted = cleanup_old_files(OUTPUT_DIR, 1.0)
    return {"deleted": deleted}


# ============================================================
# DEBUG - AI Analysis Status
# ============================================================

@app.get("/debug/ai", tags=["Debug"])
async def debug_ai(
    language: str = "pt",
):
    """
    🧠 **DEBUG AI** — Verifica se a análise AI está configurada correctamente.
    
    Testa:
    - Se OPENAI_API_KEY está definida
    - Se o pacote openai está instalado
    - Se a chamada à API funciona
    - Faz um mini-pedido de teste ao modelo
    
    **Não precisa de vídeo** — apenas testa a conexão.
    """
    import time
    checks = {
        "openai_api_key_set": False,
        "openai_api_key_preview": None,
        "openai_api_key_length": None,
        "openai_model": None,
        "openai_package_installed": False,
        "openai_package_version": None,
        "api_call_success": False,
        "api_call_error": None,
        "api_call_latency_ms": None,
        "test_response": None,
        "language_requested": language,
        "supported_languages": ["pt", "en", "es", "fr", "de", "it"],
        "env_debug": {
            k: f"...{v[-4:]}" if len(v) > 8 else f"({len(v)} chars)"
            for k, v in os.environ.items()
            if "OPENAI" in k.upper()
        },
        "total_env_vars": len(os.environ),
    }

    # 1. Check API key
    api_key = os.getenv("OPENAI_API_KEY", "")
    # Also try common typos / case variants
    if not api_key:
        for variant in ["openai_api_key", "OpenAI_API_Key", "OPENAI_KEY", "OPEN_AI_API_KEY"]:
            api_key = os.getenv(variant, "")
            if api_key:
                checks["api_call_error"] = f"Found key under wrong name: '{variant}' — rename to 'OPENAI_API_KEY'"
                break
    
    if api_key:
        checks["openai_api_key_set"] = True
        checks["openai_api_key_length"] = len(api_key)
        checks["openai_api_key_preview"] = f"sk-...{api_key[-4:]}" if len(api_key) > 8 else f"too_short({len(api_key)}chars)"
    else:
        checks["api_call_error"] = "OPENAI_API_KEY env var is not set or empty. Check Railway Variables tab — the variable must be on the same service (not just shared)."
        return JSONResponse(content=checks)

    # 2. Check model
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    checks["openai_model"] = model

    # 3. Check openai package
    try:
        import openai
        checks["openai_package_installed"] = True
        checks["openai_package_version"] = openai.__version__
    except ImportError:
        checks["api_call_error"] = "openai package not installed"
        return JSONResponse(content=checks)

    # 4. Test API call
    try:
        from openai import AsyncOpenAI
        client = AsyncOpenAI(api_key=api_key)

        start = time.monotonic()
        response = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant. Reply in one short sentence."},
                {"role": "user", "content": f"Say 'AI analysis is working!' in {language} language."},
            ],
            max_tokens=50,
            temperature=0.5,
        )
        elapsed = (time.monotonic() - start) * 1000

        checks["api_call_success"] = True
        checks["api_call_latency_ms"] = round(elapsed, 1)
        checks["test_response"] = response.choices[0].message.content
        checks["tokens_used"] = {
            "prompt": response.usage.prompt_tokens if response.usage else None,
            "completion": response.usage.completion_tokens if response.usage else None,
            "total": response.usage.total_tokens if response.usage else None,
        }

    except Exception as e:
        checks["api_call_error"] = f"{type(e).__name__}: {str(e)}"

    return JSONResponse(content=checks)


# For running directly with uvicorn
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
