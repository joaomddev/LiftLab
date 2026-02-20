"""Athlifyr Video Analysis API - Simplified endpoints."""

import os
import uuid
import tempfile
from pathlib import Path
from typing import Optional

import cv2
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

from .models import (
    HealthResponse, PoseAngles, Skeleton3D, Landmark3D, SkeletonBone,
    FullAnalysisResponse, BodyAnalysisResponse
)
from .processing import OUTPUT_DIR, cleanup_old_files
from .detection import find_circle_at_point
from .pose import process_full_analysis_video, process_body_analysis_video
from .tracker import BarbellTracker, TrackerType
from .video_io import validate_video_file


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
MAX_FILE_SIZE = 100 * 1024 * 1024  # 100 MB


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
    seed_x: int = Form(..., ge=0, description="Coordenada X onde clicaste no peso"),
    seed_y: int = Form(..., ge=0, description="Coordenada Y onde clicaste no peso"),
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
    - **seed_x, seed_y**: Coordenadas onde o user tocou no peso/disco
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
    try:
        # Read video content
        content = await video.read()
        
        # Check file size
        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"Ficheiro muito grande. Máximo: {MAX_FILE_SIZE // (1024*1024)} MB"
            )
        
        # Save to temp file
        suffix = Path(video.filename).suffix if video.filename else ".mp4"
        fd, temp_video_path = tempfile.mkstemp(suffix=suffix)
        try:
            os.write(fd, content)
        finally:
            os.close(fd)
        
        # Validate video
        is_valid, message, video_info = validate_video_file(
            temp_video_path,
            max_duration_sec=max_duration_sec or 20.0
        )
        
        if not is_valid or video_info is None:
            raise HTTPException(status_code=400, detail=f"Vídeo inválido: {message}")
        
        # Auto-detect plate center if enabled
        final_seed_x = seed_x
        final_seed_y = seed_y
        detected_radius = None
        
        if auto_detect:
            cap = cv2.VideoCapture(temp_video_path)
            try:
                frame_idx = seed_frame if seed_frame is not None else 0
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                
                if ret and frame is not None:
                    detected = find_circle_at_point(frame, seed_x, seed_y)
                    if detected:
                        final_seed_x = detected.center_x
                        final_seed_y = detected.center_y
                        detected_radius = detected.radius
            finally:
                cap.release()
        
        # Initialize tracker
        tracker = BarbellTracker(
            tracker_type=TrackerType.CSRT,
            roi_size=120,
            confidence_threshold=0.3,
            use_refinement=True,
            smoothing=True,
            smoothing_window=5
        )
        
        # Perform bidirectional tracking
        tracking_result = tracker.track_bidirectional(
            temp_video_path,
            video_info,
            final_seed_x,
            final_seed_y,
            seed_frame or 0
        )
        
        tracking_success = tracking_result.success and len(tracking_result.valid_points) >= 2
        
        # Generate output filename
        output_filename = f"full_{uuid.uuid4().hex[:8]}.mp4"
        output_path = str(OUTPUT_DIR / output_filename)
        
        # Process video with BOTH tracking and pose
        stats = process_full_analysis_video(
            input_path=temp_video_path,
            output_path=output_path,
            tracking_result=tracking_result if tracking_success else None,
            show_angles=show_angles,
            max_duration_sec=max_duration_sec or 20.0
        )
        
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
    try:
        # Read video content
        content = await video.read()
        
        # Check file size
        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"Ficheiro muito grande. Máximo: {MAX_FILE_SIZE // (1024*1024)} MB"
            )
        
        # Save to temp file
        suffix = Path(video.filename).suffix if video.filename else ".mp4"
        fd, temp_video_path = tempfile.mkstemp(suffix=suffix)
        try:
            os.write(fd, content)
        finally:
            os.close(fd)
        
        # Validate video
        is_valid, message, video_info = validate_video_file(
            temp_video_path,
            max_duration_sec=max_duration_sec or 20.0
        )
        
        if not is_valid or video_info is None:
            raise HTTPException(status_code=400, detail=f"Vídeo inválido: {message}")
        
        # Generate output filename
        output_filename = f"body_{uuid.uuid4().hex[:8]}.mp4"
        output_path = str(OUTPUT_DIR / output_filename)
        
        # Process video with full body pose
        stats = process_body_analysis_video(
            input_path=temp_video_path,
            output_path=output_path,
            show_angles=show_angles,
            max_duration_sec=max_duration_sec or 20.0
        )
        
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
