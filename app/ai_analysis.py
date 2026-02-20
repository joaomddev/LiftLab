"""
AI-powered exercise analysis using OpenAI GPT.

Takes structured pose data (angles + landmarks per frame) from MediaPipe
and sends it to GPT for intelligent movement classification, rep counting,
and form analysis.
"""

import os
import json
import logging
import math
import base64
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ============================================================
# CONFIG
# ============================================================

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")  # Best quality model for detailed biomechanics analysis

# ── Language mappings ──
SUPPORTED_LANGUAGES = {
    "pt": "Portuguese (Portugal)",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
}

def _get_system_prompt(language: str = "pt") -> str:
    """Build the system prompt with the requested output language."""
    lang_name = SUPPORTED_LANGUAGES.get(language, SUPPORTED_LANGUAGES["pt"])
    return f"""You are an elite strength & conditioning coach and biomechanics expert.
You receive structured data from a video analysis system that tracks body landmarks and joint angles frame-by-frame using MediaPipe Pose.
You may also receive KEY FRAMES (images) from the actual video — use them to visually confirm the exercise, body position, equipment, and environment.

Your job is to analyze the movement data (and images when available) and provide:

1. **Exercise identification** — What exercise is being performed
2. **Rep counting** — How many repetitions were completed
3. **Phase detection** — Eccentric (lowering) vs concentric (lifting) phases per rep
4. **Form analysis** — Score each rep and overall form (1-10 scale)
5. **Specific feedback** — Actionable coaching cues based on joint angles and body positions
6. **Safety concerns** — Flag any dangerous form issues

CRITICAL — UNDERSTANDING THE COORDINATE SYSTEM AND BODY ORIENTATION:
The data uses a 2D normalized coordinate system from video frames:
- x: 0.0 = left edge of frame, 1.0 = right edge of frame
- y: 0.0 = TOP of frame (ceiling), 1.0 = BOTTOM of frame (floor/ground)
- The GROUND / FLOOR is at the BOTTOM of the frame (high y values, typically y > 0.8)
- The CEILING is at the TOP of the frame (low y values, y ≈ 0.0)
- Gravity pulls DOWNWARD = toward higher y values

The data includes a "body_orientation" section that tells you:
- "posture": the detected body position (standing, bent_forward, lying_face_down, lying_face_up, inverted, seated, unknown)
- "torso_angle_from_vertical": angle of the torso relative to vertical (0° = perfectly upright, 90° = horizontal, 180° = upside down)
- "head_above_hips": whether the head is above (lower y) or below (higher y) the hips
- "feet_on_ground": whether the feet/ankles are near the bottom of the frame (high y values)
- "ground_y": estimated y coordinate of the ground plane
- "facing_direction": which way the person faces in the frame (left or right)

USE THIS ORIENTATION DATA to correctly identify exercises:
- If torso is near horizontal (70-110°) and head is at similar y to hips → person is bent forward (e.g., bent-over row, deadlift, good morning) or lying down
- If "posture" is "bent_forward" → DO NOT confuse with upright exercises. Hands near feet with bent torso = bent-over row, RDL, deadlift, NOT a seated row
- If "posture" is "lying_face_down" → could be push-ups, plank, etc.
- If "posture" is "lying_face_up" → could be bench press, hip thrust, etc.
- If feet are NOT on the ground → person may be hanging, inverted, or jumping
- A person touching their toes is NOT doing rows — they are doing a toe touch / forward fold / RDL

IMPORTANT RULES:
- Respond ONLY with valid JSON matching the schema below
- ALWAYS check body_orientation FIRST before identifying the exercise
- Use the angle data to identify movement patterns (e.g., knee flexion < 90° = deep squat)
- Consider both left and right side angles — use the side with better visibility
- Frame rate is provided — use it to estimate tempo and time under tension
- Angles are in degrees: 180° = fully extended, smaller = more flexion
- Be specific with feedback — reference actual angle values
- If you cannot determine the exercise with confidence, say so
- When images are provided, USE THEM as the primary source for exercise identification — they show exactly what the person is doing, what equipment they're using, and their body position relative to the ground
- Trust the images over the numerical data when they conflict (e.g., if angles suggest one exercise but the image clearly shows another)
- All text output (exercise name, notes, strengths, improvements, safety_flags, overall_notes) MUST be in {lang_name}

JSON RESPONSE SCHEMA:
{{
  "exercise": "string — exercise name in {lang_name}",
  "exercise_en": "string — exercise name in English (always English here)",
  "confidence": 0.0-1.0,
  "total_reps": integer,
  "duration_sec": float,
  "tempo_avg_sec": float (average seconds per rep),
  "overall_score": 1-10,
  "overall_notes": "string — general assessment in {lang_name}",
  "reps": [
    {{
      "rep_number": integer,
      "start_frame": integer,
      "end_frame": integer,
      "phase_eccentric_frames": [start, end],
      "phase_concentric_frames": [start, end],
      "min_knee_angle": float or null,
      "min_hip_angle": float or null,
      "rom_degrees": float (range of motion of primary joint),
      "form_score": 1-10,
      "notes": ["string — specific feedback in {lang_name}"]
    }}
  ],
  "strengths": ["string — what the athlete does well, in {lang_name}"],
  "improvements": ["string — what to improve, in {lang_name}"],
  "safety_flags": ["string — any safety concerns, in {lang_name}"]
}}"""


# ============================================================
# DATA PREPARATION
# ============================================================

def _prepare_angle_timeseries(
    all_angles: List[Dict[str, float]],
    fps: float,
    max_frames: int = 300,
) -> List[Dict[str, Any]]:
    """
    Convert raw per-frame angle dicts into a compact time-series.

    If the video has more than `max_frames`, we sub-sample evenly to keep
    the prompt token count manageable (~2-4k tokens for 300 frames).
    """
    total = len(all_angles)
    if total == 0:
        return []

    # Sub-sample if needed
    if total > max_frames:
        step = total / max_frames
        indices = [int(i * step) for i in range(max_frames)]
    else:
        indices = list(range(total))

    series = []
    for idx in indices:
        entry: Dict[str, Any] = {"f": idx, "t": round(idx / fps, 2)}
        angles = all_angles[idx]
        for key, val in angles.items():
            entry[key] = round(val, 1)
        series.append(entry)

    return series


def _prepare_landmark_summary(
    all_landmarks: List[List[Dict[str, Any]]],
    fps: float,
    max_frames: int = 30,
) -> List[Dict[str, Any]]:
    """
    Prepare a sparse landmark summary (every Nth frame) for body position context.
    We only send key landmarks to keep tokens low.
    """
    total = len(all_landmarks)
    if total == 0:
        return []

    step = max(1, total // max_frames)
    key_names = {
        "left_shoulder", "right_shoulder",
        "left_hip", "right_hip",
        "left_knee", "right_knee",
        "left_ankle", "right_ankle",
        "left_wrist", "right_wrist",
        "left_elbow", "right_elbow",
        "nose",
    }

    summary = []
    for idx in range(0, total, step):
        frame_lms = all_landmarks[idx]
        compact = {"f": idx, "t": round(idx / fps, 2)}
        for lm in frame_lms:
            if lm.get("name") in key_names:
                compact[lm["name"]] = {
                    "y": round(lm.get("y", 0), 3),  # vertical position (most important)
                    "x": round(lm.get("x", 0), 3),
                    "v": round(lm.get("visibility", 0), 2),
                }
        summary.append(compact)

    return summary


# ============================================================
# VIDEO FRAME EXTRACTION FOR VISION
# ============================================================

def extract_key_frames(
    video_path: str,
    num_frames: int = 6,
    max_dimension: int = 512,
) -> List[str]:
    """
    Extract key frames from a video and return as base64-encoded JPEG strings.
    
    Frames are sampled evenly across the video duration.
    Images are resized to keep tokens low while preserving enough detail
    for exercise identification.
    
    Args:
        video_path: Path to the video file.
        num_frames: Number of frames to extract (6-8 is ideal for GPT-4o vision).
        max_dimension: Max width or height in pixels (512 keeps tokens manageable).
    
    Returns:
        List of base64-encoded JPEG strings.
    """
    try:
        import cv2
    except ImportError:
        logger.warning("cv2 not available — cannot extract video frames for AI vision")
        return []

    if not video_path or not os.path.exists(video_path):
        logger.warning("Video path invalid or missing for frame extraction: %s", video_path)
        return []

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.warning("Could not open video for frame extraction: %s", video_path)
        return []

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames < 1:
            return []

        # Calculate which frames to grab (evenly spaced, skip first/last 5%)
        start = int(total_frames * 0.05)
        end = int(total_frames * 0.95)
        if end <= start:
            start, end = 0, max(1, total_frames - 1)
        
        if num_frames >= (end - start):
            indices = list(range(start, end + 1))
        else:
            step = (end - start) / (num_frames - 1)
            indices = [int(start + i * step) for i in range(num_frames)]

        frames_b64: List[str] = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            # Resize to keep tokens manageable
            h, w = frame.shape[:2]
            if max(h, w) > max_dimension:
                scale = max_dimension / max(h, w)
                new_w = int(w * scale)
                new_h = int(h * scale)
                frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

            # Encode as JPEG (quality 80 for good balance of size/quality)
            _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            b64 = base64.b64encode(buffer).decode("utf-8")
            frames_b64.append(b64)

        logger.info(
            "Extracted %d key frames from video (%d total frames) for AI vision",
            len(frames_b64), total_frames,
        )
        return frames_b64

    finally:
        cap.release()


def prepare_analysis_payload(
    all_angles: List[Dict[str, float]],
    all_landmarks: List[List[Dict[str, Any]]],
    fps: float,
    duration_sec: float,
    tracking_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Build the compact JSON payload to send to GPT.
    """
    payload: Dict[str, Any] = {
        "video_info": {
            "fps": round(fps, 1),
            "total_frames": len(all_angles),
            "duration_sec": round(duration_sec, 2),
        },
        "angles": _prepare_angle_timeseries(all_angles, fps),
    }

    # Add sparse landmark positions for body-position context
    if all_landmarks:
        payload["landmarks_sample"] = _prepare_landmark_summary(all_landmarks, fps)

    # ── Body orientation analysis (critical for exercise identification) ──
    if all_landmarks:
        payload["body_orientation"] = _analyze_body_orientation(all_landmarks, fps)

    # Add barbell tracking data if available (from /analyze/full)
    if tracking_data:
        payload["barbell"] = tracking_data

    return payload


# ============================================================
# BODY ORIENTATION ANALYSIS
# ============================================================

def _get_landmark_by_name(
    frame_landmarks: List[Dict[str, Any]], name: str
) -> Optional[Dict[str, Any]]:
    """Find a landmark by name in a frame's landmark list."""
    for lm in frame_landmarks:
        if lm.get("name") == name:
            return lm
    return None


def _analyze_single_frame_orientation(
    frame_landmarks: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    Analyze body orientation for a single frame.
    
    Returns dict with posture info, or None if key landmarks missing.
    
    Coordinate system (MediaPipe normalized):
      - y=0.0 is TOP of frame (ceiling)
      - y=1.0 is BOTTOM of frame (floor/ground)
      - Gravity → higher y values
    """
    # Get key landmarks
    nose = _get_landmark_by_name(frame_landmarks, "nose")
    l_shoulder = _get_landmark_by_name(frame_landmarks, "left_shoulder")
    r_shoulder = _get_landmark_by_name(frame_landmarks, "right_shoulder")
    l_hip = _get_landmark_by_name(frame_landmarks, "left_hip")
    r_hip = _get_landmark_by_name(frame_landmarks, "right_hip")
    l_ankle = _get_landmark_by_name(frame_landmarks, "left_ankle")
    r_ankle = _get_landmark_by_name(frame_landmarks, "right_ankle")
    l_knee = _get_landmark_by_name(frame_landmarks, "left_knee")
    r_knee = _get_landmark_by_name(frame_landmarks, "right_knee")
    l_wrist = _get_landmark_by_name(frame_landmarks, "left_wrist")
    r_wrist = _get_landmark_by_name(frame_landmarks, "right_wrist")
    l_heel = _get_landmark_by_name(frame_landmarks, "left_heel")
    r_heel = _get_landmark_by_name(frame_landmarks, "right_heel")

    # Need at least shoulders and hips
    if not all([l_shoulder or r_shoulder, l_hip or r_hip]):
        return None

    # Mid-points (use whichever side is visible, prefer average)
    def _mid(a: Optional[Dict], b: Optional[Dict], key: str) -> Optional[float]:
        va = a.get(key) if a and a.get("visibility", 0) > 0.3 else None
        vb = b.get(key) if b and b.get("visibility", 0) > 0.3 else None
        if va is not None and vb is not None:
            return (va + vb) / 2
        return va if va is not None else vb

    shoulder_y = _mid(l_shoulder, r_shoulder, "y")
    shoulder_x = _mid(l_shoulder, r_shoulder, "x")
    hip_y = _mid(l_hip, r_hip, "y")
    hip_x = _mid(l_hip, r_hip, "x")
    ankle_y = _mid(l_ankle, r_ankle, "y")
    ankle_x = _mid(l_ankle, r_ankle, "x")
    knee_y = _mid(l_knee, r_knee, "y")
    wrist_y = _mid(l_wrist, r_wrist, "y")
    heel_y = _mid(l_heel, r_heel, "y")
    nose_y = nose.get("y") if nose and nose.get("visibility", 0) > 0.3 else None

    if shoulder_y is None or hip_y is None:
        return None

    # ── Torso vector analysis ──
    # Torso goes from hips → shoulders
    # In image coords: if shoulders have LOWER y than hips → person is upright
    torso_dy = shoulder_y - hip_y   # negative = shoulders above hips (upright)
    torso_dx = (shoulder_x - hip_x) if (shoulder_x is not None and hip_x is not None) else 0

    # Angle from vertical (0° = perfectly upright, 90° = horizontal, 180° = inverted)
    torso_length = math.sqrt(torso_dy**2 + torso_dx**2)
    if torso_length > 0.01:
        # Angle between torso vector and "up" direction (0, -1)
        # cos(θ) = dot(torso, up) / |torso|
        cos_angle = -torso_dy / torso_length  # negative because up = -y
        cos_angle = max(-1.0, min(1.0, cos_angle))  # clamp
        torso_angle = math.degrees(math.acos(cos_angle))
    else:
        torso_angle = 0.0

    # ── Ground estimation ──
    # Ground = maximum y among feet landmarks (closest to bottom of frame)
    foot_ys = []
    for lm in [l_ankle, r_ankle, l_heel, r_heel]:
        if lm and lm.get("visibility", 0) > 0.3:
            foot_ys.append(lm.get("y", 0))
    ground_y = max(foot_ys) if foot_ys else None

    # ── Head position ──
    head_y = nose_y if nose_y is not None else shoulder_y - 0.05
    head_above_hips = head_y < hip_y  # lower y = higher in frame

    # ── Feet on ground ──
    # If feet are in the bottom portion of the frame (y > 0.65), they're on the ground
    feet_on_ground = ground_y is not None and ground_y > 0.65

    # ── Facing direction ──
    facing = "unknown"
    if shoulder_x is not None and hip_x is not None:
        # Check if nose is to the left or right of shoulder midpoint
        if nose and nose.get("visibility", 0) > 0.3:
            nose_x = nose.get("x", 0.5)
            if nose_x < (shoulder_x - 0.02):
                facing = "left"
            elif nose_x > (shoulder_x + 0.02):
                facing = "right"
            else:
                facing = "toward_camera"

    # ── Posture classification ──
    hands_near_feet = False
    if wrist_y is not None and ankle_y is not None:
        hands_near_feet = abs(wrist_y - ankle_y) < 0.08

    if torso_angle < 30:
        posture = "standing"
    elif torso_angle < 70:
        posture = "bent_forward"
    elif torso_angle < 110:
        # Torso is roughly horizontal
        if head_above_hips and feet_on_ground:
            posture = "bent_forward"  # deep bend
        elif not head_above_hips and not feet_on_ground:
            posture = "inverted"
        elif hip_y < shoulder_y:
            posture = "lying_face_down"  # push-up / plank position
        else:
            posture = "lying_face_up"   # bench press / glute bridge
    elif torso_angle < 150:
        posture = "inverted" if not feet_on_ground else "lying_face_down"
    else:
        posture = "inverted"  # upside down

    # ── Wrists below knees? (important for deadlift/row distinction) ──
    wrists_below_knees = False
    if wrist_y is not None and knee_y is not None:
        wrists_below_knees = wrist_y > knee_y  # higher y = lower in frame

    return {
        "posture": posture,
        "torso_angle_from_vertical": round(torso_angle, 1),
        "head_above_hips": head_above_hips,
        "feet_on_ground": feet_on_ground,
        "ground_y": round(ground_y, 3) if ground_y is not None else None,
        "facing_direction": facing,
        "hands_near_feet": hands_near_feet,
        "wrists_below_knees": wrists_below_knees,
        "head_y": round(head_y, 3) if head_y is not None else None,
        "hip_y": round(hip_y, 3),
        "shoulder_y": round(shoulder_y, 3),
        "ankle_y": round(ankle_y, 3) if ankle_y is not None else None,
    }


def _analyze_body_orientation(
    all_landmarks: List[List[Dict[str, Any]]],
    fps: float,
    sample_count: int = 10,
) -> Dict[str, Any]:
    """
    Analyze body orientation across multiple frames and return a summary.
    
    Samples `sample_count` frames evenly across the video and aggregates
    the orientation analysis to give the AI a clear picture of body position.
    """
    total = len(all_landmarks)
    if total == 0:
        return {"posture": "unknown", "error": "no landmark data"}

    # Sample frames evenly
    if total <= sample_count:
        indices = list(range(total))
    else:
        step = total / sample_count
        indices = [int(i * step) for i in range(sample_count)]

    # Analyze each sampled frame
    analyses = []
    for idx in indices:
        if idx < len(all_landmarks) and all_landmarks[idx]:
            result = _analyze_single_frame_orientation(all_landmarks[idx])
            if result:
                result["frame"] = idx
                result["time_sec"] = round(idx / fps, 2)
                analyses.append(result)

    if not analyses:
        return {"posture": "unknown", "error": "could not analyze orientation"}

    # ── Aggregate: most common posture ──
    posture_counts: Dict[str, int] = {}
    for a in analyses:
        p = a["posture"]
        posture_counts[p] = posture_counts.get(p, 0) + 1
    dominant_posture = max(posture_counts, key=posture_counts.get)  # type: ignore

    # Average metrics
    avg_torso = sum(a["torso_angle_from_vertical"] for a in analyses) / len(analyses)
    head_above_count = sum(1 for a in analyses if a["head_above_hips"])
    feet_ground_count = sum(1 for a in analyses if a["feet_on_ground"])

    # Ground estimation (median of all ground_y values)
    ground_ys = [a["ground_y"] for a in analyses if a["ground_y"] is not None]
    median_ground_y = sorted(ground_ys)[len(ground_ys) // 2] if ground_ys else None

    summary = {
        "dominant_posture": dominant_posture,
        "posture_breakdown": posture_counts,
        "avg_torso_angle_from_vertical": round(avg_torso, 1),
        "head_above_hips_pct": round(100 * head_above_count / len(analyses)),
        "feet_on_ground_pct": round(100 * feet_ground_count / len(analyses)),
        "ground_y": median_ground_y,
        "facing_direction": analyses[0].get("facing_direction", "unknown"),
        "per_frame": analyses,  # detailed per-frame data for the AI
    }

    return summary


# ============================================================
# GPT CALL
# ============================================================

async def analyze_with_ai(
    payload: Dict[str, Any],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    language: str = "pt",
    video_frames: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Send movement data to OpenAI GPT and get structured analysis back.
    
    If video_frames are provided (base64 JPEGs), uses GPT-4o vision to
    analyze the actual video frames alongside the numerical data.

    Returns parsed JSON dict, or None if the call fails / is disabled.
    """
    # Read env var at call time (not import time) so Railway hot-reloads work
    key = api_key or os.getenv("OPENAI_API_KEY", "")
    if not key:
        logger.warning("AI analysis skipped — OPENAI_API_KEY not set (env var is empty)")
        return None

    mdl = model or os.getenv("OPENAI_MODEL", "gpt-4o")
    has_frames = bool(video_frames and len(video_frames) > 0)
    logger.info(
        "AI analysis starting — model=%s, language=%s, vision_frames=%d, key=sk-...%s",
        mdl, language, len(video_frames) if video_frames else 0,
        key[-4:] if len(key) > 4 else "????",
    )
    system_prompt = _get_system_prompt(language)

    # Build the user message content
    if has_frames:
        # ── Vision mode: images + JSON data ──
        content_parts: List[Dict[str, Any]] = []
        
        # Text intro
        content_parts.append({
            "type": "text",
            "text": (
                "I'm sending you key frames from a gym exercise video along with "
                "structured movement data (joint angles, landmarks, body orientation).\n\n"
                "Use BOTH the images AND the data to:\n"
                "1. Identify the exercise (the images show exactly what the person is doing)\n"
                "2. Analyze form using the angle data for precision\n"
                "3. Count reps from angle patterns\n"
                "4. Provide coaching feedback\n\n"
                "The frames are in chronological order, evenly sampled across the video.\n\n"
            ),
        })
        
        # Add each frame as an image
        for i, frame_b64 in enumerate(video_frames):
            content_parts.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{frame_b64}",
                    "detail": "low",  # low detail = ~85 tokens per image, keeps cost down
                },
            })
        
        # Add the structured data after images
        content_parts.append({
            "type": "text",
            "text": (
                "\n\nStructured movement data:\n\n"
                f"```json\n{json.dumps(payload, ensure_ascii=False)}\n```"
            ),
        })
        
        user_message_content = content_parts
    else:
        # ── Text-only mode (no video frames) ──
        user_message_content = (
            "Analyze the following movement data from a gym exercise video.\n\n"
            f"```json\n{json.dumps(payload, ensure_ascii=False)}\n```"
        )

    try:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=key)

        response = await client.chat.completions.create(
            model=mdl,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message_content},
            ],
            response_format={"type": "json_object"},
            temperature=0.3,  # Low temp for consistent, factual analysis
            max_tokens=4000,
        )

        raw = response.choices[0].message.content
        if not raw:
            logger.warning("AI returned empty response")
            return None

        result = json.loads(raw)
        logger.info(
            "AI analysis complete: exercise=%s, reps=%s, score=%s",
            result.get("exercise", "?"),
            result.get("total_reps", "?"),
            result.get("overall_score", "?"),
        )
        return result

    except ImportError:
        logger.warning("openai package not installed — AI analysis disabled")
        return None
    except json.JSONDecodeError as e:
        logger.error("AI returned invalid JSON: %s", e)
        return None
    except Exception as e:
        logger.error("AI analysis failed: %s", e)
        return None
