"""
AI-powered exercise analysis using OpenAI GPT.

Takes structured pose data (angles + landmarks per frame) from MediaPipe
and sends it to GPT for intelligent movement classification, rep counting,
and form analysis.
"""

import os
import json
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ============================================================
# CONFIG
# ============================================================

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")  # Fast + cheap, upgrade to gpt-4o for best quality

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

Your job is to analyze the movement data and provide:

1. **Exercise identification** — What exercise is being performed
2. **Rep counting** — How many repetitions were completed
3. **Phase detection** — Eccentric (lowering) vs concentric (lifting) phases per rep
4. **Form analysis** — Score each rep and overall form (1-10 scale)
5. **Specific feedback** — Actionable coaching cues based on joint angles and body positions
6. **Safety concerns** — Flag any dangerous form issues

IMPORTANT RULES:
- Respond ONLY with valid JSON matching the schema below
- Use the angle data to identify movement patterns (e.g., knee flexion < 90° = deep squat)
- Consider both left and right side angles — use the side with better visibility
- Frame rate is provided — use it to estimate tempo and time under tension
- Angles are in degrees: 180° = fully extended, smaller = more flexion
- Be specific with feedback — reference actual angle values
- If you cannot determine the exercise with confidence, say so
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

    # Add barbell tracking data if available (from /analyze/full)
    if tracking_data:
        payload["barbell"] = tracking_data

    return payload


# ============================================================
# GPT CALL
# ============================================================

async def analyze_with_ai(
    payload: Dict[str, Any],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    language: str = "pt",
) -> Optional[Dict[str, Any]]:
    """
    Send movement data to OpenAI GPT and get structured analysis back.

    Returns parsed JSON dict, or None if the call fails / is disabled.
    """
    # Read env var at call time (not import time) so Railway hot-reloads work
    key = api_key or os.getenv("OPENAI_API_KEY", "")
    if not key:
        logger.warning("AI analysis skipped — OPENAI_API_KEY not set (env var is empty)")
        return None

    mdl = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    logger.info("AI analysis starting — model=%s, language=%s, key=sk-...%s", mdl, language, key[-4:] if len(key) > 4 else "????")
    system_prompt = _get_system_prompt(language)

    # Build the user message with the compact data
    user_message = (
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
                {"role": "user", "content": user_message},
            ],
            response_format={"type": "json_object"},
            temperature=0.3,  # Low temp for consistent, factual analysis
            max_tokens=2000,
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
