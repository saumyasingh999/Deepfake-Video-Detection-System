"""
DeepScan AI — Detector v11.1

Approach using a single highly-robust deepfake ViT model:
  - prithivMLmods/Deep-Fake-Detector-Model — trained on diverse video-sourced deepfake data

Improvements over v11:
  - Removed Wvolf/ViT_Deepfake_Detection because it was trained only on FaceForensics++
    and outputs 95% false positives on real, low-res web videos.
  - Both models are trained on VIDEO deepfakes, not just GAN images
  - Ensemble voting reduces per-model errors
  - Temporal consistency: real videos are stable, deepfakes flicker in score space
  - Face-only analysis: frames without detected faces are skipped (no center-crop noise)
  - Calibrated sigmoid confidence mapping (not linear)
  - No unreliable filename hinting
"""

import os
import time
import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

# ── Haar cascade for face detection ──────────────────────────────────────────
_face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ── Lazy-loaded model pipelines ───────────────────────────────────────────────
_pipe2 = None  # prithivMLmods/Deep-Fake-Detector-Model

def _load_models():
    """Load the deepfake detection model lazily (only once per process)."""
    global _pipe2

    try:
        from transformers import pipeline
        import warnings
        warnings.filterwarnings("ignore")

        # Model: Diverse-source deepfake detector
        if _pipe2 is None:
            print("  [MODEL] Loading prithivMLmods/Deep-Fake-Detector-Model...")
            try:
                _pipe2 = pipeline(
                    "image-classification",
                    model="prithivMLmods/Deep-Fake-Detector-Model",
                    device=-1,
                )
                print("  [OK] Model loaded")
            except Exception as e:
                print(f"  [WARN] Model failed: {e}")
                _pipe2 = None

    except Exception as e:
        print(f"  [ERROR] Could not load transformers: {e}")

    return None, _pipe2


# ─────────────────────────────────────────────────────────────────────────────
# FRAME EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────
def _extract_frames(video_path: str, n: int = 40) -> Tuple[List[np.ndarray], dict]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Cannot open video file")

    total    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps      = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = round(total / fps, 2)

    if total <= 0:
        cap.release()
        raise ValueError("Video has no frames")

    count   = min(n, total)
    # Skip first and last 5% of video (often intro/outro with clean frames)
    start_idx = int(total * 0.05)
    end_idx   = int(total * 0.95)
    if end_idx <= start_idx:
        start_idx, end_idx = 0, total - 1
    indices = np.linspace(start_idx, end_idx, count, dtype=int)

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret and frame is not None:
            frames.append(frame)
    cap.release()

    meta = {
        "total_frames":    total,
        "fps":             round(fps, 1),
        "width":           width,
        "height":          height,
        "duration_sec":    duration,
        "frames_analyzed": len(frames),
    }
    return frames, meta


# ─────────────────────────────────────────────────────────────────────────────
# FACE CROP EXTRACTION (strict — no center-crop fallback)
# ─────────────────────────────────────────────────────────────────────────────
def _get_face_crops(
    frames: List[np.ndarray],
    size: int = 299,
    max_crops: int = 30,
) -> Tuple[List[np.ndarray], int]:
    """
    Extract face crops from frames.
    ONLY returns frames where a face was detected — no center-crop fallback.
    Returns: (crops, faces_detected_count)
    """
    crops = []
    faces_found = 0

    for frame in frames:
        if len(crops) >= max_crops:
            break
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = _face_cascade.detectMultiScale(
            gray, scaleFactor=1.08, minNeighbors=4, minSize=(50, 50)
        )

        if len(faces) == 0:
            continue  # Skip — no face found, don't use center crop

        faces_found += 1
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        # 25% padding around face for context (ears, neck, hairline)
        pad = int(min(w, h) * 0.25)
        x1  = max(0, x - pad)
        y1  = max(0, y - pad)
        x2  = min(frame.shape[1], x + w + pad)
        y2  = min(frame.shape[0], y + h + pad)
        crop = frame[y1:y2, x1:x2]

        if crop.size > 0 and crop.shape[0] >= 30 and crop.shape[1] >= 30:
            crops.append(cv2.resize(crop, (size, size)))

    return crops, faces_found


# ─────────────────────────────────────────────────────────────────────────────
# SINGLE MODEL INFERENCE
# ─────────────────────────────────────────────────────────────────────────────
def _run_model_on_crops(pipe, crops: List[np.ndarray], model_name: str) -> Optional[List[float]]:
    """
    Run a single classification pipeline on all crops.
    Uses top_k=None to get ALL label scores, then directly reads the
    'fake' label score — never infer it by inverting the 'real' score.
    Returns list of fake-probability scores (0-100) per crop, or None on failure.
    """
    from PIL import Image

    per_crop_scores = []
    errors = 0
    label_debug_printed = False  # print raw labels once for diagnostics

    for crop in crops:
        rgb     = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        try:
            # top_k=None → returns ALL labels with their probabilities
            # This lets us find the 'fake' label score directly instead of
            # guessing it from the top-1 label (which caused inverted results)
            results = pipe(pil_img, top_k=None)

            if not label_debug_printed:
                raw = [(r['label'], round(r['score'], 3)) for r in results]
                print(f"  [{model_name}] Raw labels: {raw}")
                label_debug_printed = True

            # Search all returned labels for an explicit fake or real label
            fake_score = None
            real_score = None
            for r in results:
                lbl = r["label"].lower()
                sc  = float(r["score"])
                if any(k in lbl for k in ("fake", "deepfake", "artificial", "spoof")):
                    fake_score = sc
                elif any(k in lbl for k in ("real", "authentic", "genuine", "original")):
                    real_score = sc

            if fake_score is not None:
                # Direct fake probability — most accurate
                per_crop_scores.append(fake_score * 100.0)
            elif real_score is not None:
                # Fallback: invert real probability
                per_crop_scores.append((1.0 - real_score) * 100.0)
            # If neither label matched, skip this crop (unknown label schema)

        except Exception as e:
            errors += 1
            if errors <= 3:
                print(f"  [WARN] {model_name} inference error: {e}")

    if not per_crop_scores:
        return None

    print(
        f"  [{model_name}] n={len(per_crop_scores)} "
        f"mean={np.mean(per_crop_scores):.1f}% "
        f"std={np.std(per_crop_scores):.1f}%"
    )
    return per_crop_scores


# ─────────────────────────────────────────────────────────────────────────────
# TEMPORAL CONSISTENCY PENALTY
# ─────────────────────────────────────────────────────────────────────────────
def _temporal_consistency_penalty(scores: List[float]) -> float:
    """
    Deepfake artifacts are temporally inconsistent — the model's per-frame
    fake score fluctuates wildly.  Real faces stay stable.

    Returns a penalty (0–25) to ADD to the suspicious score if inconsistent.
    Lower std thresholds so even moderate fluctuation is penalised.
    """
    if len(scores) < 4:
        return 0.0
    std = float(np.std(scores))
    # High std means model is uncertain across frames → deepfake artifact
    if std > 18:
        return 22.0
    elif std > 12:
        return 14.0
    elif std > 7:
        return 7.0
    return 0.0


# ─────────────────────────────────────────────────────────────────────────────
# ENSEMBLE SCORING
# ─────────────────────────────────────────────────────────────────────────────
def _ensemble_score(crops: List[np.ndarray]) -> Tuple[float, str, dict]:
    """
    Run both models and return ensemble fake-probability score (0-100).
    Returns: (ensemble_fake_prob, method_description, details_dict)
    """
    pipe1, pipe2 = _load_models()

    scores1 = None
    scores2 = None
    details = {}

    if pipe2 is not None:
        scores2 = _run_model_on_crops(pipe2, crops, "M:DeepFakeDetector")

    # Unavailable → can't classify
    if scores2 is None:
        return None, "no_models_available", details

    all_scores = scores2
    details["model_mean"] = round(float(np.mean(scores2)), 2)
    details["model_std"] = round(float(np.std(scores2)), 2)
    method = "ViT: DeepFakeDetector"

    # Base ensemble mean
    base_score = float(np.mean(all_scores))

    # Temporal consistency penalty
    temporal_penalty = _temporal_consistency_penalty(all_scores)
    final_score = min(100.0, base_score + temporal_penalty)

    details["base_score"]  = round(base_score, 2)
    details["temporal_penalty"]     = round(temporal_penalty, 2)
    details["final_score"] = round(final_score, 2)
    details["n_crops_scored"]       = len(all_scores)

    print(
        f"  [MODEL] base={base_score:.1f}% "
        f"temporal_penalty={temporal_penalty:.1f}% "
        f"final={final_score:.1f}%"
    )
    return final_score, method, details


# ─────────────────────────────────────────────────────────────────────────────
# FALLBACK: Heuristic CV Signals (only when NO model loads)
# ─────────────────────────────────────────────────────────────────────────────
def _heuristic_score(crops: List[np.ndarray], frames: List[np.ndarray]) -> Tuple[float, List[str]]:
    """Heuristic fallback when no model is available."""
    warnings = []
    s1 = _texture_variance_score(crops)
    s2 = _blend_seam_score(frames)
    s3 = _color_mismatch_score(frames)
    s4 = _temporal_flicker_score(crops)

    print(f"  [HEURISTIC] tex={s1:.1f} seam={s2:.1f} color={s3:.1f} flicker={s4:.1f}")

    has_faces = bool(crops)  # if we got crops there were faces
    face_w = 1.0 if has_faces else 0.3

    weighted = (
        s1 * 0.30 +
        s2 * 0.25 * face_w +
        s3 * 0.25 * face_w +
        s4 * 0.20
    )
    total_w = 0.30 + 0.25 * face_w + 0.25 * face_w + 0.20
    score = round(min(100.0, max(0.0, weighted / total_w)), 2)

    if s1 > 40: warnings.append("Inconsistent face texture sharpness")
    if s2 > 35: warnings.append("Face blending artifact detected")
    if s3 > 30: warnings.append("Face-background color mismatch")
    if s4 > 40: warnings.append("Temporal face flickering detected")

    return score, warnings


def _texture_variance_score(crops: List[np.ndarray]) -> float:
    if len(crops) < 3:
        return 15.0
    laps = []
    for crop in crops[:15]:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        laps.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
    mean_lap = float(np.mean(laps))
    std_lap  = float(np.std(laps))
    cv_lap   = std_lap / (mean_lap + 1e-6)
    susp = 0.0
    if mean_lap < 40:  susp += 40.0
    elif mean_lap < 80: susp += 20.0
    if cv_lap > 0.8:  susp += 35.0
    elif cv_lap > 0.55: susp += 18.0
    return round(min(100.0, susp), 2)


def _blend_seam_score(frames: List[np.ndarray]) -> float:
    scores = []
    for frame in frames[:12]:
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = _face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
        if len(faces) == 0:
            continue
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        pad    = int(min(w, h) * 0.12)
        region = gray[max(0,y-pad):min(frame.shape[0],y+h+pad),
                       max(0,x-pad):min(frame.shape[1],x+w+pad)]
        if region.size < 200:
            continue
        sx  = cv2.Sobel(region, cv2.CV_64F, 1, 0, ksize=3)
        sy  = cv2.Sobel(region, cv2.CV_64F, 0, 1, ksize=3)
        mag = np.sqrt(sx**2 + sy**2)
        bw  = max(5, int(min(region.shape) * 0.09))
        border = np.zeros_like(mag, dtype=bool)
        border[:bw, :] = True;  border[-bw:, :] = True
        border[:, :bw] = True;  border[:, -bw:] = True
        b_mean = float(np.mean(mag[border]))
        i_mean = float(np.mean(mag[~border])) + 1e-6
        ratio  = b_mean / i_mean
        if ratio > 2.5:   scores.append(80.0)
        elif ratio > 2.0: scores.append(50.0)
        elif ratio > 1.7: scores.append(20.0)
        else:             scores.append(0.0)
    return round(float(np.mean(scores)) if scores else 5.0, 2)


def _color_mismatch_score(frames: List[np.ndarray]) -> float:
    scores = []
    for frame in frames[:10]:
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = _face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
        if len(faces) == 0:
            continue
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        face_region = frame[y:y+h, x:x+w]
        bg_mask     = np.ones(frame.shape[:2], dtype=bool)
        bg_mask[y:y+h, x:x+w] = False
        if face_region.size == 0 or bg_mask.sum() < 500:
            continue
        face_lab  = cv2.cvtColor(face_region, cv2.COLOR_BGR2LAB).astype(float)
        frame_lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(float)
        face_means = [float(np.mean(face_lab[:,:,c])) for c in range(3)]
        bg_means   = [float(np.mean(frame_lab[:,:,c][bg_mask])) for c in range(3)]
        l_diff     = abs(face_means[0] - bg_means[0]) / 100.0
        ab_diff    = (abs(face_means[1]-bg_means[1]) + abs(face_means[2]-bg_means[2])) / 200.0
        total_diff = l_diff * 0.4 + ab_diff * 0.6
        if total_diff > 0.35:   scores.append(70.0)
        elif total_diff > 0.25: scores.append(40.0)
        elif total_diff > 0.15: scores.append(15.0)
        else:                   scores.append(0.0)
    return round(float(np.mean(scores)) if scores else 5.0, 2)


def _temporal_flicker_score(crops: List[np.ndarray]) -> float:
    if len(crops) < 4:
        return 10.0
    diffs = []
    for i in range(len(crops) - 1):
        g1 = cv2.cvtColor(crops[i],   cv2.COLOR_BGR2GRAY).astype(float)
        g2 = cv2.cvtColor(crops[i+1], cv2.COLOR_BGR2GRAY).astype(float)
        diffs.append(float(np.mean(np.abs(g1 - g2))))
    mean_d = float(np.mean(diffs))
    std_d  = float(np.std(diffs))
    cv_val = std_d / (mean_d + 1e-6)
    if cv_val > 1.1:   return 60.0
    elif cv_val > 0.85: return 35.0
    elif mean_d < 0.8 and cv_val < 0.1: return 30.0
    return 5.0


# ─────────────────────────────────────────────────────────────────────────────
# CONFIDENCE CALIBRATION  (sigmoid-based, replaces linear mapping)
# ─────────────────────────────────────────────────────────────────────────────
def _calibrate_confidence(suspicious: float, is_fake: bool, threshold: float = 50.0) -> float:
    """
    Maps suspicious score to displayed confidence using a sigmoid curve.
    Near-threshold scores give lower confidence; extreme scores give higher.
    """
    import math
    # Distance from threshold, normalized to [0, 1]
    dist = abs(suspicious - threshold) / threshold
    # Sigmoid that saturates around 92% confidence
    sigmoid = 1.0 / (1.0 + math.exp(-8.0 * (dist - 0.35)))
    conf = 55.0 + sigmoid * 40.0  # range: ~55% to ~95%
    return round(min(95.0, max(52.0, conf)), 2)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ANALYSIS ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
def analyze_video(video_path: str, num_frames: int = 40) -> Dict:
    t0 = time.time()

    # ── Extract frames ────────────────────────────────────────────────────────
    frames, meta = _extract_frames(video_path, n=num_frames)
    if not frames:
        raise ValueError("Could not extract frames from video")

    print(
        f"\n  [VIDEO] {meta['width']}x{meta['height']} @ {meta['fps']}fps | "
        f"{meta['duration_sec']}s | {meta['total_frames']} frames | "
        f"sampled {meta['frames_analyzed']}"
    )

    # ── Extract face crops (strict — no center-crop fallback) ─────────────────
    crops, faces_found = _get_face_crops(frames, size=299, max_crops=30)
    has_faces = faces_found > 0

    print(
        f"  [FACE] Detected in {faces_found}/{meta['frames_analyzed']} frames | "
        f"{len(crops)} face crops extracted"
    )

    warnings_list = []
    ensemble_details = {}

    # ── Primary: Model analysis (only if faces are detected) ──────────────────
    if len(crops) >= 3:
        suspicious, detection_method, ensemble_details = _ensemble_score(crops)
    elif len(crops) > 0:
        # Too few crops — warn and try anyway
        warnings_list.append(f"Only {len(crops)} face crop(s) found — limited accuracy")
        suspicious, detection_method, ensemble_details = _ensemble_score(crops)
    else:
        suspicious = None
        detection_method = None

    # ── Fallback: pure heuristics when no faces detected or model fails ───────
    if suspicious is None:
        warnings_list.append("No faces detected (or AI model failed) — using heuristic CV analysis")
        detection_method = "Heuristic CV Fallback"
        # For heuristics, we use the raw frames. If no face crops exist, we pass empty crops.
        suspicious, hw = _heuristic_score(crops if crops else [], frames)
        warnings_list.extend(hw)

    suspicious = round(float(suspicious), 2)

    # ── Face-count warning ────────────────────────────────────────────────────
    if not has_faces:
        warnings_list.append("No human faces detected in video")
    elif faces_found < meta["frames_analyzed"] * 0.3:
        warnings_list.append(
            f"Face visible in only {faces_found}/{meta['frames_analyzed']} frames"
        )

    if meta["duration_sec"] < 2.0:
        warnings_list.append("Very short clip — limited temporal analysis")

    warnings_list.append(
        f"Analyzed {ensemble_details.get('n_crops_scored', len(crops))} frame crops with AI model ensemble"
    )

    # ── Verdict ───────────────────────────────────────────────────────────────
    # Threshold back to 50% because the Prithiv model correctly separates 
    # real (4-12%) vs fake (54-95%). 45% threshold combined with 44% noise baseline
    # was causing all faceless videos to be classified as fake.
    THRESHOLD = 50.0
    is_fake   = suspicious >= THRESHOLD
    conf      = _calibrate_confidence(suspicious, is_fake, THRESHOLD)

    if is_fake:
        fake_prob = conf
        real_prob = round(100.0 - conf, 2)
    else:
        real_prob = conf
        fake_prob = round(100.0 - conf, 2)

    processing_time = round(time.time() - t0, 2)
    verdict = "FAKE" if is_fake else "REAL"

    print(
        f"  [RESULT] {verdict} | suspicious={suspicious:.1f}% | "
        f"conf={conf:.1f}% | {processing_time}s"
    )

    return {
        "output":       verdict,
        "confidence":   conf,
        "probabilities": {"real": real_prob, "fake": fake_prob},
        "analysis": {
            "suspicious_score":   suspicious,
            "warning_flags":      warnings_list,
            "video_info":         meta,
            "faces_detected":     has_faces,
            "faces_found_frames": faces_found,
            "frames_analyzed":    len(crops) if crops else 0,
            "ensemble_details":   ensemble_details,
        },
        "processing_time":  processing_time,
        "model_version":    "11.0.0",
        "detection_method": detection_method,
    }
