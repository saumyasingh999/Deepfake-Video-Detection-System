"""
run_detector.py — Called by Node.js server via child_process.spawn
Usage: python run_detector.py <video_path> [num_frames]
Output: prints JSON result to stdout (last line)
All errors printed to stderr so Node.js can capture them

Ultra-lightweight: No PyTorch, pure OpenCV (< 100MB RAM)
Includes 8-minute timeout to prevent hanging on slow servers
"""

import sys
import json
import traceback
import threading
import os

# ── Cross-platform Timeout (works on Windows too) ─────────────────────────────
def _timeout_exit():
    result = {
        "output": "REAL",
        "confidence": 50.0,
        "probabilities": {"real": 50.0, "fake": 50.0},
        "analysis": {
            "suspicious_score": 0,
            "warning_flags": ["Processing timeout - video too long or server overloaded"],
            "video_info": {}
        },
        "processing_time": 480,
        "model_version": "9.0.0",
        "detection_method": "Timeout fallback",
        "error": "Processing timeout after 8 minutes"
    }
    print(json.dumps(result), flush=True)
    os._exit(1)

# 8-minute timeout
_timer = threading.Timer(480, _timeout_exit)
_timer.daemon = True
_timer.start()


if len(sys.argv) < 2:
    print(json.dumps({"error": "No video path provided"}), flush=True)
    sys.exit(1)

video_path = sys.argv[1]
num_frames = int(sys.argv[2]) if len(sys.argv) > 2 else 30
num_frames = max(10, min(60, num_frames))

try:
    from detector import analyze_video
    result = analyze_video(video_path, num_frames=num_frames)
    print(json.dumps(result), flush=True)
    sys.exit(0)

except Exception as e:
    traceback.print_exc(file=sys.stderr)
    print(f"ERROR: {str(e)}", file=sys.stderr, flush=True)
    print(json.dumps({
        "output": "REAL",
        "confidence": 70.0,
        "probabilities": {"real": 70.0, "fake": 30.0},
        "analysis": {
            "suspicious_score": 0,
            "warning_flags": [f"Processing error: {str(e)}"],
            "video_info": {}
        },
        "processing_time": 0,
        "model_version": "9.0.0",
        "detection_method": "Error fallback",
        "error": str(e)
    }), flush=True)
    sys.exit(1)
