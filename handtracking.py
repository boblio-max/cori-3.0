"""CORI 3.0 hand tracking - webcam -> MediaPipe hand landmarks on screen.

Run:  python handtracking.py [--camera 0] [--hands 2] [--no-mirror] [--print]
Press q or Esc in the window to quit.

Inputs: webcam frames (OpenCV) + hand_landmarker.task (auto-downloaded next to
this script). Output: annotated preview window; with --print, one line per
detected hand with the 21 normalized landmarks (x, y, z).
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_FILE = Path(__file__).with_name("hand_landmarker.task")
MIN_MODEL_BYTES = 1_000_000  # the real model is ~7.8 MB; anything smaller is a broken download

HAND_CONNECTIONS = tuple(
    (c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS
)
FINGERTIPS = {4, 8, 12, 16, 20}


def ensure_model(path: Path = MODEL_FILE) -> Path:
    """Download the hand landmarker model if it is missing or truncated; return its path."""
    if path.exists() and path.stat().st_size >= MIN_MODEL_BYTES:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    print(f"Downloading hand landmarker model -> {path.name} ...", flush=True)
    try:
        urllib.request.urlretrieve(MODEL_URL, tmp)
        if tmp.stat().st_size < MIN_MODEL_BYTES:
            raise OSError(f"downloaded model is only {tmp.stat().st_size} bytes")
        tmp.replace(path)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise SystemExit(
            f"Could not download the hand landmarker model: {exc}\n"
            f"Download it manually and save it as {path}"
        ) from exc
    print(f"Model ready ({path.stat().st_size / 1e6:.1f} MB).", flush=True)
    return path


def build_detector(model_path: Path, num_hands: int, min_confidence: float) -> vision.HandLandmarker:
    """Create a VIDEO-mode HandLandmarker (video mode enables landmark tracking between frames)."""
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=num_hands,
        min_hand_detection_confidence=min_confidence,
        min_hand_presence_confidence=min_confidence,
        min_tracking_confidence=min_confidence,
    )
    return vision.HandLandmarker.create_from_options(options)


def draw_hands(frame: np.ndarray, result: vision.HandLandmarkerResult) -> None:
    """Draw the 21 landmarks and their bones in place on a BGR frame."""
    h, w = frame.shape[:2]
    for hand in result.hand_landmarks:
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand]
        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, pts[start], pts[end], (0, 200, 255), 2, cv2.LINE_AA)
        for idx, pt in enumerate(pts):
            if idx in FINGERTIPS:
                color, radius = (0, 255, 0), 7
            elif idx == 0:
                color, radius = (255, 0, 255), 6
            else:
                color, radius = (0, 0, 255), 4
            cv2.circle(frame, pt, radius, color, cv2.FILLED, cv2.LINE_AA)

def draw_center_points(frame: np.ndarray, result: vision.HandLandmarkerResult) -> None:
    """Draw the center point of the hand on a BGR frame."""
    h, w = frame.shape[:2]
    center_x = w//2
    center_y = h//2
    for hand in result.hand_landmarks:
        # Calculate the center point of the hand landmarks
        center_hand_x = int(sum(lm.x for lm in hand) / len(hand) * w)
        center_hand_y = int(sum(lm.y for lm in hand) / len(hand) * h)
        cv2.circle(frame, (center_x, center_y), 5, (0, 255, 255), cv2.FILLED, cv2.LINE_AA)
        cv2.circle(frame, (center_hand_x, center_hand_y), 5, (255, 255, 0), cv2.FILLED, cv2.LINE_AA)
        cv2.line(frame, (center_x, center_y), (center_hand_x, center_hand_y), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(frame, (center_x, center_y), (center_hand_x, center_y), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(frame, (center_hand_x, center_y), (center_hand_x, center_hand_y), (255, 255, 255), 1, cv2.LINE_AA)
        
def apply_cosine(a: int, b: int, c: int) -> float:
    theta = np.arccos((a**2 + b**2 - c**2) / (2 * a * b))
    return np.degrees(theta)

def get_distance(a: tuple[int, int], b: tuple[int, int]) -> float:
    """Calculate the Euclidean distance between two points."""
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

def calculate_distance(frame: np.ndarray, result: vision.HandLandmarkerResult) -> float:
    """Calculate the distance between the center of the frame and the center of the hand."""
    h, w = frame.shape[:2]
    center_x = w // 2
    center_y = h // 2
    for hand in result.hand_landmarks:
        # Calculate the center point of the hand landmarks
        center_hand_x = int(sum(lm.x for lm in hand) / len(hand) * w)
        center_hand_y = int(sum(lm.y for lm in hand) / len(hand) * h)
        
        theta = apply_cosine(
            get_distance((center_x, h),(center_x, 0)), 
            get_distance((center_x, 0), (center_hand_x, center_hand_y)), 
            get_distance((center_hand_x, center_hand_y), (center_x, h))
            )
        
        # Calculate Euclidean distance
        distance = ((center_hand_x - center_x) ** 2 + (center_hand_y - center_y) ** 2) ** 0.5
        return distance, theta
    

    return float('inf')  # Return infinity if no hands are detected

def print_hands(result: vision.HandLandmarkerResult) -> None:
    """Emit one line per hand: label, score, then the 21 normalized landmarks."""
    for hand, handedness in zip(result.hand_landmarks, result.handedness):
        label = handedness[0].category_name if handedness else "hand"
        score = handedness[0].score if handedness else 0.0
        coords = " ".join(f"{lm.x:.3f},{lm.y:.3f},{lm.z:.3f}" for lm in hand)
        print(f"{label} {score:.2f} {coords}", flush=True)


def run(
    camera: int = 0,
    num_hands: int = 2,
    min_confidence: float = 0.5,
    mirror: bool = True,
    verbose: bool = False,
) -> int:
    """Open the camera and track hands until the user quits. Returns a process exit code."""
    model_path = ensure_model()
    detector = build_detector(model_path, num_hands, min_confidence)

    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        detector.close()
        print(f"Could not open camera index {camera}.", file=sys.stderr)
        return 1

    window = "CORI Hand Tracking"
    last_ts = -1
    frames = 0
    fps = 0.0
    prev = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera stopped returning frames.", file=sys.stderr)
                break

            if mirror:
                frame = cv2.flip(frame, 1)

            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            # VIDEO mode needs strictly increasing timestamps.
            ts = max(last_ts + 1, int(time.monotonic() * 1000))
            last_ts = ts
            result = detector.detect_for_video(mp_image, ts)

            if result.hand_landmarks:
                draw_hands(frame, result)
                distance, theta = calculate_distance(frame, result)
                print(f"Distance: {distance:.2f}, Angle: {theta:.2f}")
                draw_center_points(frame, result)
                if verbose:
                    print_hands(result)

            now = time.perf_counter()
            dt = now - prev
            prev = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt
            cv2.putText(
                frame,
                f"{fps:5.1f} FPS  hands: {len(result.hand_landmarks)}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(window, frame)
            frames += 1
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            # Window closed with the X button (only meaningful once it exists).
            if frames > 1 and cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CORI 3.0 hand tracking preview.")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default 0)")
    parser.add_argument("--hands", type=int, default=2, help="max hands to detect (default 2)")
    parser.add_argument(
        "--confidence", type=float, default=0.5, help="detection/tracking confidence (default 0.5)"
    )
    parser.add_argument("--no-mirror", action="store_true", help="do not mirror the frame")
    parser.add_argument("--print", dest="verbose", action="store_true", help="print landmarks to stdout")
    args = parser.parse_args(argv)
    return run(
        camera=args.camera,
        num_hands=args.hands,
        min_confidence=args.confidence,
        mirror=not args.no_mirror,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    raise SystemExit(main())
