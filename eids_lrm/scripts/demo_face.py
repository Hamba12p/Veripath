"""
scripts/demo_face.py
Minimal standalone demo — runs FaceMesh on your webcam and overlays:
  - 468 landmark mesh
  - Real-time emotion label + confidence bar
  - EAR / brow / mouth metrics
Press Q to quit.
"""
import math
import sys
import time

import cv2
import mediapipe as mp
import numpy as np

sys.path.insert(0, ".")
from eids.camera.face_mesh import (
    _ear, _brow_compression, _mouth_open, _head_yaw,
    classify_emotion,
    LEFT_EYE_TOP, LEFT_EYE_BOTTOM, LEFT_EYE_LEFT, LEFT_EYE_RIGHT,
    RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM, RIGHT_EYE_LEFT, RIGHT_EYE_RIGHT,
    LEFT_BROW_INNER, RIGHT_BROW_INNER, NOSE_BRIDGE,
    MOUTH_TOP, MOUTH_BOTTOM, MOUTH_LEFT, MOUTH_RIGHT,
)

mp_face_mesh = mp.solutions.face_mesh
mp_drawing   = mp.solutions.drawing_utils
mp_styles    = mp.solutions.drawing_styles

EMOTION_COLORS = {
    "calm":       (80,  200, 120),
    "focused":    (80,  160, 240),
    "stressed":   (240, 180,  60),
    "angry":      (60,  60,  240),
    "fatigued":   (140, 100,  60),
    "distracted": (240, 120,  60),
    "fearful":    (200,  60, 200),
    "neutral":    (180, 180, 180),
    "unknown":    (100, 100, 100),
}


def draw_bar(frame, label: str, value: float, x: int, y: int, color=(200,200,200)):
    bar_w = int(value * 200)
    cv2.rectangle(frame, (x, y), (x + 200, y + 12), (50,50,50), -1)
    cv2.rectangle(frame, (x, y), (x + bar_w, y + 12), color, -1)
    cv2.putText(frame, f"{label}: {value:.2f}", (x, y - 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (230,230,230), 1)


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    ema = {}
    eye_closed_since = None

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    ) as mesh:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = mesh.process(rgb)

            if result.multi_face_landmarks:
                lm = result.multi_face_landmarks[0].landmark

                # Draw mesh
                mp_drawing.draw_landmarks(
                    frame,
                    result.multi_face_landmarks[0],
                    mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_styles.get_default_face_mesh_contours_style(),
                )

                # Metrics
                l_ear = _ear(LEFT_EYE_TOP, LEFT_EYE_BOTTOM, LEFT_EYE_LEFT, LEFT_EYE_RIGHT, lm)
                r_ear = _ear(RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM, RIGHT_EYE_LEFT, RIGHT_EYE_RIGHT, lm)
                ear   = (l_ear + r_ear) / 2
                brow  = _brow_compression(LEFT_BROW_INNER, RIGHT_BROW_INNER, NOSE_BRIDGE, lm)
                mouth = _mouth_open(MOUTH_TOP, MOUTH_BOTTOM, MOUTH_LEFT, MOUTH_RIGHT, lm)
                yaw   = _head_yaw(lm, 640, 480)

                now = time.time()
                if ear < 0.15:
                    eye_closed_since = eye_closed_since or now
                    eye_ms = (now - eye_closed_since) * 1000
                else:
                    eye_closed_since = None
                    eye_ms = 0.0

                result_e = classify_emotion(ear, brow, mouth, yaw, eye_ms)
                for k, v in result_e["scores"].items():
                    ema[k] = 0.15 * v + 0.85 * ema.get(k, v)

                dominant = max(ema, key=ema.get)
                conf     = ema[dominant]
                color    = EMOTION_COLORS.get(dominant, (180,180,180))

                # Overlay background panel
                overlay = frame.copy()
                cv2.rectangle(overlay, (8, 8), (280, 260), (20,20,20), -1)
                cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

                # Emotion label
                cv2.putText(frame, dominant.upper(), (15, 40),
                            cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 2)
                cv2.putText(frame, f"conf: {conf:.2f}", (15, 62),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1)

                # Metric bars
                draw_bar(frame, "EAR",   min(ear  / 0.4, 1.0),  15, 80,  (80,200,120))
                draw_bar(frame, "Brow",  min(brow  / 0.1, 1.0),  15, 105, (240,180,60))
                draw_bar(frame, "Mouth", min(mouth / 0.15, 1.0), 15, 130, (200,80,80))
                yaw_norm = min(abs(yaw) / 90.0, 1.0)
                draw_bar(frame, "Yaw",   yaw_norm,                15, 155, (80,160,240))

                # Top 3 emotion scores
                sorted_e = sorted(ema.items(), key=lambda x: x[1], reverse=True)[:3]
                for i, (em, sc) in enumerate(sorted_e):
                    c = EMOTION_COLORS.get(em, (180,180,180))
                    draw_bar(frame, em, sc, 15, 185 + i * 22, c)

                # Eye-closed warning
                if eye_ms > 300:
                    cv2.putText(frame, f"⚠ EYE CLOSED {eye_ms:.0f}ms", (15, 250),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
            else:
                cv2.putText(frame, "No face detected", (15, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100,100,100), 1)

            cv2.putText(frame, "EIDS v1.0 | Q to quit", (400, 470),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100,100,100), 1)
            cv2.imshow("EIDS — FaceMesh Demo", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
