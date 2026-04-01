"""
Real-Time Facial Emotion Detection System
Backend: Flask + OpenCV + MediaPipe Tasks API + Geometric Landmark Estimator
Compatible with MediaPipe >= 0.10.x (NO solutions API)

FIXED v4:
- sqrt() applied to weak signals (sad/fear/disgust) — real camera blendshapes are 5-10x
  smaller than expected; sqrt(0.04)=0.20 instead of linear 0.04
- Surprise: jawOpen weight reduced 0.55 → 0.30, now needs BOTH jaw drop + brow raise
- Angry vs Sad confusion fixed: frown without squint now penalizes Angry score
- Disgust: noseSneer + lipUp both get sqrt boost
- Neutral: threshold lowered to 0.12, multiplier raised to 5.0 (almost never wins)
- Temperature: 0.22 → 0.20 (even sharper decisions)
"""

from flask import Flask, Response, render_template, jsonify, request
import cv2
import numpy as np
import mediapipe as mp
import threading
import time
import os
import math
import urllib.request
from collections import deque
import base64
from io import BytesIO
from PIL import Image

try:
    from tensorflow.keras.models import load_model
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

app = Flask(__name__)

EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
EMOTION_COLORS = {
    "Angry":    (0,   0,   220),
    "Disgust":  (0,   180, 0),
    "Fear":     (180, 0,   180),
    "Happy":    (0,   220, 120),
    "Sad":      (220, 120, 0),
    "Surprise": (0,   165, 255),
    "Neutral":  (140, 140, 140),
}
EMOTION_EMOJI = {
    "Angry": "Angry", "Disgust": "Disgust", "Fear": "Fear",
    "Happy": "Happy", "Sad": "Sad", "Surprise": "Surprise", "Neutral": "Neutral"
}

# Download face_landmarker.task if missing
LANDMARKER_MODEL = "face_landmarker.task"
if not os.path.exists(LANDMARKER_MODEL):
    print("Downloading face_landmarker.task...")
    url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    try:
        urllib.request.urlretrieve(url, LANDMARKER_MODEL)
        print("Downloaded face_landmarker.task")
    except Exception as e:
        print(f"Download failed: {e}")

# FaceLandmarker
face_landmarker = None
if os.path.exists(LANDMARKER_MODEL):
    try:
        opts = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=LANDMARKER_MODEL),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=5,
            output_face_blendshapes=True,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        face_landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(opts)
        print("FaceLandmarker loaded (Tasks API)")
    except Exception as e:
        print(f"FaceLandmarker failed: {e}")

haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

CONTOURS = [
    [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,
     152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109,10],
    [33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246,33],
    [362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398,362],
    [61,146,91,181,84,17,314,405,321,375,291,308,324,318,402,317,14,87,178,88,95,61],
    [70,63,105,66,107,55,65,52,53,46],
    [300,293,334,296,336,285,295,282,283,276],
    [168,6,197,195,5,4],
]

def draw_face_mesh(frame, landmarks_list, h, w):
    if not landmarks_list:
        return
    for landmarks in landmarks_list:
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
        n = len(pts)
        for i in range(0, n-1, 3):
            for j in range(i+1, min(i+8, n)):
                dx = pts[i][0]-pts[j][0]; dy = pts[i][1]-pts[j][1]
                if dx*dx+dy*dy < 2500:
                    cv2.line(frame, pts[i], pts[j], (0,100,60), 1, cv2.LINE_AA)
        for contour in CONTOURS:
            valid = [idx for idx in contour if idx < n]
            for k in range(len(valid)-1):
                cv2.line(frame, pts[valid[k]], pts[valid[k+1]], (0,230,130), 1, cv2.LINE_AA)
        for (px,py) in pts[:468]:
            cv2.circle(frame, (px,py), 1, (60,255,140), -1, cv2.LINE_AA)
        for idx in range(468, min(478, n)):
            cv2.circle(frame, pts[idx], 2, (0,180,255), -1, cv2.LINE_AA)


def dist(p1, p2):
    return float(np.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2))


def blendshape_emotion(blendshapes):
    """
    MediaPipe 52 blendshapes → 7 emotions.
    Fixed v4: sqrt() boost on weak real-camera signals, cross-inhibition between emotions.
    """
    bs = {b.category_name: b.score for b in blendshapes}

    def g(name, default=0.0):
        return bs.get(name, default)

    def sq(v):
        """
        sqrt boost for weak blendshape signals.
        Real camera values are often 0.02-0.06 for genuine expressions.
        sqrt(0.04) = 0.20, sqrt(0.09) = 0.30 — much more usable.
        """
        return math.sqrt(max(v, 0))

    # ── Smile / Frown
    smile_l      = g("mouthSmileLeft")
    smile_r      = g("mouthSmileRight")
    frown_l      = g("mouthFrownLeft")
    frown_r      = g("mouthFrownRight")
    dimple_l     = g("mouthDimpleLeft")
    dimple_r     = g("mouthDimpleRight")

    # ── Mouth
    jaw_open     = g("jawOpen")
    jaw_fwd      = g("jawForward")
    lip_up_l     = g("mouthUpperUpLeft")
    lip_up_r     = g("mouthUpperUpRight")
    lip_stretch  = g("mouthStretchLeft") + g("mouthStretchRight")
    mouth_press  = g("mouthPressLeft")   + g("mouthPressRight")
    mouth_pucker = g("mouthPucker")
    mouth_close  = g("mouthClose")

    # ── Brows
    brow_dn_l    = g("browDownLeft")
    brow_dn_r    = g("browDownRight")
    brow_out_l   = g("browOuterUpLeft")
    brow_out_r   = g("browOuterUpRight")
    brow_inner   = g("browInnerUp")

    # ── Eyes
    eye_wide_l   = g("eyeWideLeft")
    eye_wide_r   = g("eyeWideRight")
    eye_sq_l     = g("eyeSquintLeft")
    eye_sq_r     = g("eyeSquintRight")
    cheek_sq_l   = g("cheekSquintLeft")
    cheek_sq_r   = g("cheekSquintRight")

    # ── Nose / Cheek
    nose_sneer_l = g("noseSneerLeft")
    nose_sneer_r = g("noseSneerRight")
    cheek_puff   = g("cheekPuff")

    scores = np.zeros(7)   # Angry Disgust Fear Happy Sad Surprise Neutral

    # ── HAPPY (3) — works well, minor jaw_open penalty tweak
    scores[3] = np.clip(
        (smile_l + smile_r) * 0.9
        + (cheek_sq_l + cheek_sq_r) * 0.3
        - (frown_l + frown_r) * 0.6
        - jaw_open * 0.15,
        0, 1)

    # ── SURPRISE (5)
    # FIX: Old jaw_open*0.55 alone triggered Surprise on any open-mouth expression.
    # Now brow raise is the PRIMARY signal. Jaw alone is not enough.
    brow_raise = (brow_out_l + brow_out_r + brow_inner) / 3
    scores[5] = np.clip(
        jaw_open * 0.30                          # reduced from 0.55
        + brow_raise * 0.50                      # primary signal now
        + (eye_wide_l + eye_wide_r) * 0.25
        - (brow_dn_l + brow_dn_r) * 0.40        # furrowed brow kills Surprise
        - (smile_l + smile_r) * 0.20,
        0, 1)

    # ── ANGRY (0)
    # FIX: Added penalties for frown (without squint = sad) and brow_inner (= sad/fear).
    # Angry = brow DOWN + eye SQUINT together. Not just brow down alone.
    scores[0] = np.clip(
        (brow_dn_l + brow_dn_r) * 0.55
        + (eye_sq_l + eye_sq_r) * 0.25
        + mouth_press * 0.25
        + mouth_close * 0.15
        - (smile_l + smile_r) * 0.40
        - sq(frown_l + frown_r) * 0.20           # frown alone = sad, penalize Angry
        - brow_inner * 0.15,                     # inner brow raise = sad/fear, not angry
        0, 1)

    # ── SAD (4)
    # FIX: sqrt() on frown so real-cam value of 0.04 becomes 0.20 (usable signal).
    # Also penalize if brow is hard-furrowed (that's Angry territory).
    sad_raw = (
        sq(frown_l + frown_r) * 0.90             # sqrt boost: 0.04→0.20, 0.09→0.30
        + sq(brow_inner) * 0.55                  # inner brow raise with sqrt
        + (eye_sq_l + eye_sq_r) * 0.20
        + (dimple_l + dimple_r) * 0.25
        + jaw_fwd * 0.15
        - (smile_l + smile_r) * 0.50
        - jaw_open * 0.20
        - (brow_dn_l + brow_dn_r) * 0.20        # hard furrow = Angry not Sad
    )
    scores[4] = np.clip(sad_raw, 0, 1)

    # ── FEAR (2)
    # FIX: sqrt() on brow_inner + lip_stretch. Wide eyes remain linear (they're reliable).
    fear_raw = (
        sq(brow_inner) * 0.55                    # sqrt boost
        + sq(lip_stretch) * 0.40                 # sqrt boost: stretched lips
        + (eye_wide_l + eye_wide_r) * 0.40       # wide eyes = strongest fear signal
        + jaw_open * 0.15
        + cheek_puff * 0.15
        - (brow_dn_l + brow_dn_r) * 0.25        # furrowed = Angry not Fear
        - (smile_l + smile_r) * 0.30
    )
    scores[2] = np.clip(fear_raw, 0, 1)

    # ── DISGUST (1)
    # FIX: sqrt() on noseSneer (often 0.02-0.05 in real camera).
    # noseSneer + lipUp are the two primary disgust signals.
    scores[1] = np.clip(
        sq(nose_sneer_l + nose_sneer_r) * 0.55   # sqrt boost — primary signal
        + sq(lip_up_l + lip_up_r) * 0.35         # sqrt boost — lip curl
        + (cheek_sq_l + cheek_sq_r) * 0.15
        + mouth_pucker * 0.10
        + jaw_fwd * 0.12
        - (smile_l + smile_r) * 0.40,
        0, 1)

    # ── NEUTRAL (6)
    # FIX: threshold 0.18→0.12, multiplier 4.0→5.0.
    # Neutral only wins when literally all other signals are near zero.
    max_other = float(np.max(scores[:6]))
    scores[6] = np.clip(0.12 - max_other * 5.0, 0, 0.12)

    scores = np.clip(scores, 0, None)
    exp_s = np.exp(scores / 0.20)    # temperature 0.20 = sharper than v3's 0.22
    probs = exp_s / exp_s.sum()
    idx   = int(np.argmax(probs))
    return EMOTIONS[idx], float(probs[idx]), probs.tolist()


def geometric_emotion(landmarks, w, h):
    """Improved fallback geometry when blendshapes unavailable."""

    def pt(idx):
        lm = landmarks[idx]
        return np.array([lm.x * w, lm.y * h])

    def pdist(a, b):
        return float(np.linalg.norm(a - b))

    face_h = pdist(pt(10), pt(152)) + 1e-6

    # Mouth
    mouth_open  = pdist(pt(13), pt(14)) / face_h
    mouth_width = pdist(pt(61), pt(291)) / face_h
    lip_cy      = (pt(13)[1] + pt(14)[1]) / 2
    corner_y    = (pt(61)[1] + pt(291)[1]) / 2
    smile_ratio = (lip_cy - corner_y) / face_h

    # Brows
    brow_l_h   = (pt(159)[1] - pt(66)[1])  / face_h
    brow_r_h   = (pt(386)[1] - pt(296)[1]) / face_h
    brow_avg   = (brow_l_h + brow_r_h) / 2
    brow_inner = pdist(pt(107), pt(336))    / face_h

    # Inner brow raise
    inner_l_h = (pt(159)[1] - pt(107)[1]) / face_h
    inner_r_h = (pt(386)[1] - pt(336)[1]) / face_h
    inner_brow_raise = (inner_l_h + inner_r_h) / 2

    # Eyes
    eye_l = pdist(pt(159), pt(145)) / face_h
    eye_r = pdist(pt(386), pt(374)) / face_h
    eye   = (eye_l + eye_r) / 2

    scores = np.zeros(7)

    scores[3] = np.clip(-smile_ratio * 22 + (mouth_width - 0.28) * 8, 0, 1)
    scores[5] = np.clip(mouth_open * 16 + brow_avg * 10 + eye * 8, 0, 1)
    scores[0] = np.clip((0.20 - brow_inner) * 20 + (0.06 - brow_avg) * 8, 0, 1)

    # v3: SAD — boosted
    scores[4] = np.clip(smile_ratio * 28 + inner_brow_raise * 18 + (0.03 - eye) * 6, 0, 1)

    # v3: FEAR — boosted
    scores[2] = np.clip(inner_brow_raise * 22 + eye * 14 + mouth_open * 5
                        - mouth_open * 8 * (1 if mouth_open > 0.12 else 0), 0, 1)

    scores[1] = np.clip((0.03 - brow_avg) * 12 + (0.30 - mouth_width) * 10, 0, 1)

    # v3: NEUTRAL — suppressed harder
    scores[6] = np.clip(0.20 - float(np.max(scores[:6])) * 2.5, 0, 0.20)

    scores = np.clip(scores, 0, None)
    exp_s = np.exp(scores / 0.25)
    probs = exp_s / exp_s.sum()
    idx   = int(np.argmax(probs))
    return EMOTIONS[idx], float(probs[idx]), probs.tolist()


class EmotionDetector:
    def __init__(self):
        self.model = None
        self.model_loaded = False
        if TF_AVAILABLE and os.path.exists("emotion_model.h5"):
            try:
                self.model = load_model("emotion_model.h5")
                self.model_loaded = True
                print("CNN model loaded")
            except Exception as e:
                print(f"CNN load failed: {e}")
        else:
            print("Using MediaPipe blendshape emotion engine (Fixed v4)")

        self.emotion_history = deque(maxlen=30)
        self.fps_counter     = deque(maxlen=10)
        self.last_emotion    = "Neutral"
        self.confidence      = 0.0
        self.all_probs       = [1/7]*7
        self.faces_count     = 0
        self._smooth         = {}  # face_id -> deque of probs

    def preprocess_face(self, face_img):
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        img  = cv2.resize(gray, (48,48)).astype("float32") / 255.0
        return img.reshape(1,48,48,1)

    def smooth(self, fid, probs, n=3):
        """
        Window=3, steep weights (0.3 to 1.0).
        Newest frame dominates — snappy transitions, no Neutral-stickiness.
        """
        if fid not in self._smooth:
            self._smooth[fid] = deque(maxlen=n)
        self._smooth[fid].append(probs)

        history = list(self._smooth[fid])
        weights = np.linspace(0.3, 1.0, len(history))
        weights /= weights.sum()
        avg = np.average(history, axis=0, weights=weights)

        idx = int(np.argmax(avg))
        return EMOTIONS[idx], float(avg[idx]), avg.tolist()

    def detect_faces_haar(self, frame):
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = haar.detectMultiScale(gray, 1.1, 5, minSize=(48,48), flags=cv2.CASCADE_SCALE_IMAGE)
        return list(faces) if len(faces) > 0 else []

    def process_frame(self, frame):
        t0 = time.time()
        h, w = frame.shape[:2]

        faces = self.detect_faces_haar(frame)
        self.faces_count = len(faces)
        dominant_emotion = "No Face"
        dominant_conf    = 0.0
        face_labels      = []

        # Run FaceLandmarker once per frame
        lm_result = None
        if face_landmarker:
            try:
                rgb       = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img    = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                lm_result = face_landmarker.detect(mp_img)
                draw_face_mesh(frame, lm_result.face_landmarks, h, w)
                if not faces:
                    self.faces_count = len(lm_result.face_landmarks)
            except Exception:
                pass

        for face_id, (x, y, fw, fh) in enumerate(faces):
            if fw < 30 or fh < 30:
                continue

            if self.model_loaded:
                pad = int(fw * 0.1)
                roi = frame[max(0,y-pad):min(h,y+fh+pad), max(0,x-pad):min(w,x+fw+pad)]
                if roi.size == 0:
                    continue
                probs_arr = self.model.predict(self.preprocess_face(roi), verbose=0)[0]
                emo   = EMOTIONS[int(np.argmax(probs_arr))]
                conf  = float(np.max(probs_arr))
                probs = probs_arr.tolist()

            elif lm_result and lm_result.face_landmarks:
                cx_h = x + fw/2; cy_h = y + fh/2
                best_i = 0; best_d = 1e9
                for i, lms in enumerate(lm_result.face_landmarks):
                    xs = [l.x*w for l in lms]; ys = [l.y*h for l in lms]
                    cx = (min(xs)+max(xs))/2;   cy = (min(ys)+max(ys))/2
                    d  = abs(cx-cx_h)+abs(cy-cy_h)
                    if d < best_d:
                        best_d = d; best_i = i

                lms = lm_result.face_landmarks[best_i]
                if lm_result.face_blendshapes and len(lm_result.face_blendshapes) > best_i:
                    emo, conf, probs = blendshape_emotion(lm_result.face_blendshapes[best_i])
                else:
                    emo, conf, probs = geometric_emotion(lms, w, h)
            else:
                emo, conf, probs = "Neutral", 0.3, [1/7]*7

            emo, conf, probs = self.smooth(face_id, probs)
            color = EMOTION_COLORS.get(emo, (255,255,255))
            face_labels.append((x, y, fw, fh, emo, conf, color))
            if conf > dominant_conf:
                dominant_conf = conf; dominant_emotion = emo; self.all_probs = probs

        # Draw labels
        for (x, y, fw, fh, emo, conf, color) in face_labels:
            label  = f"{emo}  {conf*100:.0f}%"
            font   = cv2.FONT_HERSHEY_SIMPLEX
            fscale, thick = 0.72, 2
            (lw, lh), base = cv2.getTextSize(label, font, fscale, thick)
            pad = 7; tx, ty = x, max(y-14, lh+pad)
            cv2.rectangle(frame, (tx-pad, ty-lh-pad), (tx+lw+pad, ty+base), color, -1)
            cv2.rectangle(frame, (tx-pad, ty-lh-pad), (tx+lw+pad, ty+base), (255,255,255), 1)
            cv2.putText(frame, label, (tx,ty), font, fscale, (255,255,255), thick, cv2.LINE_AA)
            bw = int(fw*conf); y2 = y+fh
            cv2.rectangle(frame, (x,y2+4), (x+fw,y2+8), (40,40,40), -1)
            cv2.rectangle(frame, (x,y2+4), (x+bw,y2+8), color, -1)

        # HUD
        elapsed = time.time() - t0
        self.fps_counter.append(1.0 / max(elapsed, 0.001))
        fps = np.mean(self.fps_counter)
        ov = frame.copy()
        cv2.rectangle(ov, (0,0), (310,80), (0,0,0), -1)
        cv2.addWeighted(ov, 0.45, frame, 0.55, 0, frame)
        cv2.putText(frame, f"FPS: {fps:.1f}", (10,22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,100), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Faces: {self.faces_count}", (10,44), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,200,255), 2, cv2.LINE_AA)
        engine = "CNN" if self.model_loaded else "Blendshape v4"
        cv2.putText(frame, f"Engine: {engine}", (10,66), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180,180,180), 1, cv2.LINE_AA)

        self.last_emotion = dominant_emotion
        self.confidence   = dominant_conf
        self.emotion_history.append(dominant_emotion)
        return frame


detector    = EmotionDetector()
camera      = None
camera_lock = threading.Lock()

def get_camera():
    global camera
    with camera_lock:
        if camera is None or not camera.isOpened():
            camera = cv2.VideoCapture(0)
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            camera.set(cv2.CAP_PROP_FPS, 30)
    return camera

def generate_frames():
    cam = get_camera()
    while True:
        success, frame = cam.read()
        if not success:
            break
        frame     = cv2.flip(frame, 1)
        processed = detector.process_frame(frame)
        _, buffer = cv2.imencode(".jpg", processed, [cv2.IMWRITE_JPEG_QUALITY, 85])
        yield b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n'

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/stats")
def stats():
    history = list(detector.emotion_history)
    emotion_counts = {e: history.count(e) for e in EMOTIONS}
    engine_name = "CNN (FER2013)" if detector.model_loaded else "MediaPipe Blendshapes v4"
    return jsonify({
        "emotion":        detector.last_emotion,
        "confidence":     round(detector.confidence * 100, 1),
        "faces":          detector.faces_count,
        "probabilities":  {EMOTIONS[i]: round(detector.all_probs[i]*100, 1) for i in range(7)},
        "history_counts": emotion_counts,
        "model":          engine_name,
        "emoji":          detector.last_emotion
    })

@app.route("/upload_image", methods=["POST"])
def upload_image():
    """Process uploaded image and detect emotions"""
    try:
        if 'image' not in request.files:
            return jsonify({"error": "No image file provided"}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        # Read image file
        image_bytes = file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            return jsonify({"error": "Invalid image file"}), 400
        
        # Process the image
        h, w = frame.shape[:2]
        
        # Detect faces using Haar Cascade
        faces = detector.detect_faces_haar(frame)
        face_results = []
        
        # Run FaceLandmarker once per frame
        lm_result = None
        if face_landmarker:
            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                lm_result = face_landmarker.detect(mp_img)
                draw_face_mesh(frame, lm_result.face_landmarks, h, w)
            except Exception:
                pass
        
        # Process each detected face
        for face_id, (x, y, fw, fh) in enumerate(faces):
            if fw < 30 or fh < 30:
                continue
            
            if detector.model_loaded:
                pad = int(fw * 0.1)
                roi = frame[max(0,y-pad):min(h,y+fh+pad), max(0,x-pad):min(w,x+fw+pad)]
                if roi.size == 0:
                    continue
                probs_arr = detector.model.predict(detector.preprocess_face(roi), verbose=0)[0]
                emo = EMOTIONS[int(np.argmax(probs_arr))]
                conf = float(np.max(probs_arr))
                probs = probs_arr.tolist()
            
            elif lm_result and lm_result.face_landmarks:
                cx_h = x + fw/2
                cy_h = y + fh/2
                best_i = 0
                best_d = 1e9
                for i, lms in enumerate(lm_result.face_landmarks):
                    xs = [l.x*w for l in lms]
                    ys = [l.y*h for l in lms]
                    cx = (min(xs)+max(xs))/2
                    cy = (min(ys)+max(ys))/2
                    d = abs(cx-cx_h)+abs(cy-cy_h)
                    if d < best_d:
                        best_d = d
                        best_i = i
                
                lms = lm_result.face_landmarks[best_i]
                if lm_result.face_blendshapes and len(lm_result.face_blendshapes) > best_i:
                    emo, conf, probs = blendshape_emotion(lm_result.face_blendshapes[best_i])
                else:
                    emo, conf, probs = geometric_emotion(lms, w, h)
            else:
                emo, conf, probs = "Neutral", 0.3, [1/7]*7
            
            # Draw bounding box and label
            color = EMOTION_COLORS.get(emo, (255,255,255))
            label = f"{emo}  {conf*100:.0f}%"
            font = cv2.FONT_HERSHEY_SIMPLEX
            fscale, thick = 0.72, 2
            (lw, lh), base = cv2.getTextSize(label, font, fscale, thick)
            pad = 7
            tx, ty = x, max(y-14, lh+pad)
            
            # Draw label background
            cv2.rectangle(frame, (tx-pad, ty-lh-pad), (tx+lw+pad, ty+base), color, -1)
            cv2.rectangle(frame, (tx-pad, ty-lh-pad), (tx+lw+pad, ty+base), (255,255,255), 1)
            cv2.putText(frame, label, (tx, ty), font, fscale, (255,255,255), thick, cv2.LINE_AA)
            
            # Draw confidence bar
            bw = int(fw*conf)
            y2 = y+fh
            cv2.rectangle(frame, (x,y2+4), (x+fw,y2+8), (40,40,40), -1)
            cv2.rectangle(frame, (x,y2+4), (x+bw,y2+8), color, -1)
            
            # Store face result
            face_results.append({
                "emotion": emo,
                "confidence": round(conf * 100, 1),
                "bbox": [int(x), int(y), int(fw), int(fh)],
                "probabilities": {EMOTIONS[i]: round(probs[i]*100, 1) for i in range(7)}
            })
        
        # Encode processed image to base64
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            "success": True,
            "faces_count": len(face_results),
            "faces": face_results,
            "processed_image": f"data:image/jpeg;base64,{img_base64}",
            "model": "CNN (FER2013)" if detector.model_loaded else "MediaPipe Blendshapes v4"
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    print("EmotiSense AI v4 starting (Fixed Blendshape engine)...")
    print("Open http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)