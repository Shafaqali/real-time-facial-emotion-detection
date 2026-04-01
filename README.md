# 🧠 EmotiSense AI — Real-Time Facial Emotion Detection System

A production-grade **Real-Time Facial Emotion Detection** web application built with Python, 
OpenCV, MediaPipe, TensorFlow/Keras CNN, and Flask. Detects 7 emotions from live webcam feed.

---

## 📸 Features

- ✅ Real-time webcam video processing
- ✅ **Image upload for emotion detection**
- ✅ 7 Emotion classes: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral
- ✅ CNN trained on FER2013 dataset (35,887 images)
- ✅ MediaPipe face detection (+ Haar Cascade fallback)
- ✅ Live confidence bars, probability visualization
- ✅ Session history chart
- ✅ FPS counter, multi-face support
- ✅ Geometric fallback if no trained model found
- ✅ Beautiful dark-mode cyberpunk UI

---

## 🗂️ Project Structure

```
emotion_detection/
├── app.py              ← Flask backend (main file to run)
├── train_model.py      ← CNN training script (FER2013)
├── requirements.txt    ← Python dependencies
├── emotion_model.h5    ← Trained model (after training)
├── fer2013.csv         ← Dataset (download from Kaggle)
└── templates/
    └── index.html      ← Web UI frontend
```

---

## ⚙️ Technologies Used

| Category | Technology |
|---|---|
| Language | Python 3.9+ |
| Deep Learning | TensorFlow, Keras, CNN |
| Computer Vision | OpenCV, MediaPipe |
| Numerics | NumPy |
| Visualization | Matplotlib |
| Dataset | FER2013 (Kaggle) |
| Web Framework | Flask |
| Frontend | HTML5, CSS3, JavaScript |
| Tools | VS Code, Jupyter Notebook |

---

## 🚀 Setup & Installation

### Step 1 — Clone / Navigate to project
```bash
cd emotion_detection
```

### Step 2 — Create virtual environment
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

---

## 🎯 Option A: Run WITHOUT Training (Demo Mode)

If you just want to see the app working immediately:
```bash
python app.py
```
→ Opens at http://localhost:5000  
→ Uses **Geometric Estimator** (rule-based, no ML model needed)

---

## 🏋️ Option B: Train the CNN Model (Full AI Mode)

### Step 1 — Download FER2013 Dataset
1. Go to: https://www.kaggle.com/datasets/msambare/fer2013
2. Download `fer2013.csv`
3. Place it in the `emotion_detection/` folder

### Step 2 — Train the model
```bash
python train_model.py
```
Training takes ~1-2 hours on CPU, ~15 min on GPU.  
Saves `emotion_model.h5` when done.

### Step 3 — Run the app
```bash
python app.py
```
→ Opens at http://localhost:5000  
→ Now uses **CNN (FER2013)** engine

---

## 🧠 CNN Architecture

```
Input: 48×48×1 (grayscale face)
   ↓
Conv2D(64) → BN → Conv2D(64) → BN → MaxPool → Dropout(0.25)
   ↓
Conv2D(128) → BN → Conv2D(128) → BN → MaxPool → Dropout(0.25)
   ↓
Conv2D(256) → BN → Conv2D(256) → BN → MaxPool → Dropout(0.25)
   ↓
Conv2D(512) → BN → MaxPool → Dropout(0.3)
   ↓
Flatten → Dense(1024) → BN → Dropout(0.5)
   ↓
Dense(512) → Dropout(0.4)
   ↓
Dense(7) → Softmax
   ↓
Output: [Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral]
```

Expected accuracy: ~65-68% on FER2013 test set.

---

## 🖥️ How It Works

```
Webcam → OpenCV Frame Capture
   ↓
Flip & Resize (640×480)
   ↓
MediaPipe Face Detection
   ↓
Face ROI Extraction
   ↓
Preprocessing: Grayscale → Resize(48×48) → Normalize(/255)
   ↓
CNN Prediction → 7 Emotion Probabilities
   ↓
Draw Bounding Box + Label + Confidence Bar
   ↓
MJPEG Stream → Browser
   ↓
Flask /stats endpoint → Live UI update (300ms polling)
```

---

## 🌐 Web App Routes

| Route | Description |
|---|---|
| `/` | Main web interface |
| `/video_feed` | MJPEG video stream |
| `/stats` | JSON stats (emotion, confidence, probabilities) |
| `/upload_image` | Upload image for emotion detection (POST) |

---

## 📤 Using Image Upload Feature

1. Click the **"📤 Upload Image"** button in the top-right corner
2. Select an image file (JPG, PNG, etc.)
3. The system will:
   - Detect all faces in the image
   - Analyze emotions for each face
   - Draw bounding boxes with emotion labels
   - Show detailed probability breakdown
4. View results in the modal popup with:
   - Processed image with annotations
   - Emotion for each detected face
   - Confidence scores
   - Full probability distribution

---

## 📊 FER2013 Dataset Info

- **Total images**: 35,887
- **Resolution**: 48×48 pixels, grayscale
- **Classes**: 7 emotions
- **Split**: 80% train / 20% validation

---

## 💡 Tips

- Use **good lighting** for best detection
- **Face the camera directly** for highest accuracy
- FER2013 model performs best on **frontal faces**
- Try GPU training: `pip install tensorflow-gpu`

---

## 👨‍💻 Development Tools

- **IDE**: Visual Studio Code
- **Notebooks**: Jupyter Notebook (for analysis)
- **Dataset**: Kaggle FER2013
- **Version Control**: Git

---

Made with ❤️ using Python, TensorFlow, OpenCV, MediaPipe