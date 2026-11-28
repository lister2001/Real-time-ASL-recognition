# Hand Sign (ASL Alphabet) Recognition

A real-time hand sign recognition system that uses **MediaPipe Hands** to extract 21 hand landmarks from a webcam feed and a lightweight **TensorFlow/Keras neural network** to classify them into the 26 letters of the ASL alphabet (A–Z). Includes both a live camera application and a full training pipeline for the classifier.

## How It Works

1. **Hand detection & landmark extraction** — MediaPipe Hands detects up to 2 hands per frame and returns 21 (x, y) keypoints per hand.
2. **Preprocessing** — Landmarks are converted to coordinates relative to the wrist (landmark 0), flattened into a 42-length vector (21 points × 2), and normalized by the maximum absolute value so the model is invariant to hand position/scale in the frame.
3. **Classification** — The 42-value vector is fed into a small dense neural network (or its quantized `.tflite` equivalent for fast inference) which outputs a softmax over 26 classes (A–Z).
4. **Display** — The predicted letter, hand bounding box, and skeleton overlay are drawn on the live video feed along with FPS.

## Project Structure

```
.
├── app.py                          # Main application: live inference / data collection
├── keypoint_classification.ipynb   # Original training notebook
├── train_and_evaluate.py           # Training + fair evaluation script (current model)
├── keypoint_classifier.py          # TFLite wrapper class used by app.py at inference time
├── keypoint_classifier.keras       # Trained Keras model (full precision)
├── keypoint_classifier.tflite      # Quantized model used for real-time inference
├── keypoint_classifier_label.csv   # Class labels (A–Z)
├── cvfpscalc.py                    # Utility to compute rolling FPS
└── requirements.txt                # Python dependencies
```

> **Note on paths:** `app.py` imports from `utils.cvfpscalc` and `model.keypoint_classifier.keypoint_classifier`, and expects the label CSV, `.tflite` model, and dataset CSV under `model/keypoint_classifier/`. When setting up the repo, arrange the files into that structure (see [Setup](#setup) below) or update the import/path strings to match wherever you place them.

## Model Architecture

A compact fully-connected network trained on the 42-dimensional (21 landmarks × x,y) normalized keypoint vectors:

```
Input(42)
→ BatchNormalization
→ Dense(128, activation='mish') → Dropout(0.1)
→ Dense(64,  activation='mish') → Dropout(0.1)
→ Dense(32,  activation='mish')
→ Dense(26,  activation='softmax')
```

- **Params:** ~16.9K total (~16.8K trainable) — small enough for real-time CPU inference
- **Optimizer / Loss:** Adam / sparse categorical crossentropy
- **Training:** up to 1000 epochs, batch size 128, `EarlyStopping` on validation loss (patience 20, best weights restored)
- **Split:** 70/15/15 train/validation/test, stratified, `random_state=42` — the test set is used only once, at the end
- **Deployment format:** converted to a quantized TensorFlow Lite model (`keypoint_classifier.tflite`) via `TFLiteConverter` with default optimizations, for lightweight real-time inference in `app.py`

## Results

Dataset: 36,402 labelled landmark samples (26 classes, 477–4,136 per class). Test set: 5,461 samples.

| Model | Test accuracy | Macro-F1 |
|---|---|---|
| Logistic Regression | 53.7% | 53.3% |
| KNN (k=5) | 93.4% | 93.9% |
| Random Forest (300 trees) | 93.9% | 94.7% |
| MLP, original settings (L2 0.01, dropout 0.5) | 84.9% | 84.4% |
| **MLP, current (no L2, dropout 0.1)** | **95.0%** | **95.3%** |
| Same MLP as quantized TFLite (27 KB) | 94.9% | 95.2% |

- The original settings **underfit**: training accuracy was only ~86%, about the same as test accuracy. Reducing regularization (chosen on the validation set) raised test accuracy from ~85% to ~95% (training accuracy 97.6%).
- Logistic Regression's 54% shows the landmark-to-letter mapping is strongly non-linear.
- TFLite quantization keeps 99.3% of predictions identical to the Keras model, with a 0.1-point accuracy drop.
- Weakest letters (recall): L 89%, T 90%, U 92%, K 92%, V 92%. Most common confusions: A→E, V→U, L→T, L→A, K→G — letters with similar hand shapes.
- Limitation: samples were collected as webcam frames, and the split is random, so frames from the same recording session can appear in both train and test. Accuracy on a completely new person or lighting setup may be lower.

## Setup

1. **Clone/arrange the project** so the expected directory layout exists:
   ```
   model/
     keypoint_classifier/
       keypoint_classifier.py
       keypoint_classifier.keras
       keypoint_classifier.tflite
       keypoint_classifier_label.csv
       keypoint.csv           # training data, generated/collected via app.py
   utils/
     cvfpscalc.py
   app.py
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   Key libraries: `opencv-python`, `mediapipe`, `tensorflow==2.16.1`, `numpy`, `pandas`, `scikit-learn`, `seaborn`, `matplotlib`, `Pillow`.

## Usage

### Run live recognition
```bash
python app.py
```
Optional flags:
- `--device` — camera index (default `0`)
- `--width`, `--height` — capture resolution (default `960x540`)
- `--min_detection_confidence`, `--min_tracking_confidence` — MediaPipe thresholds
- `--use_static_image_mode` — treat each frame as a standalone image (useful for stills)

Press **ESC** to quit the live window.

### Collect training data
`app.py` doubles as a data-collection tool with three modes, switched via keypress while the window is focused:
- **n** — Inference mode (default): shows live predictions.
- **k** — Key-point logging mode: press a letter key **A–Z** (mapped to labels 0–25) while showing a hand sign to append normalized landmark rows to `model/keypoint_classifier/keypoint.csv`.
- **d** — Bulk dataset mode: reads images from a folder structure at `model/dataset/dataset 1/<class_name>/*.jpg`, runs them through MediaPipe, and logs the resulting landmarks to the same CSV — useful for building a dataset from a folder of labeled images rather than live capture.

### Retrain the classifier
```bash
python train_and_evaluate.py model/keypoint_classifier/keypoint.csv
```
Trains the baselines and MLP variants, picks the best MLP on the validation set, prints test results, and saves `keypoint_classifier.keras` and the quantized `keypoint_classifier.tflite` (used by `app.py`) to `model/keypoint_classifier/`. Takes ~10 minutes on a 2-core CPU.

The original notebook `keypoint_classification.ipynb` (75/25 split, L2 0.01 + dropout 0.5, ~86% accuracy) is kept for reference:
1. Reads `model/keypoint_classifier/keypoint.csv` (columns: label, then 42 landmark values).
2. Splits into train/test (75/25).
3. Builds, trains, and evaluates the dense network described above.
4. Saves the trained model to `keypoint_classifier.keras`.
5. Converts and quantizes it to `keypoint_classifier.tflite` for use in `app.py`.
6. Includes a confusion matrix / classification report cell for per-class error analysis.

## Tech Stack

- **Computer vision:** OpenCV, MediaPipe (Hands solution)
- **Modeling:** TensorFlow / Keras (training), TensorFlow Lite (inference)
- **Data/eval:** NumPy, pandas, scikit-learn, seaborn, matplotlib

## Notes / Possible Next Steps

- Letters that involve motion in real ASL (notably **J** and **Z**) are inherently hard for a single-frame, static-keypoint classifier — worth checking per-class accuracy in the confusion matrix for these.
- To test generalization properly, hold out samples from a different person or recording session as the test set; data augmentation (small rotations/translations of landmarks) could help with new users.
- `finger_gesture_id` in `app.py` is currently hardcoded to `0` — a second, unused classification hook that could be wired up for dynamic gesture recognition later.