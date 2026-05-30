# Iris Classification Project

This project implements a robust computer vision pipeline for Iris Recognition/Classification. The system processes raw eye images, isolates the iris using computer vision techniques, and trains a deep learning model (EfficientNet-B0) to classify the identities of the individuals.

## Project Structure

```
mata mata/
│
├── data/
│   ├── raw/             # Place your original, uncropped eye images here
│   └── processed/       # Preprocessed and cropped iris images go here (auto-generated)
│
├── models/              # Saved model weights (.pth) after training
│
├── integrasi/           # Folder for standalone GUI application and inference
│   ├── models/          # Contains model weights and face_landmarker.task
│   ├── app.py           # Main GUI application script
│   └── requirements.txt # Requirements specifically for the integration package
│
├── src/
│   ├── pre_process.py   # Script to detect pupils, crop irises, and resize
│   └── train.py         # Script to train the EfficientNet-B0 model using K-Fold CV
│
└── README.md
```

## 1. How to Get & Organize Data

To use this project, you need to collect images of eyes. The dataset should be organized into folders corresponding to each person's name inside the `data/raw/` directory.

Example structure:

```text
data/raw/
├── Anang/
│   ├── eye_image_1.jpg
│   └── eye_image_2.jpg
├── Fikri/
│   └── eye_image_1.jpg
└── ...
```

*Note: Make sure each class has enough images to allow for effective Cross-Validation (preferably > 3 images per person).*

## 2. Preprocessing

Before training, the raw images must be processed to focus strictly on the iris features. Run the preprocessing script:

```bash
python src/pre_process.py
```

### What does the preprocessing script do?

1. **Grayscale & Blurring**: Converts the image to grayscale and applies a median blur to reduce noise.
2. **Pupil Detection**: Uses the `cv2.HoughCircles` algorithm on a scaled-down version of the image to robustly detect the pupil (the darkest, circular region near the center of the eye).
3. **Iris Cropping**: Calculates the approximate boundary of the iris (which is generally ~3.5x the radius of the pupil) and tightly crops a bounding box around it. If detection fails, it safely falls back to a centralized crop.
4. **Resizing**: Resizes the cropped iris to `224x224` pixels to match the input requirements of the EfficientNet-B0 model.
5. **Output**: Saves the formatted images in `data/processed/` following the same folder structure as the raw data.

## 3. Model Training

Once the data is preprocessed, you can start the training process:

```bash
python src/train.py
```

### Training Pipeline Details:

- **Architecture**: The model is built on top of **EfficientNet-B0** (pretrained on ImageNet). The classifier head has been modified to include `BatchNorm1d` and `Dropout` to stabilize training and prevent overfitting.
- **Cross-Validation**: Because biometric datasets can sometimes be small, the script uses 5-Fold Stratified Cross-Validation. This ensures every image gets a chance to be in the validation set while keeping class distributions balanced.
- **Data Augmentation**: We apply moderate augmentations (Random Horizontal Flip, Random 10° Rotation, and slight Color Jitter) to make the model robust without distorting the critical iris patterns.
- **Checkpoints**: The best performing weights for each fold are automatically saved into the `models/` directory (e.g., `efficientnet_fold1_best.pth`).

## 4. Inference and GUI Application

This project also includes a standalone GUI application for real-time inference using your laptop's camera or via image upload. This is located in the `integrasi/` folder.

SWA Validation Accuracy:
Fold 1 : 57.14%

Fold 2 : 85.71%

Fold 3 : 85.71%

Fold 4 : 85.71%

Fold 5 : 71.43%

To run the GUI app, make sure you have all the dependencies installed (including `mediapipe` for the modern Tasks API):

```bash
pip install -r integrasi/requirements.txt
python integrasi/app.py
```

### Features of the GUI App:

- **MediaPipe Tasks API**: Automatically detects the face and extracts the right eye using the modern `face_landmarker.task` model.
- **Pupil Verification**: Runs a secondary HoughCircles check to ensure a pupil is actually visible before classifying.
- **Asynchronous Inference**: Model loading and camera inference run on background threads to keep the UI responsive.
- **Portability**: The `integrasi` folder is designed to be zipped and shared as a standalone tool.
