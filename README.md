# Real-Time Human Detection System

A machine learning application that identifies whether a human or object ("thing") is present in a live camera feed using computer vision and deep learning.

## Features

- **Real-time Detection**: Processes live camera feed in real-time
- **High Accuracy**: Uses pre-trained HOG + SVM model (built into OpenCV)
- **Visual Feedback**: Draws bounding boxes around detected humans with confidence scores
- **Simple Classification**: Clearly indicates "HUMAN" or "THING" status
- **Efficient**: Optimized for real-time performance on standard hardware
- **No External Models**: Uses OpenCV's built-in detector (no downloads required)

## Technology Stack

- **OpenCV**: Camera capture and image processing
- **Deep Learning**: MobileNet SSD for object detection
- **Python**: Core programming language
- **NumPy**: Numerical computations

## Installation

### Prerequisites

- Python 3.8 or higher
- Webcam/camera connected to your computer

### Setup

1. **Clone or navigate to the project directory**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

That's it! The model is built into OpenCV, so no additional downloads are needed.

## Usage

### Basic Usage

Run the human detection system:

```bash
python human_detector.py
```

### Controls

- **Press 'q'**: Quit the application
- The application will display:
  - Live camera feed
  - Green bounding boxes around detected humans
  - Confidence scores for each detection
  - Overall status (HUMAN or THING)
  - Frame counter

### Using as a Module

You can also import and use the detector in your own code:

```python
from human_detector import HumanDetector
import cv2

# Initialize detector
detector = HumanDetector(confidence_threshold=0.5)

# Capture a frame
cap = cv2.VideoCapture(0)
ret, frame = cap.read()

# Detect humans
annotated_frame, detections = detector.detect_humans(frame)

# Get simple classification
classification = detector.classify_frame(frame)
print(f"Classification: {classification}")

# Access detection details
for detection in detections:
    print(f"Confidence: {detection['confidence']:.2%}")
    print(f"Bounding Box: {detection['bbox']}")
```

## How It Works

### Model Architecture

The system uses **HOG (Histogram of Oriented Gradients) + SVM (Support Vector Machine)**:

1. **HOG**: Feature descriptor that captures edge directions and gradients in the image
2. **SVM**: Linear classifier trained specifically on human/pedestrian detection
3. **Training**: Pre-trained on thousands of human images with various poses and backgrounds
4. **Built-in**: Comes pre-packaged with OpenCV (no external downloads needed)

### Detection Pipeline

1. **Frame Capture**: Captures frames from camera feed
2. **Preprocessing**: Resizes and normalizes image for model input
3. **Inference**: Runs detection model to identify objects
4. **Filtering**: Filters detections for "person" class only
5. **Post-processing**: Applies confidence threshold and draws annotations
6. **Classification**: Determines if frame contains human or not

### Confidence Threshold

The default confidence threshold is 0.5 (50%). You can adjust this:

```python
detector = HumanDetector(confidence_threshold=0.7)  # More strict
detector = HumanDetector(confidence_threshold=0.3)  # More lenient
```

## Performance

- **FPS**: Typically 15-30 FPS on modern laptops
- **Latency**: Real-time (< 50ms per frame)
- **Accuracy**: High accuracy for clearly visible humans
- **Resource Usage**: Moderate CPU usage, no GPU required

## Troubleshooting

### Camera not opening
- Check if another application is using the camera
- On macOS, ensure Terminal/VS Code has camera permissions in System Settings

### Low detection accuracy
- Ensure good lighting conditions
- Position camera to capture full body or at least upper body
- Avoid cluttered backgrounds
- Stand at medium distance (2-4 meters works best)wnload
- Verify files exist in `models/` directory

### Low FPS
- Reduce frame resolution
- Increase confidence threshold to reduce processing
- Close other resource-intensive applications

### False detections
- Increase confidence threshold
- Ensure good lighting conditions
- Position camera at eye level for best results

## Fallback Mode

If the MobileNet SSD model fails to load, the system automatically falls back to Haar Cascade detection, which is less accurate but still functional.

## Project Structure

```requirements.txt       # Python dependencies  
└── README.md             # This file
└── models/               # Downloaded model files (created automatically)
    ├── MobileNetSSD_deploy.prototxt
    └── MobileNetSSD_deploy.caffemodel
```

## Future Enhancements

- Multiple person tracking with unique IDs
- Activity recognition (sitting, standing, walking)
- Save detection logs and statistics
- Support for video file input
- GPU acceleration with CUDA
- Web interface for remote monitoring
- Alert system for unauthorized detection

## License

This project uses pre-trained models from the open-source community. Please respect their respective licenses.

## Credits

- MobileNet SSD implementation by chuanqi305
- OpenCV library for computer vision capabilities
- HOG + SVM implementation by OpenCV team
- OpenCV library for computer vision capabilities
- Dalal and Triggs for the original HOG descriptor paper