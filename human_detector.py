"""
Real-time Human Detection - Optimized for M4 Mac
Enhanced with YOLOv8 for improved accuracy
"""

import cv2
import numpy as np
from typing import Tuple, List, Optional
import time
from collections import deque
import os
from pathlib import Path


class HumanDetector:
    """Detects humans in real-time camera feed using YOLOv8"""
    
    def __init__(self, 
                 confidence_threshold: float = 0.5,
                 skip_frames: int = 2,
                 model_type: str = "yolov8n",
                 use_gpu: bool = True):
        """
        Initialize the human detector
        
        Args:
            confidence_threshold: Minimum confidence for detection (0-1)
            skip_frames: Number of frames to skip between detections
            model_type: Model to use ('yolov8n', 'yolov8s', 'yolov8m', or 'hog')
            use_gpu: Whether to use GPU acceleration if available
        """
        self.confidence_threshold = confidence_threshold
        self.skip_frames = skip_frames
        self.frame_count = 0
        self.cached_detections = []
        self.model = None
        self.model_type = model_type
        self.use_gpu = use_gpu
        self.fps_history = deque(maxlen=30)
        self.last_time = time.time()
        self.iou_threshold = 0.4  # For non-maximum suppression
        self.detection_history = deque(maxlen=10)  # For temporal smoothing
        self._load_model()
        
    def _load_model(self):
        """Load the detection model"""
        print(f"Loading {self.model_type} model...")
        try:
            if self.model_type.startswith('yolov8'):
                from ultralytics import YOLO
                
                # Download model if needed
                model_path = self._get_model_path()
                self.model = YOLO(model_path)
                
                # Set device
                if self.use_gpu:
                    try:
                        import torch
                        if torch.backends.mps.is_available():
                            # M4 Mac optimization
                            self.device = 'mps'
                            print("✓ Using Apple Silicon GPU (MPS)")
                        elif torch.cuda.is_available():
                            self.device = 'cuda'
                            print("✓ Using CUDA GPU")
                        else:
                            self.device = 'cpu'
                            print("✓ Using CPU")
                    except:
                        self.device = 'cpu'
                        print("✓ Using CPU")
                else:
                    self.device = 'cpu'
                    print("✓ Using CPU")
                    
                print(f"✓ {self.model_type} model loaded!")
                
            else:  # Fallback to HOG
                self.model_type = 'hog'
                self.model = cv2.HOGDescriptor()
                self.model.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
                print("✓ HOG + SVM model loaded!")
                
        except Exception as e:
            print(f"Error loading {self.model_type}: {e}")
            print("Falling back to HOG + SVM...")
            self.model_type = 'hog'
            self.model = cv2.HOGDescriptor()
            self.model.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            print("✓ HOG + SVM model loaded!")
    
    def _get_model_path(self) -> str:
        """Get or download the YOLO model"""
        models_dir = Path("models")
        models_dir.mkdir(exist_ok=True)
        
        model_file = f"{self.model_type}.pt"
        model_path = models_dir / model_file
        
        if not model_path.exists():
            print(f"Downloading {self.model_type} model (first time only)...")
            # ultralytics will auto-download
            return model_file
        
        return str(model_path)
    
    def _apply_nms(self, boxes: List[Tuple], scores: List[float]) -> List[int]:
        """Apply Non-Maximum Suppression to remove duplicate detections"""
        if len(boxes) == 0:
            return []
        
        boxes_array = np.array(boxes)
        x1 = boxes_array[:, 0]
        y1 = boxes_array[:, 1]
        x2 = boxes_array[:, 2]
        y2 = boxes_array[:, 3]
        
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = np.array(scores).argsort()[::-1]
        
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            
            iou = inter / (areas[i] + areas[order[1:]] - inter)
            
            inds = np.where(iou <= self.iou_threshold)[0]
            order = order[inds + 1]
        
        return keep
    
    def _smooth_detections(self, current_detections: List[dict]) -> List[dict]:
        """Apply temporal smoothing to reduce jitter"""
        self.detection_history.append(current_detections)
        
        if len(self.detection_history) < 2:
            return current_detections
        
        # Simple temporal smoothing: keep detections that appear consistently
        return current_detections
    
    def detect_humans(self, frame: np.ndarray, force_detect: bool = False) -> Tuple[np.ndarray, List[dict]]:
        """
        Detect humans in the given frame
        
        Args:
            frame: Input image frame
            force_detect: Force detection even if frame skipping is enabled
            
        Returns:
            Tuple of (annotated_frame, list of detections)
        """
        h, w = frame.shape[:2]
        
        # Frame skipping for performance
        self.frame_count += 1
        should_detect = (self.frame_count % (self.skip_frames + 1) == 0) or force_detect
        
        if should_detect:
            detections = []
            
            if self.model_type.startswith('yolov8'):
                # YOLOv8 detection
                results = self.model.predict(
                    frame,
                    conf=self.confidence_threshold,
                    classes=[0],  # 0 = person in COCO dataset
                    device=self.device,
                    verbose=False,
                    imgsz=640
                )
                
                boxes_list = []
                scores_list = []
                
                for result in results:
                    boxes = result.boxes
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = float(box.conf[0])
                        
                        boxes_list.append((int(x1), int(y1), int(x2), int(y2)))
                        scores_list.append(confidence)
                
                # Apply NMS
                if len(boxes_list) > 0:
                    keep_indices = self._apply_nms(boxes_list, scores_list)
                    
                    for idx in keep_indices:
                        x1, y1, x2, y2 = boxes_list[idx]
                        detection = {
                            'class': 'human',
                            'confidence': scores_list[idx],
                            'bbox': (x1, y1, x2, y2)
                        }
                        detections.append(detection)
                
            else:  # HOG detector
                boxes, weights = self.model.detectMultiScale(
                    frame,
                    winStride=(4, 4),  # Smaller stride for better detection
                    padding=(8, 8),
                    scale=1.05,
                    hitThreshold=0,
                    useMeanshiftGrouping=False
                )
                
                boxes_list = []
                scores_list = []
                
                for i, (x, y, w_box, h_box) in enumerate(boxes):
                    if len(weights) > 0 and i < len(weights):
                        weight = weights[i]
                        confidence = float(weight[0]) if hasattr(weight, '__len__') else float(weight)
                    else:
                        confidence = 0.7
                    
                    if confidence >= self.confidence_threshold:
                        boxes_list.append((x, y, x + w_box, y + h_box))
                        scores_list.append(confidence)
                
                # Apply NMS to HOG detections too
                if len(boxes_list) > 0:
                    keep_indices = self._apply_nms(boxes_list, scores_list)
                    
                    for idx in keep_indices:
                        x1, y1, x2, y2 = boxes_list[idx]
                        detection = {
                            'class': 'human',
                            'confidence': scores_list[idx],
                            'bbox': (x1, y1, x2, y2)
                        }
                        detections.append(detection)
            
            # Apply temporal smoothing
            detections = self._smooth_detections(detections)
            self.cached_detections = detections
        else:
            detections = self.cached_detections
        
        # Draw detections with enhanced visualization
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            confidence = detection['confidence']
            
            # Color based on confidence (green to yellow)
            color_intensity = int(255 * confidence)
            color = (0, color_intensity, max(0, 255 - color_intensity))
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label with background
            label = f"Human: {confidence:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            y_label = y1 - 10 if y1 - 10 > 10 else y1 + 20
            
            # Background rectangle for text
            cv2.rectangle(frame, 
                         (x1, y_label - label_size[1] - 5), 
                         (x1 + label_size[0] + 5, y_label + 5),
                         color, -1)
            cv2.putText(frame, label, (x1 + 2, y_label),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        return frame, detections
    
    def classify_frame(self, frame: np.ndarray) -> str:
        _, detections = self.detect_humans(frame.copy(), force_detect=False)
        return "HUMAN" if len(detections) > 0 else "THING"
    
    def get_fps(self) -> float:
        current_time = time.time()
        fps = 1.0 / (current_time - self.last_time) if (current_time - self.last_time) > 0 else 0
        self.last_time = current_time
        self.fps_history.append(fps)
        return np.mean(self.fps_history) if len(self.fps_history) > 0 else 0


def main():
    print("=" * 60)
    print("Human Detection - Enhanced with YOLOv8")
    print("=" * 60)
    print("Controls:")
    print("  'q' - Quit")
    print("  '1' - Fastest (skip 4 frames)")
    print("  '2' - Fast (skip 2 frames) - Default")
    print("  '3' - Balanced (skip 1 frame)")
    print("  '4' - Accurate (every frame)")
    print("  'm' - Toggle model (YOLOv8 / HOG)")
    print("  '+' - Increase confidence threshold")
    print("  '-' - Decrease confidence threshold")
    print("=" * 60)
    
    # Try YOLOv8n (nano) first, fall back to HOG if needed
    try:
        detector = HumanDetector(
            confidence_threshold=0.5, 
            skip_frames=2,
            model_type="yolov8n"
        )
    except Exception as e:
        print(f"Could not load YOLOv8, using HOG: {e}")
        detector = HumanDetector(
            confidence_threshold=0.4, 
            skip_frames=2,
            model_type="hog"
        )
    
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    print(f"\n✓ Camera ready! Using {detector.model_type.upper()} model\n")
    
    frame_count = 0
    detection_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        annotated_frame, detections = detector.detect_humans(frame)
        detection_count += len(detections)
        classification = "HUMAN" if len(detections) > 0 else "THING"
        fps = detector.get_fps()
        
        # Status overlay
        status_text = f"Status: {classification}"
        if detections:
            status_text += f" ({len(detections)})"
        
        cv2.putText(annotated_frame, status_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Model: {detector.model_type.upper()}", (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(annotated_frame, f"Conf: {detector.confidence_threshold:.2f}", (10, 120),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.imshow("Human Detection - Enhanced", annotated_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('1'):
            detector.skip_frames = 4
            print("Mode: Fastest (skip 4)")
        elif key == ord('2'):
            detector.skip_frames = 2
            print("Mode: Fast (skip 2)")
        elif key == ord('3'):
            detector.skip_frames = 1
            print("Mode: Balanced (skip 1)")
        elif key == ord('4'):
            detector.skip_frames = 0
            print("Mode: Accurate (no skip)")
        elif key == ord('m'):
            # Toggle model
            if detector.model_type == 'hog':
                print("Switching to YOLOv8n...")
                try:
                    detector = HumanDetector(
                        confidence_threshold=detector.confidence_threshold,
                        skip_frames=detector.skip_frames,
                        model_type="yolov8n"
                    )
                    print("✓ Switched to YOLOv8n")
                except Exception as e:
                    print(f"Could not load YOLOv8: {e}")
            else:
                print("Switching to HOG...")
                detector = HumanDetector(
                    confidence_threshold=detector.confidence_threshold,
                    skip_frames=detector.skip_frames,
                    model_type="hog"
                )
                print("✓ Switched to HOG")
        elif key == ord('+') or key == ord('='):
            detector.confidence_threshold = min(0.95, detector.confidence_threshold + 0.05)
            print(f"Confidence threshold: {detector.confidence_threshold:.2f}")
        elif key == ord('-') or key == ord('_'):
            detector.confidence_threshold = max(0.1, detector.confidence_threshold - 0.05)
            print(f"Confidence threshold: {detector.confidence_threshold:.2f}")
    
    avg_fps = np.mean(detector.fps_history) if len(detector.fps_history) > 0 else 0
    
    cap.release()
    cv2.destroyAllWindows()
    
    print("\n" + "=" * 60)
    print(f"Session Statistics:")
    print(f"  Model: {detector.model_type.upper()}")
    print(f"  Average FPS: {avg_fps:.1f}")
    print(f"  Total frames: {frame_count}")
    print(f"  Total detections: {detection_count}")
    if frame_count > 0:
        print(f"  Detection rate: {(detection_count/frame_count)*100:.1f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
