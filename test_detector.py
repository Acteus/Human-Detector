"""
Quick test script to verify the human detector is working
Run this before using the full camera application
"""

import cv2
import numpy as np
from human_detector import HumanDetector


def test_detector():
    """Test the human detector setup"""
    print("=" * 60)
    print("Human Detector Test")
    print("=" * 60)
    
    # Test 1: Initialize detector
    print("\n[Test 1] Initializing detector...")
    try:
        detector = HumanDetector(confidence_threshold=0.5)
        print("✓ Detector initialized successfully")
    except Exception as e:
        print(f"✗ Failed to initialize detector: {e}")
        return False
    
    # Test 2: Check camera availability
    print("\n[Test 2] Checking camera...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("✗ Camera not available")
        print("  Try:")
        print("  - Check if another app is using the camera")
        print("  - Check camera permissions in System Settings")
        return False
    else:
        print("✓ Camera is accessible")
    
    # Test 3: Capture a test frame
    print("\n[Test 3] Capturing test frame...")
    ret, frame = cap.read()
    if not ret:
        print("✗ Failed to capture frame")
        cap.release()
        return False
    else:
        h, w = frame.shape[:2]
        print(f"✓ Frame captured: {w}x{h} pixels")
    
    # Test 4: Test detection on frame
    print("\n[Test 4] Testing detection...")
    try:
        annotated_frame, detections = detector.detect_humans(frame)
        print(f"✓ Detection successful")
        print(f"  Humans detected: {len(detections)}")
        if len(detections) > 0:
            print("  Note: Position yourself in front of the camera for better results")
    except Exception as e:
        print(f"✗ Detection failed: {e}")
        cap.release()
        return False
    
    # Test 5: Test classification
    print("\n[Test 5] Testing classification...")
    try:
        classification = detector.classify_frame(frame)
        print(f"✓ Classification successful: {classification}")
    except Exception as e:
        print(f"✗ Classification failed: {e}")
        cap.release()
        return False
    
    cap.release()
    
    print("\n" + "=" * 60)
    print("✓ All tests passed!")
    print("=" * 60)
    print("\nYou can now run: python human_detector.py")
    return True


if __name__ == "__main__":
    success = test_detector()
    if not success:
        print("\n⚠ Some tests failed. Please check the errors above.")
        exit(1)
