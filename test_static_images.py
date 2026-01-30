"""
Test the human detector with a static test image
This allows testing without camera permissions
"""

import cv2
import numpy as np
from human_detector import HumanDetector


def create_test_image_with_human():
    """Create a simple test image with a human silhouette"""
    # Create a blank image (white background)
    img = np.ones((480, 640, 3), dtype=np.uint8) * 255
    
    # Draw a simple human silhouette
    # Head
    cv2.circle(img, (320, 150), 40, (100, 100, 100), -1)
    
    # Body
    cv2.rectangle(img, (280, 190), (360, 350), (100, 100, 100), -1)
    
    # Arms
    cv2.rectangle(img, (240, 200), (280, 300), (100, 100, 100), -1)  # Left arm
    cv2.rectangle(img, (360, 200), (400, 300), (100, 100, 100), -1)  # Right arm
    
    # Legs
    cv2.rectangle(img, (285, 350), (315, 450), (100, 100, 100), -1)  # Left leg
    cv2.rectangle(img, (325, 350), (355, 450), (100, 100, 100), -1)  # Right leg
    
    return img


def create_test_image_no_human():
    """Create a test image without humans (just objects)"""
    img = np.ones((480, 640, 3), dtype=np.uint8) * 255
    
    # Draw some objects (not humans)
    cv2.circle(img, (200, 200), 50, (0, 0, 255), -1)  # Red circle
    cv2.rectangle(img, (400, 150), (500, 250), (0, 255, 0), -1)  # Green rectangle
    cv2.circle(img, (320, 400), 60, (255, 0, 0), -1)  # Blue circle
    
    return img


def test_with_images():
    """Test detection with synthetic images"""
    print("=" * 60)
    print("Testing Human Detector with Static Images")
    print("=" * 60)
    
    # Initialize detector
    print("\nInitializing detector...")
    detector = HumanDetector(confidence_threshold=0.3)
    
    # Test 1: Image with human
    print("\n[Test 1] Testing with human silhouette...")
    img_human = create_test_image_with_human()
    annotated, detections = detector.detect_humans(img_human.copy())
    classification = detector.classify_frame(img_human)
    
    print(f"  Detections: {len(detections)}")
    print(f"  Classification: {classification}")
    
    if len(detections) > 0:
        print("  ✓ Human detected in image with human!")
        for det in detections:
            print(f"    - Confidence: {det['confidence']:.2f}")
    else:
        print("  ⚠ No human detected (may need real image)")
    
    # Save result
    cv2.imwrite("test_result_human.jpg", annotated)
    print("  Saved: test_result_human.jpg")
    
    # Test 2: Image without human
    print("\n[Test 2] Testing with objects only...")
    img_objects = create_test_image_no_human()
    annotated2, detections2 = detector.detect_humans(img_objects.copy())
    classification2 = detector.classify_frame(img_objects)
    
    print(f"  Detections: {len(detections2)}")
    print(f"  Classification: {classification2}")
    
    if len(detections2) == 0:
        print("  ✓ Correctly identified: No humans!")
    else:
        print("  ⚠ False positive (expected for simple shapes)")
    
    # Save result
    cv2.imwrite("test_result_objects.jpg", annotated2)
    print("  Saved: test_result_objects.jpg")
    
    print("\n" + "=" * 60)
    print("Testing Complete!")
    print("=" * 60)
    print("\nNote: This detector works best with real camera images")
    print("To use with live camera, run: python human_detector.py")
    print("\n⚠ Camera Permission Required:")
    print("  1. Go to System Settings > Privacy & Security > Camera")
    print("  2. Enable camera access for Terminal or VS Code")
    print("  3. Restart your terminal/VS Code")


if __name__ == "__main__":
    test_with_images()
