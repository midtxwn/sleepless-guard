#!/usr/bin/env python3
"""Capture reference images for vLLM behavior analysis.

This script captures three reference images that will be sent with every
VLM request and cached by vLLM after first encoding:

1. Background - Empty scene for comparison
2. Normal - Person with normal/visible behavior
3. Suspicious - Person with suspicious behavior (masked, hiding face, etc.)

Usage:
    python capture_references.py --camera 0 --output data/reference
"""

import argparse
import cv2
import os
from pathlib import Path


def capture_reference(camera_id: int, output_dir: str):
    """Capture reference images from camera.
    
    Args:
        camera_id: Camera device ID
        output_dir: Directory to save reference images
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Open camera
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"Error: Could not open camera {camera_id}")
        return
    
    print("\n" + "="*60)
    print("Reference Image Capture for vLLM")
    print("="*60)
    print("\nThese images will be sent with every VLM request.")
    print("They will be cached by vLLM after first encoding.\n")
    
    references = [
        ("background", "Ensure NO ONE is in the frame (empty background)"),
        ("normal", "Enter the frame with face VISIBLE and normal behavior"),
        ("suspicious", "Enter the frame with face HIDDEN (mask/hands/turned away)"),
    ]
    
    captured = {}
    
    for ref_name, instructions in references:
        print(f"\n{'='*60}")
        print(f"Capturing: {ref_name.upper()}")
        print(f"{'='*60}")
        print(f"Instructions: {instructions}")
        print("\nPress 'p' to capture")
        print("Press 'q' to skip")
        print()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to read frame")
                break
            
            # Display instructions on frame
            display = frame.copy()
            cv2.putText(display, f"Capture: {ref_name}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(display, instructions[:50], (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
            cv2.putText(display, "Press 'p' to capture, 'q' to skip", (10, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            cv2.imshow("Reference Capture", display)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('p'):
                # Save image
                filepath = output_path / f"{ref_name}.jpg"
                cv2.imwrite(str(filepath), frame)
                captured[ref_name] = filepath
                print(f"✓ Saved: {filepath}")
                break
                
            elif key == ord('q'):
                print(f"✗ Skipped: {ref_name}")
                break
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"\n{'='*60}")
    print("Capture Complete!")
    print(f"{'='*60}")
    print(f"\nCaptured {len(captured)}/3 reference images:")
    for name, path in captured.items():
        print(f"  - {name}: {path}")
    
    if len(captured) < 3:
        print(f"\n⚠ Warning: Missing {3 - len(captured)} reference images")
        print("You can re-run this script to capture missing images.")
    else:
        print("\n✓ All reference images captured!")
        print("Update config.yaml to use these paths:")
        print("\nreference_images:")
        for name in ["background", "normal", "suspicious"]:
            print(f"  {name}: \"{output_dir}/{name}.jpg\"")


def main():
    parser = argparse.ArgumentParser(
        description="Capture reference images for vLLM behavior analysis"
    )
    parser.add_argument(
        "--camera", "-c",
        type=int,
        default=0,
        help="Camera device ID (default: 0)"
    )
    parser.add_argument(
        "--output", "-o",
        default="data/reference",
        help="Output directory for reference images (default: data/reference)"
    )
    
    args = parser.parse_args()
    capture_reference(args.camera, args.output)


if __name__ == "__main__":
    main()
