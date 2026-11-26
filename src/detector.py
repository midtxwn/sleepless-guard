"""Layer 1: Person detection and tracking using YOLO26n + ByteTrack."""

from ultralytics import YOLO
from typing import List, Dict, Optional, Tuple
import cv2
import numpy as np
from dataclasses import dataclass


@dataclass
class Detection:
    """Detection result from YOLO."""
    track_id: int
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float


class PersonDetector:
    """YOLO26n with ByteTrack tracking."""
    
    def __init__(self, model_path: str = "yolo26n.pt", conf: float = 0.5):
        """Initialize detector.
        
        Args:
            model_path: Path to YOLO model
            conf: Confidence threshold for person detection
        """
        self.model = YOLO(model_path)
        self.conf = conf
        self.active_tracks: Dict[int, Dict] = {}
        
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Detect and track persons in frame.
        
        Args:
            frame: Input image (BGR format)
            
        Returns:
            List of Detection objects with track IDs
        """
        results = self.model.track(
            frame, 
            persist=True, 
            classes=[0],  # Person class only
            conf=self.conf,
            tracker="bytetrack.yaml",
            verbose=False  # Suppress YOLO output
        )
        
        detections = []
        for box in results[0].boxes:
            if box.id is None:
                continue
                
            track_id = int(box.id)
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            
            detections.append(Detection(
                track_id=track_id,
                bbox=(int(x1), int(y1), int(x2), int(y2)),
                confidence=float(box.conf)
            ))
            
        return detections
    
    def get_track_duration(self, track_id: int) -> int:
        """Get how many frames this track has existed.
        
        Args:
            track_id: Track ID to check
            
        Returns:
            Frame count for this track
        """
        if track_id not in self.active_tracks:
            self.active_tracks[track_id] = {"frame_count": 0}
        self.active_tracks[track_id]["frame_count"] += 1
        return self.active_tracks[track_id]["frame_count"]
