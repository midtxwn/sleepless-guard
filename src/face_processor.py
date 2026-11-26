"""Layers 2 & 3: Face detection and recognition."""

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from typing import Optional, Tuple, Dict
from pathlib import Path


class FaceProcessor:
    """YuNet face detection + InsightFace recognition."""
    
    def __init__(self, 
                 yunet_model: str = "models/face_detection_yunet_2023mar.onnx",
                 insightface_model_dir: str = "models/insightface_models",
                 whitelist_dir: str = "data/whitelist",
                 recognition_threshold: float = 0.65):
        """Initialize face processor.
        
        Args:
            yunet_model: Path to YuNet model file
            insightface_model_dir: Path to InsightFace models directory
            whitelist_dir: Directory containing reference face images
            recognition_threshold: Similarity threshold for whitelist matching
        """
        # YuNet for face detection
        self.yunet = cv2.FaceDetectorYN_create(
            model=yunet_model,
            config="",
            input_size=(320, 320),
            score_threshold=0.6
        )
        
        # InsightFace for recognition
        self.recognizer = FaceAnalysis(name='buffalo_l', root=insightface_model_dir)
        self.recognizer.prepare(ctx_id=-1, det_size=(640, 640))
        
        self.threshold = recognition_threshold
        self.whitelist = self._load_whitelist(whitelist_dir)
        
    def _load_whitelist(self, whitelist_dir: str) -> Dict[str, np.ndarray]:
        """Load reference faces and compute embeddings.
        
        Args:
            whitelist_dir: Path to whitelist directory
            
        Returns:
            Dictionary mapping names to face embeddings
        """
        whitelist = {}
        whitelist_path = Path(whitelist_dir)
        
        if not whitelist_path.exists():
            print(f"Warning: Whitelist directory {whitelist_dir} not found")
            return whitelist
            
        for img_file in whitelist_path.glob("*.png"):
            name = img_file.stem
            img = cv2.imread(str(img_file))
            if img is not None:
                faces = self.recognizer.get(img)
                if len(faces) > 0:
                    whitelist[name] = faces[0].embedding
                    print(f"Loaded whitelist: {name}")
                    
        return whitelist
    
    def detect_face(self, image: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Detect face in image.
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Bounding box (x1, y1, x2, y2) or None if no face
        """
        h, w = image.shape[:2]
        self.yunet.setInputSize((w, h))
        _, faces = self.yunet.detect(image)
        
        if faces is None or len(faces) == 0:
            return None
            
        # Get face with highest confidence
        best_face = max(faces, key=lambda f: f[14])
        x, y, face_w, face_h = best_face[:4].astype(int)
        
        return (x, y, x + face_w, y + face_h)
    
    def recognize_face(self, face_image: np.ndarray) -> Tuple[bool, str]:
        """Check if face matches whitelist.
        
        Args:
            face_image: Cropped face image
            
        Returns:
            Tuple of (is_whitelisted, person_name_or_unknown)
        """
        faces = self.recognizer.get(face_image)
        
        if len(faces) == 0:
            return False, "no_face"
            
        embedding = faces[0].embedding
        embedding = embedding / np.linalg.norm(embedding)
        
        # Compare to whitelist
        for name, ref_embedding in self.whitelist.items():
            ref_embedding = ref_embedding / np.linalg.norm(ref_embedding)
            similarity = np.dot(embedding, ref_embedding)
            
            if similarity >= self.threshold:
                return True, name
                
        return False, "unknown"
    
    def process_person(self, frame: np.ndarray, bbox: Tuple[int, ...]) -> Tuple[str, Optional[np.ndarray]]:
        """Full face pipeline: detect + recognize.
        
        Args:
            frame: Full camera frame
            bbox: Person bounding box (x1, y1, x2, y2)
            
        Returns:
            Tuple of (status, face_crop_or_none)
            Status: "whitelisted:name", "unknown", or "no_face"
        """
        x1, y1, x2, y2 = bbox
        # Ensure valid crop
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        if x2 <= x1 or y2 <= y1:
            return "no_face", None
            
        person_crop = frame[y1:y2, x1:x2]
        
        # Detect face
        face_bbox = self.detect_face(person_crop)
        if face_bbox is None:
            return "no_face", None
            
        fx1, fy1, fx2, fy2 = face_bbox
        face_crop = person_crop[fy1:fy2, fx1:fx2]
        
        if face_crop.size == 0 or face_crop.shape[0] == 0 or face_crop.shape[1] == 0:
            return "no_face", None
        
        # Recognize
        is_whitelisted, name = self.recognize_face(face_crop)
        
        if is_whitelisted:
            return f"whitelisted:{name}", face_crop
        else:
            return "unknown", face_crop
