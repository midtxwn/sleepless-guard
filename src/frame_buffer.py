"""Global LIFO frame buffer for VLM processing."""

import numpy as np
from typing import List, Tuple
from dataclasses import dataclass
import time


@dataclass
class FrameData:
    """Single frame with metadata."""
    frame: np.ndarray
    track_id: int
    timestamp: float
    
    def to_dict(self):
        return {
            'track_id': self.track_id,
            'timestamp': self.timestamp
        }


class FrameBuffer:
    """Global LIFO frame buffer - stores frames in RAM for VLM processing."""
    
    def __init__(self, max_size: int = 20):
        """Initialize buffer.
        
        Args:
            max_size: Maximum frames to store
        """
        self.max_size = max_size
        self.frames: List[FrameData] = []  # LIFO - newest at end
        self.last_frame_time: float = 0
    
    def push(self, frame: np.ndarray, track_id: int):
        """Add frame to buffer (LIFO - newest at end).
        
        Args:
            frame: Image array
            track_id: Track ID of detected person
        """
        frame_data = FrameData(
            frame=frame.copy(),
            track_id=track_id,
            timestamp=time.time()
        )
        self.frames.append(frame_data)
        self.last_frame_time = time.time()
        
        # Auto-evict oldest if over max
        while len(self.frames) > self.max_size:
            self.frames.pop(0)  # Remove oldest
    
    def pop_latest(self, n: int) -> List[FrameData]:
        """Get latest N frames (LIFO - most recent first).
        
        Args:
            n: Number of frames to pop
            
        Returns:
            List of latest N frame data
        """
        n = min(n, len(self.frames))
        if n == 0:
            return []
        
        # Get latest n frames (from end of list)
        result = self.frames[-n:]
        self.frames = self.frames[:-n]
        return result
    
    def pop_all(self) -> List[FrameData]:
        """Get all frames and clear buffer.
        
        Returns:
            All frame data
        """
        result = self.frames
        self.frames = []
        return result
    
    def get_all(self) -> List[FrameData]:
        """Get all frames without removing.
        
        Returns:
            All frame data
        """
        return list(self.frames)
    
    def get_latest(self, n: int) -> List[FrameData]:
        """Get latest N frames without removing.
        
        Args:
            n: Number of frames
            
        Returns:
            Latest N frames
        """
        n = min(n, len(self.frames))
        return self.frames[-n:]
    
    def clear(self):
        """Clear all frames."""
        self.frames.clear()
    
    def __len__(self):
        return len(self.frames)
    
    @property
    def is_empty(self) -> bool:
        return len(self.frames) == 0
    
    @property
    def time_since_last_frame(self) -> float:
        return time.time() - self.last_frame_time
