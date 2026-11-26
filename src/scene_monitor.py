"""Scene monitoring for activity detection."""

import cv2
import numpy as np
from typing import Optional


class SceneMonitor:
    """Monitors scene for activity using frame difference.
    
    Detects if there's any movement in the frame by comparing
    to the previous frame.
    """
    
    def __init__(self, 
                 threshold: int = 15,
                 min_changed_pixels: int = 500,
                 enabled: bool = True):
        """Initialize scene monitor.
        
        Args:
            threshold: Pixel difference threshold (0-255). Higher = less sensitive
            min_changed_pixels: Minimum pixels that must change to detect activity
            enabled: Whether scene monitoring is active
        """
        self.threshold = threshold
        self.min_changed_pixels = min_changed_pixels
        self.enabled = enabled
        
        self._previous_frame: Optional[np.ndarray] = None
        self._frame_count = 0
        
        # Stats for debugging
        self._last_changed_pixels = 0
        self._has_activity = False
    
    def has_activity(self, frame: np.ndarray) -> bool:
        """Check if there's activity in the frame.
        
        Args:
            frame: Current frame (BGR format)
            
        Returns:
            True if there's significant movement, False otherwise
        """
        if not self.enabled:
            return True  # If disabled, always report activity
        
        self._frame_count += 1
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        
        if self._previous_frame is None:
            # First frame - initialize and report activity
            self._previous_frame = gray
            return True
        
        # Compute frame difference
        diff = cv2.absdiff(self._previous_frame, gray)
        
        # Apply threshold
        _, mask = cv2.threshold(diff, self.threshold, 255, cv2.THRESH_BINARY)
        
        # Count changed pixels
        self._last_changed_pixels = cv2.countNonZero(mask)
        self._has_activity = self._last_changed_pixels >= self.min_changed_pixels
        
        # Update previous frame
        self._previous_frame = gray
        
        return self._has_activity
    
    def reset_background(self):
        """Reset the reference frame.
        
        Call this when scene changes significantly (camera moved, etc.)
        """
        self._previous_frame = None
        self._frame_count = 0
    
    @property
    def stats(self) -> dict:
        """Get current stats for debugging."""
        return {
            'frame_count': self._frame_count,
            'last_changed_pixels': self._last_changed_pixels,
            'threshold': self.threshold,
            'min_changed_pixels': self.min_changed_pixels,
            'has_activity': self._has_activity
        }
    
    def disable(self):
        """Disable scene monitoring."""
        self.enabled = False
    
    def enable(self):
        """Enable scene monitoring."""
        self.enabled = True


# TODO: Replace frame difference with better motion detection
# =============================================================================
# Current: Frame difference - misses slow movement (< 1-2 pixels per frame)
# 
# BETTER ALTERNATIVES TO RESEARCH:
# -----------------------------------------------------------------------------
# 1. cv2.createBackgroundSubtractorKNN()
#    - K-Nearest Neighbors background subtraction
#    - Better than MOG2 at handling lighting changes
#    - Usage: 
#      fgbg = cv2.createBackgroundSubtractorKNN()
#      fg_mask = fgbg.apply(frame)
#
# 2. cv2.accumulateWeighted() - Running Average Background
#    - Maintains weighted average of recent frames as background
#    - Very robust, handles gradual lighting changes
#    - Usage:
#      bg = np.zeros_like(gray)
#      cv2.accumulateWeighted(gray, bg, 0.01)
#      diff = cv2.absdiff(gray, cv2.convertScaleAbs(bg))
#
# 3. Grid-Based Motion Detection
#    - Divide frame into cells, check motion per cell
#    - Very robust to lighting, no background model needed
#    - Good for detecting partial movement in frame
#
# 4. Optical Flow (cv2.calcOpticalFlowFarneback)
#    - Tracks actual movement vectors
#    - Most accurate but slowest (~30ms)
#    - Best for complex scenes
#
# CONSIDERATIONS FOR CCTV:
# - Indoor vs outdoor (outdoor needs more robust solution)
# - Fixed camera vs PTZ
# - Day/night cycles (affects background subtraction)
# =============================================================================
