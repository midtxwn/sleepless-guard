"""Debug visualization with OpenCV GUI."""

import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple
import time
from datetime import datetime


class DebugVisualizer:
    """Real-time visualization for debugging."""
    
    def __init__(self, enabled: bool = True, window_name: str = "Sleepless Guard - Debug"):
        """Initialize visualizer.
        
        Args:
            enabled: Whether to show visualization
            window_name: OpenCV window name
        """
        self.enabled = enabled
        self.window_name = window_name
        self.frame_count = 0
        self.start_time = time.time()
        self.last_fps_time = time.time()
        self.fps = 0
        
        # Color scheme
        self.colors = {
            'person': (0, 255, 0),      # Green
            'face': (255, 0, 0),        # Blue
            'unknown': (0, 0, 255),     # Red
            'whitelisted': (0, 255, 255), # Yellow
            'text': (255, 255, 255),    # White
            'alert': (0, 0, 255)        # Red
        }
        
        if self.enabled:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            
    def show_frame(self, 
                   frame: np.ndarray, 
                   detections: List,
                   contexts: Dict = None,
                   performance: Dict = None):
        """Display frame with overlays.
        
        Args:
            frame: Camera frame to display
            detections: List of Detection objects
            contexts: Dictionary of track_id -> PersonContext
            performance: Performance metrics
        """
        if not self.enabled:
            return
            
        self.frame_count += 1
        display_frame = frame.copy()
        h, w = display_frame.shape[:2]
        
        # Calculate FPS
        current_time = time.time()
        if current_time - self.last_fps_time >= 1.0:
            self.fps = self.frame_count / (current_time - self.start_time)
            self.last_fps_time = current_time
        
        # Draw detections
        for det in detections:
            self._draw_detection(display_frame, det, contexts)
        
        # Draw info panel
        self._draw_info_panel(display_frame, detections, contexts, performance)
        
        # Show frame
        cv2.imshow(self.window_name, display_frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            return 'quit'
        elif key == ord('p'):
            return 'pause'
        elif key == ord('s'):
            return 'save'
            
        return None
    
    def _draw_detection(self, 
                       frame: np.ndarray, 
                       detection,
                       contexts: Dict = None):
        """Draw bounding box and info for a detection."""
        x1, y1, x2, y2 = detection.bbox
        track_id = detection.track_id
        
        # Determine color based on status
        color = self.colors['person']
        label = f"ID:{track_id}"
        
        if contexts and track_id in contexts:
            context = contexts[track_id]
            if context.status.startswith("whitelisted"):
                color = self.colors['whitelisted']
                name = context.status.split(":")[1]
                label = f"ID:{track_id} ✓ {name}"
            elif context.status == "unknown":
                color = self.colors['unknown']
                label = f"ID:{track_id} ? {context.duration:.0f}s"
            elif context.alert_triggered:
                color = self.colors['alert']
                label = f"ID:{track_id} 🚨 ALERT"
        
        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Draw label background
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        cv2.rectangle(frame, 
                     (x1, y1 - label_size[1] - 10), 
                     (x1 + label_size[0], y1), 
                     color, -1)
        
        # Draw label text
        cv2.putText(frame, label, (x1, y1 - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['text'], 2)
    
    def _draw_info_panel(self, 
                        frame: np.ndarray,
                        detections: List,
                        contexts: Dict,
                        performance: Dict):
        """Draw information panel overlay."""
        h, w = frame.shape[:2]
        
        # Create overlay for semi-transparent background
        overlay = frame.copy()
        panel_x = 10
        panel_y = 10
        panel_w = 300
        panel_h = 120 + len(detections) * 20
        
        cv2.rectangle(overlay, 
                     (panel_x, panel_y), 
                     (panel_x + panel_w, panel_y + panel_h), 
                     (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Draw text
        y_offset = panel_y + 25
        line_height = 20
        
        # Header
        cv2.putText(frame, "SLEEPLESS GUARD - DEBUG", 
                   (panel_x + 10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors['text'], 2)
        y_offset += line_height + 5
        
        # FPS and performance
        fps_text = f"FPS: {self.fps:.1f}"
        cv2.putText(frame, fps_text, 
                   (panel_x + 10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['text'], 1)
        y_offset += line_height
        
        # Person count
        person_text = f"Persons: {len(detections)}"
        cv2.putText(frame, person_text, 
                   (panel_x + 10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['text'], 1)
        y_offset += line_height
        
        # Qwen status
        if performance:
            qwen_status = performance.get('qwen_status', 'idle')
            qwen_text = f"Qwen: {qwen_status}"
            cv2.putText(frame, qwen_text, 
                       (panel_x + 10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['text'], 1)
            y_offset += line_height
        
        # Active tracks summary
        if contexts:
            y_offset += 5
            cv2.putText(frame, "Active Tracks:", 
                       (panel_x + 10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['text'], 1)
            y_offset += line_height
            
            for track_id, context in list(contexts.items())[-3:]:  # Show last 3
                status_icon = "✓" if context.status.startswith("whitelisted") else "?"
                track_text = f"  ID:{track_id} {status_icon} {context.duration:.0f}s"
                cv2.putText(frame, track_text, 
                           (panel_x + 10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.colors['text'], 1)
                y_offset += line_height - 2
        
        # Controls hint
        hint_y = h - 20
        hint_text = "[Q]uit  [P]ause  [S]ave frame"
        cv2.putText(frame, hint_text, 
                   (10, hint_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)
    
    def log(self, message: str, track_id: Optional[int] = None):
        """Print debug message with optional track ID prefix.
        
        Args:
            message: Message to print
            track_id: Optional track ID for prefix
        """
        timestamp = datetime.now().strftime("%H:%M:%S")
        prefix = f"[Track {track_id}] " if track_id else ""
        print(f"[{timestamp}] {prefix}{message}")
    
    def close(self):
        """Close visualization window."""
        if self.enabled:
            try:
                cv2.destroyWindow(self.window_name)
            except cv2.error:
                pass
            
    def save_frame(self, frame: np.ndarray, filename: Optional[str] = None):
        """Save current frame to disk.
        
        Args:
            frame: Frame to save
            filename: Optional filename, auto-generated if None
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"debug_frame_{timestamp}.jpg"
        
        cv2.imwrite(filename, frame)
        self.log(f"Saved frame: {filename}")
