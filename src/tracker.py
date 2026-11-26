"""In-memory person tracking and context management."""

from typing import Dict, List, Optional
from dataclasses import dataclass, field
from datetime import datetime
import time


@dataclass
class PersonContext:
    """Context for a tracked person."""
    track_id: int
    first_seen: float
    last_seen: float
    descriptions: List[str] = field(default_factory=list)
    frame_count: int = 0
    status: str = "unknown"  # unknown, whitelisted:name, no_face
    best_face_path: Optional[str] = None
    alert_triggered: bool = False
    last_analysis_time: Optional[float] = None
    recent_frames: List = field(default_factory=list)  # Buffer for suspicious frames
    suspicious: bool = False  # True when MONITOR or ALERT returned
    max_buffer_size: int = 4
    
    @property
    def duration(self) -> float:
        """Total time tracked in seconds."""
        return self.last_seen - self.first_seen
    
    def add_description(self, description: str):
        """Add Qwen analysis result."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.descriptions.append(f"[{timestamp}] {description}")
        # Keep only last 5 descriptions
        if len(self.descriptions) > 5:
            self.descriptions.pop(0)
        self.last_analysis_time = time.time()
    
    def add_frame(self, frame):
        """Add frame to recent buffer."""
        self.recent_frames.append(frame.copy())
        if len(self.recent_frames) > self.max_buffer_size:
            self.recent_frames.pop(0)
    
    def clear_buffer(self):
        """Clear recent frames buffer."""
        self.recent_frames.clear()


class PersonTracker:
    """Manages in-memory context for all tracked persons."""
    
    def __init__(self, max_age_seconds: float = 2.0):
        """Initialize tracker.
        
        Args:
            max_age_seconds: How long to keep context after person disappears
        """
        self.contexts: Dict[int, PersonContext] = {}
        self.max_age = max_age_seconds
        
    def update(self, track_id: int) -> PersonContext:
        """Update or create context for track_id.
        
        Args:
            track_id: Person's tracking ID from ByteTrack
            
        Returns:
            PersonContext for this track_id
        """
        current_time = time.time()
        
        if track_id not in self.contexts:
            # New person
            self.contexts[track_id] = PersonContext(
                track_id=track_id,
                first_seen=current_time,
                last_seen=current_time
            )
        else:
            # Existing person
            self.contexts[track_id].last_seen = current_time
            
        self.contexts[track_id].frame_count += 1
        return self.contexts[track_id]
    
    def cleanup_old_tracks(self, active_track_ids: List[int]):
        """Remove persons no longer detected.
        
        Args:
            active_track_ids: List of currently active track IDs
        """
        current_time = time.time()
        to_remove = []
        
        for track_id, context in self.contexts.items():
            if track_id not in active_track_ids:
                # Check if stale
                if current_time - context.last_seen > self.max_age:
                    to_remove.append(track_id)
                    
        for track_id in to_remove:
            del self.contexts[track_id]
            
    def should_reanalyze(self, track_id: int, interval_seconds: float = 5.0) -> bool:
        """Check if enough time passed since last Qwen analysis.
        
        Args:
            track_id: Person's tracking ID
            interval_seconds: Minimum time between analyses
            
        Returns:
            True if should analyze again
        """
        if track_id not in self.contexts:
            return True
            
        context = self.contexts[track_id]
        if context.last_analysis_time is None:
            return True
            
        time_since_last = time.time() - context.last_analysis_time
        return time_since_last >= interval_seconds
    
    def get_context_history(self, track_id: int) -> List[str]:
        """Get previous Qwen outputs for prompt enrichment.
        
        Args:
            track_id: Person's tracking ID
            
        Returns:
            List of previous descriptions
        """
        if track_id not in self.contexts:
            return []
        return self.contexts[track_id].descriptions
    
    def get_active_tracks(self) -> List[int]:
        """Get list of currently active track IDs."""
        return list(self.contexts.keys())
    
    def get_context(self, track_id: int) -> Optional[PersonContext]:
        """Get context for a specific track."""
        return self.contexts.get(track_id)
