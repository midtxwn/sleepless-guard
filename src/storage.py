"""Disk storage for frames and evidence."""

from pathlib import Path
from typing import Optional, Dict
import cv2
import json
from datetime import datetime
import shutil
import time


class FrameStorage:
    """Stores frames for evidence and analysis."""

    def __init__(self,
                 tracks_dir: str = "data/tracks",
                 alerts_dir: str = "data/alerts",
                 monitor_dir: str = "data/monitor",
                 save_interval_seconds: float = 15.0,
                 suspicious_save_interval_seconds: float = 2.0,
                 save_enabled: bool = True):
        """Initialize storage.

        Args:
            tracks_dir: Directory for active person frames
            alerts_dir: Directory for confirmed threats
            monitor_dir: Directory for MONITOR-level observations
            save_interval_seconds: Minimum seconds between saves per track
            suspicious_save_interval_seconds: Save interval when suspicious
            save_enabled: Master switch - when False, nothing is saved to disk
        """
        self.tracks_dir = Path(tracks_dir)
        self.alerts_dir = Path(alerts_dir)
        self.monitor_dir = Path(monitor_dir)
        self.save_interval = save_interval_seconds
        self.suspicious_save_interval = suspicious_save_interval_seconds
        self.save_enabled = save_enabled
        self.last_saved = {}  # track_id -> last save timestamp

        # Only create directories if saving is enabled
        if self.save_enabled:
            self.tracks_dir.mkdir(parents=True, exist_ok=True)
            self.alerts_dir.mkdir(parents=True, exist_ok=True)
            self.monitor_dir.mkdir(parents=True, exist_ok=True)

    def save_frame(self,
                   track_id: int,
                   frame,
                   frame_num: int,
                   face_crop = None,
                   suspicious: bool = False) -> str:
        """Save frame for a tracked person.

        Args:
            track_id: Person's tracking ID
            frame: Full camera frame
            frame_num: Frame counter
            face_crop: Optional cropped face
            suspicious: Use faster save interval if True

        Returns:
            Path to saved frame or face crop, or None if throttled or saving disabled
        """
        # Master kill switch - skip all disk writes
        if not self.save_enabled:
            return None

        # Check throttle - use faster interval if suspicious
        now = time.time()
        last_time = self.last_saved.get(track_id, 0)
        interval = self.suspicious_save_interval if suspicious else self.save_interval
        if now - last_time < interval:
            return None  # Throttled

        self.last_saved[track_id] = now

        # Create track folder
        track_folder = self.tracks_dir / f"track_{track_id}"
        track_folder.mkdir(exist_ok=True)

        # Save full frame
        frame_path = track_folder / f"frame_{frame_num:04d}.jpg"
        cv2.imwrite(str(frame_path), frame)

        # Save face crop if available
        if face_crop is not None and face_crop.size > 0:
            face_path = track_folder / f"face_{frame_num:04d}.jpg"
            cv2.imwrite(str(face_path), face_crop)
            return str(face_path)

        return str(frame_path)

    def save_metadata(self,
                     track_id: int,
                     metadata: dict):
        """Save metadata for a track.

        Args:
            track_id: Person's tracking ID
            metadata: Dictionary of metadata
        """
        # Master kill switch - skip all disk writes
        if not self.save_enabled:
            return

        track_folder = self.tracks_dir / f"track_{track_id}"
        track_folder.mkdir(exist_ok=True)

        meta_path = track_folder / "metadata.json"
        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=2)

    def save_alert(self,
                   track_id: int,
                   analysis: str,
                   is_threat: bool):
        """Move track data to alerts folder if threat confirmed.

        Args:
            track_id: Person's tracking ID
            analysis: Qwen analysis text
            is_threat: Whether this is a confirmed threat
        """
        # Master kill switch - skip all disk writes
        if not self.save_enabled:
            return

        if not is_threat:
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        alert_folder = self.alerts_dir / f"track_{track_id}_{timestamp}"
        alert_folder.mkdir(parents=True, exist_ok=True)

        # Save analysis
        with open(alert_folder / "analysis.txt", "w") as f:
            f.write(analysis)

        # Copy images from track folder
        track_folder = self.tracks_dir / f"track_{track_id}"
        if track_folder.exists():
            shutil.copytree(track_folder, alert_folder, dirs_exist_ok=True)

        print(f"[Track {track_id}] Alert saved to {alert_folder}")

    def save_monitor(self,
                    track_id: int,
                    analysis: str,
                    frames: list = None):
        """Save frame to monitor folder when MONITOR action returned.

        Args:
            track_id: Person's tracking ID
            analysis: Qwen analysis text
            frames: List of numpy arrays (buffered frames)
        """
        # Master kill switch - skip all disk writes
        if not self.save_enabled:
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        monitor_folder = self.monitor_dir / f"track_{track_id}_{timestamp}"
        monitor_folder.mkdir(parents=True, exist_ok=True)

        # Save analysis
        with open(monitor_folder / "analysis.txt", "w") as f:
            f.write(analysis)

        # Save buffered frames
        if frames:
            for i, frame in enumerate(frames):
                frame_path = monitor_folder / f"frame_{i:03d}.jpg"
                cv2.imwrite(str(frame_path), frame)

        print(f"[Track {track_id}] Monitor saved to {monitor_folder} ({len(frames or [])} frames)")

    def save_alert_batch(self, track_ids: list, analysis: str, frames: list):
        """Save batch of frames to alerts folder.

        Args:
            track_ids: List of track IDs in this batch
            analysis: Qwen analysis text
            frames: List of FrameData objects (can be None)
        """
        # Master kill switch - skip all disk writes
        if not self.save_enabled:
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        track_set = "_".join(map(str, set(track_ids)))
        alert_folder = self.alerts_dir / f"batch_{track_set}_{timestamp}"
        alert_folder.mkdir(parents=True, exist_ok=True)

        # Save analysis
        with open(alert_folder / "analysis.txt", "w") as f:
            f.write(analysis)

        # Save metadata
        metadata = {
            'track_ids': list(set(track_ids)),
            'frame_count': len(frames) if frames else 0,
            'timestamp': timestamp
        }
        with open(alert_folder / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        # Save frames
        if frames:
            for i, frame_data in enumerate(frames):
                frame = frame_data.frame if hasattr(frame_data, 'frame') else frame_data
                frame_path = alert_folder / f"frame_{i:03d}.jpg"
                cv2.imwrite(str(frame_path), frame)

        print(f"[ALERT] Saved {len(frames) if frames else 0} frames to {alert_folder}")

    def save_monitor_batch(self, track_ids: list, analysis: str, frames: list):
        """Save batch of frames to monitor folder.

        Args:
            track_ids: List of track IDs in this batch
            analysis: Qwen analysis text
            frames: List of FrameData objects (can be None)
        """
        # Master kill switch - skip all disk writes
        if not self.save_enabled:
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        track_set = "_".join(map(str, set(track_ids)))
        monitor_folder = self.monitor_dir / f"batch_{track_set}_{timestamp}"
        monitor_folder.mkdir(parents=True, exist_ok=True)

        # Save analysis
        with open(monitor_folder / "analysis.txt", "w") as f:
            f.write(analysis)

        # Save metadata
        metadata = {
            'track_ids': list(set(track_ids)),
            'frame_count': len(frames) if frames else 0,
            'timestamp': timestamp
        }
        with open(monitor_folder / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        # Save frames
        if frames:
            for i, frame_data in enumerate(frames):
                frame = frame_data.frame if hasattr(frame_data, 'frame') else frame_data
                frame_path = monitor_folder / f"frame_{i:03d}.jpg"
                cv2.imwrite(str(frame_path), frame)

        print(f"[MONITOR] Saved {len(frames) if frames else 0} frames to {monitor_folder}")

    def cleanup_old_tracks(self, max_age_hours: int = 24):
        """Remove old track folders.

        Args:
            max_age_hours: Maximum age before deletion
        """
        # Master kill switch - skip if saving is disabled
        if not self.save_enabled:
            return

        current_time = datetime.now()

        for track_folder in self.tracks_dir.glob("track_*"):
            if track_folder.is_dir():
                # Check folder modification time
                mtime = datetime.fromtimestamp(track_folder.stat().st_mtime)
                age_hours = (current_time - mtime).total_seconds() / 3600

                if age_hours > max_age_hours:
                    shutil.rmtree(track_folder)
                    print(f"Cleaned up old track: {track_folder.name}")
