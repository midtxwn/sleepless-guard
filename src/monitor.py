"""Main security monitor orchestrator."""

import cv2
import time
from typing import Optional, Dict, List
from pathlib import Path
import asyncio

from .detector import PersonDetector, Detection
from .face_processor import FaceProcessor
from .analyzer import BehaviorAnalyzer
from .tracker import PersonTracker, PersonContext
from .storage import FrameStorage
from .debug_visualizer import DebugVisualizer
from .frame_buffer import FrameBuffer, FrameData
from .vlm_worker import VLMWorker, VLMDispatcher
from .scene_monitor import SceneMonitor


class SecurityMonitor:
    """Orchestrates all layers of the security system."""
    
    def __init__(self, config: Optional[Dict] = None, debug: bool = True):
        """Initialize security monitor.
        
        Args:
            config: Configuration dictionary
            debug: Enable debug visualization
        """
        config = config or {}
        
        # Layer 1: Person detection
        self.detector = PersonDetector(
            model_path=config.get('yolo_model', 'yolo26n.pt'),
            conf=config.get('person_confidence', 0.5)
        )
        
        # Layers 2 & 3: Face processing
        self.face_processor = FaceProcessor(
            yunet_model=config.get('yunet_model', 'models/face_detection_yunet_2023mar.onnx'),
            insightface_model_dir=config.get('insightface_model_dir', 'models/insightface_models'),
            whitelist_dir=config.get('whitelist_dir', 'data/whitelist'),
            recognition_threshold=config.get('recognition_threshold', 0.65)
        )
        
        # Layer 4: Behavior analysis
        self.analyzer = BehaviorAnalyzer(
            model=config.get('vlm_model', '/root/.cache/huggingface/Qwen3-VL-2B-Instruct'),
            base_url=config.get('vlm_base_url', 'http://localhost:8000/v1'),
            api_key=config.get('vlm_api_key', 'EMPTY'),
            target_resolution=config.get('target_resolution', 448),
            reference_images=config.get('reference_images', {})
        )
        
        # Tracking & storage
        self.tracker = PersonTracker(
            max_age_seconds=config.get('max_track_age_seconds', 2.0)
        )
        self.storage = FrameStorage(
            tracks_dir=config.get('tracks_dir', 'data/tracks'),
            alerts_dir=config.get('alerts_dir', 'data/alerts'),
            monitor_dir=config.get('monitor_dir', 'data/monitor'),
            save_interval_seconds=config.get('save_interval_seconds', 15.0),
            suspicious_save_interval_seconds=config.get('suspicious_save_interval_seconds', 2.0),
            save_enabled=config.get('save_enabled', True)
        )
        
        # Debug visualization
        self.visualizer = DebugVisualizer(enabled=debug)
        
        # Frame counter
        self.frame_counter = 0
        
        # FPS enforcement
        self.target_fps = config.get('target_fps', 10)
        self.frame_interval = 1.0 / self.target_fps
        self._last_processed_time = 0.0
        
        # VLM settings from config
        self.vlm_batch_size = config.get('vlm_batch_size', 4)
        self.vlm_buffer_size = config.get('vlm_buffer_size', 20)
        self.vlm_timeout = config.get('vlm_timeout_seconds', 3.0)
        self.vlm_min_frames = config.get('vlm_min_frames', 2)
        
        # Scene monitoring (motion detection)
        self.scene_monitor = SceneMonitor(
            threshold=config.get('scene_motion_threshold', 15),
            min_changed_pixels=config.get('scene_min_changed_pixels', 500),
            enabled=config.get('scene_monitoring', True)
        )
        self.scene_idle_fps = config.get('scene_idle_fps', 2)
        self._scene_was_active = True  # Track previous state for transition logging
        
        # Global frame buffer for VLM
        self.frame_buffer = FrameBuffer(max_size=self.vlm_buffer_size)
        
        # VLM worker with async processing
        async def vlm_process_fn(batch: List[FrameData]):
            frames = [fd.frame for fd in batch]
            track_ids = [fd.track_id for fd in batch]
            primary_track = max(set(track_ids), key=track_ids.count) if track_ids else 0
            
            ctx = self.tracker.get_context(primary_track)
            history = self.tracker.get_context_history(primary_track)
            duration = ctx.duration if ctx else 0
            
            action, analysis = self.analyzer.analyze_batch(
                frames=frames,
                track_id=primary_track,
                context_history=history,
                track_duration=duration
            )
            return action, analysis, batch
        
        self.vlm_worker = VLMWorker(
            process_fn=vlm_process_fn,
            batch_size=self.vlm_batch_size,
            min_frames=self.vlm_min_frames,
            timeout_seconds=self.vlm_timeout
        )
        
        # Add result callback
        self.vlm_worker.add_result_callback(self._handle_vlm_result)
        
        # VLM dispatcher
        self.vlm_dispatcher = VLMDispatcher(
            vlm_worker=self.vlm_worker,
            frame_buffer=self.frame_buffer
        )
        
        # Logging state
        self._last_logged_yolo_tracks = set()
        self._last_logged_status = {}
        
    def _handle_vlm_result(self, result, batch: List[FrameData]):
        """Handle VLM result callback.
        
        Args:
            result: Tuple of (action, analysis, batch)
            batch: Frame data that was processed
        """
        action, analysis, frames = result
        
        # Get track IDs from batch
        track_ids = [fd.track_id for fd in frames]
        unique_tracks = set(track_ids)
        
        # Log result
        print(f"[VLM] Result: {action}")
        print(f"[VLM] Full analysis:\n{analysis}")
        print("-" * 50)
        
        # Handle based on action
        if action == "ALERT":
            # Save ALL buffer to alerts
            all_frames = self.frame_buffer.get_all()
            if all_frames:
                self.storage.save_alert_batch(track_ids, analysis, all_frames)
            print(f"[VLM] 🚨 ALERT SAVED ({len(unique_tracks)} tracks)")
            
        elif action == "MONITOR":
            # Save ALL buffer to monitor
            all_frames = self.frame_buffer.get_all()
            if all_frames:
                self.storage.save_monitor_batch(track_ids, analysis, all_frames)
            print(f"[VLM] 👁️ MONITOR SAVED ({len(unique_tracks)} tracks)")
            
        else:
            # NONE - clear buffer
            self.frame_buffer.clear()
            print(f"[VLM] NONE - buffer cleared")
    
    def process_frame(self, frame) -> Optional[str]:
        """Process single frame through all layers.
        
        Args:
            frame: Camera frame (BGR format)
            
        Returns:
            'quit' if user pressed Q, None otherwise
        """
        self.frame_counter += 1
        
        # Check for scene activity (motion detection)
        has_activity = self.scene_monitor.has_activity(frame)
        
        if not has_activity:
            # No motion - skip everything
            if self._scene_was_active:
                print("[Scene] Scene idle - pausing pipeline")
            self._scene_was_active = False
            return None
        
        # Activity detected
        if not self._scene_was_active:
            print("[Scene] Motion detected - running full pipeline")
        self._scene_was_active = True
        
        # Layer 1: Detect persons
        detections = self.detector.detect(frame)
        current_tracks = {d.track_id for d in detections}
        new_tracks = current_tracks - self._last_logged_yolo_tracks
        if new_tracks:
            print(f"[YOLO] New person(s) detected: {sorted(new_tracks)}")
        active_tracks = [d.track_id for d in detections]
        
        # Update tracker
        self.tracker.cleanup_old_tracks(active_tracks)
        
        # Clean up logging state for removed tracks
        self._last_logged_yolo_tracks = current_tracks
        removed_tracks = set(self._last_logged_status.keys()) - current_tracks
        for t in removed_tracks:
            self._last_logged_status.pop(t, None)
        
        # Push frame to global buffer (for all detections)
        if detections:
            # Push one frame per detection (or just push once per frame)
            self.frame_buffer.push(frame, active_tracks[0] if active_tracks else 0)
        
        # VLM dispatch check - non-blocking
        self.vlm_dispatcher.dispatch()
        
        # Process each detected person for face processing (not VLM)
        for detection in detections:
            self._process_face(detection, frame)
        
        # Update visualizer
        contexts = {k: v for k, v in self.tracker.contexts.items()}
        performance = {'qwen_status': 'busy' if self.vlm_worker.is_busy() else 'idle', 'scene': 'active'}
        result = self.visualizer.show_frame(
            frame, 
            detections, 
            contexts,
            performance
        )
        
        return result
    
    def _process_face(self, detection: Detection, frame):
        """Process face for a detection.
        
        Args:
            detection: Detection result from YOLO
            frame: Full camera frame
        """
        track_id = detection.track_id
        bbox = detection.bbox
        
        # Update context
        context = self.tracker.update(track_id)
        
        # Face check
        if self._last_logged_status.get(track_id) != detection.track_id:
            print(f"[Face] Processing track {track_id}...")
        
        status, face_crop = self.face_processor.process_person(frame, bbox)
        
        # Only log status changes
        if self._last_logged_status.get(track_id) != status:
            print(f"[Face] Track {track_id} status: {status}")
            self._last_logged_status[track_id] = status
        
        context.status = status
        
        # Save frame to disk (use faster interval if suspicious)
        self.storage.save_frame(
            track_id, 
            frame, 
            self.frame_counter, 
            face_crop,
            suspicious=context.suspicious
        )
    
    def run(self, camera_id: int = 0):
        """Main processing loop.
        
        Args:
            camera_id: Camera device ID
        """
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print(f"Error: Could not open camera {camera_id}")
            return
            
        print("=" * 50)
        print("SLEEPLESS GUARD - Security Monitor")
        print("=" * 50)
        print(f"Camera: {camera_id}")
        print(f"Target FPS: {self.target_fps}")
        print(f"Scene monitoring: {'ON' if self.scene_monitor.enabled else 'OFF'}")
        print(f"Debug visualization: {'ON' if self.visualizer.enabled else 'OFF'}")
        print(f"VLM batch size: {self.vlm_batch_size}")
        print(f"VLM buffer size: {self.vlm_buffer_size}")
        print("Press 'Q' to quit, 'P' to pause, 'S' to save frame")
        print("=" * 50)
        
        paused = False
        
        try:
            while True:
                if not paused:
                    ret, frame = cap.read()
                    if not ret:
                        print("Error: Could not read frame")
                        break
                    
                    # FPS enforcement - skip if too soon
                    current_time = time.time()
                    delta = current_time - self._last_processed_time
                    if delta < self.frame_interval:
                        sleep_time = self.frame_interval - delta
                        time.sleep(sleep_time)
                        continue
                    self._last_processed_time = current_time
                    
                    # Process frame
                    result = self.process_frame(frame)
                    
                    if result == 'quit':
                        break
                    elif result == 'pause':
                        paused = not paused
                        print("Paused" if paused else "Resumed")
                    elif result == 'save':
                        self.visualizer.save_frame(frame)
                else:
                    # When paused, just wait for key
                    key = cv2.waitKey(100) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord('p'):
                        paused = False
                        print("Resumed")
                        
        except KeyboardInterrupt:
            print("\nStopping...")
        finally:
            cap.release()
            self.visualizer.close()
            print("Monitor stopped")
    
    def cleanup(self):
        """Cleanup resources."""
        self.vlm_worker.stop()
        self.visualizer.close()
