"""Async VLM worker for non-blocking batch processing."""

import asyncio
import threading
from typing import List, Callable, Optional
from dataclasses import dataclass
import time

from .frame_buffer import FrameBuffer, FrameData


@dataclass
class VLMBatch:
    """Batch of frames for VLM processing."""
    frames: List[FrameData]
    enqueue_time: float


class VLMWorker:
    """Async VLM worker - processes frames in background thread."""
    
    def __init__(self, 
                 process_fn: Callable,
                 batch_size: int = 4,
                 min_frames: int = 2,
                 timeout_seconds: float = 3.0):
        """Initialize VLM worker.
        
        Args:
            process_fn: Async function to call with batch frames
            batch_size: Preferred batch size
            min_frames: Minimum frames to send
            timeout_seconds: Max seconds to wait before forcing dispatch
        """
        self.process_fn = process_fn
        self.batch_size = batch_size
        self.min_frames = min_frames
        self.timeout_seconds = timeout_seconds
        
        self._busy = False
        self._lock = threading.Lock()
        self._result_callbacks: List[Callable] = []
        self._running = True
    
    def is_busy(self) -> bool:
        """Check if VLM is currently processing."""
        with self._lock:
            return self._busy
    
    def enqueue(self, batch: List[FrameData]):
        """Enqueue batch for processing (non-blocking).
        
        Args:
            batch: List of frame data to process
        """
        if not batch:
            return
            
        # Run in background thread
        thread = threading.Thread(target=self._process_batch, args=(batch,))
        thread.daemon = True
        thread.start()
    
    def _process_batch(self, batch: List[FrameData]):
        """Process batch in background thread."""
        with self._lock:
            if self._busy:
                return  # Skip if already processing
            self._busy = True
        
        try:
            # Run the async process function in event loop
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                result = loop.run_until_complete(
                    self.process_fn(batch)
                )
                # Notify callbacks
                for callback in self._result_callbacks:
                    try:
                        callback(result, batch)
                    except Exception as e:
                        print(f"VLM callback error: {e}")
            finally:
                loop.close()
        except Exception as e:
            print(f"VLM processing error: {e}")
        finally:
            with self._lock:
                self._busy = False
    
    def add_result_callback(self, callback: Callable):
        """Add callback for VLM results.
        
        Args:
            callback: Function(result, batch) to call on completion
        """
        self._result_callbacks.append(callback)
    
    def stop(self):
        """Stop the worker."""
        self._running = False


class VLMDispatcher:
    """Manages frame buffer and dispatches to VLM worker."""
    
    def __init__(self,
                 vlm_worker: VLMWorker,
                 frame_buffer: FrameBuffer):
        """Initialize dispatcher.
        
        Args:
            vlm_worker: VLM worker instance
            frame_buffer: Global frame buffer
        """
        self.vlm_worker = vlm_worker
        self.frame_buffer = frame_buffer
    
    def should_dispatch(self) -> bool:
        """Check if we should dispatch a batch to VLM.
        
        Returns:
            True if should dispatch
        """
        if self.vlm_worker.is_busy():
            return False
        
        frames = len(self.frame_buffer)
        if frames >= self.vlm_worker.batch_size:
            return True
        
        # Check timeout
        if frames >= self.vlm_worker.min_frames:
            if self.frame_buffer.time_since_last_frame > self.vlm_worker.timeout_seconds:
                return True
        
        return False
    
    def dispatch(self) -> bool:
        """Dispatch batch to VLM if conditions met.
        
        Returns:
            True if dispatched
        """
        if not self.should_dispatch():
            return False
        
        # Determine batch size
        frames = len(self.frame_buffer)
        if frames >= self.vlm_worker.batch_size:
            batch = self.frame_buffer.pop_latest(self.vlm_worker.batch_size)
        else:
            # Send whatever we have (timeout case)
            batch = self.frame_buffer.pop_all()
        
        if batch:
            self.vlm_worker.enqueue(batch)
            return True
        
        return False
