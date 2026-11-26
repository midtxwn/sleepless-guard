"""Layer 4: vLLM-based behavior analysis with reference image caching."""

import base64
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np
from openai import OpenAI
from PIL import Image

logger = logging.getLogger(__name__)


class BehaviorAnalyzer:
    """vLLM-based behavior analysis with automatic encoder caching for reference images.
    
    Uses Qwen3-VL via vLLM for vision-language understanding.
    Leverages vLLM's automatic encoder caching to avoid re-encoding
    reference images after the first request.
    
    Reference images (background, normal, suspicious) are sent with every
    request and cached by vLLM after first encoding.
    
    Alert Policy:
    - ALERT is raised only once per track_id
    - Flag resets when track disappears for > max_track_age_seconds (2.0s)
    - This prevents spam while allowing re-entry alerts
    """
    
    def __init__(
        self,
        model: str = "/root/.cache/huggingface/Qwen3-VL-2B-Instruct",
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        target_resolution: int = 448,
        reference_images: Optional[Dict[str, str]] = None,
    ):
        """Initialize vLLM analyzer.
        
        Args:
            model: Model name (must match vLLM served model)
            base_url: vLLM OpenAI-compatible API endpoint
            api_key: API key (vLLM doesn't require one, use "EMPTY")
            target_resolution: Image resize target for model
            reference_images: Dict mapping names to image paths
                Example: {"background": "ref/background.jpg", ...}
        """
        self.model = model
        self.target_resolution = target_resolution
        
        # Initialize OpenAI client pointing to vLLM server
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        
        # Load reference images and cache their base64 encoding
        self.reference_base64 = self._load_and_cache_reference_images(reference_images or {})
        
        # System prompt (invariant, cached via APC)
        self.system_prompt = self._build_system_prompt()
        
        # Track first request for caching demonstration
        self.first_request = True
        
        logger.info(f"[VLLM] Initialized analyzer with model: {model}")
        logger.info(f"[VLLM] Reference images cached: {list(self.reference_base64.keys())}")
    
    def _load_and_cache_reference_images(self, ref_config: Dict[str, str]) -> Dict[str, str]:
        """Load reference images from disk and cache their base64 encoding.
        
        Args:
            ref_config: Dictionary mapping names to file paths
            
        Returns:
            Dictionary of base64-encoded image strings
        """
        base64_cache = {}
        for name, path in ref_config.items():
            try:
                if Path(path).exists():
                    img = Image.open(path).convert("RGB")
                    img = self._resize_image(img)
                    base64_str = self._pil_to_base64(img)
                    base64_cache[name] = base64_str
                    logger.info(f"[VLLM] Loaded and cached reference image: {name} ({img.size})")
                else:
                    logger.warning(f"[VLLM] Reference image not found: {path}")
            except Exception as e:
                logger.error(f"[VLLM] Error loading {name}: {e}")
        
        return base64_cache
    
    def _build_system_prompt(self) -> str:
        """Build the invariant system prompt.
        
        This prompt is cached via vLLM's APC and reused for all requests.
        """
        return """You are a security camera AI analyzing video frames for threats.

Your task is to analyze the provided images and determine if there is a security threat.

IMAGES STRUCTURE (pay close attention to labels):
- REFERENCE 1 - EMPTY SCENE: Baseline image with NO people (for comparison)
- REFERENCE 2 - NORMAL: Person with visible face, relaxed posture, non-threatening
- REFERENCE 3 - SUSPICIOUS: Hidden face, tense posture, or concerning behavior
- CURRENT FRAME 1 of N: Video sequence showing behavior over time (multiple frames)

BINARY DECISION RULE - Follow exactly:

CAN YOU SEE THE PERSON'S FACE?
→ YES (face clearly visible, can identify person): ACTION = NONE
→ NO (face hidden, obscured, covered): ACTION = ALERT

EXAMPLES:
- Face visible (no hood/mask): NONE ✓
- Hood over head but face visible: NONE ✓
- Hood pulled up over face: ALERT ✓
- Mask covering face: ALERT ✓
- Face blurred/obscured: ALERT ✓
- Scarf covering face: ALERT ✓
- Face clearly visible: NONE ✓

CONTEXT: Use REFERENCE images to help determine if face is visible or hidden.

Output format:
DESCRIPTION: What you see in current video sequence - specifically describe the face
FACE_VISIBILITY: YES or NO
ACTION: NONE | MONITOR | ALERT
REASON: Brief explanation"""
    
    def analyze(
        self,
        frame: np.ndarray,
        track_id: int,
        context_history: List[str],
        track_duration: float,
    ) -> Tuple[str, str]:
        """Analyze behavior with temporal context.
        
        Args:
            frame: Current frame to analyze
            track_id: Person tracking ID
            context_history: Previous VLM outputs for this person
            track_duration: How long person has been tracked (seconds)
            
        Returns:
            Tuple of (action, analysis_text)
            action: "NONE" | "MONITOR" | "ALERT"
            analysis_text: Full VLM response
        """
        return self.analyze_batch([frame], track_id, context_history, track_duration)
    
    def analyze_batch(
        self,
        frames: List[np.ndarray],
        track_id: int,
        context_history: List[str],
        track_duration: float,
    ) -> Tuple[str, str]:
        """Analyze batch of frames with reference images.
        
        Sends reference images (cached by vLLM) + current frames.
        First request encodes references, subsequent requests use cache.
        
        Args:
            frames: List of frames to analyze
            track_id: Primary track ID
            context_history: Previous outputs
            track_duration: How long tracked
            
        Returns:
            Tuple of (action, analysis_text)
        """
        # Build user prompt with context (without images)
        user_prompt = self._build_user_prompt(
            len(frames), track_id, track_duration, context_history
        )
        
        # Build content list with EXPLICIT labels for each image
        # This ensures VLM understands which are references vs current frame
        content_list: list = []
        
        # Add context text first
        content_list.append({"type": "text", "text": user_prompt})
        
        # Reference Image 1: EMPTY SCENE
        if "background" in self.reference_base64:
            content_list.append({
                "type": "text", 
                "text": "REFERENCE 1 - EMPTY SCENE (baseline, no people):"
            })
            content_list.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{self.reference_base64['background']}"}
            })
        
        # Reference Image 2: NORMAL BEHAVIOR
        if "normal" in self.reference_base64:
            content_list.append({
                "type": "text", 
                "text": "REFERENCE 2 - NORMAL (person with visible face, relaxed, non-threatening):"
            })
            content_list.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{self.reference_base64['normal']}"}
            })
        
        # Reference Image 3: SUSPICIOUS BEHAVIOR
        if "suspicious" in self.reference_base64:
            content_list.append({
                "type": "text", 
                "text": "REFERENCE 3 - SUSPICIOUS (hidden face, tense posture, concerning):"
            })
            content_list.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{self.reference_base64['suspicious']}"}
            })
        
        # Current frame(s) - clearly labeled as a SEQUENCE
        num_frames = len(frames)
        for i, frame in enumerate(frames):
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            pil_img = self._resize_image(pil_img)
            frame_b64 = self._pil_to_base64(pil_img)
            
            content_list.append({
                "type": "text", 
                "text": f"CURRENT FRAME {i+1} of {num_frames} (video sequence showing behavior over time):"
            })
            content_list.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{frame_b64}"}
            })
        
        try:
            # Log first request (shows caching is working)
            if self.first_request:
                logger.info("[VLLM] First request - encoding reference images...")
            
            # Call vLLM via OpenAI-compatible API
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": self.system_prompt,
                    },
                    {
                        "role": "user",
                        "content": content_list,
                    },
                ],
                max_tokens=256,
                temperature=0.1,  # Low temperature for consistent decisions
            )
            
            if self.first_request:
                logger.info("[VLLM] First request complete - reference images now cached!")
                self.first_request = False
            
            analysis = response.choices[0].message.content.strip()
            action = self._extract_action(analysis)
            
            return action, analysis
            
        except Exception as e:
            logger.error(f"[VLLM] Error analyzing track {track_id}: {e}")
            return "MONITOR", f"VLM error - defaulting to MONITOR: {e}"
    
    def _build_user_prompt(
        self, num_frames: int, track_id: int, duration: float, context_history: List[str]
    ) -> str:
        """Build user prompt with temporal context."""
        prompt = f"""ANALYSIS REQUEST:
Track ID: {track_id}
Duration tracked: {duration:.1f}s
Frames in sequence: {num_frames}

"""
        
        if context_history:
            prompt += "Previous observations for this track:\n"
            for i, ctx in enumerate(context_history[-5:], 1):  # Last 5 observations
                prompt += f"- {ctx}\n"
            
            # Check if ALERT was previously triggered
            recent_alerts = [ctx for ctx in context_history[-5:] if "ALERT" in ctx.upper()]
            if recent_alerts:
                prompt += f"\n⚠️ WARNING: This track has previously triggered ALERT. Current situation may be same threat. Consider MONITOR instead of re-ALERTing if behavior unchanged.\n"
        
        prompt += "\nAnalyze the CURRENT FRAMES (video sequence) and provide your decision."
        return prompt
    
    def _extract_action(self, analysis: str) -> str:
        """Extract action from VLM response.
        
        Looks for "ACTION: X" pattern, falls back to keyword search.
        Defaults to MONITOR on parse failure.
        
        Args:
            analysis: VLM's full response
            
        Returns:
            Action: "NONE" | "MONITOR" | "ALERT"
        """
        upper = analysis.upper()
        
        # Look for explicit ACTION: pattern
        if "ACTION: ALERT" in upper:
            return "ALERT"
        elif "ACTION: MONITOR" in upper:
            return "MONITOR"
        elif "ACTION: NONE" in upper:
            return "NONE"
        
        # Fallback: check last line or full text
        lines = analysis.strip().split("\n")
        last_line = lines[-1].upper() if lines else ""
        
        if "ALERT" in last_line:
            return "ALERT"
        elif "MONITOR" in last_line:
            return "MONITOR"
        elif "NONE" in last_line:
            return "NONE"
        
        # Default to MONITOR on any parse failure
        logger.warning(f"[VLLM] Could not parse action from: {analysis[:100]}...")
        return "MONITOR"
    
    def _resize_image(self, img: Image.Image) -> Image.Image:
        """Resize image to target resolution."""
        w, h = img.size
        if h > w:
            new_h = self.target_resolution
            new_w = int(w * self.target_resolution / h)
        else:
            new_w = self.target_resolution
            new_h = int(h * self.target_resolution / w)
        return img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    
    def _pil_to_base64(self, img: Image.Image) -> str:
        """Convert PIL Image to base64 string."""
        import io
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=85)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")
