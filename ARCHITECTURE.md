# Architecture

Sleepless Guard is a camera-monitoring pipeline. `SecurityMonitor` coordinates the camera loop, detection, face processing, frame buffering, VLM requests, visualization, and local storage.

## Data flow

1. `SceneMonitor` compares frames and skips the detection pipeline when the scene is idle.
2. `PersonDetector` uses YOLO and ByteTrack to detect people and assign track IDs.
3. If people are detected, the monitor adds a frame to the shared `FrameBuffer` and asks `VLMDispatcher` whether a batch is ready. The buffer records the first active track ID for that frame.
4. `VLMWorker` processes eligible batches in a background thread. `BehaviorAnalyzer` sends frames, optional reference images, and track context to an OpenAI-compatible vLLM endpoint. The prompt requests `NONE`, `MONITOR`, or `ALERT`.
5. `FaceProcessor` separately detects faces with YuNet and compares embeddings against known PNG images using InsightFace. The resulting status is stored in the track context and displayed by the visualizer.
6. `FrameStorage` can save track frames and VLM results when enabled. The checked-in configuration disables this storage by default.

VLM dispatch happens before face processing, independently of the face-recognition result.

## Components

| Component | Responsibility |
| --- | --- |
| `src/monitor.py` | Coordinates the camera loop and components |
| `src/scene_monitor.py` | Detects scene activity using frame differences |
| `src/detector.py` | Detects and tracks people |
| `src/face_processor.py` | Detects faces and compares them with known faces |
| `src/frame_buffer.py` and `src/vlm_worker.py` | Buffer frames and dispatch batches |
| `src/analyzer.py` | Builds requests and interprets VLM responses |
| `src/tracker.py` | Maintains per-person context |
| `src/storage.py` | Writes track frames and analysis results |
| `src/debug_visualizer.py` | Displays the feed and debug information |

Reference images are encoded and kept in memory by the client. The example server enables prefix caching. Consult [README.md](README.md) for setup and [config.yaml](config.yaml) for the available settings.
