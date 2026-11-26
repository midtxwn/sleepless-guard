# Sleepless Guard

<p align="center">
  <img src="docs/demo.gif" alt="Sleepless Guard concept demo" width="600"/>
</p>

Sleepless Guard is a camera-monitoring project that combines person tracking, face recognition, and vision-language analysis. It was inspired by the idea of looking after my grandmother's house and built to explore multimodal models for continuous monitoring.

## How it works

1. A motion detector checks the camera feed for activity.
2. YOLO detects people and ByteTrack assigns track IDs.
3. Frames with detections enter a buffer for background VLM analysis. The current prompt focuses on whether a face is visible and requests an `ALERT`, `MONITOR`, or `NONE` response.
4. YuNet and InsightFace separately check detected faces against optional reference images of known people. Recognition status is shown in the debug view; it does **not** currently prevent VLM analysis.
5. When storage is enabled, the application can save track frames and VLM results locally.

The VLM request can include optional reference images and track context. The client keeps encoded reference images in memory, and the provided vLLM configuration enables prefix caching; any server-side caching benefit depends on the server and workload.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the components and data flow.

## Setup

The project requires Python 3.10 or newer, a camera, the model files below, and a separate vLLM server with sufficient resources for the selected vision-language model. GPU and memory needs depend on the model and deployment. The pinned dependencies reflect the original environment, including CPU-specific PyTorch packages, and may need adjustment for a different platform.

```bash
git clone https://github.com/midtxwn/sleepless-guard.git
cd sleepless-guard
python -m venv cctv_env
```

Activate the environment with `cctv_env\Scripts\activate` on Windows or `source cctv_env/bin/activate` on Linux/macOS, then install dependencies:

```bash
pip install -r requirements.txt
```

### Models and vLLM

| Component | Configuration | Purpose |
| --- | --- | --- |
| YOLO26n | `yolo_model` | Person detection and tracking |
| YuNet | `yunet_model` | Face detection |
| InsightFace `buffalo_l` | `insightface_model_dir` | Face recognition |
| Qwen3-VL | `vlm_model` and `vlm_base_url` | Vision-language analysis through vLLM |

Place the YOLO and YuNet model files at their configured paths. YuNet is loaded directly from disk; it is not downloaded by this project. InsightFace manages its model files under its configured root. The model files and local data are not included in the repository.

Start a compatible vLLM server separately and set `vlm_base_url` and `vlm_model` in `config.yaml` to match its endpoint and served model name. The checked-in configuration and [Docker Compose file](docker/vllm-server/docker-compose.yml) use a local model path inside the server container. The Compose configuration expects model files under `docker/vllm-server/models/` and an NVIDIA GPU runtime. Adapt the paths and server settings to your environment.

### Optional images

- Add PNG files with known faces to `data/whitelist/`; the filename becomes the displayed name.
- Add `background.jpg`, `normal.jpg`, and `suspicious.jpg` to `data/reference/` for VLM context, or change their paths in `config.yaml`. Missing reference images are skipped. `capture_references.py` provides a camera-based capture helper.

## Usage

```bash
python main.py
python main.py --camera 0 --config config.yaml
python main.py --no-debug --whitelist data/whitelist
```

In the debug window, `Q` quits, `P` pauses or resumes, and `S` saves the current frame. These controls depend on the visualization window being active.

Edit [config.yaml](config.yaml) for detection thresholds, camera settings, VLM options, reference images, and storage paths. `save_enabled` is **false** in the checked-in configuration; set it to `true` to enable track and alert storage. The debug window's manual frame-save control writes separately from this storage setting.

## Project layout

| Path | Purpose |
| --- | --- |
| `main.py` | Command-line entry point |
| `src/` | Monitoring, detection, tracking, VLM, and storage components |
| `config.yaml` | Runtime configuration |
| `capture_references.py` | Optional reference image capture |
| `docker/vllm-server/` | Example vLLM server configuration |

## License and acknowledgments

Released under the [MIT License](LICENSE). Built using [Ultralytics YOLO](https://ultralytics.com/), [OpenCV](https://opencv.org/), [InsightFace](https://insightface.ai/), [Qwen](https://qwenlm.github.io/), and [vLLM](https://vllm.ai/).
