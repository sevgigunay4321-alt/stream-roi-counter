# stream-roi-counter

Real-time RTSP/video object detection and ROI line-crossing counter with FPS/latency metrics and Docker.

## Metrics and Observations

- **Video Read Speed (I/O):** 395 frames in 1.26 s, **314.59 FPS** (~3.2 ms/frame) for `annotated.mp4` — *Note: This measures OpenCV read speed only; model inference time was not measured separately.*
- **Error / False-Positive Note:** Frame-to-frame bounding-box/detection drops and ID continuity breaks were observed during crowded and side-by-side crossings (occlusion).
- **Visual Evidence:** `demo_1.png`, `demo_2.png`
## Setup and Run

### Local (Python)

```bash
git clone [https://github.com/sevgigunay4321-alt/stream-roi-counter.git](https://github.com/sevgigunay4321-alt/stream-roi-counter.git)
cd stream-roi-counter
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
