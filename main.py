import csv
from datetime import datetime
import json
from pathlib import Path
import time

import cv2
from ultralytics import YOLO

base = Path(__file__).parent
video_path = next(base.glob("sample.*"), None)
if video_path is None:
    raise FileNotFoundError("proje klasorunde sample.* videosu bulunamadi.")

model = YOLO("yolo11n.pt")
cap = cv2.VideoCapture(str(video_path))
if not cap.isOpened():
    raise RuntimeError(f"Video acilamadi: {video_path}")

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
if w <= 0 or h <= 0:
    cap.release()
    raise RuntimeError("Gecersiz video boyutlari (w/h <= 0).")

fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

out = cv2.VideoWriter(
    str(base / "annotated.mp4"),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (w, h),
)

seen_ids = set()
events = []
line_y = int(h * 0.6)
line_y = max(0, min(h - 1, line_y))

frame_idx = 0
start_time = time.perf_counter()

while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break

    frame_idx += 1
    results = model.track(frame, persist=True, classes=[0], verbose=False)
    cv2.line(frame, (0, line_y), (w, line_y), (0, 255, 255), 2)

    if results and results[0].boxes is not None and results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.int().cpu().tolist()
        confs = (
            results[0].boxes.conf.cpu().tolist()
            if results[0].boxes.conf is not None
            else [None] * len(ids)
        )

        for box, track_id, conf in zip(boxes, ids, confs):
            x1, y1, x2, y2 = map(int, box)
            cy = (y1 + y2) // 2
            if cy >= line_y and track_id not in seen_ids:
                seen_ids.add(track_id)
                events.append(
                    {
                        "timestamp": datetime.now().isoformat(timespec="seconds"),
                        "frame": frame_idx,
                        "object_id": track_id,
                        "cy": cy,
                        "line_y": line_y,
                        "conf": round(float(conf), 3) if conf is not None else None,
                    }
                )

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
            cv2.putText(
                frame,
                f"ID:{track_id}",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 200, 0),
                2,
            )

    cv2.putText(
        frame,
        f"Count: {len(seen_ids)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
    )
    out.write(frame)

elapsed = time.perf_counter() - start_time
cap.release()
out.release()

summary = {
    "source": video_path.name,
    "model": "yolo11n.pt",
    "resolution": f"{w}x{h}",
    "line_y": line_y,
    "total_frames": frame_idx,
    "elapsed_sec": round(elapsed, 2),
    "avg_fps": round(frame_idx / max(elapsed, 1e-6), 2),
    "total_count": len(seen_ids),
}

summary_path = base / "summary.json"
events_path = base / "events.csv"

with open(summary_path, "w", encoding="utf-8") as f:
    json.dump({"summary": summary, "events": events}, f, indent=2, ensure_ascii=False)

with open(events_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f, fieldnames=["timestamp", "frame", "object_id", "cy", "line_y", "conf"]
    )
    writer.writeheader()
    writer.writerows(events)

print("Bitti:", base / "annotated.mp4")
print("Ozet:", summary_path)
print("Log:", events_path)