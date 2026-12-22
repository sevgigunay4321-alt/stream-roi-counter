from pathlib import Path
import cv2
from ultralytics import YOLO

base = Path(__file__).parent
video_path = next(base.glob("sample.*"), None)
if video_path is None:
    raise FileNotFoundError("proje klasorunde sample.* videosu bulunamadi.")

model = YOLO("yolo11n.pt")
cap = cv2.VideoCapture(str(video_path))

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

out = cv2.VideoWriter(
    str(base / "annotated.mp4"),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (w, h),
)

seen_ids = set()
line_y = int(h * 0.6)

while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break

    results = model.track(frame, persist=True, classes=[0], verbose=False)
    cv2.line(frame, (0, line_y), (w, line_y), (0, 255, 255), 2)

    if results and results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.int().cpu().tolist()

        for box, track_id in zip(boxes, ids):
            x1, y1, x2, y2 = map(int, box)
            cy = (y1 + y2) // 2
            if cy >= line_y:
                seen_ids.add(track_id)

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

cap.release()
out.release()
print("Bitti:", base / "annotated.mp4")