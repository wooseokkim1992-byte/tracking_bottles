"""Run from the project directory with python main.py --show."""
import argparse
import json
import time
from collections import deque
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from .falling import FallDetector
else:
    from falling import FallDetector

TRACKER = "ultralytics-tracker.yaml"


def frames(video, cv2):
    if video:
        cap = cv2.VideoCapture(video)
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not cap.isOpened() or not fps > 0:
                raise SystemExit(f"Cannot read video or frame rate: {video}")
            i = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    if not i:
                        raise SystemExit("No decodable frames")
                    break
                yield i / fps, frame
                i += 1
        finally:
            cap.release()
        return

    from picamera2 import Picamera2

    camera = Picamera2()
    try:
        config = camera.create_video_configuration(
            main={"size": (640, 480), "format": "RGB888"},
            controls={"FrameRate": 30}, queue=False
        )
        camera.configure(config)
        camera.start()
        while True:
            request = camera.capture_request()
            try:
                frame = request.make_array("main").copy()
                ts = request.get_metadata()["SensorTimestamp"] / 1e9
            finally:
                request.release()
            yield ts, frame
    finally:
        camera.close()


def run(args):
    import cv2
    from ultralytics import YOLO

    if not Path(args.model).exists():
        raise SystemExit("Model missing. Follow the export step in README.md.")
    model = YOLO(args.model, task="detect")
    detector = FallDetector(args.shelf, args.drop, args.speed)
    count = 0
    start = time.monotonic()
    samples = deque([start], maxlen=11)
    origin = None
    with closing(frames(args.video, cv2)) as stream:
        for frame_no, (now, frame) in enumerate(stream, start=1):
            if origin is None:
                origin = now
            h, w = frame.shape[:2]
            result = model.track(frame, tracker=TRACKER, persist=True, classes=[39, 41],
                                 conf=0.1, imgsz=args.imgsz, device="cpu", verbose=False)[0]
            detector.expire(now)
            if args.show:
                line = round(h * args.shelf)
                cv2.line(frame, (0, line), (w - 1, line), (255, 255, 0), 2)
            boxes = result.boxes
            if boxes is not None and boxes.id is not None:
                for box, idx, cls in zip(boxes.xyxy.tolist(), boxes.id.tolist(), boxes.cls.tolist()):
                    x1, y1, x2, y2 = box
                    key = int(idx)
                    name = result.names[int(cls)]
                    state, vy, event = detector.update(key, now, (y1 + y2) / (2 * h), y2 / h)
                    if event and int(cls) == 39:
                        record = dict(event="bottle_fall", id=key, elapsed_s=round(now-origin, 3),
                                      processed_utc=datetime.now(timezone.utc).isoformat(),
                                      source=args.video or "camera", vy_px_s=round(vy*h))
                        message = json.dumps(record, ensure_ascii=False)
                        print(message, flush=True)
                        with open("events.jsonl", "a", encoding="utf-8") as log:
                            log.write(message + "\n")
                    if args.show:
                        color = (0, 0, 255) if event else (0, 255, 0)
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                        label = f"{name} #{key} {state} {vy*h:.0f}px/s"
                        cv2.putText(frame, label, (int(x1), max(18, int(y1)-5)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            if args.show:
                samples.append(time.monotonic())
                fps = (len(samples) - 1) / max(samples[-1] - samples[0], 1e-9)
                objects = len(boxes) if boxes is not None else 0
                stats = f"Frame: {frame_no}   FPS: {fps:.1f}   Objects: {objects}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                width = cv2.getTextSize(stats, font, 1, 1)[0][0]
                scale = min(0.6, max(0.1, (w - 20) / width))
                cv2.rectangle(frame, (0, 0), (int(width * scale) + 18, 32), (25, 25, 25), -1)
                cv2.putText(frame, stats, (9, 22), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow("Shelf", frame)
                if cv2.waitKey(1) & 255 == ord("q"):
                    break
            count += 1
            elapsed = time.monotonic() - start
            if elapsed >= 2:
                print(f"{count/elapsed:.1f} FPS | {len(detector.tracks)} recent tracks", flush=True)
                count, start = 0, time.monotonic()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="yolo26n_ncnn_model")
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--video", help="constant frame rate video instead of Pi camera")
    parser.add_argument("--show", action="store_true", help="preview with shelf line")
    parser.add_argument("--shelf", type=float, default=0.5, help="shelf Y / frame height")
    parser.add_argument("--drop", type=float, default=0.12, help="minimum drop / frame height")
    parser.add_argument("--speed", type=float, default=0.5, help="minimum frame heights per second")
    args = parser.parse_args()
    if not (0 < args.shelf < 1 and 0 < args.drop < 1 and 0 < args.speed < float("inf")
            and args.imgsz > 0 and args.imgsz % 32 == 0):
        parser.error("Use shelf and drop in (0,1), positive speed and imgsz divisible by 32")
    try:
        run(args)
    except KeyboardInterrupt:
        pass
    finally:
        if args.show:
            import cv2
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
