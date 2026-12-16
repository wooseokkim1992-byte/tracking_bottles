"""Detect cups in Pi camera frames or a video file."""
import argparse
import time
from collections import deque
from contextlib import closing
from pathlib import Path

import yaml
DEFAULT_MODEL = Path(__file__).resolve().with_name("yolo26n_ncnn_model")
DEFAULT_SIZE = 416
DATA = DEFAULT_MODEL.with_name("data.yaml")


def normalize(name):
    return " ".join(name.casefold().replace("_", " ").replace("-", " ").split())


def target_classes(names, data=DATA):
    config = yaml.safe_load(data.read_text(encoding="utf-8"))
    labels = config.get("names") if isinstance(config, dict) else None
    if not isinstance(labels, (dict, list)) or not labels:
        raise SystemExit(f"Missing or invalid names in {data}")
    labels = list(labels.values()) if isinstance(labels, dict) else labels
    if not all(isinstance(label, str) and label.strip() for label in labels):
        raise SystemExit(f"Invalid class label in {data}")
    allowed = {normalize(label) for label in labels}
    # Match by name because IDs differ between the custom and COCO models.
    cup_terms = {"cup", "cups", "mug", "mugs", "teacup", "teacups", "tumbler", "tumblers", "컵", "머그컵", "텀블러"}
    return [idx for idx, label in names.items()
            if normalize(label) in allowed or normalize(label).split()[-1] in cup_terms]


def frames(video, cv2):
    if video:
        cap = cv2.VideoCapture(video)
        try:
            ok, frame = cap.read()
            if not ok:
                raise SystemExit(f"Cannot read video: {video}")
            while ok:
                yield frame
                ok, frame = cap.read()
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
            yield camera.capture_array("main")
    finally:
        camera.close()


def run(args):
    import cv2
    from ultralytics import YOLO

    if not Path(args.model).exists():
        raise SystemExit(f"Model missing: {args.model}. Copy yolo26n_ncnn_model next to main.py or use --model yolo26n.pt.")
    model = YOLO(args.model, task="detect")
    classes = target_classes(model.names)
    if not classes:
        raise SystemExit(f"No matching classes in {model.names}")
    print(f"Model: {args.model} | Targets: {[(i, model.names[i]) for i in classes]}")
    last_report = time.monotonic()
    samples = deque([last_report], maxlen=11)
    with closing(frames(args.video, cv2)) as stream:
        for frame_no, frame in enumerate(stream, start=1):
            result = model.predict(frame, classes=classes, conf=args.conf, imgsz=args.imgsz,
                                   device="cpu", verbose=False)[0]
            boxes = result.boxes
            objects = len(boxes) if boxes is not None else 0
            now = time.monotonic()
            samples.append(now)
            fps = (len(samples) - 1) / max(now - samples[0], 1e-9)
            if frame_no == 1 or now - last_report >= 2:
                labels = [f"{result.names[int(c)]} {score:.2f}"
                          for c, score in zip(boxes.cls.tolist(), boxes.conf.tolist())] if objects else []
                print(f"Frame: {frame_no} FPS: {fps:.1f} Objects: {objects}", ", ".join(labels), flush=True)
                last_report = now
            if args.show:
                frame = result.plot(line_width=2, conf=True)
                w = frame.shape[1]
                stats = f"Frame: {frame_no}   FPS: {fps:.1f}   Objects: {objects}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                width = cv2.getTextSize(stats, font, 1, 1)[0][0]
                scale = min(0.6, max(0.1, (w - 20) / width))
                cv2.rectangle(frame, (0, 0), (int(width * scale) + 18, 32), (25, 25, 25), -1)
                cv2.putText(frame, stats, (9, 22), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow("Cup detection", frame)
                if cv2.waitKey(1) & 255 == ord("q"):
                    break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--imgsz", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--video", help="video path instead of Pi camera")
    parser.add_argument("--show", action="store_true", help="preview detections")
    parser.add_argument("--conf", type=float, default=0.25, help="minimum confidence (default 0.25)")
    args = parser.parse_args()
    if not 0 < args.conf <= 1 or args.imgsz <= 0 or args.imgsz % 32:
        parser.error("Use confidence in (0, 1] and a positive image size divisible by 32")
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
