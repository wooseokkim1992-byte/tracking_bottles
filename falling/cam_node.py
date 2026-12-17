"""Jetson MQTT camera node. Run from falling/ with common.py and config.json
in this directory or in ../edge-system/. ROI coordinates are source pixels.
MQTT zones and event boxes are normalized to the transmitted ROI image.

    python cam_node.py --name cam1 --engine yolov26_480x640_fp16.engine --show
    python cam_node.py --source 0 --model yolov8n.pt --watch person --imgsz 320
"""
import argparse
import base64
import sys
from collections import deque
import time
from contextlib import closing
from pathlib import Path
from queue import Empty, SimpleQueue

import cv2

if __package__:
    from . import main as vision
else:
    import main as vision


CSI = ("nvarguscamerasrc sensor-id=0 ! nvvidconv ! "
       "video/x-raw,width=640,height=480,format=BGRx ! videoconvert ! "
       "video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="cam1")
    p.add_argument("--engine", "--model", type=Path, default=vision.DEFAULT_ENGINE,
                   help="yolo*.engine (bottle/cup), cup*.engine (plastic cup), or Ultralytics .pt")
    p.add_argument("--source", "--video", default="csi",
                   help="csi (default), USB index, video file or GStreamer pipeline")
    p.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--max-age-ms", type=int, help=argparse.SUPPRESS)
    p.add_argument("--show", action="store_true")
    p.add_argument("--imgsz", type=int, default=320, help="Only for .pt models")
    p.add_argument("--watch", nargs="+", help="Default: engine labels or person (.pt)")
    p.add_argument("--need", type=int, default=2)
    p.add_argument("--miss", type=int, default=5)
    args = p.parse_args(argv)
    if args.engine.suffix not in (".engine", ".pt"):
        p.error("Use a .engine or .pt file")
    if not 0 <= args.conf < 1 or not 0 < args.iou <= 1:
        p.error("Use 0 <= conf < 1 and 0 < iou <= 1")
    if args.max_age_ms is not None:
        print("--max-age-ms is ignored for synchronous inference", file=sys.stderr)
    if min(args.need, args.miss, args.imgsz) < 1:
        p.error("Use positive need, miss and imgsz")
    if args.roi and (min(args.roi[:2]) < 0 or min(args.roi[2:]) <= 0):
        p.error("ROI needs nonnegative X,Y and positive W,H")
    if args.source == "csi":
        args.source = CSI
    args.auto_watch = args.watch is None
    if args.auto_watch:
        try:
            args.watch = default_watch(args.engine)
        except RuntimeError as exc:
            p.error(str(exc))
    args.watch = list(dict.fromkeys(args.watch))
    return args


def default_watch(path):
    if path.suffix == ".engine":
        return list(vision.labels_for_engine(path).values())
    return ["person"]


def load_mqtt():
    here = Path(__file__).resolve().parent
    if not (here / "common.py").is_file():
        here = here.parent / "edge-system"
    if not (here / "common.py").is_file():
        raise RuntimeError("Place common.py and config.json alongside cam_node.py or in ../edge-system")
    sys.path.insert(0, str(here))
    try:
        import common
        return common
    finally:
        sys.path.pop(0)


def temperature():
    try:
        return round(int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000, 1)
    except (OSError, ValueError):
        return 0.0


def in_zone(box, zone):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return zone[0] <= cx <= zone[2] and zone[1] <= cy <= zone[3]


class Detector:
    """Use main.py's detector and its CUDA context on the calling thread."""
    def __init__(self, path, args):
        self.path = path
        self.args = args
        if path.suffix == ".engine":
            self.model = vision.YoloDetector(path)
        elif path.suffix == ".pt":
            from ultralytics import YOLO
            self.model = YOLO(str(path))
        else:
            raise ValueError("Expected .engine or .pt")

    def predict(self, image, conf):
        if self.path.suffix == ".engine":
            h, w = image.shape[:2]
            boxes = self.model.predict(image, conf, self.args.iou)
            return tuple((self.model.labels[k], float(score),
                          [round(x1/w, 4), round(y1/h, 4), round(x2/w, 4), round(y2/h, 4)])
                         for x1, y1, x2, y2, score, k in boxes)
        result = self.model.predict(image, imgsz=self.args.imgsz, conf=conf,
                                    iou=self.args.iou, verbose=False)[0]
        return tuple((self.model.names[int(k)], float(score), [round(v, 4) for v in box])
                     for box, score, k in zip(result.boxes.xyxyn.tolist(),
                                              result.boxes.conf.tolist(), result.boxes.cls.tolist()))


class CameraNode:
    def __init__(self, args, mqtt):
        self.args = args
        self.mqtt = mqtt
        self.auto_watch = args.auto_watch
        self.commands = SimpleQueue()
        self.state = dict(conf=args.conf, watch=args.watch, zone=[0, 0, 1, 1], model=str(args.engine))
        self.seen, self.gone, self.since = {}, {}, {}
        self.count = 0
        self.last_status = None

    def topic(self, kind):
        return self.mqtt.topic(self.args.name, kind)

    def on_message(self, topic, payload):
        cmd = self.mqtt.unpack(payload)
        if isinstance(cmd, dict):
            self.commands.put(cmd)

    def apply_commands(self):
        while True:
            try:
                cmd = self.commands.get_nowait()
            except Empty:
                return
            changes = cmd.get("set", {})
            new = self.state.copy()
            if isinstance(changes, dict):
                conf = changes.get("conf")
                if isinstance(conf, (float, int)) and 0 <= conf < 1:
                    new["conf"] = conf
                watch = changes.get("watch")
                if isinstance(watch, list) and all(isinstance(v, str) for v in watch):
                    self.auto_watch = False
                    new["watch"] = list(dict.fromkeys(watch))
                zone = changes.get("zone")
                if (isinstance(zone, list) and len(zone) == 4
                        and all(isinstance(v, (float, int)) and 0 <= v <= 1 for v in zone)
                        and zone[0] < zone[2] and zone[1] < zone[3]):
                    new["zone"] = zone
            if isinstance(cmd.get("model"), str) and cmd["model"] != new["model"]:
                try:
                    path = Path(cmd["model"])
                    if path.name != cmd["model"] or not path.is_file():
                        raise ValueError("Use an existing model filename in the working directory")
                    replacement = Detector(path, self.args)
                except Exception as exc:
                    print(f"Model change failed: {exc}")
                else:
                    self.detector = replacement
                    new["model"] = str(path)
                    if self.auto_watch:
                        new["watch"] = default_watch(path)
                    self.last_status = None
            if new["zone"] != self.state["zone"] or new["model"] != self.state["model"]:
                self.seen.clear()
                self.gone.clear()
                self.since.clear()
            for label in set(self.state["watch"]) - set(new["watch"]):
                for counters in (self.seen, self.gone, self.since):
                    counters.pop(label, None)
            self.state = new

    def events(self, image, boxes, latency_ms, now):
        for label in self.state["watch"]:
            hits = [(score, box) for name, score, box in boxes
                    if name == label and in_zone(box, self.state["zone"])]
            self.seen[label] = self.seen.get(label, 0) + 1 if hits else 0
            self.gone[label] = 0 if hits else self.gone.get(label, 0) + 1
            if label not in self.since and self.seen[label] >= self.args.need:
                score, box = max(hits)
                ok, snap = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not ok:
                    continue
                self.since[label] = now
                event = dict(kind="enter", conf=round(score, 3), box=box, count=len(hits),
                             infer_ms=round(latency_ms),
                             image=base64.b64encode(snap.tobytes()).decode())
            elif label in self.since and self.gone[label] >= self.args.miss:
                event = dict(kind="leave", dwell=round(now - self.since.pop(label), 1))
            else:
                continue
            self.count += 1
            event.update(id=f"{self.args.name}-{int(now)}-{self.count:04d}",
                         cam=self.args.name, label=label, ts=round(now, 3))
            self.client.publish(self.topic("event"), self.mqtt.pack(event), qos=1)
            print(event["kind"], label, event["id"], flush=True)

    def capture(self):
        total = hits = 0
        score_sum = 0.0
        last_report = time.monotonic()
        samples = deque([last_report], maxlen=11)
        with closing(vision.frames(self.args.source)) as stream:
            for image in stream:
                self.apply_commands()
                frame = vision.crop(image, self.args.roi)
                start = time.monotonic()
                boxes = self.detector.predict(frame, self.state["conf"])
                end = time.monotonic()
                latency_ms = (end - start) * 1000
                samples.append(end)
                fps = (len(samples) - 1) / max(end - samples[0], 1e-9)
                total += 1
                if boxes:
                    hits += 1
                    score_sum += max(score for _, score, _ in boxes)
                # The JPEG, event and preview always describe the same ROI.
                now = time.time()
                self.events(frame, boxes, latency_ms, now)
                if self.last_status is None or end - self.last_status >= 5:
                    self.last_status = end
                    status = dict(self.state, cam=self.args.name, online=True, count=len(boxes),
                                  fps=round(fps, 1), infer_ms=round(latency_ms),
                                  temp=temperature(), present=sorted(self.since), ts=round(now, 3))
                    self.client.publish(self.topic("status"), self.mqtt.pack(status), qos=1, retain=True)
                stats = f"Frame: {total}   FPS: {fps:.1f}   Objects: {len(boxes)}"
                if total == 1 or end - last_report >= 2:
                    print(stats, [(name, round(score, 3)) for name, score, _ in boxes], flush=True)
                    last_report = end
                if self.display(frame.copy(), boxes, stats):
                    break
        if total:
            mean = f"{score_sum/hits:.3f}" if hits else "N/A"
            print(f"Frames with detections: {hits}/{total} ({hits/total:.1%}) | "
                  f"Mean top confidence on detected frames: {mean}")

    def display(self, image, boxes, stats):
        h, w = image.shape[:2]
        state = self.state
        x, y, right, bottom = state["zone"]
        cv2.rectangle(image, (int(x*w), int(y*h)), (int(right*w)-1, int(bottom*h)-1), (0, 215, 255), 1)
        for label, score, box in boxes:
            hit = label in state["watch"] and in_zone(box, state["zone"])
            color = (60, 200, 60) if hit else (150, 150, 150)
            p1 = (int(box[0]*w), int(box[1]*h))
            cv2.rectangle(image, p1, (int(box[2]*w), int(box[3]*h)), color, 2)
            cv2.putText(image, f"{label} {score:.2f}", (p1[0], max(16, p1[1]-5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        font = cv2.FONT_HERSHEY_SIMPLEX
        # Keep dashboard zone coordinates aligned with the ROI (no header padding).
        dashboard = cv2.resize(image, (480, 360))
        cv2.putText(dashboard, stats, (6, 350), font, .45, (255, 255, 255), 1, cv2.LINE_AA)
        ok, jpeg = cv2.imencode(".jpg", dashboard, [cv2.IMWRITE_JPEG_QUALITY, 60])
        if ok:
            self.client.publish(self.topic("frame"), jpeg.tobytes(), qos=0)
        if self.args.show:
            view = cv2.copyMakeBorder(image, 32, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
            width = cv2.getTextSize(stats, font, 1, 1)[0][0]
            scale = min(0.6, max(0.1, (w - 18) / width))
            cv2.putText(view, stats, (9, 22), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(self.args.name, view)
            return cv2.waitKey(1) & 255 == ord("q")
        return False

    def serve(self):
        offline = self.mqtt.pack({"cam": self.args.name, "online": False})
        self.client = self.mqtt.connect(self.args.name, self.on_message,
                                        [self.topic("cmd"), self.mqtt.topic("all", "cmd")],
                                        (self.topic("status"), offline))
        try:
            self.detector = Detector(self.args.engine, self.args)
            self.capture()
        except KeyboardInterrupt:
            pass
        finally:
            self.detector = None
            self.client.publish(self.topic("status"), offline, qos=1, retain=True)
            self.client.disconnect()
            self.client.loop_stop()
            if self.args.show:
                cv2.destroyAllWindows()


if __name__ == "__main__":
    args = parse_args()
    try:
        CameraNode(args, load_mqtt()).serve()
    except (ImportError, RuntimeError) as exc:
        raise SystemExit(str(exc))
