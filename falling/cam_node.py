"""Jetson MQTT camera node. Run from falling/ with common.py and config.json
in this directory or in ../edge-system/. ROI coordinates are source pixels.
MQTT zones and event boxes are normalized to the transmitted ROI image.
Live capture publishes the latest preview even while inference is busy.
Events use the original inference image. Local files process every frame.

    python cam_node.py --name cam1 --engine yolov26_480x640_fp16.engine --show
    python cam_node.py --source 0 --model yolov8n.pt --watch person --imgsz 320
"""
import argparse
import base64
import sys
from collections import deque
import time
import threading
from dataclasses import dataclass
from enum import Enum, auto
from contextlib import closing
from pathlib import Path
from queue import Empty, SimpleQueue
from typing import Optional

import cv2
import numpy as np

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
    p.add_argument("--max-age-ms", type=int, default=250, help="Hide stale live overlays after N ms")
    p.add_argument("--sync", action="store_true", help="Use synchronous TensorRT for comparison")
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
    if args.max_age_ms < 0:
        p.error("Use nonnegative max-age-ms")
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


class BufferState(Enum):
    NOTHING = auto()
    WRITING = auto()
    READY = auto()
    INFERRING = auto()


class FrameBuffer:
    """Two ordinary NumPy slots. Queue only metadata, never pixel arrays."""

    def __init__(self):
        self.condition = threading.Condition()
        self.slots = None
        self.states = [BufferState.NOTHING] * 2
        self.ready = deque()
        self.dropped = 0
        self.closed = False
        self.cancelled = False
        self.finished = 0

    def put(self, number, captured, image) -> Optional[bool]:
        """Return True on admission, False on overload, None on shutdown."""
        if self.slots is None:
            self.slots = np.empty((2,) + image.shape, dtype=image.dtype)
        if image.shape != self.slots.shape[1:] or image.dtype != self.slots.dtype:
            raise RuntimeError("Camera format changed. Restart with a fixed resolution.")
        with self.condition:
            if self.closed:
                return None
            if BufferState.NOTHING not in self.states:
                self.dropped += 1
                return False
            index = self.states.index(BufferState.NOTHING)
            self.states[index] = BufferState.WRITING
        try:
            np.copyto(self.slots[index], image)
        except BaseException:
            with self.condition:
                self.states[index] = BufferState.NOTHING
            raise
        with self.condition:
            if self.closed:
                self.states[index] = BufferState.NOTHING
                return None
            self.states[index] = BufferState.READY
            self.ready.append((index, number, captured))
            self.condition.notify_all()
            return True

    def take(self, gpu_done=None):
        # Only one consumer. Never hold the camera lock across a CUDA call.
        if gpu_done is not None:
            while not gpu_done.query():
                with self.condition:
                    if self.ready:
                        break
                    if self.closed:
                        return None
                    self.condition.wait(timeout=0.002)
            else:
                return None
        with self.condition:
            self.condition.wait_for(lambda: self.closed or self.ready)
            if not self.ready:
                return None
            index, number, captured = self.ready.popleft()
            self.states[index] = BufferState.INFERRING
            return index, number, captured, self.slots[index]

    def release(self, index, completed=None):
        with self.condition:
            if self.states[index] is not BufferState.INFERRING:
                raise RuntimeError("Slot is not owned by inference")
            self.states[index] = BufferState.NOTHING
            if completed is not None:
                self.finished = completed
            self.condition.notify_all()

    def wait_for_result(self, number):
        with self.condition:
            self.condition.wait_for(lambda: self.closed or self.finished >= number)
            return self.finished >= number

    def close(self, drain=False):
        with self.condition:
            self.closed = True
            if not drain:
                self.cancelled = True
                while self.ready:
                    index, _, _ = self.ready.popleft()
                    self.states[index] = BufferState.NOTHING
            self.condition.notify_all()


@dataclass(frozen=True)
class Prediction:
    state: dict
    boxes: tuple
    snapshot: Optional[np.ndarray]
    latency_ms: float
    fps: float
    ended: float
    timestamp: float


class MqttOutbox:
    """Drop-oldest FIFO for predictions plus one latest preview. No lock during I/O."""
    LIMIT = 4

    def __init__(self):
        self.condition = threading.Condition()
        self.predictions = deque()
        self.dropped = 0
        self.preview = None
        self.closed = False

    def submit(self, prediction):
        with self.condition:
            if self.closed:
                return
            if len(self.predictions) >= self.LIMIT:
                self.predictions.popleft()
                self.dropped += 1
            self.predictions.append(prediction)
            self.condition.notify_all()

    def offer(self, image, stats, recording):
        # The camera reuses its display array immediately after returning.
        preview = (image.copy(), stats)
        with self.condition:
            if recording:
                self.condition.wait_for(lambda: self.closed or self.preview is None)
            if not self.closed:
                self.preview = preview
                self.condition.notify_all()

    def take(self):
        with self.condition:
            self.condition.wait_for(lambda: self.closed or self.predictions or self.preview)
            if not self.predictions and self.preview is None:
                return None
            result = self.predictions.popleft() if self.predictions else None
            preview, self.preview = self.preview, None
            self.condition.notify_all()
            return result, preview

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()


class BoxBuffer:
    """Fixed display storage. MQTT receives uncapped boxes for retained predictions."""
    CAPACITY = 100

    def __init__(self, state):
        # Store references to class names so .pt models can use arbitrary labels.
        self.data = np.empty(self.CAPACITY, dtype=[
            ("label", object), ("score", np.float32), ("box", np.float64, (4,))
        ])
        self.count = self.number = 0
        self.captured = self.fps = self.latency = 0.0
        self.state = state

    def write(self, boxes, number, captured, fps, latency, state):
        self.count = len(boxes)
        for i, box in enumerate(boxes):
            self.data[i] = box
        self.number, self.captured = number, captured
        self.fps, self.latency, self.state = fps, latency, state

    def poll(self, shared, lock):
        if not lock.acquire(blocking=False):
            return False
        try:
            if shared.number == self.number:
                return False
            n = shared.count
            np.copyto(self.data[:n], shared.data[:n])
            self.count, self.number = n, shared.number
            self.captured, self.fps = shared.captured, shared.fps
            self.latency, self.state = shared.latency, shared.state
            return True
        finally:
            lock.release()

    def visible(self, number, now, max_age_ms):
        if self.number != number and (now - self.captured) * 1000 > max_age_ms:
            return self.data[:0]
        return self.data[:self.count]


def open_cuda():
    import pycuda.driver as cuda
    cuda.init()
    # Use the same primary context as PyTorch when switching between .pt and .engine.
    context = cuda.Device(0).retain_primary_context()
    context.push()
    return context


class Detector:
    """Use main.py's detector and its CUDA context on the calling thread."""
    def __init__(self, path, args):
        self.path = path
        self.args = args
        if path.suffix == ".engine":
            self.model = vision.YoloDetector(path, autoinit=False)
        elif path.suffix == ".pt":
            from ultralytics import YOLO
            self.model = YOLO(str(path))
        else:
            raise ValueError("Expected .engine or .pt")

    def close(self):
        if self.path.suffix == ".engine":
            self.model.close()
        self.model = None

    def predict(self, image, conf, prepared=None, overlap=None):
        if self.path.suffix == ".engine":
            h, w = image.shape[:2]
            if self.args.sync:
                boxes = self.model.predict(image, conf, self.args.iou)
            else:
                boxes = self.model.predict(image, conf, self.args.iou, prepared, overlap)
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
        self.event_state = self.state
        self.outbox = MqttOutbox()
        self.mqtt_ready = threading.Event()
        self.mqtt_error = None
        self.frames = FrameBuffer()
        self.prefetched = None
        source = args.source
        self.recording = not source.isdigit() and "!" not in source and Path(source).is_file()
        self.box_lock = threading.Lock()
        self.results = BoxBuffer(self.state)
        self.cache = BoxBuffer(self.state)
        self.dashboard = np.empty((360, 480, 3), dtype=np.uint8)
        self.ready = threading.Event()
        self.detector = self.cuda_context = self.error = None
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
                    replacement = self.load_detector(path)
                except Exception as exc:
                    print(f"Model change failed: {exc}")
                else:
                    if self.detector is not None:
                        self.detector.close()
                    self.detector = replacement
                    new["model"] = str(path)
                    if self.auto_watch:
                        new["watch"] = default_watch(path)
            self.state = new

    def events(self, image, boxes, latency_ms, now):
        for label in self.event_state["watch"]:
            hits = [(score, box) for name, score, box in boxes
                    if name == label and in_zone(box, self.event_state["zone"])]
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

    def publish_prediction(self, result):
        # Read the configuration that produced this result, even after a model switch.
        state = result.state
        previous = self.event_state
        if state is not previous:
            if state["model"] != previous["model"]:
                self.last_status = None
            if state["zone"] != previous["zone"] or state["model"] != previous["model"]:
                self.seen.clear()
                self.gone.clear()
                self.since.clear()
            for label in set(previous["watch"]) - set(state["watch"]):
                for counters in (self.seen, self.gone, self.since):
                    counters.pop(label, None)
            self.event_state = state

        self.events(result.snapshot, result.boxes, result.latency_ms, result.timestamp)
        if self.last_status is None or result.ended - self.last_status >= 5:
            self.last_status = result.ended
            status = dict(state, cam=self.args.name, online=True, count=len(result.boxes),
                          fps=round(result.fps, 1), infer_ms=round(result.latency_ms),
                          temp=temperature(), present=sorted(self.since), ts=round(result.timestamp, 3))
            self.client.publish(self.topic("status"), self.mqtt.pack(status), qos=1, retain=True)

    def publish_frame(self, image, stats):
        dashboard = cv2.resize(image, (480, 360), dst=self.dashboard)
        self.draw_stats(dashboard, stats, 330, 20, .45)
        ok, jpeg = cv2.imencode(".jpg", dashboard, [cv2.IMWRITE_JPEG_QUALITY, 60])
        if ok:
            self.client.publish(self.topic("frame"), jpeg.tobytes(), qos=0)

    def mqtt_worker(self):
        try:
            offline = self.mqtt.pack({"cam": self.args.name, "online": False})
            self.client = self.mqtt.connect(self.args.name, self.on_message,
                                            [self.topic("cmd"), self.mqtt.topic("all", "cmd")],
                                            (self.topic("status"), offline))
            try:
                self.mqtt_ready.set()
                while True:
                    batch = self.outbox.take()
                    if batch is None:
                        break
                    result, preview = batch
                    if result is not None:
                        self.publish_prediction(result)
                    if preview is not None:
                        self.publish_frame(*preview)
            finally:
                try:
                    self.client.publish(self.topic("status"), offline, qos=1, retain=True)
                finally:
                    try:
                        self.client.disconnect()
                    finally:
                        self.client.loop_stop()
        except BaseException as exc:
            self.mqtt_error = f"{type(exc).__name__}: {exc}"
            self.frames.close()
        finally:
            self.outbox.close()
            self.mqtt_ready.set()

    def load_detector(self, path):
        if path.suffix == ".engine" and self.cuda_context is None:
            self.cuda_context = open_cuda()
        return Detector(path, self.args)

    def infer(self):
        """Own CUDA, model changes and inference on this thread."""
        try:
            self.detector = self.load_detector(self.args.engine)
            self.ready.set()
            self.process_frames()
        except BaseException as exc:
            # Do not transfer a traceback holding GPU resources across threads.
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                if self.prefetched is not None:
                    self.frames.release(self.prefetched[0][0])
                    self.prefetched = None
                if self.detector is not None:
                    self.detector.close()
                    self.detector = None
            except Exception as exc:
                self.error = self.error or f"Detector cleanup: {exc}"
            finally:
                try:
                    if self.cuda_context is not None:
                        try:
                            self.cuda_context.pop()
                        finally:
                            self.cuda_context.detach()
                except Exception as exc:
                    self.error = self.error or f"CUDA cleanup: {exc}"
                self.frames.close()
                self.ready.set()

    def prefetch(self, gpu_done):
        """Prepare at most one live frame without touching active device buffers."""
        if self.recording:
            return
        item = self.frames.take(gpu_done)
        if item is None:
            return
        try:
            started = time.monotonic()
            prepared = self.detector.model.prepare(item[3])
            self.prefetched = (item, self.detector, prepared, time.monotonic() - started)
        except BaseException:
            self.frames.release(item[0])
            raise

    def process_frames(self):
        total = hits = 0
        score_sum = 0.0
        samples = deque([time.monotonic()], maxlen=11)
        while True:
            if self.prefetched is None:
                item = self.frames.take()
                if item is None:
                    break
                owner, prepared, prep_seconds = None, None, 0.0
            else:
                item, owner, prepared, prep_seconds = self.prefetched
                self.prefetched = None
                if self.frames.cancelled:
                    self.frames.release(item[0])
                    break
            index, number, captured, frame = item
            completed = None
            try:
                self.apply_commands()
                # An MQTT model switch can change the input shape or dtype.
                if owner is not self.detector:
                    prepared, prep_seconds = None, 0.0
                start = time.monotonic()
                boxes = self.detector.predict(frame, self.state["conf"], prepared, self.prefetch)
                end = time.monotonic()
                latency_ms = (prep_seconds + end - start) * 1000
                samples.append(end)
                fps = (len(samples) - 1) / max(end - samples[0], 1e-9)
                total += 1
                if boxes:
                    hits += 1
                    score_sum += max(score for _, score, _ in boxes)

                # Limit the overlay only. Keep all boxes for the zone and MQTT counts.
                overlay = boxes
                if len(boxes) > BoxBuffer.CAPACITY:
                    overlay = sorted(boxes, key=lambda b: b[1], reverse=True)[:BoxBuffer.CAPACITY]
                with self.box_lock:
                    self.results.write(overlay, number, captured, fps, latency_ms, self.state)

                # MQTT may still need the unannotated ROI after this slot is reused.
                snapshot = frame.copy() if boxes else None
                result = Prediction(self.state, boxes, snapshot, latency_ms, fps, end, time.time())
                completed = number
            finally:
                self.frames.release(index, completed)
            self.outbox.submit(result)
        if total:
            mean = f"{score_sum/hits:.3f}" if hits else "N/A"
            print(f"Frames with detections: {hits}/{total} ({hits/total:.1%}) | "
                  f"Mean top confidence on detected frames: {mean}")

    def capture(self):
        # Local recordings wait for inference on every frame.
        source = self.args.source
        recording = self.recording
        samples = deque(maxlen=11)
        last_report = None
        display_image = None
        cache = self.cache
        with closing(vision.frames(source)) as stream:
            for number, image in enumerate(stream, 1):
                captured = time.monotonic()
                frame = vision.crop(image, self.args.roi)
                if self.frames.put(number, captured, frame) is None:
                    break
                if recording and not self.frames.wait_for_result(number):
                    break
                cache.poll(self.results, self.box_lock)
                now = time.monotonic()
                boxes = cache.visible(number, now, self.args.max_age_ms)
                samples.append(captured)
                fps = (len(samples) - 1) / max(captured - samples[0], 1e-9)
                stats = f"Frame: {number}  FPS: {fps:.1f}  Infer: {cache.fps:.1f}  Objects: {len(boxes)}"
                drops = f"Camera Dropped: {self.frames.dropped}  MQTT Dropped: {self.outbox.dropped}"
                if last_report is None or now - last_report >= 2:
                    age = f"{(now-cache.captured)*1000:.0f}ms" if cache.number else "waiting"
                    print(stats, f"ID: {cache.number} Age: {age}", drops,
                          [(name, round(float(score), 3)) for name, score, _ in boxes], flush=True)
                    last_report = now
                if display_image is None:
                    display_image = np.empty_like(frame)
                np.copyto(display_image, frame)
                if self.display(display_image, boxes, (stats, drops), recording):
                    break
            else:
                return True
        return False

    @staticmethod
    def draw_stats(image, lines, y, spacing, max_scale):
        font = cv2.FONT_HERSHEY_SIMPLEX
        width = max(cv2.getTextSize(line, font, 1, 1)[0][0] for line in lines)
        scale = min(max_scale, max(.1, (image.shape[1] - 16) / width))
        for line in lines:
            cv2.putText(image, line, (8, y), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
            y += spacing

    def display(self, image, boxes, stats, recording):
        h, w = image.shape[:2]
        state = self.cache.state
        x, y, right, bottom = state["zone"]
        cv2.rectangle(image, (int(x*w), int(y*h)), (int(right*w)-1, int(bottom*h)-1), (0, 215, 255), 1)
        for label, score, box in boxes:
            hit = label in state["watch"] and in_zone(box, state["zone"])
            color = (60, 200, 60) if hit else (150, 150, 150)
            p1 = (int(box[0]*w), int(box[1]*h))
            cv2.rectangle(image, p1, (int(box[2]*w), int(box[3]*h)), color, 2)
            cv2.putText(image, f"{label} {score:.2f}", (p1[0], max(16, p1[1]-5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        self.outbox.offer(image, stats, recording)
        if self.args.show:
            view = cv2.copyMakeBorder(image, 56, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
            self.draw_stats(view, stats, 21, 24, .6)
            cv2.imshow(self.args.name, view)
            return cv2.waitKey(1) & 255 == ord("q")
        return False

    def serve(self):
        publisher = threading.Thread(target=self.mqtt_worker, name="MQTT")
        worker = threading.Thread(target=self.infer, name="Inference")
        publisher.start()
        try:
            self.mqtt_ready.wait()
            if not self.mqtt_error:
                worker.start()
                drain = False
                try:
                    self.ready.wait()
                    if not self.error:
                        drain = self.capture()
                finally:
                    self.frames.close(drain=drain)
                    worker.join()
        except KeyboardInterrupt:
            pass
        finally:
            # No more producers. Flush queued results before the retained offline status.
            self.outbox.close()
            publisher.join()
            if self.args.show:
                cv2.destroyAllWindows()
        if self.mqtt_error:
            raise RuntimeError("MQTT failed: " + self.mqtt_error)
        if self.error:
            raise RuntimeError("Inference failed: " + self.error)


if __name__ == "__main__":
    args = parse_args()
    try:
        CameraNode(args, load_mqtt()).serve()
    except (ImportError, RuntimeError) as exc:
        raise SystemExit(str(exc))
