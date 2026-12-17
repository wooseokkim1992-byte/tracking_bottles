"""YOLO bottle and cup detection on Jetson Nano with TensorRT 8.x and PyCUDA."""
import argparse
import time
from collections import deque
from contextlib import closing, suppress
from pathlib import Path

import cv2
import numpy as np

DEFAULT_ENGINE = Path(__file__).resolve().with_name("yolov8n_2class_320_fp16.engine")
LABELS = {0: "bottle", 1: "cup"}
CUP_LABELS = {0: "plastic cup"}


def labels_for_engine(path):
    name = Path(path).name.lower()
    if name.startswith("yolo"):
        return LABELS
    if name.startswith("cup"):
        return CUP_LABELS
    raise RuntimeError(f"Unknown engine {path}: use a yolo or cup filename prefix")


def frames(source):
    if "!" in source:
        cap = cv2.VideoCapture(source, cv2.CAP_GSTREAMER)
    else:
        cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    try:
        if not cap.isOpened():
            raise RuntimeError("Could not open source: " + source)
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("No frame received from " + source)
        while ok:
            yield frame
            ok, frame = cap.read()
        if source.isdigit() or "!" in source:
            raise RuntimeError("Camera stopped sending frames")
    finally:
        cap.release()


def crop(frame, roi):
    if roi is None:
        return frame
    x, y, width, height = roi
    if (min(x, y) < 0 or min(width, height) <= 0 or
            x + width > frame.shape[1] or y + height > frame.shape[0]):
        raise SystemExit(f"ROI {roi} outside frame {frame.shape[1]}x{frame.shape[0]}")
    return frame[y:y + height, x:x + width]


def preprocess(frame, height, width, dtype):
    """Letterbox the BGR frame, then normalize to contiguous RGB NCHW."""
    rows, cols = frame.shape[:2]
    gain = min(width / cols, height / rows)
    w, h = max(1, round(cols * gain)), max(1, round(rows * gain))
    left, top = (width - w) // 2, (height - h) // 2
    if (w, h) != (cols, rows):
        frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
    if (w, h) != (width, height):
        frame = cv2.copyMakeBorder(frame, top, height - h - top, left, width - w - left,
                                   cv2.BORDER_CONSTANT, value=(114, 114, 114))
    blob = np.ascontiguousarray(frame[:, :, ::-1].transpose(2, 0, 1)[None], dtype=dtype)
    blob /= 255.0
    return blob, (w / cols, h / rows, left, top)


def decode(output, transform, shape, conf, iou):
    """Decode raw YOLO [1, 4 + classes, N] and suppress duplicates per class."""
    sx, sy, dx, dy = transform
    rows, cols = shape[:2]
    pred = output[0]
    mask = (pred[4:] > conf).any(axis=0)
    candidates = pred[:, mask].T.astype(np.float32, copy=False)
    if not len(candidates):
        return []
    winners = candidates[:, 4:].argmax(axis=1)
    detections = []
    for class_id in range(pred.shape[0] - 4):
        boxes, scores = [], []
        for row in candidates[winners == class_id]:
            cx, cy, w, h = row[:4]
            score = row[4 + class_id]
            if not np.isfinite(row).all() or w <= 0 or h <= 0:
                continue
            x = int(round((cx - w / 2 - dx) / sx))
            y = int(round((cy - h / 2 - dy) / sy))
            boxes.append([x, y, max(1, int(round(w / sx))), max(1, int(round(h / sy)))])
            scores.append(float(score))
        if not boxes:
            continue
        indices = cv2.dnn.NMSBoxes(boxes, scores, conf, iou)
        for idx in np.asarray(indices).reshape(-1):
            x, y, w, h = boxes[idx]
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(cols - 1, x + w), min(rows - 1, y + h)
            if x2 > x1 and y2 > y1:
                detections.append((x1, y1, x2, y2, scores[idx], class_id))
    return detections


class YoloDetector:
    """Load a trtexec plan once and reuse its context and device buffers."""

    def __init__(self, path, *, autoinit=True):
        if not path.is_file():
            raise RuntimeError("Missing engine: {}. Build it on the Jetson with trtexec (README.md).".format(path))
        self.labels = labels_for_engine(path)
        import tensorrt as trt
        if trt.__version__.split(".")[0] != "8":
            raise RuntimeError("Expected TensorRT 8.x, found " + trt.__version__)
        if autoinit:  # cam_node owns a context on its inference thread.
            import pycuda.autoinit
        import pycuda.driver as cuda

        self.stream = self.done = None
        self.cuda = cuda
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if engine is None:
            raise RuntimeError("Engine load failed. Rebuild it on this Jetson with the installed TensorRT.")
        if engine.has_implicit_batch_dimension or engine.num_bindings != 2:
            raise RuntimeError("Expected two explicit-batch TensorRT bindings")
        self.i = 0 if engine.binding_is_input(0) else 1
        self.o = 1 - self.i
        shapes = [tuple(engine.get_binding_shape(k)) for k in range(2)]
        inp, out = shapes[self.i], shapes[self.o]
        channels = 4 + len(self.labels)
        if (not engine.binding_is_input(self.i) or engine.binding_is_input(self.o)
                or len(inp) != 4 or inp[:2] != (1, 3) or len(out) != 3 or out[:2] != (1, channels)
                or min(inp + out) <= 0):
            raise RuntimeError(
                f"{path.name} selects {self.labels}: expected static [1,3,H,W] -> "
                f"[1,{channels},N], got {inp} -> {out}. Check engine prefix and class count."
            )
        dtypes = {trt.float32: np.float32, trt.float16: np.float16}
        types = [dtypes.get(engine.get_binding_dtype(k)) for k in range(2)]
        if None in types or any(engine.get_binding_format(k) != trt.TensorFormat.LINEAR for k in range(2)):
            raise RuntimeError("Expected linear FP32 or FP16 I/O")
        self.context = engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Could not create a TensorRT execution context")
        self.height, self.width = inp[2:]
        self.dtype = types[self.i]
        self.output = np.empty(out, dtype=types[self.o])
        self.buffers = [cuda.mem_alloc(int(np.prod(s)) * np.dtype(t).itemsize)
                        for s, t in zip(shapes, types)]
        self.bindings = [int(buf) for buf in self.buffers]
        names = ", ".join(f"{name} ({i})" for i, name in self.labels.items())
        print(f"TensorRT {trt.__version__} | {path.name} | {inp} -> {out} | {names}", flush=True)

    def close(self):
        self.done = self.stream = None
        self.context = None
        for buffer in self.buffers:
            buffer.free()
        self.buffers.clear()
        self.engine = None
        self.runtime = None

    def prepare(self, frame):
        return preprocess(frame, self.height, self.width, self.dtype)

    def predict(self, frame, conf, iou, prepared=None, overlap=None):
        """Run one engine at a time. The optional callback may only do CPU work."""
        blob, transform = prepared if prepared is not None else self.prepare(frame)
        # Pageable host arrays require synchronous copies.
        self.cuda.memcpy_htod(self.buffers[self.i], blob)
        if overlap is None:
            if not self.context.execute_v2(self.bindings):
                raise RuntimeError("TensorRT execute_v2 failed")
        else:
            if self.stream is None:
                self.stream = self.cuda.Stream()
                self.done = self.cuda.Event(flags=self.cuda.event_flags.DISABLE_TIMING)
            try:
                if not self.context.execute_async_v2(bindings=self.bindings,
                                                     stream_handle=self.stream.handle):
                    raise RuntimeError("TensorRT execute_async_v2 failed")
                self.done.record(self.stream)
                overlap(self.done)
                self.done.synchronize()
            except BaseException:
                # Even a CPU preprocessing failure must drain outstanding GPU work.
                self.stream.synchronize()
                raise
        self.cuda.memcpy_dtoh(self.output, self.buffers[self.o])
        return decode(self.output, transform, frame.shape, conf, iou)


def preview(frame, detections, stats, labels):
    for x1, y1, x2, y2, score, class_id in detections:
        color = (0, 220, 255) if labels[class_id] == "bottle" else (80, 230, 80)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{labels[class_id]} {score:.2f}", (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    # Put statistics outside the image so the HUD never covers a cup.
    view = cv2.copyMakeBorder(frame, 32, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
    font = cv2.FONT_HERSHEY_SIMPLEX
    width = cv2.getTextSize(stats, font, 1, 1)[0][0]
    scale = min(0.6, max(0.1, (view.shape[1] - 18) / width))
    cv2.putText(view, stats, (9, 22), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imshow("Bottle and cup detection", view)
    return (cv2.waitKey(1) & 255) == ord("q")


def run(args):
    detector = YoloDetector(args.engine)
    total = hits = 0
    score_sum = 0.0
    last_report = time.monotonic()
    samples = deque([last_report], maxlen=11)
    with closing(frames(args.source)) as stream, suppress(KeyboardInterrupt):
        for frame in stream:
            frame = crop(frame, args.roi)
            detections = detector.predict(frame, args.conf, args.iou)
            total += 1
            if detections:
                hits += 1
                score_sum += max(det[4] for det in detections)
            now = time.monotonic()
            samples.append(now)
            fps = (len(samples) - 1) / max(now - samples[0], 1e-9)
            stats = "Frame: {}   FPS: {:.1f}   Objects: {}".format(total, fps, len(detections))
            if total == 1 or now - last_report >= 2:
                print(stats, [(detector.labels[d[5]], round(d[4], 3)) for d in detections], flush=True)
                last_report = now
            if args.show and preview(frame, detections, stats, detector.labels):
                break
    if total:
        mean = "{:.3f}".format(score_sum / hits) if hits else "N/A"
        print("Frames with detections: {}/{} ({:.1%}) | Mean top confidence on detected frames: {}".format(
            hits, total, hits / total, mean))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", "--model", type=Path, default=DEFAULT_ENGINE, help="yolo*.engine: bottle/cup, cup*.engine: plastic cup")
    parser.add_argument("--source", "--video", default="nvarguscamerasrc sensor-id=0 ! nvvidconv ! video/x-raw,width=640,height=480,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false", help="USB index, file or GStreamer pipeline")
    parser.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.conf < 1 or not 0 < args.iou <= 1:
        parser.error("Use 0 <= conf < 1 and 0 < iou <= 1")
    if args.engine.suffix != ".engine":
        parser.error("Build a .engine from ONNX with trtexec first (README.md)")
    try:
        run(args)
    except (ImportError, RuntimeError) as exc:
        raise SystemExit(str(exc))
    finally:
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
