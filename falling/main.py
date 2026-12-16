"""YOLOv8n plastic cup detection on Jetson Nano with TensorRT 8.2."""
import argparse
import time
from collections import deque
from contextlib import closing, suppress
from pathlib import Path

import yaml
DEFAULT_MODEL = Path(__file__).resolve().with_name("best.onnx")
DEFAULT_SIZE = 320
DATA = DEFAULT_MODEL.with_name("data.yaml")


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
    """Single-class YOLOv8 head [1,5,N]. The fifth channel is the class score."""
    sx, sy, dx, dy = transform
    rows, cols = shape[:2]
    pred = output[0].T
    candidates = pred[pred[:, 4] > conf].astype(np.float32)
    boxes, scores = [], []
    for cx, cy, w, h, score in candidates:
        if w <= 0 or h <= 0 or not np.isfinite([cx, cy, w, h, score]).all():
            continue
        x = int(round((cx - w / 2 - dx) / sx))
        y = int(round((cy - h / 2 - dy) / sy))
        boxes.append([x, y, max(1, int(round(w / sx))), max(1, int(round(h / sy)))])
        scores.append(float(score))
    if not boxes:
        return []
    indices = cv2.dnn.NMSBoxes(boxes, scores, conf, iou)
    detections = []
    for idx in np.asarray(indices).reshape(-1):
        x, y, w, h = boxes[idx]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(cols - 1, x + w), min(rows - 1, y + h)
        if x2 > x1 and y2 > y1:
            detections.append((x1, y1, x2, y2, scores[idx]))
    return detections


class CupDetector:
    """Load a trtexec plan once and reuse its context and device buffers."""

    def __init__(self, path):
        if not path.is_file():
            raise RuntimeError("Missing engine: {}. Build it on the Jetson with trtexec (README.md).".format(path))
        import tensorrt as trt
        if trt.__version__.split(".")[0] != "8":
            raise RuntimeError("Expected TensorRT 8.x, found " + trt.__version__)
        import pycuda.autoinit  # Keep a CUDA context current on the inference thread.
        import pycuda.driver as cuda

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
        if (not engine.binding_is_input(self.i) or engine.binding_is_input(self.o)
                or len(inp) != 4 or inp[:2] != (1, 3) or len(out) != 3 or out[:2] != (1, 5)
                or min(inp + out) <= 0):
            raise RuntimeError("Expected static [1,3,H,W] -> [1,5,N], got {} -> {}".format(inp, out))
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
        print("TensorRT {} | {} | {} -> {} | plastic cup (0)".format(
            trt.__version__, path.name, inp, out), flush=True)

    def predict(self, frame, conf, iou):
        blob, transform = preprocess(frame, self.height, self.width, self.dtype)
        self.cuda.memcpy_htod(self.buffers[self.i], blob)
        if not self.context.execute_v2(self.bindings):
            raise RuntimeError("TensorRT execute_v2 failed")
        self.cuda.memcpy_dtoh(self.output, self.buffers[self.o])
        return decode(self.output, transform, frame.shape, conf, iou)


def preview(frame, detections, stats):
    for x1, y1, x2, y2, score in detections:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, "plastic cup {:.2f}".format(score), (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    # Put statistics outside the image so the HUD never covers a cup.
    view = cv2.copyMakeBorder(frame, 32, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
    font = cv2.FONT_HERSHEY_SIMPLEX
    width = cv2.getTextSize(stats, font, 1, 1)[0][0]
    scale = min(0.6, max(0.1, (view.shape[1] - 18) / width))
    cv2.putText(view, stats, (9, 22), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imshow("Cup detection", view)
    return (cv2.waitKey(1) & 255) == ord("q")


def run(args):
    import cv2
    from ultralytics import YOLO

    if not Path(args.model).exists():
        raise SystemExit(f"Model missing: {args.model}. Copy best.onnx next to main.py or use --model best_ncnn_model.")
    model = YOLO(args.model, task="detect")
    classes = target_classes(model.names)
    if not classes:
        raise SystemExit(f"No matching classes in {model.names}")
    print(f"Model: {args.model} | Targets: {[(i, model.names[i]) for i in classes]}")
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
                print(stats, [round(d[4], 3) for d in detections], flush=True)
                last_report = now
            if args.show and preview(frame, detections, stats):
                break
    if total:
        mean = "{:.3f}".format(score_sum / hits) if hits else "N/A"
        print("Frames with detections: {}/{} ({:.1%}) | Mean top confidence on detected frames: {}".format(
            hits, total, hits / total, mean))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", "--model", type=Path, default=DEFAULT_ENGINE, help="raw trtexec .engine")
    parser.add_argument("--source", "--video", default="0", help="USB index, file or GStreamer pipeline")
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
