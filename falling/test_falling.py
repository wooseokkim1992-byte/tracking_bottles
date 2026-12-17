"""Host-side tests for main.py without a GPU or an engine."""
import unittest
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import numpy as np

if __package__:
    from . import main
else:
    import main


class DetectorTests(unittest.TestCase):
    def test_default_engine(self):
        self.assertEqual(main.DEFAULT_ENGINE.name, "yolov8n_2class_320_fp16.engine")

    def test_missing_engine(self):
        with self.assertRaisesRegex(RuntimeError, "Missing engine"):
            main.YoloDetector(Path(__file__) / "missing.engine")

    def test_preprocess_and_boxes(self):
        frame = np.full((480, 640, 3), (0, 127, 255), np.uint8)
        for size in (320, 640):
            blob, transform = main.preprocess(frame, size, size, np.float32)
            self.assertEqual(blob.shape, (1, 3, size, size))
            self.assertTrue(blob.flags.c_contiguous)
            np.testing.assert_allclose(blob[0, :, 0, 0], 114 / 255)
            np.testing.assert_allclose(blob[0, :, size//2, 0], [1, 127/255, 0])
            pred = np.zeros((1, 6, 3), np.float32)
            self.assertFalse(main.decode(pred, transform, frame.shape, .25, .45))
            pred[0, :4] = np.array([320, 320, 80, 160])[:, None] * (size/640)
            pred[0, 4] = [.89, .85, .04]
            dets = main.decode(pred, transform, frame.shape, .25, .45)
            self.assertEqual(len(dets), 1)
            self.assertEqual(dets[0][:4], (280, 160, 360, 320))
            self.assertAlmostEqual(dets[0][4], .89)
            pred[0, 5, 2] = .9
            both = main.decode(pred, transform, frame.shape, .25, .45)
            self.assertEqual([box[5] for box in both], [0, 1])

    def test_plastic_cup_decode_and_display(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        pred = np.zeros((1, 5, 6300), np.float16)
        pred[0, :4, :3] = np.array([320, 240, 100, 80])[:, None]
        pred[0, 4, :3] = [.875, .75, .1]
        boxes = main.decode(pred, (1, 1, 0, 0), frame.shape, .15, .70)
        self.assertEqual(boxes, [(270, 200, 370, 280, .875, 0)])
        with patch.object(main.cv2, "putText") as put, patch.object(main.cv2, "imshow"), \
                patch.object(main.cv2, "waitKey", return_value=0):
            main.preview(frame, boxes, (), main.labels_for_output(pred.shape))
            self.assertEqual(put.call_args[0][1], "plastic cup 0.88")

    def test_supported_output_layouts(self):
        self.assertEqual(main.labels_for_output((1, 5, 6300)), {0: "plastic cup"})
        self.assertEqual(main.labels_for_output((1, 6, 6300)), {0: "bottle", 1: "cup"})
        for shape in ((1, 84, 6300), (1, 5, -1), (1, 6300, 5), (1, 5), (2, 5, 6300)):
            with self.assertRaises(RuntimeError):
                main.labels_for_output(shape)

    def test_roi(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        self.assertIs(main.crop(frame, None), frame)
        self.assertEqual(main.crop(frame, (80, 60, 480, 360)).shape, (360, 480, 3))
        with self.assertRaises(SystemExit):
            main.crop(frame, (80, 0, 640, 480))

    def test_mock_engine_reversed_bindings(self):
        for inp, out, labels in [
            ((1, 3, 480, 640), (1, 5, 6300), {0: "plastic cup"}),
            ((1, 3, 320, 320), (1, 6, 2100), {0: "bottle", 1: "cup"}),
        ]:
            with self.subTest(out=out):
                self.check_engine(inp, out, labels)

    def check_engine(self, inp, out, labels):
        trt, cuda = MagicMock(), MagicMock()
        trt.__version__ = "8.0.1.6"
        trt.float32, trt.float16 = 0, 1
        engine = trt.Runtime.return_value.deserialize_cuda_engine.return_value
        engine.has_implicit_batch_dimension = False
        engine.num_bindings = 2
        engine.binding_is_input.side_effect = lambda i: i == 1
        engine.get_binding_shape.side_effect = [out, inp]
        engine.get_binding_dtype.side_effect = [0, 1]
        engine.get_binding_format.return_value = trt.TensorFormat.LINEAR
        buffers = [MagicMock(), MagicMock()]
        for buf, ptr in zip(buffers, (111, 222)):
            buf.__int__.return_value = ptr
        cuda.mem_alloc.side_effect = buffers
        cuda.memcpy_dtoh.side_effect = lambda arr, buf: arr.fill(0)
        with patch.dict("sys.modules", {"tensorrt": trt, **cuda_modules(cuda)}):
            with main.closing(main.YoloDetector(Path(__file__))) as det:
                self.assertEqual(det.labels, labels)
                self.assertEqual(det.predict(np.zeros((480, 640, 3), np.uint8), .25, .45), [])
        for buf in buffers:
            buf.free.assert_called_once()
        engine.create_execution_context.return_value.execute_v2.assert_called_once_with([111, 222])
        self.assertIs(cuda.memcpy_htod.call_args[0][0], buffers[1])
        self.assertIs(cuda.memcpy_dtoh.call_args[0][1], buffers[0])


def cuda_modules(cuda):
    return {"pycuda": SimpleNamespace(driver=cuda), "pycuda.driver": cuda}


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(source="0", engine=main.DEFAULT_ENGINE, roi=None,
                                    show=False, conf=.25, iou=.45, max_age_ms=250)
        self.cuda = MagicMock()
        self.ctx = self.cuda.Device.return_value.make_context.return_value
        self.detector = MagicMock()
        self.detector.labels = main.LABELS
        self.detector.predict.return_value = []
        for obj in (patch.dict("sys.modules", cuda_modules(self.cuda)),
                    patch.object(main, "YoloDetector", return_value=self.detector),
                    patch("builtins.print")):
            obj.start()
            self.addCleanup(obj.stop)

    def test_double_buffer_and_nonblocking_read(self):
        shared = main.Exchange()
        shared.publish(100)
        self.assertEqual(shared.take(), 100)
        for n in (101, 102, 103):
            shared.publish(n)
        self.assertEqual(shared.reading, 100)
        self.assertEqual(shared.take(), 103)
        shared.post("latest")
        with shared.result_lock:
            self.assertEqual(shared.poll("previous"), "previous")
        self.assertEqual(shared.poll(None), "latest")
        shared.stop()
        self.assertIsNone(shared.take())

    def test_expiry_and_alignment(self):
        frame = main.Frame(8, 1.1, np.zeros((12, 12, 3)))
        result = main.Result(7, 1, frame.image.shape, ("box",), 10, 70)
        self.assertEqual(main.visible_boxes(result, frame, 1.2, 250), result.boxes)
        self.assertEqual(main.visible_boxes(result, frame, 1.3, 250), ())
        frame = main.Frame(8, 1.1, np.zeros((24, 12, 3)))
        self.assertEqual(main.visible_boxes(result, frame, 1.2, 250), ())

    def test_camera_advances_while_gpu_busy(self):
        started, release, finished = (threading.Event() for _ in range(3))
        seen, threads = [], []
        self.args.show = True

        def predict(image, *args):
            threads.append(threading.current_thread())
            if not seen:
                started.set()
                if not release.wait(3):
                    raise RuntimeError("camera blocked")
            seen.append(int(image[0, 0, 0]))
            if len(seen) == 2:
                finished.set()
            return []

        def stream():
            for i in range(4):
                yield np.full((20, 20, 3), i, np.uint8)
                if not i:
                    self.assertTrue(started.wait(3))
            release.set()
            self.assertTrue(finished.wait(3))

        def show(image, *args):
            self.assertIs(threading.current_thread(), threading.main_thread())
            image.fill(255)  # Must not change the worker's image.
            return False

        self.detector.predict.side_effect = predict
        self.ctx.pop.side_effect = lambda: threads.append(threading.current_thread())
        with patch.object(main, "frames", return_value=stream()), patch.object(main, "preview", show):
            main.run(self.args)
        self.assertEqual(seen, [0, 3])
        self.assertEqual(len(set(threads)), 1)
        self.assertIsNot(threads[0], threading.current_thread())
        self.assertFalse(threads[0].is_alive())
        self.ctx.detach.assert_called_once()

    def test_file_preserves_all_frames_and_stats(self):
        self.args.source = __file__
        self.detector.predict.side_effect = [[(1, 2, 3, 4, .84, 1)], []]
        with patch.object(main, "frames", return_value=(np.zeros((3, 3, 3)) for _ in range(2))), \
                patch("builtins.print") as output:
            main.run(self.args)
        self.assertIn("1/2 (50.0%)", output.call_args[0][0])
        self.assertIn("0.840", output.call_args[0][0])

    def test_worker_error_wakes_file_reader(self):
        self.args.source = __file__
        self.detector.predict.side_effect = RuntimeError("GPU failed")
        with patch.object(main, "frames", return_value=(np.zeros((3, 3, 3)) for _ in range(2))):
            with self.assertRaisesRegex(RuntimeError, "GPU failed"):
                main.run(self.args)
        self.detector.close.assert_called_once()
        self.ctx.pop.assert_called_once()
        self.ctx.detach.assert_called_once()

    def test_quit_wakes_idle_worker(self):
        self.args.show = True
        with patch.object(main, "frames", return_value=(np.zeros((3, 3, 3)) for _ in range(3))), \
                patch.object(main, "preview", return_value=True) as show:
            main.run(self.args)
        show.assert_called_once()
        self.ctx.pop.assert_called_once()


if __name__ == '__main__':
    unittest.main()
