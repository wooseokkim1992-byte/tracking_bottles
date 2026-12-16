"""Host-side tests for main.py without a GPU or an engine."""
import unittest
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
        self.assertEqual(main.DEFAULT_ENGINE.name, "cup_v8n_320_fp16.engine")

    def test_missing_engine(self):
        with self.assertRaisesRegex(RuntimeError, "Missing engine"):
            main.CupDetector(Path(__file__) / "missing.engine")

    def test_preprocess_and_boxes(self):
        frame = np.full((480, 640, 3), (0, 127, 255), np.uint8)
        for size in (320, 640):
            blob, transform = main.preprocess(frame, size, size, np.float32)
            self.assertEqual(blob.shape, (1, 3, size, size))
            self.assertTrue(blob.flags.c_contiguous)
            np.testing.assert_allclose(blob[0, :, 0, 0], 114 / 255)
            np.testing.assert_allclose(blob[0, :, size//2, 0], [1, 127/255, 0])
            pred = np.zeros((1, 5, 3), np.float32)
            self.assertFalse(main.decode(pred, transform, frame.shape, .25, .45))
            pred[0, :4] = np.array([320, 320, 80, 160])[:, None] * (size/640)
            pred[0, 4] = [.89, .85, .04]
            dets = main.decode(pred, transform, frame.shape, .25, .45)
            self.assertEqual(len(dets), 1)
            self.assertEqual(dets[0][:4], (280, 160, 360, 320))
            self.assertAlmostEqual(dets[0][4], .89)

    def test_roi(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        self.assertIs(main.crop(frame, None), frame)
        self.assertEqual(main.crop(frame, (80, 60, 480, 360)).shape, (360, 480, 3))
        with self.assertRaises(SystemExit):
            main.crop(frame, (80, 0, 640, 480))

    def test_mock_engine_reversed_bindings(self):
        trt, cuda = MagicMock(), MagicMock()
        trt.__version__ = "8.0.1.6"
        trt.float32, trt.float16 = 0, 1
        engine = trt.Runtime.return_value.deserialize_cuda_engine.return_value
        engine.has_implicit_batch_dimension = False
        engine.num_bindings = 2
        engine.binding_is_input.side_effect = lambda i: i == 1
        engine.get_binding_shape.side_effect = [(1, 5, 2100), (1, 3, 320, 320)]
        engine.get_binding_dtype.side_effect = [0, 1]
        engine.get_binding_format.return_value = trt.TensorFormat.LINEAR
        cuda.mem_alloc.side_effect = [111, 222]
        cuda.memcpy_dtoh.side_effect = lambda arr, buf: arr.fill(0)
        with patch.dict("sys.modules", {"tensorrt": trt}), patch.object(main, "CudaRuntime", return_value=cuda):
            with main.closing(main.CupDetector(Path(__file__))) as det:
                self.assertEqual(det.predict(np.zeros((480, 640, 3), np.uint8), .25, .45), [])
        self.assertEqual([c[0][0] for c in cuda.free.call_args_list], [222, 111])
        engine.create_execution_context.return_value.execute_v2.assert_called_once_with([111,222])
        self.assertEqual(cuda.memcpy_htod.call_args[0][0], 222)
        self.assertEqual(cuda.memcpy_dtoh.call_args[0][1], 111)

    def test_cuda_copy(self):
        import ctypes
        lib = MagicMock()
        memory = ctypes.create_string_buffer(64)

        def allocate(address, size):
            ctypes.cast(address, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.addressof(memory)
            return 0

        def transfer(dst, src, size, direction):
            ctypes.memmove(dst, src, size)
            return 0

        lib.cudaMalloc.side_effect = allocate
        lib.cudaMemcpy.side_effect = transfer
        lib.cudaSetDevice.return_value = lib.cudaFree.return_value = 0
        with patch.object(main, "load_trt", return_value=MagicMock(__file__="mock", __version__="8.0")), patch.object(
                main.ctypes, "CDLL", return_value=lib):
            main.check_environment()
        self.assertEqual([c[0][3] for c in lib.cudaMemcpy.call_args_list], [1, 2])
        lib.cudaFree.assert_called_once_with(ctypes.addressof(memory))

    def test_stats(self):
        opts = SimpleNamespace(source='0', engine=main.DEFAULT_ENGINE, roi=None, show=False, conf=.25, iou=.45)
        with patch.object(main, 'CupDetector') as ctor, patch.object(main, 'frames', return_value=(i for i in range(2))), patch('builtins.print') as output:
            ctor.return_value.predict.side_effect = [[(1, 2, 3, 4, .84)], []]
            main.run(opts)
        self.assertIn('1/2 (50.0%)', output.call_args[0][0])
        self.assertIn('0.840', output.call_args[0][0])


if __name__ == '__main__':
    unittest.main()
