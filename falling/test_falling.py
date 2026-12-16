import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch, mock_open

if __package__:
    from .falling import FallDetector
    from . import main
else:
    from falling import FallDetector
    import main


class DetectionTests(unittest.TestCase):
    def setUp(self):
        self.d = FallDetector()
        for i in range(7):
            self.d.update(1, i/10, 0.4, 0.5)

    def observe(self, ys, key=1, start=7):
        return [self.d.update(key, i/10, y, y+0.1)[2] for i, y in enumerate(ys, start)]

    def test_fall_once(self):
        self.assertEqual(self.observe([.46, .55, .66, .78]), [False, True, False, False])

    def test_lift(self):
        self.assertFalse(any(self.observe([.33, .25, .4, .65])))

    def test_slow(self):
        self.assertFalse(any(self.observe([.43, .46, .49, .52, .55])))

    def test_new_id(self):
        self.assertFalse(any(self.observe([.46, .55, .66], key=2)))

    def test_gap(self):
        self.assertFalse(any(self.observe([.46, .55, .66], start=12)))
        self.d.expire(2)
        self.assertFalse(self.d.tracks)

    def test_single_jump(self):
        self.assertFalse(any(self.observe([.6, .6, .6])))

    def test_app(self):
        model = MagicMock()
        def result(y):
            boxes = MagicMock()
            boxes.xyxy.tolist.return_value = [[0, y-10, 20, y+10], [30, y-10, 50, y+10]]
            boxes.id.tolist.return_value = [1, 2]
            boxes.cls.tolist.return_value = [39, 41]
            return [SimpleNamespace(boxes=boxes, names={39: 'bottle', 41: 'cup'})]
        model.track.side_effect = [result(y) for y in [40]*7 + [46, 55, 66]]
        stream = ((i/10, SimpleNamespace(shape=(100, 100, 3))) for i in range(10))
        args = SimpleNamespace(model=".", video=None, shelf=.5, drop=.12, speed=.5,
                               show=False, imgsz=416)
        log = mock_open()
        with patch.dict("sys.modules", {"ultralytics": SimpleNamespace(YOLO=lambda *a, **k: model),
                                        "cv2": MagicMock()}), patch.object(main, "frames", return_value=stream), \
                patch("builtins.open", log), patch("builtins.print"):
            main.run(args)
        log().write.assert_called_once()
        record = json.loads(log().write.call_args.args[0])
        self.assertEqual((record["id"], record["elapsed_s"]), (1, .8))
        self.assertEqual(model.track.call_args.kwargs["tracker"], "ultralytics-tracker.yaml")
        self.assertTrue(model.track.call_args.kwargs["persist"])

    def test_preview(self):
        cv = MagicMock()
        cv.getTextSize.return_value = ((500, 20), 0)
        cv.waitKey.return_value = -1
        model = MagicMock()
        boxes = MagicMock()
        boxes.id = None
        boxes.__len__.return_value = 2
        model.track.side_effect = [[SimpleNamespace(boxes=b)] for b in (boxes, None)]
        stream = ((i/10, SimpleNamespace(shape=(480, 640, 3))) for i in range(2))
        args = SimpleNamespace(model=".", video=None, shelf=.5, drop=.12, speed=.5,
                               show=True, imgsz=416)
        with patch.dict("sys.modules", {"ultralytics": SimpleNamespace(YOLO=lambda *a, **k: model),
                                        "cv2": cv}), patch.object(main, "frames", return_value=stream), \
                patch.object(main.time, "monotonic", side_effect=[0, .1, .1, .2, .2]):
            main.run(args)
        self.assertEqual([call.args[1] for call in cv.putText.call_args_list],
                         ["Frame: 1   FPS: 10.0   Objects: 2", "Frame: 2   FPS: 10.0   Objects: 0"])
