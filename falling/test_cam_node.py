"""Camera node tests without an MQTT broker, CUDA or a camera."""
import base64
import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

if __package__:
    from . import cam_node as cam
else:
    import cam_node as cam


class CameraTests(unittest.TestCase):
    def test_defaults_and_aliases(self):
        args = cam.parse_args([])
        self.assertEqual(args.engine, cam.vision.DEFAULT_ENGINE)
        self.assertEqual(args.watch, ["bottle", "cup"])
        self.assertEqual((args.conf, args.iou, args.max_age_ms), (.25, .45, 250))
        self.assertTrue(args.source.endswith("sync=false"))
        args = cam.parse_args(["--model", "old.pt", "--video", "0", "--imgsz", "640"])
        self.assertEqual((args.engine, args.source, args.imgsz), (Path("old.pt"), "0", 640))
        self.assertEqual(args.watch, ["person"])

    def test_pt_prediction(self):
        yolo = MagicMock()
        yolo.names = {0: "cup"}
        boxes = yolo.predict.return_value[0].boxes
        boxes.xyxyn.tolist.return_value = [[0, 0, .5, .5]]
        boxes.conf.tolist.return_value = [.75]
        boxes.cls.tolist.return_value = [0]
        with patch.dict("sys.modules", {"ultralytics": MagicMock(YOLO=lambda _: yolo)}):
            detector = cam.Detector(Path("old.pt"), cam.parse_args(["--iou", ".6"]))
            self.assertEqual(detector.predict(None, .4)[0][:2], ("cup", .75))
            yolo.predict.assert_called_once_with(None, imgsz=320, conf=.4, iou=.6, verbose=False)

    def test_inference_events_and_cleanup(self):
        args = cam.parse_args(["--video", __file__, "--engine", "new.engine",
                               "--roi", "10", "10", "160", "120", "--iou", ".6",
                               "--max-age-ms", "0", "--show"])
        mqtt = MagicMock()
        mqtt.topic = lambda name, kind: name + "/" + kind
        mqtt.pack, mqtt.unpack = json.dumps, json.loads
        node = cam.CameraNode(args, mqtt)
        node.on_message("", b'{"set":{"conf":0.35,"zone":[0,0,0.7,1]}}')
        frame = np.zeros((150, 200, 3), np.uint8)
        engine = MagicMock()
        engine.labels = cam.vision.LABELS
        hit = [(0, 0, 80, 60, .91, 1), (130, 0, 150, 90, .99, 1)]
        engine.predict.side_effect = [hit, hit, hit, [], [], [], [], []]
        driver = MagicMock()
        with patch.dict("sys.modules", {"pycuda": MagicMock(driver=driver), "pycuda.driver": driver}), \
                patch.object(cam.vision, "YoloDetector", return_value=engine), \
                patch.object(cam.vision, "frames", return_value=(frame for _ in range(8))), \
                patch.object(cv2, "imshow"), patch.object(cv2, "destroyAllWindows"), \
                patch.object(cv2, "waitKey", side_effect=[0]*7+[ord("q")]):
            node.serve()
        args0 = engine.predict.call_args[0]
        self.assertEqual(args0[0].shape, (120, 160, 3))
        self.assertEqual(args0[1:], (.35, .6))
        messages = node.client.publish.call_args_list
        events = [json.loads(c[0][1]) for c in messages if c[0][0] == "cam1/event"]
        self.assertEqual([e["kind"] for e in events], ["enter", "leave"])
        self.assertEqual(events[0]["box"], [0, 0, .5, .5])
        self.assertEqual(events[0]["count"], 1)
        snap = cv2.imdecode(np.frombuffer(base64.b64decode(events[0]["image"]), np.uint8), 1)
        self.assertEqual(snap.shape, (120, 160, 3))
        self.assertFalse(snap.any())
        self.assertFalse(json.loads(messages[-1][0][1])["online"])
        engine.close.assert_called_once()
        node.client.disconnect.assert_called_once()

    def test_repeated_preview_does_not_trigger_event(self):
        node = cam.CameraNode(cam.parse_args(["--max-age-ms", "250"]), MagicMock())
        node.client = MagicMock()
        image = np.zeros((120, 160, 3), np.uint8)
        result = cam.vision.Result(1, 1., image.shape, (("cup", .9, [0, 0, .5, .5]),), 1., 15)
        node.events(image, result, 1.)
        with patch.object(cam.time, "monotonic", side_effect=[1.1, 1.5]):
            for number in (2, 3):
                node.display(cam.vision.Frame(number, 1., image), 30, result)
        self.assertEqual(node.seen["cup"], 1)
        self.assertFalse(node.since)
