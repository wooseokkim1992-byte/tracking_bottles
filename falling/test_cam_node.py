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
        self.assertEqual((args.conf, args.iou), (.25, .45))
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
        args = cam.parse_args(["--video", __file__, "--engine", "yolov26.engine",
                               "--roi", "10", "10", "160", "120", "--iou", ".6",
                               "--show"])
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
        with patch.object(cam.vision, "YoloDetector", return_value=engine), \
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
        self.assertEqual(engine.predict.call_count, 8)
        self.assertEqual(sum(c[0][0] == "cam1/frame" for c in messages), 8)
        node.client.disconnect.assert_called_once()

    def test_single_class_and_eof(self):
        args = cam.parse_args(["--engine", "cup_train.engine", "--need", "1"])
        self.assertEqual(args.watch, ["plastic cup"])
        mqtt = MagicMock()
        mqtt.topic = lambda name, kind: name + "/" + kind
        mqtt.pack = json.dumps
        node = cam.CameraNode(args, mqtt)
        engine = MagicMock()
        engine.labels = cam.vision.CUP_LABELS
        engine.predict.return_value = [(10, 10, 60, 60, .87, 0)]
        frame = np.zeros((120, 160, 3), np.uint8)
        with patch.object(cam.vision, "YoloDetector", return_value=engine), \
                patch.object(cam.vision, "frames", return_value=(frame for _ in range(2))) as frames:
            node.serve()
        frames.assert_called_once()
        self.assertEqual(engine.predict.call_count, 2)
        messages = node.client.publish.call_args_list
        events = [json.loads(c[0][1]) for c in messages if c[0][0] == "cam1/event"]
        self.assertEqual([e["label"] for e in events], ["plastic cup"])
        status = next(json.loads(c[0][1]) for c in messages if c[0][0] == "cam1/status")
        self.assertEqual(status["present"], ["plastic cup"])
        self.assertEqual(status["watch"], ["plastic cup"])

    def test_model_switch_follows_labels_unless_watch_explicit(self):
        mqtt = MagicMock()
        mqtt.unpack = json.loads
        node = cam.CameraNode(cam.parse_args([]), mqtt)
        node.since["bottle"] = 1
        with patch.object(Path, "is_file", return_value=True), patch.object(cam.vision, "YoloDetector"):
            node.on_message("", b'{"model":"cup_v1.engine"}')
            node.apply_commands()
            self.assertEqual(node.state["watch"], ["plastic cup"])
            self.assertFalse(node.since)
            node.on_message("", b'{"model":"yolo_test.engine","set":{"watch":["cup"]}}')
            node.apply_commands()
            self.assertEqual(node.state["watch"], ["cup"])

    def test_error_sends_offline(self):
        mqtt = MagicMock()
        mqtt.pack = json.dumps
        node = cam.CameraNode(cam.parse_args([]), mqtt)
        with patch.object(cam.vision, "YoloDetector", side_effect=RuntimeError("load failed")):
            with self.assertRaisesRegex(RuntimeError, "load failed"):
                node.serve()
        offline = node.client.publish.call_args
        self.assertFalse(json.loads(offline[0][1])["online"])
        self.assertEqual(offline[1], {"qos": 1, "retain": True})
        node.client.disconnect.assert_called_once()
