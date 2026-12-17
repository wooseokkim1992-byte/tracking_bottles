"""Camera node tests without an MQTT broker, CUDA or a camera."""
import base64
import json
import unittest
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

if __package__:
    from . import cam_node as cam
else:
    import cam_node as cam


def iter_frames(n):
    for _ in range(n):
        yield np.zeros((30, 40, 3), np.uint8)


class CameraTests(unittest.TestCase):
    def setUp(self):
        cuda = patch.object(cam, "open_cuda")
        self.cuda = cuda.start()
        self.addCleanup(cuda.stop)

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
        args = cam.parse_args(["--sync", "--video", __file__, "--engine", "yolov26.engine",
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
        args = cam.parse_args(["--engine", "cup_train.engine", "--need", "1", "--video", __file__])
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
            # Only the MQTT consumer may change event counters. Old results may still be queued.
            self.assertIn("bottle", node.since)
            node.client = mqtt.connect.return_value
            node.publish_prediction(cam.Prediction(node.state, (), None, 5, 10, 5, 1))
            self.assertFalse(node.since)
            node.on_message("", b'{"model":"yolo_test.engine","set":{"watch":["cup"]}}')
            node.apply_commands()
            self.assertEqual(node.state["watch"], ["cup"])

    def test_fixed_slots_only_write_nothing_and_keep_ready(self):
        buf = cam.FrameBuffer()
        state = cam.BufferState
        image = np.zeros((8, 10, 3), np.uint8)
        real_copy = np.copyto

        def observe(dst, src):
            self.assertEqual(buf.states, [state.WRITING, state.NOTHING])
            real_copy(dst, src)

        with patch.object(np, "copyto", observe):
            self.assertTrue(buf.put(1, .1, image))
        slots = buf.slots
        self.assertEqual(buf.states, [state.READY, state.NOTHING])
        index, number, _, first = buf.take()
        self.assertEqual((index, number), (0, 1))
        image.fill(2)
        self.assertTrue(buf.put(2, .2, image))
        self.assertEqual(buf.states, [state.INFERRING, state.READY])
        for number in range(3, 30):
            image.fill(number)
            self.assertFalse(buf.put(number, number / 10, image))
        self.assertEqual(buf.dropped, 27)
        self.assertIs(buf.slots, slots)
        self.assertFalse(first.any())
        buf.release(index, 1)
        self.assertTrue(buf.put(30, 3, image))
        index, number, _, second = buf.take()
        self.assertEqual(number, 2)
        self.assertTrue(np.all(second == 2))
        self.assertFalse(np.shares_memory(first, second))
        buf.release(index, number)
        index, number, _, third = buf.take()
        self.assertTrue(np.shares_memory(first, third))
        buf.release(index, number)
        self.assertEqual(buf.states, [state.NOTHING] * 2)
        with self.assertRaisesRegex(RuntimeError, "format changed"):
            buf.put(31, 3.1, image[:2])

    def test_write_error_and_abort_release_slots(self):
        buf = cam.FrameBuffer()
        image = np.zeros((8, 10, 3), np.uint8)
        with patch.object(np, "copyto", side_effect=ValueError("copy")):
            with self.assertRaises(ValueError):
                buf.put(1, .1, image)
        self.assertEqual(buf.states, [cam.BufferState.NOTHING] * 2)
        buf.put(2, .2, image)
        index = buf.take()[0]
        buf.put(3, .3, image)
        buf.close()
        self.assertEqual(buf.states[index], cam.BufferState.INFERRING)
        buf.release(index)
        self.assertIsNone(buf.take())
        self.assertEqual(buf.states, [cam.BufferState.NOTHING] * 2)

    def test_mqtt_outbox_latest_preview_ordered_results_and_drain(self):
        out = cam.MqttOutbox()
        frame = np.zeros((3, 3, 3), np.uint8)
        for i in range(3):
            frame.fill(i)
            out.offer(frame, str(i), False)
            out.submit(i)
        frame.fill(8)
        out.close()
        result, (snapshot, stats) = out.take()
        self.assertEqual((result, stats), (0, "2"))
        self.assertTrue(np.all(snapshot == 2))
        self.assertEqual(out.take(), (1, None))
        self.assertEqual(out.take(), (2, None))
        self.assertIsNone(out.take())

    def test_outbox_drops_oldest_without_waiting(self):
        out = cam.MqttOutbox()
        with patch.object(out.condition, "wait_for", side_effect=AssertionError("blocked")):
            for number in range(out.LIMIT + 2):
                out.submit(number)
        out.close()
        out.submit(99)
        self.assertEqual(out.dropped, 2)
        self.assertEqual([out.take()[0] for _ in range(out.LIMIT)], list(range(2, out.LIMIT + 2)))
        self.assertIsNone(out.take())

    def test_drop_counters_in_log_window_and_preview(self):
        node = self.mqtt_node(["--source", "0", "--show"])
        node.frames.dropped = 3
        node.outbox.dropped = 7
        drops = "Camera Dropped: 3  MQTT Dropped: 7"
        with patch.object(cam.vision, "frames", return_value=iter_frames(1)), patch("builtins.print") as log, \
                patch.object(cv2, "imshow"), patch.object(cv2, "waitKey", return_value=-1), \
                patch.object(cv2, "putText", wraps=cv2.putText) as draw:
            node.capture()
            self.assertIn(drops, log.call_args[0])
            _, preview = node.outbox.take()
            node.client = MagicMock()
            node.publish_frame(*preview)
            self.assertEqual(sum(call.args[1] == drops for call in draw.call_args_list), 2)

    def test_mqtt_connection_failure_skips_camera(self):
        node = self.mqtt_node([])
        node.mqtt.connect.side_effect = SystemExit("broker unavailable")
        with self.assertRaisesRegex(RuntimeError, "MQTT failed.*broker unavailable"):
            node.serve()
        self.cuda.assert_not_called()

    def test_publisher_failure_wakes_producers(self):
        node = self.mqtt_node(["--video", __file__])
        client = node.mqtt.connect.return_value

        def fail(topic, payload, **kwargs):
            if topic.endswith("/frame"):
                raise RuntimeError("publish error")

        client.publish.side_effect = fail
        with patch.object(cam.vision, "YoloDetector") as model, \
                patch.object(cam.vision, "frames", return_value=iter_frames(12)):
            model.return_value.predict.return_value = []
            with self.assertRaisesRegex(RuntimeError, "MQTT failed.*publish error"):
                node.serve()
        client.disconnect.assert_called_once()
        client.loop_stop.assert_called_once()
        self.assertEqual(node.frames.states, [cam.BufferState.NOTHING] * 2)

    def test_try_lock_local_copy_expiry_and_empty_result(self):
        node = cam.CameraNode(cam.parse_args([]), MagicMock())
        cache, shared = node.cache, node.results
        boxes = [("cup", .9, [0, 0, .5, .5])]
        shared.write(boxes, 1, 1, 10, 80, node.state)
        cache.poll(shared, node.box_lock)
        with node.box_lock:
            shared.write([("bottle", .8, [0, 0, 1, 1])], 2, 1.1, 10, 80, node.state)
            self.assertFalse(cache.poll(shared, node.box_lock))
        self.assertEqual(cache.visible(3, 1.2, 250)[0]["label"], "cup")
        self.assertEqual(len(cache.visible(4, 1.3, 250)), 0)
        self.assertTrue(cache.poll(shared, node.box_lock))
        self.assertEqual(cache.data[0]["label"], "bottle")
        shared.write([], 5, 1.4, 10, 80, node.state)
        cache.poll(shared, node.box_lock)
        self.assertEqual(cache.count, 0)

    def async_pair(self):
        node = self.mqtt_node(["--source", "0"])
        for i in (1, 2):
            node.frames.put(i, 0, np.full((30, 40, 3), i, np.uint8))
        node.frames.close(drain=True)
        model = object.__new__(cam.vision.YoloDetector)
        model.context, model.cuda = MagicMock(), MagicMock()
        model.stream = model.done = None
        model.cuda.Event.return_value.query.return_value = False
        model.buffers = [MagicMock(), MagicMock()]
        model.bindings, model.i, model.o = [1, 2], 0, 1
        model.output = np.zeros((1, 6, 10), np.float32)
        model.labels = cam.vision.LABELS
        model.prepare = MagicMock()
        return node, model

    def test_async_prepares_second_frame_before_first_readback(self):
        node, model = self.async_pair()
        log = []
        def prepare(frame):
            value = int(frame[0, 0, 0])
            log.append(("prepare", value))
            return value, None

        model.prepare.side_effect = prepare
        model.cuda.memcpy_htod.side_effect = lambda dst, src: log.append(("upload", src))
        model.context.execute_async_v2.side_effect = lambda **kw: log.append("launch") or True
        event = model.cuda.Event.return_value
        event.synchronize.side_effect = lambda: log.append("wait")
        model.cuda.memcpy_dtoh.side_effect = lambda *_: log.append("read")
        with patch.object(cam.vision, "YoloDetector", return_value=model), patch.object(cam.vision, "decode", return_value=[]):
            node.infer()
        self.assertIsNone(node.error)
        self.assertEqual(log, [("prepare", 1), ("upload", 1), "launch", ("prepare", 2),
                               "wait", "read", ("upload", 2), "launch", "wait", "read"])
        model.cuda.Stream.assert_called_once()
        event.record.assert_called_with(model.cuda.Stream.return_value)
        self.assertEqual(node.frames.finished, 2)
        self.assertEqual(node.frames.states, [cam.BufferState.NOTHING] * 2)

    def test_async_error_drains_gpu_and_releases_both_slots(self):
        node, model = self.async_pair()
        model.prepare.side_effect = [(1, None), RuntimeError("preprocessing failed")]
        with patch.object(cam.vision, "YoloDetector", return_value=model):
            node.infer()
        self.assertIn("preprocessing failed", node.error)
        model.cuda.Stream.return_value.synchronize.assert_called_once()
        model.cuda.memcpy_dtoh.assert_not_called()
        self.assertEqual(node.frames.states, [cam.BufferState.NOTHING] * 2)

    def test_gpu_completion_does_not_require_next_camera_frame(self):
        buf = cam.FrameBuffer()
        event = MagicMock()
        event.query.side_effect = [False, True]
        self.assertIsNone(buf.take(event))

    def test_live_capture_and_mqtt_continue_during_inference(self):
        node = self.mqtt_node(["--source", "0", "--need", "1", "--miss", "1"])
        started, resume = threading.Event(), threading.Event()
        seen = []
        published = threading.Event()
        publishers = set()

        def on_publish(topic, payload, **kwargs):
            publishers.add(threading.current_thread().name)
            if topic == "cam1/frame":
                published.set()

        node.mqtt.connect.return_value.publish.side_effect = on_publish
        engine = MagicMock()
        engine.labels = cam.vision.LABELS

        def predict(image, *_):
            self.assertIsNot(threading.current_thread(), threading.main_thread())
            if not seen:
                started.set()
                if not resume.wait(3):
                    raise RuntimeError("camera waited for inference")
            seen.append(int(image[0, 0, 0]))
            return [(2, 2, 10, 10, .91, 1)] if len(seen) == 1 else []

        def stream():
            image = np.zeros((30, 40, 3), np.uint8)
            yield image
            self.assertTrue(started.wait(3))
            try:
                for value in range(1, 5):
                    image.fill(value)
                    yield image
                self.assertTrue(published.wait(2))
                self.assertEqual(node.frames.dropped, 3)
            finally:
                resume.set()

        engine.predict.side_effect = predict
        with patch.object(cam.vision, "YoloDetector", return_value=engine), \
                patch.object(cam.vision, "frames", return_value=stream()):
            node.serve()
        self.assertEqual(seen, [0, 1])
        self.assertEqual(publishers, {"MQTT"})
        self.assertEqual(node.frames.states, [cam.BufferState.NOTHING] * 2)
        messages = node.client.publish.call_args_list
        self.assertTrue(all(c[1]["qos"] == 0 for c in messages if c[0][0] == "cam1/frame"))
        events = [json.loads(c[0][1]) for c in messages if c[0][0] == "cam1/event"]
        self.assertEqual([e["kind"] for e in events], ["enter", "leave"])
        snap = cv2.imdecode(np.frombuffer(base64.b64decode(events[0]["image"]), np.uint8), 1)
        self.assertFalse(snap.any())
        self.assertEqual(node.mqtt.connect.call_args[0][2], ["cam1/cmd", "all/cmd"])
        self.assertEqual(messages[-1][0][0], "cam1/status")
        self.assertFalse(json.loads(messages[-1][0][1])["online"])
        engine.close.assert_called_once()
        self.cuda.return_value.pop.assert_called_once()
        self.cuda.return_value.detach.assert_called_once()

    def mqtt_node(self, args):
        mqtt = MagicMock()
        mqtt.topic = lambda name, kind: name + "/" + kind
        mqtt.pack, mqtt.unpack = json.dumps, json.loads
        return cam.CameraNode(cam.parse_args(args), mqtt)

    def test_overlay_limit_preserves_mqtt_count(self):
        node = self.mqtt_node(["--video", __file__, "--need", "1"])
        engine = MagicMock()
        engine.labels = cam.vision.LABELS
        engine.predict.return_value = [(1, 1, 10, 10, i / 200, 1) for i in range(101)]
        with patch.object(cam.vision, "YoloDetector", return_value=engine), \
                patch.object(cam.vision, "frames", return_value=iter_frames(1)), \
                patch("builtins.print"):
            node.serve()
        self.assertEqual(node.cache.count, 100)
        self.assertAlmostEqual(node.cache.data[0]["score"], .5)
        events = [json.loads(c[0][1]) for c in node.client.publish.call_args_list
                  if c[0][0] == "cam1/event"]
        self.assertEqual(events[0]["count"], 101)

    def test_prediction_failure_wakes_waiting_reader_and_publishes_offline(self):
        node = self.mqtt_node(["--video", __file__])
        with patch.object(cam.vision, "YoloDetector") as model, \
                patch.object(cam.vision, "frames", return_value=iter_frames(1)):
            model.return_value.predict.side_effect = RuntimeError("failed prediction")
            with self.assertRaisesRegex(RuntimeError, "failed prediction"):
                node.serve()
        self.assertFalse(json.loads(node.client.publish.call_args[0][1])["online"])
        node.client.loop_stop.assert_called_once()
        self.cuda.return_value.detach.assert_called_once()

    def test_slow_mqtt_does_not_block_live_display_or_corrupt_snapshot(self):
        node = self.mqtt_node(["--source", "0", "--need", "1"])
        blocked, unblock = threading.Event(), threading.Event()
        progress = threading.Condition()
        seen = []

        def slow_preview(*args):
            blocked.set()
            if not unblock.wait(4):
                raise RuntimeError("camera stalled behind MQTT")

        def predict(frame, *_):
            with progress:
                seen.append(int(frame[0, 0, 0]))
                progress.notify_all()
            return [(2, 2, 10, 10, .91, 1)]

        def stream():
            try:
                yield np.zeros((30, 40, 3), np.uint8)
                self.assertTrue(blocked.wait(2))
                for i in range(1, 4):
                    with progress:
                        self.assertTrue(progress.wait_for(lambda: len(seen) >= i, 2))
                    yield np.full((30, 40, 3), i * 50, np.uint8)
                with progress:
                    self.assertTrue(progress.wait_for(lambda: len(seen) == 4, 2))
            finally:
                unblock.set()

        with patch.object(cam.vision, "YoloDetector") as model, \
                patch.object(cam.vision, "frames", return_value=stream()), \
                patch.object(node, "publish_frame", side_effect=slow_preview):
            model.return_value.labels = cam.vision.LABELS
            model.return_value.predict.side_effect = predict
            node.serve()
        self.assertEqual(seen, [0, 50, 100, 150])
        self.assertEqual(node.seen["cup"], 4)
        events = [json.loads(c[0][1]) for c in node.client.publish.call_args_list
                  if c[0][0] == "cam1/event"]
        self.assertEqual(len(events), 1)
        snap = cv2.imdecode(np.frombuffer(base64.b64decode(events[0]["image"]), np.uint8), 1)
        self.assertFalse(snap.any())
        self.assertEqual(node.frames.dropped, 0)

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
