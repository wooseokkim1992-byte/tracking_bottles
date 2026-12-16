import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

if __package__:
    from . import main
else:
    import main


class DetectionTests(unittest.TestCase):
    def test_pi_defaults(self):
        self.assertEqual(main.DEFAULT_MODEL.name, "yolo26n_ncnn_model")
        self.assertEqual(main.DEFAULT_SIZE, 416)

    def test_custom(self):
        self.assertEqual(main.target_classes({0: "plastic cup"}), [0])

    def test_coco(self):
        names = {0: "person", 39: "bottle", 40: "wine glass", 41: "cup", 45: "bowl"}
        self.assertEqual(main.target_classes(names), [41])

    def test_aliases(self):
        names = {1: "coffee_mug", 2: "CUP", 3: "paper-cup", 4: "cupboard", 5: "cup cake"}
        self.assertEqual(main.target_classes(names), [1, 2, 3])

    def test_yaml_names_by_label(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.yaml"
            for names in ("[custom_label]", "{0: custom_label}"):
                path.write_text(f"names: {names}")
                self.assertEqual(main.target_classes({0: "person", 8: "Custom Label"}, path), [8])

    def test_no_match(self):
        self.assertEqual(main.target_classes({0: "person", 1: "bottle"}), [])

    def test_preview(self):
        cv, model, result = MagicMock(), MagicMock(), MagicMock()
        model.names = result.names = {0: "person", 5: "cup"}
        result.boxes.__len__.return_value = 1
        result.boxes.cls.tolist.return_value = [5]
        result.boxes.conf.tolist.return_value = [.84]
        result.plot.return_value.shape = (480, 640, 3)
        model.predict.return_value = [result]
        cv.getTextSize.return_value = ((500, 20), 0)
        cv.waitKey.return_value = ord("q")
        args = SimpleNamespace(model=".", video=None, show=True, imgsz=640, conf=.2)
        with patch.dict("sys.modules", {"cv2": cv, "ultralytics": SimpleNamespace(YOLO=MagicMock(return_value=model))}), \
                patch.object(main, "frames", return_value=(i for i in [1])), patch("builtins.print"):
            main.run(args)
        model.predict.assert_called_once_with(1, classes=[5], conf=.2, imgsz=640, device="cpu", verbose=False)
        result.plot.assert_called_once_with(line_width=2, conf=True)
        self.assertIn("Objects: 1", cv.putText.call_args.args[1])
