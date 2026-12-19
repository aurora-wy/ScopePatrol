"""Run with python -m unittest discover -s pipeline/tests."""
import csv
import importlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
vis = importlib.import_module("06_visualize")


class MatchingTests(unittest.TestCase):
    def test_confusion_is_not_a_hit(self):
        gt = [(4, 0, 0, 20, 20), (4, 40, 40, 60, 60), (4, 80, 80, 100, 100)]
        pred = [(0, 0, 20, 20, .9, 4), (40, 40, 60, 60, .8, 3)]
        matrix, (counts, hits) = vis.match(gt, pred, 1000, 1000)
        self.assertEqual(matrix[4], {4: 1, 3: 1, "miss": 1})
        self.assertEqual((counts["<0.2%"], hits["<0.2%"]), (3, 1))

    def test_class_priority_duplicates_and_exact_iou_threshold(self):
        gt = [(4, 0, 0, 10, 10)]
        pred = [(0, 0, 10, 10, .99, 3), (0, 0, 5, 10, .9, 4), (0, 0, 5, 10, .8, 4)]
        matrix, (_, hits) = vis.match(gt, pred, 100, 100)
        self.assertEqual(matrix[4], {4: 1})
        self.assertEqual(matrix["background"], {3: 1, 4: 1})
        self.assertEqual(sum(hits.values()), 1)

    def test_area_edges_and_one_prediction_for_two_gt(self):
        gt = [(0, 0, 0, width, 10) for width in (1, 2, 5, 20)]
        matrix, (counts, hits) = vis.match(gt, [(0, 0, 2, 10, .9, 0)], 100, 100)
        self.assertEqual(list(counts.values()), [1, 1, 1, 1])
        self.assertEqual(list(hits.values()), [0, 1, 0, 0])
        self.assertEqual(matrix[0], {0: 1, "miss": 3})

    def test_default_covers_entire_split_and_preview_is_deterministic(self):
        images = list(range(5173))
        self.assertEqual(vis.select_images(images, 0), images)
        self.assertEqual(vis.select_images(images, 3), [0, 1724, 3448])


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.runs = self.root / "runs"
        self.paths = patch.multiple(vis, RUNS=self.runs, DATASETS=self.root)
        self.paths.start()
        self.addCleanup(self.paths.stop)
        images = self.root / "six/images/val"
        labels = self.root / "six/labels/val"
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        self.config = self.root / "six/data.yaml"
        self.config.write_text(yaml.safe_dump({"names": vis.NAMES}), encoding="utf-8")
        for stem, label in [("a", "4 .5 .5 .2 .1"), ("b", "4 .5 .5 .2 .1"), ("c", "")]:
            Image.new("RGB", (100, 100)).save(images / f"{stem}.jpg")
            (labels / f"{stem}.txt").write_text(label, encoding="utf-8")

    def test_mapping_uses_ids_instead_of_yaml_order(self):
        names = dict(reversed(list(enumerate(vis.NAMES))))
        for mapping in (names, {str(i): v for i, v in names.items()}):
            self.config.write_text(yaml.safe_dump({"names": mapping, "nc": 6}, sort_keys=False),
                                   encoding="utf-8")
            vis.validate_classes(self.config)

    def test_incompatible_classes_fail_before_loading_either_source(self):
        swapped = [vis.NAMES[1], vis.NAMES[0], *vis.NAMES[2:]]
        for data in ({"names": dict(enumerate(vis.NAMES[3:])), "nc": 3},
                     {"names": swapped}, {"names": vis.NAMES, "nc": 3},
                     {"names": dict(enumerate(vis.NAMES, 1))}, {}):
            self.config.write_text(yaml.safe_dump(data), encoding="utf-8")
            for source in ("runs/B0_val/predictions.json", "runs/E1/weights/best.pt"):
                with self.subTest(data=data, source=source), redirect_stderr(io.StringIO()) as err:
                    with self.assertRaises(SystemExit) as failure:
                        vis.main([source, "six"])
                    self.assertEqual(failure.exception.code, 2)
                    self.assertIn("data.yaml", err.getvalue())
                    self.assertFalse(self.runs.exists())

    def test_zero_detections_require_confirmation_and_count_all_misses(self):
        path = self.runs / "B0_val/predictions.json"
        path.parent.mkdir(parents=True)
        path.write_text("[]", encoding="utf-8")
        out = self.runs / "B0/vis"
        with self.assertRaisesRegex(ValueError, "--allow-empty-predictions"):
            vis.main([str(path), "six"])
        self.assertFalse(out.exists())
        with self.assertWarnsRegex(UserWarning, "零检出"):
            vis.main([str(path), "six", "--allow-empty-predictions"])
        matrix = (out / "confusion.md").read_text(encoding="utf-8")
        self.assertIn("| scope_distal_end | 0 | 0 | 0 | 0 | 0 | 0 | 2 |", matrix)
        report = (out / "scale_recall.md").read_text(encoding="utf-8")
        self.assertIn("| ≥2% | 2 | 0 | 0.0% |", report)
        self.assertIn("| <0.2% | 0 | 0 | - |", report)

    def test_confirmation_never_accepts_malformed_predictions(self):
        path = self.runs / "B0_val/predictions.json"
        path.parent.mkdir(parents=True)
        for invalid in ("", "[", "{}", "null", '""', "[null]", "[{}]",
                        '[{"file_name":"a.jpg","category_id":5,"bbox":[1,2],"score":0.5}]'):
            with self.subTest(invalid=invalid):
                path.write_text(invalid, encoding="utf-8")
                with self.assertRaises(ValueError):
                    vis.main([str(path), "six", "--allow-empty-predictions"])
                self.assertFalse((self.runs / "B0/vis").exists())

    def test_b0_json_and_e1_live_share_reports(self):
        # a: correct, b: below threshold, c: false positive on an empty frame.
        scores = {"a.jpg": .8, "b.jpg": .24, "c.jpg": .99}
        path = self.runs / "B0_val/predictions.json"
        path.parent.mkdir(parents=True)
        rows = [dict(file_name=name, category_id=5, bbox=[40, 45, 20, 10], score=s)
                for name, s in scores.items()]
        path.write_text(json.dumps(rows), encoding="utf-8")
        vis.main([str(path), "six"])
        b0 = self.runs / "B0/vis"

        def predict(img, **kwargs):
            self.assertEqual(kwargs["conf"], .25)
            box = SimpleNamespace(xyxy=[[40, 45, 60, 55]], cls=4, conf=scores[Path(img).name])
            return [SimpleNamespace(boxes=[box])]

        stub = SimpleNamespace(YOLO=lambda _: SimpleNamespace(predict=predict, names=vis.NAMES))
        with patch.dict(sys.modules, {"ultralytics": stub}):
            vis.main(["runs/E1/weights/best.pt", "six"])
        e1 = self.runs / "E1/vis"
        for name in ("confusion.md", "scale_recall.md"):
            report = (b0 / name).read_text(encoding="utf-8")
            other = (e1 / name).read_text(encoding="utf-8")
            self.assertEqual(report.split("指纹 ")[1], other.split("指纹 ")[1])
        self.assertIn("| ≥2% | 2 | 1 | 50.0% |", report)
        self.assertIn("| <0.2% | 0 | 0 | - |", report)
        matrix = (b0 / "confusion.md").read_text(encoding="utf-8")
        self.assertIn("| background | 0 | 0 | 0 | 0 | 1 | 0 | 0 |", matrix)
        with (e1 / "gallery/frames.csv").open(encoding="utf-8") as f:
            self.assertEqual([r["source"] for r in csv.DictReader(f)], ["a.jpg", "b.jpg"])
        vis.main([str(path), "six", "--limit", "1"])
        self.assertEqual((b0 / "scale_recall.md").read_text(encoding="utf-8"), report)
        self.assertTrue((b0 / "val-1/scale_recall.md").exists())

    def test_no_predictions_for_frame_still_counts_all_gt(self):
        path = self.runs / "E1_val/predictions.json"
        path.parent.mkdir(parents=True)
        row = dict(file_name="a.jpg", category_id=5, bbox=[40, 45, 20, 10], score=.25)
        path.write_text(json.dumps([row]), encoding="utf-8")
        vis.main([str(path), "six"])
        report = (self.runs / "E1/vis/scale_recall.md").read_text(encoding="utf-8")
        self.assertIn("2 帧无记录", report)
        self.assertIn("| ≥2% | 2 | 1 | 50.0% |", report)

    def test_wrong_split_is_rejected_before_writing(self):
        path = self.runs / "B0_val/predictions.json"
        path.parent.mkdir(parents=True)
        path.write_text('[{"file_name":"unknown.jpg","category_id":1}]', encoding="utf-8")
        with self.assertRaises(ValueError):
            vis.main([str(path), "six"])
        self.assertFalse((self.runs / "B0/vis").exists())


if __name__ == "__main__":
    unittest.main()
