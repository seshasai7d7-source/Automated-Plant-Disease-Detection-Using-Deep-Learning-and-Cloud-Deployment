import csv
import json
import unittest
from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest
from leaf import load, display, predict, pixels


class ProjectTests(unittest.TestCase):
    def test_metrics_and_split(self):
        metrics = json.loads(Path("results/metrics.json").read_text())
        with open("results/split.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len({r["sha256"] for r in rows}))
        ids = {r["sha256"] for r in rows if r["split"] == "test"}
        with open("results/predictions.csv", newline="") as f:
            pred = list(csv.DictReader(f))
        self.assertEqual(ids, {r["sha256"] for r in pred})
        self.assertEqual(len(pred), metrics["test"])
        self.assertAlmostEqual(sum(r["truth"] == r["prediction"] for r in pred)/len(pred),
                               metrics["cnn"]["accuracy"])

    def test_inference(self):
        bundle = load()
        self.assertEqual(len(set(bundle[2])), 15)
        self.assertEqual(len(set(map(display,bundle[2]))),15)
        for case, correct in [("correct", True), ("error", False)]:
            with Image.open("results/"+case+".png") as pair:
                img = pair.crop((0,0,160,160))
                label, score, overlay = predict(bundle,img)
            self.assertIn(label,bundle[2])
            self.assertTrue(0 <= score <= 1)
            self.assertEqual(overlay.size,img.size)
            self.assertEqual(label == "Pepper__bell___Bacterial_spot",correct)

    def test_sizes(self):
        self.assertEqual(pixels(Image.new("L",(64,32))).shape,(160,160,3))
        with self.assertRaises(ValueError):
            pixels(Image.new("1",(5000,4000)))

    def test_streamlit(self):
        app = AppTest.from_file("app.py", default_timeout=90).run()
        self.assertFalse(app.exception)
        for crop, count in [("Tomato",10),("Potato",3),("Bell pepper",2)]:
            app.radio[0].set_value(crop).run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.table[0].value),count)


if __name__ == "__main__":
    unittest.main()

