import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from precisionscope import load_report, probe, save_report, summarize


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model = torch.nn.Linear(3, 1)
        x = torch.tensor([[0.01, 0.97, 1.0]])
        cls.rows = probe(
            model, lambda net: net(x).sum(), seed=17, reference="bf16", scaling="row", scope="joint"
        )

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)

    def test_export_round_trip_and_inferred_protocol(self):
        path = save_report(self.rows, self.out, meta={"model": "custom"})
        self.assertEqual(
            {p.name for p in self.out.iterdir()},
            {"report.html", "measurements.csv", "summary.csv", "report.json"},
        )
        data = load_report(path)
        self.assertEqual(
            data["meta"],
            {
                "model": "custom",
                "steps": 1,
                "seed": 17,
                "memory": "copy",
                "max_modules": 8,
                "grad_targets": None,
                "reference": "bf16",
                "scope": "joint",
                "scaling": "row",
            },
        )
        self.assertEqual(data["rows"], [dict(row, step=0) for row in self.rows])
        with (self.out / "measurements.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 2)
        with self.assertRaises(FileExistsError):
            save_report(self.rows, self.out)
        self.assertEqual(load_report(path), data)

    def test_cannot_silently_change_protocol(self):
        for key, value in (
            ("reference", "fp32"),
            ("scope", "single"),
            ("seed", 1),
            ("scaling", "tensor"),
            ("steps", 3),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                save_report(self.rows, self.out, meta={key: value})

    def test_undefined_values_do_not_reduce_the_mean(self):
        a = dict(self.rows[0], grad_rel_l2=0.1, step=0)
        b = dict(a, grad_rel_l2=None, step=1, test_only=["expert.weight"])
        c = dict(a, grad_rel_l2=0.5, step=2)
        (group,) = summarize([a, b, c])
        self.assertAlmostEqual(group["mean_grad_rel_l2"], 0.3)
        self.assertEqual(group["max_grad_rel_l2"], 0.5)
        self.assertEqual(group["support_changed_steps"], 1)
        self.assertEqual(group["valid_grad_steps"], 2)
        self.assertEqual(group["observed_steps"], 3)
        self.assertIsNone(summarize([b])[0]["mean_grad_rel_l2"])

    def test_invalid_data_and_duplicate_checkpoints(self):
        a = self.rows[0]
        for rows in (
            [],
            [a, a],
            [dict(a, loss=float("nan"))],
            [dict(a, zeroed_fraction=1.1)],
            [dict(a, calls=0)],
            [dict(a, grad_cosine=-1.02)],
            [dict(a, step=-1)],
            [{}],
        ):
            with self.assertRaises(ValueError):
                save_report(rows, self.out)
        p = self.out / "bad.json"
        p.write_text('{"schema_version":2}')
        with self.assertRaisesRegex(ValueError, "schema"):
            load_report(p)

    def test_html_and_csv_escape_user_supplied_labels(self):
        label = '=1+1</script><script>throw "BAD"</script>'
        path = save_report([dict(self.rows[0], target=label)], self.out)
        html = path.with_suffix(".html").read_text(encoding="utf-8")
        self.assertNotIn("=1+1</script>", html)
        self.assertEqual(json.loads(path.read_text())["rows"][0]["target"], label)
        with (self.out / "summary.csv").open() as f:
            self.assertEqual(next(csv.DictReader(f))["target"], "'" + label)
