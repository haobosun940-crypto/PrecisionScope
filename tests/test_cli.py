import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from precisionscope import load_report
from precisionscope.cli import main


class CLITests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)

    def run_cli(self, *args, expected=0):
        log = StringIO()
        with redirect_stdout(log), redirect_stderr(log):
            result = main(list(map(str, args)))
        self.assertEqual(result, expected, log.getvalue())
        return log.getvalue()

    def test_consistent_seed_and_offline_report_regeneration(self):
        args = ["demo", "--model", "mlp", "--steps", 2, "--formats", "bf16", "e5m2"]
        for name in ("a", "b"):
            self.run_cli(*args, "--out", self.out / name)
        a = self.out / "a" / "report.json"
        self.assertEqual(a.read_bytes(), (self.out / "b" / "report.json").read_bytes())
        data = load_report(a)
        self.assertEqual(len(data["rows"]), 12)
        self.assertEqual(data["meta"]["updates"], 1)
        self.run_cli("report", a, "--out", self.out / "regen")
        self.assertEqual(load_report(self.out / "regen" / "report.json"), data)

    def test_joint_bf16_row_mode(self):
        self.run_cli(
            "demo",
            "--model",
            "moe",
            "--steps",
            3,
            "--scope",
            "joint",
            "--targets",
            "stem",
            "gate",
            "--scaling",
            "row",
            "--reference",
            "bf16",
            "--out",
            self.out,
        )
        data = load_report(self.out / "report.json")
        self.assertEqual(len(data["rows"]), 6)
        for row in data["rows"]:
            self.assertEqual(row["calls"], 2)
            self.assertEqual(row["target"], "stem + gate")
            self.assertIn(row["format"], ("e4m3fn", "e5m2"))

    def test_sparse_sampling_and_recovery(self):
        out = self.out / "wide"
        self.run_cli(
            "demo",
            "--model",
            "moe-wide",
            "--steps",
            5,
            "--every",
            3,
            "--out",
            out,
            "--grad-targets",
            "head.weight",
            "head.bias",
            "--memory",
            "shared",
            "--targets",
            "head",
            "--formats",
            "e5m2",
        )
        data = load_report(out / "report.json")
        self.assertEqual([r["step"] for r in data["rows"]], [0, 3, 4])
        self.assertEqual(data["meta"]["steps"], 3)
        self.assertEqual(data["meta"]["grad_targets"], ["head.bias", "head.weight"])
        for row in data["rows"]:
            self.assertEqual(len(row["route_changes"]), 4)
            self.assertEqual(sum(c["changed"] for c in row["route_changes"].values()), 0)
        self.run_cli("recover", out / "trace", "--out", self.out / "copy")
        self.assertEqual(data, load_report(self.out / "copy" / "report.json"))

    def test_diagnostics(self):
        self.assertIn("gate", self.run_cli("demo", "--list-targets"))
        self.assertIn("unknown targets", self.run_cli("demo", "--targets", "missing", expected=2))
        self.assertIn("steps", self.run_cli("demo", "--steps", 0, expected=2))
