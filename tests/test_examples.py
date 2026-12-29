"""Small offline integrity checks on published examples. No external weights required."""

import json
import unittest
from pathlib import Path

from precisionscope import load_report, summarize

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class PublishedExamples(unittest.TestCase):
    def test_v1_and_v2_samples(self):
        old = load_report(EXAMPLES / "sample/report.json")
        self.assertEqual(len(old["rows"]), 168)
        self.assertNotIn("module_shares", old["rows"][0])
        d = load_report(EXAMPLES / "trace/report.json")
        self.assertEqual(len(d["rows"]), 144)
        peak = max(d["rows"], key=lambda x: x["grad_rel_l2"])
        self.assertEqual(
            (peak["target"], peak["format"], peak["step"]), ("blocks.0.gate", "e4m3fn", 12)
        )
        self.assertAlmostEqual(peak["grad_rel_l2"], 0.35825052248)
        self.assertEqual(sum(g["changed"] for g in peak["route_changes"].values()), 2)
        self.assertEqual(sum(g["total"] for g in peak["route_changes"].values()), 256)
        self.assertLess(sum(peak["module_shares"].values()), 1)
        self.assertEqual(summarize(d["rows"])[0]["route_decisions"], 2048)

    def test_pretrained_example_matches_independent_ablation(self):
        d = load_report(EXAMPLES / "trace/smollm2.json")
        ablation = json.loads((EXAMPLES / "trace/ablation.json").read_text(encoding="utf-8"))
        self.assertEqual(len(d["rows"]), 18)
        self.assertEqual(d["meta"]["grad_targets"], ablation["meta"]["grad_targets"])
        for fmt, result in ablation["results"].items():
            (row,) = [
                r
                for r in d["rows"]
                if r["step"] == 0
                and r["format"] == fmt
                and r["target"] == ablation["meta"]["target"]
            ]
            for k in ("loss_delta", "grad_rel_l2", "activation_rel_l2", "zeroed_fraction"):
                self.assertAlmostEqual(row[k], result["full"][k], places=10)
