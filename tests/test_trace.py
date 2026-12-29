import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

from precisionscope import TrainingTrace, load_report, recover_trace, save_report, summarize


class TraceTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.journal = self.root / "trace"
        self.net = nn.Sequential(nn.Linear(4, 5), nn.Dropout(0.2), nn.Linear(5, 2))
        self.x = torch.tensor([[0.24, -1.2, 7.0, -0.04], [0.7, 0.0, 3.0, 0.0]])
        self.options = {
            "model_name": "mlp",
            "batch_id": "fixed",
            "every": 3,
            "memory": "shared",
            "seed": 11,
            "metadata": {"planned_updates": 7},
        }

    def loss(self, model):
        return model(self.x).square().mean()

    def trace(self, **opts):
        return TrainingTrace(self.journal, self.loss, **{**self.options, **opts})

    def test_interrupted_trace_recovery_and_resume(self):
        trace = self.trace()
        self.assertEqual(trace.record(self.net, 0), 6)
        self.assertEqual(trace.record(self.net, 1), 0)
        self.assertEqual(trace.record(self.net, 3), 6)
        (self.journal / ".pending-crash").write_bytes(b"{")
        data = load_report(recover_trace(self.journal, self.root / "partial"))
        self.assertEqual(data["meta"]["updates"], 3)
        self.assertEqual(data["meta"]["steps"], 2)
        with self.assertRaises(FileExistsError):
            self.trace()
        with self.assertRaises(ValueError):
            self.trace(resume=True, batch_id="other")
        second = self.trace(resume=True)
        self.assertEqual(second.last_step, 3)
        with self.assertRaises(ValueError):
            second.record(self.net, 3)
        self.assertEqual(second.record(self.net, 6), 6)
        self.assertEqual(second.record(self.net, 7, force=True), 6)
        data = load_report(second.export(self.root / "final"))
        self.assertEqual([0, 3, 6, 7], sorted({r["step"] for r in data["rows"]}))
        self.assertEqual(data["meta"]["updates"], 7)
        self.assertEqual(data["meta"]["steps"], 4)
        self.assertFalse(list(self.journal.glob("*.pt")))

    def test_trace_cannot_change_training_trajectory_or_grad_accumulation(self):
        baseline = self.net.state_dict()

        def train(with_probes):
            net = nn.Sequential(nn.Linear(4, 5), nn.Dropout(0.2), nn.Linear(5, 2))
            net.load_state_dict(baseline)
            opt = torch.optim.AdamW(net.parameters())
            trace = self.trace() if with_probes else None
            torch.manual_seed(123)
            for step in range(4):
                opt.zero_grad()
                self.loss(net).backward()
                if trace:
                    trace.record(net, step)
                self.loss(net).backward()
                opt.step()
            return net.state_dict(), torch.rand(8)

        a, state = train(False)
        b, after = train(True)
        self.assertTrue(torch.equal(state, after))
        for k in a:
            self.assertTrue(torch.equal(a[k], b[k]))

    def test_corrupt_and_incompatible_observations_fail_closed(self):
        trace = self.trace()
        trace.record(self.net, 0)
        self.net.eval()
        with self.assertRaisesRegex(ValueError, "structure"):
            trace.record(self.net, 3)
        p = self.journal / "step-0.json"
        data = json.loads(p.read_text())
        data["rows"][0]["module_shares"] = {"a": 0.9, "b": 0.3}
        p.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "shares"):
            trace.export(self.root / "corrupt")
        self.assertFalse((self.root / "corrupt/report.json").exists())

    def test_tied_parameter_aliases_and_limited_support(self):
        self.net[0] = nn.Linear(4, 4)
        self.net[2] = self.net[0]
        trace = self.trace(grad_targets=["2.weight", "0.weight"])
        trace.record(self.net, 0)
        trace = self.trace(grad_targets=["2.weight", "0.weight"], resume=True)
        trace.record(self.net, 3)
        data = load_report(trace.export(self.root / "out"))
        self.assertEqual(data["meta"]["grad_targets"], ["0.weight"])

    def test_route_summary_counts_decisions_and_rejects_invalid_totals(self):
        trace = self.trace()
        trace.record(self.net, 0)
        row = load_report(self.journal / "step-0.json")["rows"][0]
        a = dict(row, route_changes={"gate": {"changed": 1, "total": 2}})
        b = dict(row, step=1, route_changes={"gate": {"changed": 0, "total": 8}})
        (metric,) = summarize([a, b])
        self.assertAlmostEqual(metric["route_change_rate"], 0.1)
        with self.assertRaisesRegex(ValueError, "route counts"):
            save_report([dict(a, route_changes={"gate": {"changed": 3, "total": 2}})], self.root)

    def test_custom_protocol_and_invalid_schedule(self):
        for opts in [
            {"every": 0},
            {"max_modules": 0},
            {"seed": -1},
            {"batch_id": ""},
            {"metadata": {"steps": 3}},
            {"memory": "alias"},
        ]:
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                self.trace(**opts)
        t = self.trace()
        with self.assertRaises(ValueError):
            t.record(self.net, -1)
        self.assertFalse(self.journal.exists())
