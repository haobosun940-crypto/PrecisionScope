import json
import math
import random
import unittest

import torch
from torch import nn

from precisionscope.probe import probe


class ProbeTests(unittest.TestCase):
    def test_golden_linear_probe(self):
        model = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[0.5, -0.5]]))
        x = torch.tensor([448.0, 1.2])
        (row,) = probe(model, lambda m: m(input=x).sum(), formats=["e4m3fn"])
        # For a linear scalar loss the weight gradient is the layer input.
        delta = 1.25 - x[1].item()
        norm = math.hypot(448.0, x[1].item())
        self.assertEqual(row["target"], "<root>")
        self.assertEqual(row["loss_ref"], ((x[0] - x[1]) * 0.5).item())
        self.assertEqual(row["loss_delta"], (448 - 1.25) * 0.5 - row["loss_ref"])
        self.assertAlmostEqual(row["grad_ref_l2"], norm)
        self.assertAlmostEqual(row["grad_diff_l2"], delta)
        self.assertAlmostEqual(row["grad_rel_l2"], delta / norm)
        self.assertAlmostEqual(row["activation_rel_l2"], delta / norm)
        self.assertAlmostEqual(
            row["grad_cosine"], (448**2 + x[1].item() * 1.25) / (norm * math.hypot(448, 1.25))
        )
        self.assertEqual(row["top_param"], "weight")
        self.assertEqual(row["top_share"], 1.0)
        self.assertEqual(row["module_shares"], {"<root>": 1.0})
        json.dumps(row, allow_nan=False)

    def test_bf16_reference_is_local_to_each_intervention(self):
        model = nn.Sequential(nn.Linear(2, 2), nn.Sigmoid(), nn.Linear(2, 1))
        x = torch.tensor([0.116, -0.821])

        def fn(m):
            return m(x).sum()

        for scope in ("single", "joint"):
            bf = probe(model, fn, scope=scope, formats=["bf16"])
            rows = probe(model, fn, scope=scope, reference="bf16")
            self.assertEqual(len(rows), 2 * len(bf))
            for row in rows:
                base = next(v for v in bf if v["target"] == row["target"])
                self.assertEqual(row["loss_ref"], base["loss"])
                self.assertNotEqual(row["format"], "bf16")
                self.assertEqual(row["calls"], 2 if scope == "joint" else 1)
        with self.assertRaises(ValueError):
            probe(model, fn, reference="bf16", formats=["bf16"])

    def test_bf16_gradient_reference_and_local_activation_error(self):
        model = nn.Linear(2, 1, bias=False)
        x = torch.tensor([448.0, 1.2])
        (row,) = probe(model, lambda m: m(x).sum(), formats="e4m3fn", reference="bf16")
        self.assertAlmostEqual(row["grad_diff_l2"], 1.25 - 1.203125)
        self.assertAlmostEqual(row["grad_ref_l2"], math.hypot(448.0, 1.203125))
        self.assertAlmostEqual(
            row["activation_rel_l2"], (1.25 - x[1].item()) / math.hypot(448.0, x[1].item())
        )

    def test_union_of_gradients_when_routing_changes(self):
        model = nn.ModuleDict(
            {
                "gate": nn.Identity(),
                "a": nn.Linear(1, 1, bias=False),
                "b": nn.Linear(1, 1, bias=False),
            }
        )

        def loss(net):
            routed = net["gate"](torch.tensor([448.0, 1.2]))
            expert = net["a"] if routed[1] < 1.22 else net["b"]
            return expert(torch.ones(1)).sum()

        (row,) = probe(model, loss, targets=["gate"], formats=["e4m3fn"])
        self.assertEqual(row["ref_only"], ["a.weight"])
        self.assertEqual(row["test_only"], ["b.weight"])
        self.assertEqual(row["top_param"], "a.weight")
        self.assertAlmostEqual(row["top_share"], 0.5)
        self.assertEqual(row["grad_cosine"], 0.0)
        self.assertAlmostEqual(row["grad_rel_l2"], math.sqrt(2))
        self.assertEqual(probe(model, loss, targets=["b"]), [])

    def test_repeated_calls_are_pooled_by_energy_and_count(self):
        model = nn.Linear(2, 1, bias=False)
        x = torch.tensor([448.0, 1.2])
        y = torch.tensor([[448.0, 1e-4], [0.0, 0.0]])
        (row,) = probe(model, lambda m: m(x).sum() + m(y).sum(), formats=["e4m3fn"])
        self.assertEqual(row["calls"], 2)
        self.assertEqual(row["zeroed_fraction"], 0.25)
        error = math.hypot(1.25 - x[1].item(), 1e-4)
        self.assertAlmostEqual(row["activation_rel_l2"], error / math.hypot(448, 448, 1.2, 1e-4))

    def test_zero_denominators_are_missing(self):
        model = nn.Linear(2, 1, bias=False)
        for row in probe(model, lambda m: m(torch.zeros(2)).sum()):
            for field in ("grad_rel_l2", "grad_cosine", "activation_rel_l2", "zeroed_fraction"):
                self.assertIsNone(row[field])
            self.assertEqual(row["grad_diff_l2"], 0)
            json.dumps(row, allow_nan=False)

    def test_same_dropout_and_rng_replay(self):
        model = nn.Sequential(nn.Dropout(0.5), nn.Linear(8, 1))
        states = random.getstate(), torch.get_rng_state()
        draws = []

        def loss(net):
            draws.append((random.random(), torch.rand(()).item()))
            return net(torch.ones(3, 8)).sum()

        with torch.no_grad():
            rows = probe(model, loss, seed=7)
        self.assertTrue(all(r["grad_diff_l2"] == 0 for r in rows))
        self.assertEqual(len(set(draws)), 1)
        self.assertEqual(random.getstate(), states[0])
        self.assertTrue(torch.equal(torch.get_rng_state(), states[1]))

    def test_mixed_modes_and_buffers_survive_a_failed_intervention(self):
        model = nn.Sequential(nn.BatchNorm1d(2), nn.Linear(2, 1))
        model[1].eval()
        model[1].weight.grad = torch.ones_like(model[1].weight)
        grad = model[1].weight.grad
        state = {k: v.clone() for k, v in model.state_dict().items()}
        before = torch.get_rng_state()
        models = []

        def loss(net):
            models.append(net)
            self.assertTrue(net[0].training)
            self.assertFalse(net[1].training)
            result = net(torch.randn(4, 2))
            if len(models) == 2:
                net.train()
                with torch.no_grad():
                    net[1].weight.zero_()
                raise RuntimeError("intentional")
            return result.sum()

        with self.assertRaisesRegex(RuntimeError, "intentional"):
            probe(model, loss)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(all(torch.equal(model.state_dict()[k], v) for k, v in state.items()))
        self.assertFalse(model[1].training)
        self.assertIs(grad, model[1].weight.grad)
        self.assertTrue(all(not m[1]._forward_pre_hooks for m in [model, *models]))

    def test_reject_invalid_probes(self):
        model = nn.Linear(2, 1)
        x = torch.ones(2)
        for kw in (
            {"targets": ["missing"]},
            {"scope": "unknown"},
            {"formats": []},
            {"formats": ["fp32"]},
            {"scaling": "other"},
            {"reference": "other"},
        ):
            with self.subTest(options=kw), self.assertRaises(ValueError):
                probe(model, lambda m: m(x).sum(), **kw)
        with self.assertRaises(TypeError):
            probe(model, lambda m: m(x))
        with self.assertRaises(ValueError):
            probe(model, lambda m: m(x).sum().detach())
        with self.assertRaises(ValueError):
            probe(model, lambda m: m(x).sum() * float("nan"))
        with self.assertRaises(ValueError):
            probe(model, lambda _: model(x).sum())
        with self.assertRaises(TypeError):
            probe(model.half(), lambda m: m(x.half()).sum())
