import unittest

import torch
from torch.nn import functional as F

from precisionscope.models import BATCH, make_task


class DemoTaskTests(unittest.TestCase):
    def test_rng_state_and_replay(self):
        before = torch.random.get_rng_state()
        for kind in ("mlp", "moe"):
            model, probe, train = make_task(kind, 17)
            clone, repeat_probe, repeat_train = make_task(kind, 17)
            for a, b in zip(model.parameters(), clone.parameters()):
                self.assertTrue(torch.equal(a, b))
            x = probe(model)
            y = train(model, 2)
            train(model, 3)
            self.assertEqual(x.item(), repeat_probe(clone).item())
            self.assertEqual(y.item(), train(model, 2).item())
            self.assertEqual(y.item(), repeat_train(clone, 2).item())
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_held_out_inputs_and_step_order(self):
        model, probe, train = make_task("mlp", 17)
        batches = []
        handle = model.stem.register_forward_pre_hook(lambda m, xs: batches.append(xs[0]))
        try:
            probe(model)
            train(model, 0)
            train(model, 1)
            train(model, 0)
            probe(model)
        finally:
            handle.remove()
        self.assertTrue(torch.equal(batches[0], batches[4]))
        self.assertTrue(torch.equal(batches[1], batches[3]))
        self.assertEqual(torch.cat(batches[:3]).unique(dim=0).size(0), 3 * BATCH)

    def test_sparse_routing_matches_dense_reference_and_trains_gate(self):
        model, probe, _ = make_task("moe", 17)
        calls = []
        hooks = [
            m.register_forward_pre_hook(lambda m, xs: calls.append(xs[0].size(0)))
            for m in model.experts
        ]
        inputs = []
        hooks.append(model.register_forward_pre_hook(lambda m, xs: inputs.append(xs[0])))
        try:
            probe(model).backward()
        finally:
            for hook in hooks:
                hook.remove()
        self.assertEqual(sum(calls), 2 * BATCH)
        self.assertGreater(model.gate.weight.grad.norm().item(), 0)
        with torch.no_grad():
            x = inputs[0]
            h = F.silu(model.stem(x))
            logits = model.gate(h)
            values, indices = logits.topk(2)
            weights = torch.zeros_like(logits).scatter(1, indices, values.softmax(1))
            outputs = torch.stack([F.silu(expert(h)) for expert in model.experts], dim=1)
            expected = model.head((weights.unsqueeze(-1) * outputs).sum(dim=1))
            torch.testing.assert_close(model(x), expected)

    def test_validation(self):
        for invalid in (("other", 17), ("moe", -1), ("mlp", True)):
            with self.assertRaises(ValueError):
                make_task(*invalid)
        model, _, train = make_task("mlp", 0)
        with self.assertRaises(ValueError):
            train(model, -1)


if __name__ == "__main__":
    unittest.main()
