"""Checks for shared storage, streamed moments, subset selection and route pairing."""

import math
import unittest
from unittest.mock import patch

import torch
from torch import nn

from precisionscope.probe import _chunks, _moments, probe


class MemoryTests(unittest.TestCase):
    def test_share_only_parameter_storage_and_preserve_ties(self):
        linear = nn.Linear(2, 2)
        model = nn.Sequential(linear, nn.BatchNorm1d(2), nn.Linear(2, 2))
        model[2].weight = linear.weight
        original_mean = model[1].running_mean.clone()
        original_grad = linear.weight.grad = torch.full_like(linear.weight, 3)
        x = torch.tensor([[1.0, 2.45], [0.25, 1.88], [1.29, 0.571]])
        copies = []

        def loss(net):
            copies.append(net)
            self.assertIsNot(net[0].weight, linear.weight)
            self.assertIs(net[0].weight, net[2].weight)
            self.assertTrue(net[0].weight.is_leaf)
            self.assertIsNone(net[0].weight.grad)
            self.assertNotEqual(net[1].running_mean.data_ptr(), model[1].running_mean.data_ptr())
            self.assertTrue(torch.equal(net[1].running_mean, original_mean))
            return net(x).square().sum()

        options = {"formats": "e4m3fn", "scope": "joint", "grad_targets": ["2.weight", "0.weight"]}
        (ref,) = probe(model, loss, **options)
        self.assertTrue(all(c[0].weight.data_ptr() != linear.weight.data_ptr() for c in copies))
        copies.clear()
        (test,) = probe(model, loss, memory="shared", **options)
        self.assertTrue(all(c[0].weight.data_ptr() == linear.weight.data_ptr() for c in copies))
        self.assertIsNot(copies[0][0].weight, copies[1][0].weight)
        self.assertEqual(test["grad_targets"], ["0.weight"])
        self.assertEqual(ref, {**test, "memory": "copy"})
        self.assertTrue(torch.equal(model[1].running_mean, original_mean))
        self.assertIs(linear.weight.grad, original_grad)

    def test_accidental_in_place_writes_are_blocked(self):
        model = nn.Linear(2, 2)
        initial = model.weight.detach().clone()

        def bad_fn(net):
            with torch.no_grad():
                net.weight[1].fill_(0)

        with self.assertRaisesRegex(RuntimeError, "read-only"):
            probe(model, bad_fn, memory="shared")
        self.assertTrue(torch.equal(initial, model.weight))

    def test_reject_unsafe_model_and_hooks(self):
        model = nn.Linear(2, 2)
        for handle in (
            model.register_forward_hook(lambda *args: None),
            model.weight.register_hook(lambda grad: grad),
        ):
            with self.assertRaisesRegex(ValueError, "hooks"):
                probe(model, lambda net: net(torch.ones(2)).sum(), memory="shared")
            handle.remove()
        with self.assertRaisesRegex(ValueError, "max_norm"):
            probe(
                nn.Sequential(nn.Embedding(3, 2, max_norm=1), model),
                lambda net: net(torch.tensor([1])).sum(),
                memory="shared",
            )

    def test_cleanup_after_failure(self):
        model = nn.Linear(2, 2)
        before = torch.get_rng_state()
        copies = []

        def fail(net):
            copies.append(net)
            y = net(torch.rand(3, 2))
            if len(copies) == 2:
                raise RuntimeError("failed test pass")
            return y.sum()

        with self.assertRaisesRegex(RuntimeError, "failed test pass"):
            probe(model, fail, memory="shared", route_targets=["<root>"])
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        for net in [model, *copies]:
            self.assertFalse(net._forward_hooks)
            self.assertFalse(net._forward_pre_hooks)

    def test_dense_and_strided_moments_match_fp64(self):
        v = torch.arange(60, dtype=torch.float32).view(3, 5, 4) / 13
        w = torch.cos(v)
        with patch("precisionscope.probe._CHUNK_ELEMENTS", 3):
            for x, y in ((v, w), (v.transpose(1, 2), w.transpose(1, 2)), (v, w[:1].expand_as(v))):
                chunks = list(_chunks(x, y))
                self.assertTrue(all(a.numel() <= 3 and b.numel() <= 3 for a, b in chunks))
                self.assertEqual(sum(a.numel() for a, _ in chunks), x.numel())
                a, b = x.double(), y.double()
                expected = [
                    a.square().sum(),
                    b.square().sum(),
                    (a - b).square().sum(),
                    (a * b).sum(),
                ]
                for val, exact in zip(_moments(x, y), expected):
                    self.assertAlmostEqual(val, exact.item(), places=10)

    def test_invalid_or_empty_selection(self):
        model = nn.Linear(2, 2)
        model.bias.requires_grad_(False)
        for kw in (
            {"grad_targets": []},
            {"grad_targets": ["not_a_param"]},
            {"grad_targets": ["bias"]},
            {"memory": "raw"},
            {"max_modules": False},
            {"max_modules": 0},
            {"max_modules": 10001},
        ):
            with self.subTest(options=kw), self.assertRaises(ValueError):
                probe(model, lambda net: net(torch.ones(2)).sum(), **kw)

    def test_one_sided_gradient_subset_and_module_shares(self):
        model = nn.ModuleDict(
            {
                "gate": nn.Identity(),
                "a": nn.Linear(1, 1, bias=False),
                "b": nn.Linear(1, 1, bias=False),
                "unused": nn.Linear(1, 1),
            }
        )

        def loss(net):
            routed = net["gate"](torch.tensor([448.0, 1.2]))
            if routed[1] < 1.22:
                return net["a"](torch.ones(1)).sum()
            return net["b"](torch.tensor([2.0])).sum()

        options = {"targets": ["gate"], "formats": "e4m3fn", "memory": "shared"}
        (row,) = probe(model, loss, **options)
        self.assertAlmostEqual(row["grad_diff_l2"], math.sqrt(5))
        self.assertEqual(row["module_shares"], {"a": 0.2, "b": 0.8})
        (limited,) = probe(model, loss, max_modules=1, **options)
        self.assertEqual(limited["module_shares"], {"b": 0.8})
        (a,) = probe(model, loss, grad_targets=["a.weight"], **options)
        self.assertEqual(a["grad_rel_l2"], 1.0)
        self.assertEqual(a["module_shares"], {"a": 1.0})
        self.assertEqual(a["ref_only"], ["a.weight"])
        (b,) = probe(model, loss, grad_targets=["b.weight"], **options)
        self.assertIsNone(b["grad_rel_l2"])
        self.assertEqual(b["grad_diff_l2"], 2.0)
        self.assertEqual(b["test_only"], ["b.weight"])
        with self.assertRaisesRegex(ValueError, "disconnected"):
            probe(model, loss, grad_targets=["unused.weight"], **options)

    def test_direct_parent_merges_weight_and_bias(self):
        model = nn.Sequential(nn.Sequential(nn.Linear(2, 1)))
        with torch.no_grad():
            model[0][0].weight.fill_(1)
            model[0][0].bias.zero_()
        (row,) = probe(
            model, lambda m: m(torch.tensor([1.2, 448.0])).square().sum(), formats="e4m3fn"
        )
        self.assertEqual(row["module_shares"], {"0.0": 1.0})
        self.assertLess(row["top_share"], 1.0)
        (same,) = probe(model, lambda m: m(torch.ones(2)).sum(), formats="bf16")
        self.assertEqual(same["module_shares"], {})
        self.assertEqual(same["route_changes"], {})


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.net = nn.ModuleDict(
            {"stem": nn.Identity(), "gate": nn.Identity(), "head": nn.Linear(3, 1)}
        )
        self.options = {
            "targets": "stem",
            "route_targets": ["gate"],
            "formats": "e4m3fn",
            "memory": "shared",
        }

    def test_reordering_is_not_a_route_change(self):
        def loss(net):
            x = net["stem"](torch.tensor([448.0, 1.2]))
            # Row 0 swaps the winners. Row 1 replaces a winner.
            first = torch.tensor([[3.0, 2.0, 1.0], [1.0, 2.0, 3.0]])
            second = torch.tensor([[2.0, 3.0, 1.0], [3.0, 2.0, 1.0]])
            gate = net["gate"](first if x[1] < 1.22 else second)
            unchanged = net["gate"](first[:1])
            return net["head"](gate).sum() + net["head"](unchanged).sum()

        (row,) = probe(self.net, loss, **self.options)
        self.assertEqual(row["route_changes"], {"gate": {"changed": 1, "total": 3}})

    def test_invalid_missing_or_misaligned_calls_fail(self):
        for alternate in (
            None,
            torch.ones(1, 2),
            torch.ones(2, 3),
            torch.ones(2, 1),
            torch.ones(3),
            torch.ones(1, 1, 3),
        ):

            def loss(net, alternate=alternate):
                x = net["stem"](torch.tensor([448.0, 1.2]))
                if x[1] < 1.22:
                    net["gate"](torch.ones(1, 3))
                elif alternate is not None:
                    net["gate"](alternate)
                return net["head"](torch.ones(1, 3)).sum()

            with (
                self.subTest(shape=None if alternate is None else alternate.shape),
                self.assertRaisesRegex(ValueError, "route target"),
            ):
                probe(self.net, loss, **self.options)
