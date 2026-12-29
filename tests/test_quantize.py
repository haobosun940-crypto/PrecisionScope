import unittest

import torch

from precisionscope.quantize import fake_quantize


class QuantizeTests(unittest.TestCase):
    def test_fp8_grid(self):
        # Include the format maximum so the dynamic scale is exactly one.
        for fmt, peak, expected in [
            ("e4m3fn", 448.0, [0, 1, 1.125, 1.25, 1.375, 1.5, -0.5625]),
            ("e5m2", 57344.0, [0, 1, 1, 1.25, 1.25, 1.5, -0.625]),
        ]:
            with self.subTest(format=fmt):
                x = torch.tensor([0, 1.04, 1.09, 1.20, 1.32, 1.49, -0.59, peak])
                actual = fake_quantize(x, fmt)
                torch.testing.assert_close(actual, torch.tensor([*expected, peak]))

    def test_bf16_has_no_scaling(self):
        x = torch.tensor([[1.003, -391.4], [1.003, 1e-5]])
        for scaling in ("row", "tensor"):
            self.assertTrue(
                torch.equal(fake_quantize(x, "bf16", scaling=scaling), x.bfloat16().float())
            )

    def test_per_row_avoids_underflow_in_a_small_row(self):
        x = torch.tensor([[[0.0, 0.0], [0.0, 1e-12]], [[1.0, 0.0], [1e-32, 0.0]]])
        for fmt in ("e4m3fn", "e5m2"):
            rounded = fake_quantize(x, fmt)
            self.assertEqual(rounded[0, 1, 1].item(), 0.0)
            self.assertTrue(torch.equal(fake_quantize(x, fmt, scaling="row"), x))

    def test_straight_through_for_zeroes_and_extreme_scales(self):
        for fmt in ("bf16", "e4m3fn", "e5m2"):
            x = torch.tensor([0.0, -4.1, 0.2, 1e-27], requires_grad=True)
            grad = torch.tensor([-3.0, 1e-4, 2.3, 4.0])
            y = fake_quantize(x, fmt)
            y.backward(grad)
            self.assertTrue(torch.equal(x.grad, grad))

    def test_empty_and_extreme_groups(self):
        for fmt in ("e4m3fn", "e5m2"):
            for x in (
                torch.zeros(2, 4),
                torch.empty(0, 4),
                torch.tensor([1e-40]),
                torch.tensor([torch.finfo(torch.float32).max]),
            ):
                self.assertTrue(torch.equal(fake_quantize(x, fmt), x))

    def test_reject_invalid_input(self):
        for value in [float("nan"), float("inf"), -float("inf")]:
            with self.assertRaises(ValueError):
                fake_quantize(torch.tensor([value]), "e4m3fn")
        with self.assertRaises(TypeError):
            fake_quantize(torch.ones(4).half(), "bf16")
        with self.assertRaises(ValueError):
            fake_quantize(torch.ones(4), "int4")
        with self.assertRaises(ValueError):
            fake_quantize(torch.ones(4), "bf16", scaling="block")
        with self.assertRaises(ValueError):
            fake_quantize(torch.tensor([torch.finfo(torch.float32).max]), "bf16")
