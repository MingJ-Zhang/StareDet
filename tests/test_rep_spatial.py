"""CPU checks for the shared expert's spatial residual and deployment form."""

import unittest
from copy import deepcopy

import torch
from torch import nn

from staredet import RepSpatialAdapter


class RepSpatialTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_identity_and_first_update(self):
        block = RepSpatialAdapter(channels=8)
        x = torch.randn(2, 8, 9, 11, requires_grad=True)
        out = block(x)
        torch.testing.assert_close(out, x, rtol=0, atol=0)
        out.square().mean().backward()
        grad = block.project.weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().max().item(), 0)

    def test_requires_eval(self):
        with self.assertRaisesRegex(RuntimeError, "eval"):
            RepSpatialAdapter().switch_to_deploy()

    @torch.no_grad()
    def test_folding(self):
        block = RepSpatialAdapter().eval()
        # A zero projection would hide every error in the fused convolution.
        nn.init.normal_(block.project.weight, std=0.05)
        for layer in block.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.weight.uniform_(0.3, 1.5)
                layer.bias.normal_()
                layer.running_mean.normal_()
                layer.running_var.uniform_(0.2, 2.0)

        deployed = deepcopy(block)
        deployed.switch_to_deploy()
        merged = deployed.dw_merged
        self.assertEqual(merged.kernel_size, (5, 5))
        self.assertEqual(merged.groups, 128)
        self.assertFalse(any(isinstance(m, nn.BatchNorm2d) for m in deployed.modules()))
        deployed.switch_to_deploy()
        self.assertIs(deployed.dw_merged, merged)

        for h, w in [(1, 1), (7, 12), (16, 23)]:
            with self.subTest(height=h, width=w):
                x = torch.randn(2, 128, h, w)
                expected = block(x)
                self.assertFalse(torch.allclose(expected, x))
                torch.testing.assert_close(deployed(x), expected, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
