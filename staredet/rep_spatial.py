"""Reparameterizable spatial adapter for StareDet."""

import torch
from torch import nn


class RepSpatialAdapter(nn.Module):
    """Spatial residual in the Fovea-MoE shared expert.

    Input and output have shape (batch, channels, height, width).
    The zero-initialized projection makes the initial mapping an identity.
    """

    def __init__(self, channels: int = 128):
        super().__init__()
        self.channels = channels
        self.deployed = False
        self.dw3x3 = self._branch(channels, kernel_size=3, padding=1)
        self.dw1x5 = self._branch(channels, kernel_size=(1, 5), padding=(0, 2))
        self.dw5x1 = self._branch(channels, kernel_size=(5, 1), padding=(2, 0))
        self.dw1x1 = self._branch(channels, kernel_size=1, padding=0)
        self.act = nn.SiLU(inplace=False)
        self.project = nn.Conv2d(channels, channels, 1, bias=False)
        nn.init.zeros_(self.project.weight)

    @staticmethod
    def _branch(channels: int, kernel_size, padding) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size, padding=padding, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
        )

    @staticmethod
    def _fuse_bn_fp64(branch: nn.Sequential):
        conv, bn = branch[0], branch[1]
        w = conv.weight.detach().double()
        gamma = bn.weight.detach().double()
        beta = bn.bias.detach().double()
        mean = bn.running_mean.detach().double()
        var = bn.running_var.detach().double()
        scale = gamma / torch.sqrt(var + float(bn.eps))
        w_eq = w * scale.view(-1, 1, 1, 1)
        b_eq = beta - mean * scale
        return w_eq, b_eq

    def switch_to_deploy(self) -> None:
        """Fold the four spatial branches in place, using frozen BN statistics.

        Call eval() first. Convert a copy to preserve the training state dict.
        Run the conversion before entering torch.inference_mode().
        """
        if self.deployed:
            return
        if any(module.training for module in self.modules()):
            raise RuntimeError("Call eval() before switch_to_deploy().")
        if torch.is_inference_mode_enabled():
            raise RuntimeError("Convert outside torch.inference_mode().")

        with torch.no_grad():
            device = self.project.weight.device
            dtype = self.project.weight.dtype
            kernel = torch.zeros(self.channels, 1, 5, 5, device=device, dtype=torch.float64)
            bias = torch.zeros(self.channels, device=device, dtype=torch.float64)

            # Center each filter on the same 5x5 support before summing.
            w3, b3 = self._fuse_bn_fp64(self.dw3x3)
            kernel[:, :, 1:4, 1:4] += w3
            bias += b3

            w15, b15 = self._fuse_bn_fp64(self.dw1x5)
            kernel[:, :, 2:3, 0:5] += w15
            bias += b15

            w51, b51 = self._fuse_bn_fp64(self.dw5x1)
            kernel[:, :, 0:5, 2:3] += w51
            bias += b51

            w1, b1 = self._fuse_bn_fp64(self.dw1x1)
            kernel[:, :, 2:3, 2:3] += w1
            bias += b1

            merged = nn.Conv2d(
                self.channels, self.channels, 5, padding=2, groups=self.channels, bias=True
            ).to(device=device, dtype=dtype)
            merged.weight.copy_(kernel.to(dtype=dtype))
            merged.bias.copy_(bias.to(dtype=dtype))
            self.dw_merged = merged.eval()
            for attr in ('dw3x3', 'dw1x5', 'dw5x1', 'dw1x1'):
                delattr(self, attr)
            self.deployed = True

    def forward(self, original: torch.Tensor) -> torch.Tensor:
        if self.deployed:
            spatial = self.dw_merged(original)
        else:
            spatial = (
                self.dw3x3(original)
                + self.dw1x5(original)
                + self.dw5x1(original)
                + self.dw1x1(original)
            )
        return original + self.project(self.act(spatial))
