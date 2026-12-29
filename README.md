# StareDet

Project website for **StareDet: A Foveated Mixture-of-Experts Architecture for Anti-UAV Detection of Tiny Targets** by Mingjie Zhang, Xiangyin Zhang, Kai Chen and Yongxu Zhou.

[Open the project page](https://staredet.mingjiezhang.cn/)

## Code availability

**Partial release.** We have released the [PyTorch implementation of the spatial adapter](staredet/rep_spatial.py) from the Fovea-MoE shared expert, together with [tests for deployment equivalence](tests/test_rep_spatial.py). **We will release the full StareDet code, including the detector, training pipeline, and evaluation scripts, upon acceptance of the paper.**

## Reparameterizable spatial adapter

The adapter takes a shared feature map of shape `[B, C, H, W]` and preserves its shape. At P3 and P4, StareDet uses 128 channels. During training, four parallel depthwise convolutions (3×3, 1×5, 5×1, and 1×1) each feed a batch normalization layer. For deployment, `switch_to_deploy()` folds the normalization statistics into the kernels and combines them in FP64 into a single 5×5 depthwise convolution. The SiLU activation, pointwise projection, and residual connection stay in place.

### Quick start

We tested the adapter with Python 3.12 and PyTorch 2.8.0 on CPU. From the repository root, run the following commands. No dataset or checkpoint is required.

```bash
python -m pip install torch
python -m unittest discover -s tests -v
```

The projection starts at zero so the adapter initially passes its input through unchanged. This example uses a nonzero projection to make the comparison meaningful.

```python
from copy import deepcopy

import torch
from staredet import RepSpatialAdapter

torch.manual_seed(42)
adapter = RepSpatialAdapter(channels=128).eval()
torch.nn.init.normal_(adapter.project.weight, std=0.05)
x = torch.randn(1, 128, 24, 42)

# Conversion replaces the branches in place. Keep the original for comparison.
deployed = deepcopy(adapter)
deployed.switch_to_deploy()
with torch.inference_mode():
    reference = adapter(x)
    result = deployed(x)
    torch.testing.assert_close(result, reference, rtol=1e-5, atol=1e-5)
    print("Maximum absolute error", (result - reference).abs().max().item())
```

## Project website

Open index.html locally or serve the root directory with any static file server. No build step is required.

The interactive viewer magnifies ground-truth annotations from DUT Anti-UAV, DUT-DVE and UAVSwarmV2. The architecture diagrams are from the authors' manuscript. Benchmark values are provisional and subject to verification. The sample frames remain subject to their respective dataset terms.

The page is set in Manrope body text and Newsreader display type, both self-hosted and distributed under the [SIL Open Font License](OFL.txt) (Newsreader license: [OFL-Newsreader.txt](OFL-Newsreader.txt)).
