import math

import torch
from torch import nn


class FourierEncoder(nn.Module):
    """
    Based on https://github.com/lucidrains/denoising-diffusion-pytorch/blob/main/denoising_diffusion_pytorch/karras_unet.py#L183
    """

    def __init__(self, dim: int):
        super().__init__()
        assert dim % 2 == 0
        half_dim = dim // 2

        # 1. Initialize self.weights
        self.weights = nn.Parameter(torch.randn(half_dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
        - t: b
        Returns:
        - embeddings: b d
        """
        # Step 1: compute frequencies f_i = 2 * pi * w_i * t
        f = 2 * math.pi * self.weights * t.unsqueeze(1)  # b half_dim

        # Step 2: compute sin(f_i) and cos(f_i)
        sin_f = torch.sin(f)  # b half_dim
        cos_f = torch.cos(f)  # b half_dim

        # Step 3: Concatenate and return
        return torch.cat([sin_f, cos_f], dim=1)  # b dim
