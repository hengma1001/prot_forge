import torch
from einops import rearrange
from einops.layers.torch import Rearrange
from torch import nn

from .mlp import MLP


class Patchifier(nn.Module):
    def __init__(self, img_size: int, patch_size: int, dim: int):
        super().__init__()
        assert img_size % patch_size == 0, "Image size must be divisible by patch size"

        # 1. Initialize whatever you need to initialize!
        self.img_size = img_size
        self.patch_size = patch_size
        self.dim = dim

        self.conv = nn.Conv2d(1, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
        - x: (bs, 1, img_size, img_size)
        Returns:
        - x: (bs, 1, img_size, img_size)
        """
        # 2. Do whatver you need to do with whatever you initialized!
        x = self.conv(x)  # (bs, dim, img_size // patch_size, img_size // patch_size)
        x = rearrange(x, "b d h w -> b (h w) d")  # (bs, num_patches, dim)
        return x


class Depatchifier(nn.Module):
    def __init__(self, img_size: int, patch_size: int, dim: int, final_dim: int = 10):
        super().__init__()
        self.patch_size = patch_size
        assert img_size % patch_size == 0, "Image size must be divisible by patch size"
        h = w = img_size // patch_size

        # Initialize whatever you need here
        self.net = nn.Sequential(
            # Norm + MLP
            nn.RMSNorm(dim, elementwise_affine=False),
            MLP([dim, 4 * dim, final_dim * patch_size**2]),
            # Depatchify
            Rearrange("b (h w) (f ph pw) -> b f (h ph) (w pw)", h=h, w=w, f=final_dim, ph=patch_size, pw=patch_size),
            # Final convolution
            nn.Conv2d(final_dim, 1, kernel_size=3, padding=1),
        )

    #   raise NotImplementedError("Implement me in Question 3.4!")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
        - x: b n d
        Returns:
        - x: b 1 32 32
        """

        return self.net(x)
